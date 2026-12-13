"""Hot/cold expert placement: which experts go in logic, which stay in ROM.

A first-order model, not a design tool. Routing statistics are synthetic.
Every constant below is an assumption; see README.md for where each comes from.
"""
import argparse
import json

import numpy as np

# Model shape (GLM-5.3 public figures: 753B total, ~40B active, 78 layers of which 75 MoE, 256 experts, top-8).
TOTAL, ACTIVE = 753e9, 40e9
MOE_LAYERS, ALL_LAYERS, EXPERTS, TOPK = 75, 78, 256, 8
EXPERT_PARAMS = (TOTAL - ACTIVE) / (MOE_LAYERS * (EXPERTS - TOPK))  # uniform experts assumed
ALWAYS_ON = ACTIVE - MOE_LAYERS * TOPK * EXPERT_PARAMS

# Area: transistors per weight, and transistors per reticle-sized die (Taalas HC1).
T_ROM_64, T_SERIAL = 7, 55
DIE = 53e9
# ROM area relative to 64 rows per bitline, from the total-area column of Ankhdjet's 7 nm depth sweep.
ROM_AREA_SCALE = {16: 289 / 198, 32: 228 / 198, 64: 1.0, 128: 182 / 198, 256: 175 / 198}

CLOCK_NS, ACT_BITS = 0.667, 8
ATTN_PRODUCTS, FFN_PRODUCTS = 3, 2
TOPICS, FAVOURED = 32, 24

# name: (expert popularity skew, topic boost, topic popularity skew)
REGIMES = {
    "uniform": (0.0, 1.0, 0.0),
    "skewed": (1.0, 1.0, 0.0),
    "clustered": (0.0, 1000.0, 0.0),
    "concentrated": (0.0, 1000.0, 1.5),
}


class Layer:
    """Synthetic top-8 routing for one layer."""

    def __init__(self, rng, skew, boost, topic_skew):
        base = 1.0 / np.arange(1, EXPERTS + 1) ** skew
        rng.shuffle(base)
        self.pref = np.tile(base, (TOPICS, 1))
        for t in range(TOPICS):
            self.pref[t, rng.choice(EXPERTS, FAVOURED, replace=False)] *= boost
        p = 1.0 / np.arange(1, TOPICS + 1) ** topic_skew
        self.topic_p = p / p.sum()

    def sample(self, rng, tokens):
        topic = rng.choice(TOPICS, tokens, p=self.topic_p)
        keys = np.log(self.pref[topic]) + rng.gumbel(size=(tokens, EXPERTS))  # Gumbel top-k
        return np.argsort(-keys, axis=1)[:, :TOPK]


def by_utilization(chosen, n_hot):
    use = np.bincount(chosen.ravel(), minlength=EXPERTS)
    return np.argsort(-use)[:n_hot]


def by_coverage(chosen, n_hot):
    """Greedy: prefer experts that complete tokens which are already nearly all-hot."""
    hot = np.zeros(EXPERTS, bool)
    member = np.zeros((chosen.shape[0], EXPERTS), bool)
    np.put_along_axis(member, chosen, True, axis=1)
    for _ in range(n_hot):
        missing = TOPK - (member & hot).sum(1)
        weight = np.where(missing > 0, 1.0 / np.maximum(missing, 1) ** 2, 0.0)
        score = (member * weight[:, None]).sum(0)
        score[hot] = -1
        hot[int(np.argmax(score))] = True
    return np.flatnonzero(hot)


def all_hot_share(chosen, hot_set):
    hot = np.zeros(EXPERTS, bool)
    hot[hot_set] = True
    return float(hot[chosen].all(1).mean())


def cost(p_all_hot, hot_fraction, always_on_logic, rom_rows):
    t_rom = T_ROM_64 * ROM_AREA_SCALE[rom_rows]
    ns_rom, ns_serial = rom_rows * ACT_BITS * CLOCK_NS, ACT_BITS * CLOCK_NS
    n_hot = hot_fraction * EXPERTS * MOE_LAYERS
    transistors = (ALWAYS_ON * (T_SERIAL if always_on_logic else t_rom)
                   + n_hot * EXPERT_PARAMS * T_SERIAL
                   + (EXPERTS * MOE_LAYERS - n_hot) * EXPERT_PARAMS * t_rom)
    ns_always = ns_serial if always_on_logic else ns_rom
    ns_ffn = p_all_hot * ns_serial + (1 - p_all_hot) * ns_rom  # a layer waits for its slowest selected expert
    ns_token = (ALL_LAYERS * ATTN_PRODUCTS * ns_always
                + MOE_LAYERS * FFN_PRODUCTS * ns_ffn
                + (ALL_LAYERS - MOE_LAYERS) * FFN_PRODUCTS * ns_always)
    return transistors / DIE, 1e9 / ns_token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=3000)
    ap.add_argument("--layers", type=int, default=4, help="independent synthetic layers to average over")
    ap.add_argument("--rom-rows", type=int, default=64, choices=sorted(ROM_AREA_SCALE))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    fractions = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]
    out = {"expert_params": EXPERT_PARAMS, "always_on": ALWAYS_ON, "rom_rows": args.rom_rows, "rows": []}
    for label, logic in (("all_rom", False), ("always_on_in_logic", True)):
        dies, tps = cost(0.0, 0.0, logic, args.rom_rows)
        out[label] = {"dies": dies, "tokens_per_s": tps}

    for name, params in REGIMES.items():
        layers = [Layer(np.random.default_rng([args.seed, i]), *params) for i in range(args.layers)]
        profile = [l.sample(np.random.default_rng([args.seed, i, 1]), args.tokens) for i, l in enumerate(layers)]
        held_out = [l.sample(np.random.default_rng([args.seed, i, 2]), args.tokens) for i, l in enumerate(layers)]
        for f in fractions:
            n_hot = round(f * EXPERTS)
            for policy, pick in (("utilization", by_utilization), ("coverage", by_coverage)):
                p = float(np.mean([all_hot_share(t, pick(pr, n_hot)) for pr, t in zip(profile, held_out)]))
                dies, tps = cost(p, f, True, args.rom_rows)
                out["rows"].append({"regime": name, "hot_fraction": f, "policy": policy,
                                    "p_all_hot": p, "dies": dies, "tokens_per_s": tps})
    if args.json:
        print(json.dumps(out, indent=1))
        return
    print(f"expert size {EXPERT_PARAMS/1e6:.1f}M params; always-on {ALWAYS_ON/1e9:.1f}B params; ROM rows {args.rom_rows}")
    for label in ("all_rom", "always_on_in_logic"):
        print(f"{label:20} {out[label]['dies']:4.0f} dies  {out[label]['tokens_per_s']:9,.0f} tokens/s")
    print(f"{'regime':13} {'hot %':>5} {'dies':>5} | {'by utilization':>26} | {'by coverage':>26}")
    for name in REGIMES:
        for f in fractions:
            r = {x["policy"]: x for x in out["rows"] if x["regime"] == name and x["hot_fraction"] == f}
            u, c = r["utilization"], r["coverage"]
            print(f"{name:13} {f*100:5.0f} {u['dies']:5.0f} | all-hot {u['p_all_hot']*100:5.1f}%  {u['tokens_per_s']:9,.0f} t/s"
                  f" | all-hot {c['p_all_hot']*100:5.1f}%  {c['tokens_per_s']:9,.0f} t/s")


if __name__ == "__main__":
    main()
