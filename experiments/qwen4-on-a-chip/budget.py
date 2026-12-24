"""Does Qwen4-35B-A3B fit on one die, with every weight in mask ROM?

An estimate, not a layout. Shapes come from the published checkpoint, and area and clock from the ROM blocks laid out in
../rom-block. The memory for context, the cost of sharing adders and the cost of scale factors are estimates.

    python budget.py             # the tables in the README
    python budget.py --share 8   # list the parts with 8 experts on each set of adders
"""

import argparse
from dataclasses import dataclass, replace

import numpy as np
from usage import EXPERTS, LAYERS, PER_TOKEN, covered, hottest, load

DIE_MM2 = 815  # Taalas HC1, close to the largest a lithography machine can expose
BITS = 8  # activation bits, one per clock

# Laid out: (rows, inputs, µm² of the whole block per weight, µm² per weight inside the arrays, clock in ns).
# The first two are new, see README.md. The others are in ../rom-block/README.md.
LAYOUTS = [
    (256, 512, 1484.5 / 32768, 0.01156, 1.047),
    (256, 2048, 3057.6 / 131072, 0.01156, 1.385),
    (256, 2560, 3557.3 / 163840, 0.01156, 1.404),
    (64, 2560, 6307.9 / 163840, 0.01691, 1.767),
]
ARRAY = {rows: array for rows, _, _, array, _ in LAYOUTS}
CLOCK = {rows: clock for rows, _, _, _, clock in LAYOUTS}  # the slowest of each depth comes last
# What a neuron needs outside the arrays grows with the weights it reads per clock.
PER_READ, PER_NEURON = np.polyfit(
    *zip(*[(n / rows, (total - array) * n) for rows, n, total, array, _ in LAYOUTS if rows == 256], strict=True), 1
)
ROM_FJ = 15.7  # per ternary digit and activation bit, 256 rows, 2,560 inputs
LOGIC_UM2 = 0.156  # per ternary weight, logic shared for energy

# Estimates.
SELECT = 0.131 / 2 / 0.88  # µm² per bit line to pick one expert's: half an AO22 gate, 88% fill
GROUP, SCALE_BITS = 128, 8  # one 8-bit scale factor per 128 weights, as in T-Qwen4
SRAM_MIB_PER_MM2 = 24.7 / 8  # WikiChip's estimate for TSMC N7
CONTEXT = 8192


@dataclass(frozen=True)
class Matrix:
    name: str
    inputs: int
    outputs: int
    copies: int
    digits: int = 3  # ternary digits per weight: 27 levels, as in T-Qwen4 for everything but the experts
    rows: int = 256
    share: int = 1  # matrices that take turns on one set of adders

    @property
    def weights(self) -> int:
        return self.inputs * self.outputs * self.copies

    @property
    def mm2(self) -> float:
        cells = self.digits + SCALE_BITS / GROUP
        select = 2 * SELECT / self.rows if self.share > 1 else 0
        neuron = self.digits * (PER_READ * self.inputs / self.rows + PER_NEURON)
        neuron += PER_NEURON  # one more running total, to apply the scale factors and join the digits
        per_output = self.inputs * cells * (ARRAY[self.rows] + select) + neuron / self.share
        return per_output * self.outputs * self.copies / 1e6


ALWAYS = [
    Matrix("Output head", 2048, 248320, 1),
    Matrix("Linear attention, in", 2048, 8192 + 4096 + 32 + 32, 30),
    Matrix("Linear attention, out", 4096, 2048, 30),
    Matrix("Sparse attention, in", 2048, 8192 + 512 + 512 + 640, 10),
    Matrix("Sparse attention, out", 4096, 2048, 10),
    Matrix("Mixing before each block, down", 8192, 256, 81),
    Matrix("Mixing before each block, up", 256, 8192, 81),
    Matrix("Mixing, weight of each branch", 8192, 4, 80),
    Matrix("Shared expert, up", 2048, 1024 + 1, 40),
    Matrix("Shared expert, down", 512, 2048, 40),
    Matrix("Router", 2048, 256, 40, digits=6),
    Matrix("n-gram features, in", 2048, 8192 + 2048, 1),
]
# From the checkpoint's own tensor list. The n-gram table and the token embedding are read, not multiplied.
VECTORS, EMBEDDING, NGRAM, DRAFT, VISION = 1_717_376, 508_559_360, 20_480_458_752, 858_624_768, 446_571_248
CHECKPOINT = 56_823_261_808
FIVE_LEVELS = 16.8 / (16.8 + 75.1)  # the share of T-Qwen4's expert weights with levels -2 to 2: two digits
EXPERT_BITS = 1.69 * (1 - FIVE_LEVELS) + 2.5 * FIVE_LEVELS  # stored bits per expert weight, scale factors included
BROAD = ("unsloth", "bartowski")  # the two texts that spread their use most evenly


def experts(share: int, digits: int | None = None) -> list[Matrix]:
    """The routed experts. By default most are ternary and some have five levels."""
    n = LAYERS * EXPERTS
    two = round(n * FIVE_LEVELS)
    kinds = [(n, digits)] if digits else [(n - two, 1), (two, 2)]
    return [
        matrix
        for copies, d in kinds
        for matrix in (
            Matrix(f"Experts, {d} digit{'s' * (d > 1)}, up", 2048, 1024, copies, d, share=share),
            Matrix(f"Experts, {d} digit{'s' * (d > 1)}, down", 512, 2048, copies, d, share=share),
        )
    ]


def mm2(parts: list[Matrix]) -> float:
    return sum(part.mm2 for part in parts)


def turns(p: np.ndarray, share: int, tokens: int = 2000, seed: int = 0) -> float:
    """Mean number of turns a layer needs when experts that share adders must wait for each other.

    Each expert is chosen as often as in the data. Which ones are chosen *together* is not in the data, so here it is
    random. Groups are formed by usage: the hottest experts go to different groups.
    """
    if share == 1:
        return 1.0
    rng, groups, total = np.random.default_rng(seed), EXPERTS // share, 0.0
    for use in p:
        rank = np.argsort(np.argsort(-use))
        lap, place = np.divmod(rank, groups)
        group = np.where(lap % 2, groups - 1 - place, place)
        # Systematic sampling in random order: exactly 8 experts per token, each with its own probability.
        order = np.argsort(rng.random((tokens, EXPERTS)), axis=1)
        reach = np.cumsum(use[order], axis=1) - rng.random((tokens, 1))
        chosen = np.ceil(reach) - np.ceil(reach - use[order]) > 0
        count = np.zeros((tokens, groups), dtype=int)
        np.add.at(count, (np.nonzero(chosen)[0], group[order][chosen]), 1)
        if not (abs(count.sum(1) - PER_TOKEN) <= 1).all():
            raise SystemExit("the sampler did not choose 8 experts per token")
        total += count.max(1).mean()
    return total / len(p)


def token_us(turns_: float, mixing_rows: int = 256) -> float:
    """Time for one token to pass through the model, matrix products only.

    In each layer nine products wait for each other: mix (2), attention in and out, mix (2), router, expert up and down.
    A further turn adds one product, not two, because up and down can overlap.
    """
    product = {rows: rows * BITS * clock / 1000 for rows, clock in CLOCK.items()}
    layer = 4 * product[mixing_rows] + (4 + turns_) * product[256]
    return LAYERS * layer + 2 * product[mixing_rows] + 2 * product[256]  # and a last mix, n-gram features, output head


def session_mm2(context: int) -> tuple[float, float]:
    """SRAM for one conversation: (state of the linear attention at 16 bits, keys and values at 8 bits)."""
    state = 30 * 32 * 128 * 128 * 2
    keys = 10 * (512 + 512 + 128 // 4) * context
    return tuple(size / 2**20 / SRAM_MIB_PER_MM2 for size in (state, keys))


def check() -> None:
    counted = sum(m.weights for m in ALWAYS + experts(1)) + VECTORS + EMBEDDING + NGRAM + DRAFT + VISION
    if counted != CHECKPOINT:
        raise SystemExit(f"the shapes add up to {counted:,} parameters, the checkpoint has {CHECKPOINT:,}")
    for rows, n, total, array, _ in LAYOUTS:
        fit = array + (PER_READ * n / rows + PER_NEURON) / n
        print(f"  {rows:4} rows, {n:4} inputs: laid out {total:.4f} µm² per weight, formula {fit:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--share", type=int, default=16, help="experts per set of adders, for the list of parts")
    a = p.parse_args()
    print(f"A neuron needs {PER_NEURON:.1f} + {PER_READ:.2f} x (weights read per clock) µm² outside the arrays")
    check()

    print(f"\nParts, {a.share} experts on each set of adders{'':12}weights   digits     mm²")
    for part in ALWAYS + experts(a.share):
        print(f"  {part.name:44}{part.weights / 1e9:8.3f} B{part.digits:6}{part.mm2:10.1f}")

    usage, always = load(), mm2(ALWAYS)
    state, keys = session_mm2(CONTEXT)
    print(f"\nAlways used {always:.0f} mm², one conversation {state:.0f} + {keys:.0f} mm² ({CONTEXT} tokens)\n")
    print("Experts per  Experts   Everything  Left on    Turns per layer, by text")
    print(f"adder set    mm²       mm²         {DIE_MM2} mm²    " + " ".join(f"{name[:12]:>12}" for name in usage))
    waits = {}
    for share in (1, 2, 4, 8, 16, 32):
        area = mm2(experts(share))
        total = area + always + state + keys
        waits[share] = {name: turns(use, share) for name, use in usage.items()}
        row = " ".join(f"{value:12.2f}" for value in waits[share].values())
        print(f"{share:<13}{area:<10.0f}{total:<12.0f}{DIE_MM2 - total:<11.0f}{row}")

    print("\nOne conversation, matrix products only (tokens/s), turns as for the first text")
    for share, by_text in waits.items():
        wait = next(iter(by_text.values()))
        now, shallow, ideal = token_us(wait), token_us(wait, 64), token_us(1)
        speeds = f"{1e6 / now:5.0f}, no waiting {1e6 / ideal:5.0f}, mixing at 64 rows {1e6 / shallow:5.0f}"
        print(f"  {share:2} per set: {speeds}")
    mixing = [m for m in ALWAYS if m.name.startswith("Mixing before")]
    print(f"  mixing at 64 rows costs {mm2([replace(m, rows=64) for m in mixing]) - mm2(mixing):.0f} mm²")

    both = mm2(experts(16)) + always + state + keys
    print(f"\nWhat would make room, from {both:.0f} mm² with 16 experts per set")
    print(f"  the conversation in memory outside the chip: {-state - keys:.0f} mm²")
    print(f"  every expert ternary, none with five levels: {mm2(experts(16, 1)) - mm2(experts(16)):.0f} mm²")
    nine = mm2([replace(m, digits=2) for m in ALWAYS])
    print(f"  nine levels, not 27, for what is always used: {nine - always:.0f} mm²")
    print(f"  the less used half of the experts in memory outside the chip: {-mm2(experts(16)) / 2:.0f} mm²")
    for name in BROAD:
        away = PER_TOKEN * LAYERS * (1 - covered(usage[name], hottest(usage[name], EXPERTS // 2)))
        megabytes = away * sum(m.weights for m in experts(1)) / LAYERS / EXPERTS * EXPERT_BITS / 8e6
        print(f"    a token then uses {away:.0f} of its 320 experts from there, {megabytes:.0f} MB ({name})")

    used = sum(m.weights * m.digits for m in ALWAYS)
    routed = sum(m.weights * m.digits for m in experts(1)) * PER_TOKEN / EXPERTS
    joules = (used + routed) * BITS * ROM_FJ * 1e-15
    print(f"\nEnergy {joules * 1e3:.2f} mJ per token, {routed / (used + routed):.0%} of it in the routed experts")
    print(f"Always-used weights in logic: {used * LOGIC_UM2 / 1e6:.0f} mm²")
    for name in BROAD:
        hot = covered(usage[name], hottest(usage[name], 8))
        area = 8 / EXPERTS * sum(m.weights * m.digits for m in experts(1)) * LOGIC_UM2 / 1e6
        print(f"The 8 hottest experts of each layer in logic: {area:.0f} mm² for {hot:.0%} of expert uses ({name})")
    print(f"Experts with 27 levels instead, {a.share} per set: {mm2(experts(a.share, 3)):.0f} mm²")


if __name__ == "__main__":
    main()
