"""How large a model fits entirely in logic, for a given amount of silicon.

Parameters = dies x transistors per die x density multiplier / transistors per weight.
Counts weights only: no KV cache, attention scoring, control or wiring overhead.
"""
import argparse

DIE = 53e9  # transistors in one reticle-sized die as actually built (Taalas HC1, 6 nm, 815 mm2)

STYLES = {  # transistors per weight
    "bit-serial, any low-bit format (estimate)": 55,
    "parallel, ternary (measured)": 230,
    "parallel, 4-bit (measured)": 520,
    "parallel, bf16-style (measured)": 1530,
}
SILICON = {  # reticle-sized dies
    "1 die": 1,
    "1 package, 9 dies side by side": 9,
    "card, one side": 16,
    "card, both sides": 32,
    "one wafer-scale part": 56,
}


def fmt(n):
    return f"{n/1e9:.1f}B" if n >= 1e9 else f"{n/1e6:.0f}M"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--density", type=float, default=1.0, help="transistors per die relative to HC1")
    args = ap.parse_args()
    print(f"density x{args.density:g} relative to HC1 (53B transistors per die)")
    print(f"{'':34}" + "".join(f"{k.split(',')[0] + ' ' + k.split(',')[1].split('(')[0].strip():>22}" for k in STYLES))
    for name, dies in SILICON.items():
        print(f"{name:34}" + "".join(f"{fmt(dies * DIE * args.density / t):>22}" for t in STYLES.values()))


if __name__ == "__main__":
    main()
