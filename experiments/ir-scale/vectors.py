"""Write random input vectors and the expected outputs of emit.py's network, as hex for $readmemh.

Usage: vectors.py WEIGHTS.npz LAYERS N SEED OUT_PREFIX
"""
import sys

import numpy as np

from emit import ACT_BITS, SHIFT, acc_width


def reference(x, weights):
    """Integer reference for emit.py's numerics. x: (n, inputs) of unsigned 8-bit values."""
    a = x.astype(object)
    for k, w in enumerate(weights):
        width = acc_width(w.shape[1])
        s = (a @ w.astype(object).T) % (1 << width)          # exact sum, kept to `width` bits
        if k == len(weights) - 1:
            return s
        signed = np.where(s >= (1 << (width - 1)), 0, s)     # ReLU on the two's-complement value
        a = (signed >> SHIFT) % (1 << ACT_BITS)              # keep bits [SHIFT+7:SHIFT], no saturation


def pack(rows, bits):
    out = []
    for r in rows:
        v = 0
        for j, e in enumerate(r):
            v |= int(e) << (j * bits)
        out.append(f"{v:x}")
    return "\n".join(out) + "\n"


def main():
    npz, sizes, n, seed, prefix = sys.argv[1], [int(s) for s in sys.argv[2].split("-")], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    data = np.load(npz)
    weights = [data[f"arr_{k}"] for k in range(len(sizes) - 1)]
    x = np.random.default_rng(seed).integers(0, 256, size=(n, sizes[0]))
    y = reference(x, weights)
    open(prefix + ".in.hex", "w").write(pack(x, ACT_BITS))
    open(prefix + ".out.hex", "w").write(pack(y, acc_width(sizes[-2])))
    print(f"vectors={n} in_bits={ACT_BITS*sizes[0]} out_bits={acc_width(sizes[-2])*sizes[-1]}")


if __name__ == "__main__":
    main()
