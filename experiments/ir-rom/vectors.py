"""Random ROM contents and input streams, with expected dot products. Usage: vectors.py N SEED OUT_DIR"""
import sys

import numpy as np

n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(seed)
w = rng.integers(-128, 128, 64)
x = rng.integers(0, 256, (n, 64))
y = (x @ w) % (1 << 24)
open(f"{out}/weights.hex", "w").write("\n".join(f"{int(v) & 0xff:02x}" for v in w) + "\n")
open(f"{out}/x.hex", "w").write("\n".join(f"{int(v):02x}" for v in x.ravel()) + "\n")
open(f"{out}/y.hex", "w").write("\n".join(f"{int(v):06x}" for v in y) + "\n")
