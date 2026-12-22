"""How much shared partial sums save as a layer gets more neurons, by weight type and activation width.

Counts adder bits (SharedLayer.adder_bits), the compiler's own estimate of full adders. No synthesis is run.
Prints one line per case. See README.md.
"""

import argparse
import time
from multiprocessing import Pool

import numpy as np

from ouroboros.lower import share, unshared

FAN_IN = 32


def weights(kind: str, neurons: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    if kind == "ternary":
        return rng.choice([-1, 0, 1], p=[0.3, 0.4, 0.3], size=(neurons, FAN_IN))
    # Gaussian, scaled so that the largest of many values reaches 7: what a per-tensor 4-bit quantizer gives.
    return np.clip(np.rint(rng.normal(size=(neurons, FAN_IN)) * 2), -7, 7).astype(int)


def case(job: tuple[str, int, int, int | None]) -> str:
    kind, bits, neurons, levels = job
    w = weights(kind, neurons)
    start = time.perf_counter()
    before, after = unshared(w, bits).adder_bits(), share(w, bits, levels).adder_bits()
    seconds = time.perf_counter() - start
    depth = "any" if levels is None else levels
    return (
        f"{kind:8} {bits}-bit activations {neurons:5} neurons, levels {depth!s:>3}: "
        f"{before / w.size:6.2f} -> {after / w.size:5.2f} adder bits per weight, x{before / after:.2f}, {seconds:.0f} s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neurons", type=int, nargs="+", default=[16, 64, 256, 1024])
    parser.add_argument("--bits", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    jobs = [(k, b, n, lv) for k in ("ternary", "int4") for b in args.bits for n in args.neurons for lv in (2, None)]
    with Pool(args.processes) as pool:
        for line in pool.imap(case, jobs):
            print(line, flush=True)
