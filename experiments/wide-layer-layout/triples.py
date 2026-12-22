"""Estimate what sharing sums of three would save on one-bit activations. An adder count: no hardware is built.

Two one-bit values add up to a two-bit value, so a shared pair saves nothing. Three also add up to two bits, and a
shared full adder saves one full adder in every neuron that reads it but the first. This picks triples greedily,
always the one most neurons need, and lets later triples use the outputs of earlier ones. See README.md.
"""

import argparse

import numpy as np
from run import weights


def best_triple(w: np.ndarray, column: np.ndarray) -> tuple[int, tuple[int, int, int, int, int]]:
    """(uses, (i, j, k, a, b)): the most common s_i + a*s_j + b*s_k, up to its overall sign."""
    best, triple = 0, (0, 0, 0, 1, 1)
    for i in range(w.shape[1] - 2):
        others = i + 1 + np.flatnonzero(column[i + 1 :] == column[i])
        reads = w[:, i] != 0
        if len(others) < 2 or reads.sum() <= best:
            continue
        relative = w[reads][:, others] * w[reads, i : i + 1]
        same, opposite = (relative > 0).astype(np.float32), (relative < 0).astype(np.float32)
        for a, first in ((1, same), (-1, opposite)):
            for b, second in ((1, same), (-1, opposite)):
                uses = np.triu(first.T @ second, 1)
                if uses.max() > best:
                    j, k = np.unravel_index(uses.argmax(), uses.shape)
                    best, triple = int(uses.max()), (i, others[j], others[k], a, b)
    return best, triple


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=int, default=32)
    p.add_argument("--neurons", type=int, nargs="+", default=[16, 64, 128, 256])
    a = p.parse_args()
    for neurons in a.neurons:
        w = weights("ternary", neurons, a.inputs)  # one column per signal, +1 or -1 where a neuron adds it
        column = np.zeros(a.inputs, dtype=int)  # the power of two each signal counts for
        bits = int(np.abs(w).sum())
        shared = saved = 0
        while True:
            uses, (i, j, k, s, t) = best_triple(w, column)
            if uses < 2:
                break
            sign = w[:, i].copy()
            readers = (sign != 0) & (w[:, j] == s * sign) & (w[:, k] == t * sign)
            assert readers.sum() == uses
            w[np.ix_(readers, [i, j, k])] = 0
            output = np.where(readers, sign, 0)[:, None]  # read twice: the sum bit, and the carry one column up
            w, column = np.hstack([w, output, output]), np.append(column, [column[i], column[i] + 1])
            live = w.any(axis=0)
            w, column = w[:, live], column[live]
            shared, saved = shared + 1, saved + uses - 1
        # A full adder leaves one bit fewer. About two rows of bits are left for the final adder.
        alone = bits - neurons * (np.log2(0.6 * a.inputs) + 1.5)
        print(
            f"{a.inputs} inputs, {neurons} neurons: {alone:.0f} full adders without sharing, "
            f"{alone - saved:.0f} with {shared} shared triples, {alone / (alone - saved):.2f}x fewer"
        )


if __name__ == "__main__":
    main()
