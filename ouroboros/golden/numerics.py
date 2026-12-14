"""Integer primitives of the numerics specification, version 0 (docs/numerics.md).

Everything here is exact integer arithmetic. Values are numpy int64 arrays; every function
checks that its inputs fit the declared formats, so a format violation is an error, never a wrap.
"""

import numpy as np

MAX_WIDTH = 62  # values are held in int64; wider formats need a different carrier


def signed_width(lo: int, hi: int) -> int:
    """Smallest two's-complement width that holds every integer in [lo, hi]."""
    if lo > hi:
        raise ValueError(f"empty range [{lo}, {hi}]")
    width = 1
    while not (-(1 << (width - 1)) <= lo and hi <= (1 << (width - 1)) - 1):
        width += 1
    return width


def _check_unsigned(x: np.ndarray, bits: int, what: str) -> None:
    if x.size and (x.min() < 0 or x.max() > (1 << bits) - 1):
        raise ValueError(f"{what} outside unsigned {bits}-bit range: [{x.min()}, {x.max()}]")


def _check_signed(x: np.ndarray, bits: int, what: str) -> None:
    if x.size and (x.min() < -(1 << (bits - 1)) or x.max() > (1 << (bits - 1)) - 1):
        raise ValueError(f"{what} outside signed {bits}-bit range: [{x.min()}, {x.max()}]")


def accumulator_range(weights: np.ndarray, bias: np.ndarray, in_bits: int) -> tuple[int, int]:
    """Exact range of `weights @ x + bias` over every unsigned `in_bits`-bit input, across all neurons.

    The weights are constants, so the bound is computed from their actual values: the largest sum
    takes the maximum input wherever a weight is positive and zero elsewhere, and the reverse for the smallest.
    """
    x_max = (1 << in_bits) - 1
    w = weights.astype(object)
    b = bias.astype(object)
    hi = (np.where(w > 0, w, 0).sum(axis=1) * x_max + b).max()
    lo = (np.where(w < 0, w, 0).sum(axis=1) * x_max + b).min()
    return int(lo), int(hi)


def accumulator_width(weights: np.ndarray, bias: np.ndarray, in_bits: int) -> int:
    """Width of the signed accumulator for a layer: the smallest that can never overflow."""
    width = signed_width(*accumulator_range(weights, bias, in_bits))
    if width > MAX_WIDTH:
        raise ValueError(f"accumulator needs {width} bits, more than the {MAX_WIDTH} this implementation carries")
    return width


def linear(x: np.ndarray, weights: np.ndarray, bias: np.ndarray, in_bits: int, weight_bits: int) -> np.ndarray:
    """Exact `x @ weights.T + bias`. x: (batch, fan_in) unsigned; weights: (neurons, fan_in) signed."""
    x, weights, bias = (np.asarray(a, dtype=np.int64) for a in (x, weights, bias))
    _check_unsigned(x, in_bits, "activation")
    _check_signed(weights, weight_bits, "weight")
    accumulator_width(weights, bias, in_bits)  # raises if the exact result would not fit the carrier
    return x @ weights.T + bias


def relu(acc: np.ndarray) -> np.ndarray:
    return np.maximum(acc, 0)


def requantize(acc: np.ndarray, shift: int, out_bits: int) -> np.ndarray:
    """Divide a non-negative value by 2**shift, rounding half up, then saturate to unsigned `out_bits`."""
    acc = np.asarray(acc, dtype=np.int64)
    if shift < 0:
        raise ValueError("shift must be non-negative")
    if acc.size and acc.min() < 0:
        raise ValueError("requantize is defined on non-negative values; apply relu first")
    rounded = (acc + (1 << (shift - 1))) >> shift if shift > 0 else acc
    return np.minimum(rounded, (1 << out_bits) - 1)
