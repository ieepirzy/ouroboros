"""The golden model: the single source of truth for what every op computes (docs/numerics.md)."""

from ouroboros.golden.mlp import Layer, QuantizedMLP
from ouroboros.golden.numerics import (
    accumulator_range,
    accumulator_width,
    linear,
    relu,
    requantize,
    signed_width,
)

__all__ = [
    "Layer",
    "QuantizedMLP",
    "accumulator_range",
    "accumulator_width",
    "linear",
    "relu",
    "requantize",
    "signed_width",
]
