"""Post-training quantization of a float MLP into the golden model's integer format. Version 0.

Deliberately simple: one real-valued scale per layer for the weights, biases rounded at accumulator
scale, and a power-of-two requantization shift chosen from calibration data. The scales are only an
interpretation of the integers; hardware sees the integers and the shifts.
"""

import numpy as np

from ouroboros.golden.mlp import Layer, QuantizedMLP
from ouroboros.golden.numerics import linear, relu, requantize


def quantize_mlp(
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    calibration: np.ndarray,
    in_bits: int,
    weight_bits: int,
    act_bits: int,
    coverage: float = 0.999,
) -> QuantizedMLP:
    """weights[k]: (neurons, fan_in) floats. calibration: (n, inputs) unsigned integers, taken as scale 1."""
    w_max = (1 << (weight_bits - 1)) - 1
    act_max = (1 << act_bits) - 1
    layers: list[Layer] = []
    a = np.asarray(calibration, dtype=np.int64)
    x_scale, bits = 1.0, in_bits
    for k, (w, b) in enumerate(zip(weights, biases, strict=True)):
        w_scale = float(np.abs(w).max()) / w_max
        w_int = np.clip(np.rint(w / w_scale), -w_max - 1, w_max).astype(np.int64)
        b_int = np.rint(b / (w_scale * x_scale)).astype(np.int64)
        if k == len(weights) - 1:
            layers.append(Layer(w_int, b_int, weight_bits))
            break
        acc = relu(linear(a, w_int, b_int, bits, weight_bits))
        target = max(float(np.quantile(acc, coverage)), 1.0)
        shift = max(0, int(np.ceil(np.log2(target / act_max))))
        layers.append(Layer(w_int, b_int, weight_bits, shift=shift, out_bits=act_bits))
        a = requantize(acc, shift, act_bits)
        x_scale, bits = w_scale * x_scale * (1 << shift), act_bits
    return QuantizedMLP(in_bits=in_bits, layers=tuple(layers))
