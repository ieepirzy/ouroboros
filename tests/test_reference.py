"""The golden forward pass against three independent implementations of the same semantics.

- arbitrary-precision Python integers, one element at a time;
- float64 arithmetic in numpy, with division and floor in place of shifts;
- PyTorch in float64 (skipped when torch is not installed).

All four must agree exactly: every value involved is an integer far below 2**53.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from ouroboros.golden import Layer, QuantizedMLP

try:
    import torch
except ImportError:  # the reference extra is optional
    torch = None

MODELS = Path(__file__).resolve().parent.parent / "models"


def random_model(rng, sizes, in_bits, weight_bits, act_bits):
    layers = []
    for k in range(len(sizes) - 1):
        lo, hi = -(1 << (weight_bits - 1)), (1 << (weight_bits - 1))
        last = k == len(sizes) - 2
        layers.append(
            Layer(
                weights=rng.integers(lo, hi, size=(sizes[k + 1], sizes[k])),
                bias=rng.integers(-200, 200, size=sizes[k + 1]),
                weight_bits=weight_bits,
                shift=0 if last else int(rng.integers(0, 7)),
                out_bits=0 if last else act_bits,
            )
        )
    return QuantizedMLP(in_bits=in_bits, layers=tuple(layers))


def python_int_forward(model, x):
    out = []
    for row in x.tolist():
        a = row
        for k, layer in enumerate(model.layers):
            acc = [
                sum(w * v for w, v in zip(ws, a, strict=True)) + b
                for ws, b in zip(layer.weights.tolist(), layer.bias.tolist(), strict=True)
            ]
            if k == len(model.layers) - 1:
                break
            a = [min(math.floor(max(v, 0) / 2**layer.shift + 0.5), 2**layer.out_bits - 1) for v in acc]
        out.append(acc)
    return np.array(out)


def float_forward(model, x):
    a = x.astype(np.float64)
    for k, layer in enumerate(model.layers):
        acc = a @ layer.weights.astype(np.float64).T + layer.bias.astype(np.float64)
        if k == len(model.layers) - 1:
            return acc.astype(np.int64)
        a = np.minimum(np.floor(np.maximum(acc, 0.0) / 2.0**layer.shift + 0.5), 2.0**layer.out_bits - 1)


def torch_forward(model, x):
    a = torch.tensor(x, dtype=torch.float64)
    for k, layer in enumerate(model.layers):
        lin = torch.nn.Linear(layer.weights.shape[1], layer.weights.shape[0], dtype=torch.float64)
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(layer.weights, dtype=torch.float64))
            lin.bias.copy_(torch.tensor(layer.bias, dtype=torch.float64))
            acc = lin(a)
            if k == len(model.layers) - 1:
                return acc.numpy().astype(np.int64)
            a = torch.clamp(torch.floor(torch.relu(acc) / 2.0**layer.shift + 0.5), max=2.0**layer.out_bits - 1)


CASES = [((8, 6, 4), 4, 4, 4), ((64, 16, 10), 5, 4, 4), ((64, 16, 10), 5, 8, 8), ((20, 12, 9, 5), 8, 6, 3)]


@pytest.mark.parametrize(("sizes", "in_bits", "weight_bits", "act_bits"), CASES)
def test_random_models_agree_with_independent_references(sizes, in_bits, weight_bits, act_bits):
    rng = np.random.default_rng(hash(sizes) % 2**32)
    for _ in range(5):
        model = random_model(rng, sizes, in_bits, weight_bits, act_bits)
        x = rng.integers(0, 1 << in_bits, size=(40, sizes[0]))
        golden = model.forward(x)
        assert np.array_equal(golden, python_int_forward(model, x))
        assert np.array_equal(golden, float_forward(model, x))


@pytest.mark.skipif(torch is None, reason="torch not installed")
@pytest.mark.parametrize(("sizes", "in_bits", "weight_bits", "act_bits"), CASES)
def test_random_models_agree_with_pytorch(sizes, in_bits, weight_bits, act_bits):
    rng = np.random.default_rng(hash(sizes) % 2**32 + 1)
    for _ in range(5):
        model = random_model(rng, sizes, in_bits, weight_bits, act_bits)
        x = rng.integers(0, 1 << in_bits, size=(40, sizes[0]))
        assert np.array_equal(model.forward(x), torch_forward(model, x))


@pytest.mark.skipif(torch is None, reason="torch not installed")
@pytest.mark.parametrize("name", ["digits_w4a4.json", "digits_w8a8.json"])
def test_digit_classifier_agrees_with_pytorch(name):
    model = QuantizedMLP.from_json((MODELS / name).read_text())
    x = np.load(MODELS / "digits_float.npz")["x_test"]
    assert np.array_equal(model.forward(x), torch_forward(model, x))


def test_the_references_can_disagree_with_a_wrong_model():
    """Guard against a comparison that cannot fail: a different rounding rule must be caught."""
    rng = np.random.default_rng(7)
    model = random_model(rng, (8, 6, 4), 4, 4, 4)
    model = QuantizedMLP(
        model.in_bits, (Layer(model.layers[0].weights, model.layers[0].bias, 4, shift=3, out_bits=4), model.layers[1])
    )
    x = rng.integers(0, 16, size=(200, 8))

    def truncating_forward(m, x):
        a = x.astype(np.int64)
        first, last = m.layers
        a = np.minimum(np.maximum(a @ first.weights.T + first.bias, 0) >> first.shift, 15)  # rounds down, not half up
        return a @ last.weights.T + last.bias

    assert not np.array_equal(model.forward(x), truncating_forward(model, x))
