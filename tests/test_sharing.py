"""Shared partial sums: the rewritten layer computes the same integers, within the ranges it declares."""

import numpy as np
import pytest

from ouroboros.lower import share, unshared
from ouroboros.lower import sharing as sharing_module


def random_weights(rng, neurons, fan_in, bits, zeros=0.3):
    weights = rng.integers(-(1 << (bits - 1)), 1 << (bits - 1), size=(neurons, fan_in))
    weights[rng.random(weights.shape) < zeros] = 0
    return weights


def evaluate(layer, x):
    """Run the layer as written: every shared sum in order, then every neuron. x is (vectors, inputs)."""
    values = list(x.T)
    for signal in layer.signals[layer.inputs :]:
        a, b, shift, sign = signal.parts
        values.append(values[a] + sign * (values[b] << shift))
    zero = np.zeros(len(x), dtype=np.int64)
    neurons = [sum((sign * (values[i] << shift) for i, shift, sign in row), zero) for row in layer.rows]
    return values, np.stack(neurons, axis=1)


@pytest.mark.parametrize("levels", [0, 1, 2, None])
@pytest.mark.parametrize("seed", range(4))
def test_shared_layer_computes_the_same_sums_within_declared_ranges(seed, levels):
    rng = np.random.default_rng(seed)
    in_bits = int(rng.integers(2, 9))
    weights = random_weights(rng, 24, 40, int(rng.integers(2, 9)))
    layer = share(weights, in_bits, levels, block=16)
    top = (1 << in_bits) - 1
    # Each signal's extremes: every input at the end of its range that pushes the signal up, or down.
    coef = layer.coefficients()
    x = np.vstack([rng.integers(0, top + 1, size=(200, 40)), top * (coef > 0), top * (coef < 0)])
    values, neurons = evaluate(layer, x)
    assert np.array_equal(neurons, x @ weights.T)
    for signal, value in zip(layer.signals, values, strict=True):
        assert (value.min(), value.max()) == (signal.lo, signal.hi)  # exact, not just safe


def test_a_pair_in_two_neurons_is_built_once_and_counted_by_hand():
    # Both neurons need x0 + 2*x1. With 8-bit inputs that sum is at most 765, 10 bits.
    weights = np.array([[1, 2, 0], [1, 2, 4]])
    before, after = unshared(weights, 8), share(weights, 8)
    (shared,) = after.signals[3:]
    assert shared.parts == (0, 1, 1, 1) and (shared.lo, shared.hi, shared.width) == (0, 765, 10)
    assert after.rows == (((3, 0, 1),), ((2, 2, 1), (3, 0, 1)))
    assert before.adder_bits() == 5 * 8
    assert after.adder_bits() == (8 + 8 - 10) + 10 + (8 + 10)


def test_opposite_signs_and_repeated_digits_share_too():
    # x0 - x1 in one neuron, x1 - x0 in the other: one signal, used with both signs.
    layer = share(np.array([[1, -1], [-1, 1]]), 8)
    assert len(layer.signals) == 3 and layer.signals[2].signed
    assert sorted(sign for row in layer.rows for _, _, sign in row) == [-1, 1]
    # 5*x0 = x0 + 4*x0 in every neuron: an input pairs with itself.
    layer = share(np.array([[5], [5], [-5], [10]]), 8)
    assert [s.parts for s in layer.signals[1:]] == [(0, 0, 2, 1)]


def test_one_bit_inputs_share_nothing():
    # Two 1-bit values make a 2-bit sum, so no neuron would add fewer bits.
    weights = random_weights(np.random.default_rng(0), 64, 16, 4, zeros=0.1)
    assert len(share(weights, 1).signals) == 16
    assert len(share(weights, 8).signals) > 16


def test_levels_bound_the_nesting_and_more_levels_never_cost_adders_here():
    weights = random_weights(np.random.default_rng(1), 32, 32, 4)
    layers = [share(weights, 8, levels) for levels in (0, 1, 2, None)]
    assert [max(s.level for s in layer.signals) for layer in layers[:3]] == [0, 1, 2]
    assert max(s.level for s in layers[3].signals) > 2
    bits = [layer.adder_bits() for layer in layers]
    assert bits == sorted(bits, reverse=True) and bits[-1] < 0.7 * bits[0]
    assert layers[0].adder_bits() == unshared(weights, 8).adder_bits()


def test_sharing_stays_inside_a_block():
    weights = random_weights(np.random.default_rng(2), 32, 24, 4)
    layer = share(weights, 8, block=8)
    assert len(layer.signals) > 24
    for row in layer.coefficients()[24:]:
        assert len({j // 8 for j in np.flatnonzero(row)}) == 1


def test_a_wrong_rewrite_is_refused(monkeypatch):
    """The exactness check can fail: a pass that loses one sign must not return a layer."""
    terms = sharing_module._Block.terms

    def one_sign_lost(self):
        (i, signal, shift, sign), *rest = terms(self)
        return [(i, signal, shift, -sign), *rest]

    monkeypatch.setattr(sharing_module._Block, "terms", one_sign_lost)
    with pytest.raises(AssertionError, match="reproduce"):
        share(random_weights(np.random.default_rng(3), 16, 16, 4), 8)
