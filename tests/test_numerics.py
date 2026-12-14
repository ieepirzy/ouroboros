"""The integer primitives, against hand-computed values and brute force."""

import itertools

import numpy as np
import pytest

from ouroboros.golden import accumulator_range, accumulator_width, linear, relu, requantize, signed_width


@pytest.mark.parametrize(
    ("lo", "hi", "width"),
    [(0, 0, 1), (-1, 0, 1), (0, 1, 2), (-128, 127, 8), (-129, 127, 9), (0, 127, 8), (0, 128, 9), (-25, 50, 7)],
)
def test_signed_width(lo, hi, width):
    assert signed_width(lo, hi) == width


def test_accumulator_range_by_hand():
    w = np.array([[3, -2], [1, 1]])
    b = np.array([5, -4])
    # 4-bit inputs, so x is 0..15. Neuron 0: 3*15+5 = 50 down to -2*15+5 = -25. Neuron 1: 30-4 = 26 down to -4.
    assert accumulator_range(w, b, in_bits=4) == (-25, 50)
    assert accumulator_width(w, b, in_bits=4) == 7


def test_accumulator_range_is_exact_by_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = rng.integers(-8, 8, size=(3, 3))
        b = rng.integers(-50, 50, size=3)
        every_input = np.array(list(itertools.product(range(8), repeat=3)))
        acc = linear(every_input, w, b, in_bits=3, weight_bits=4)
        assert (int(acc.min()), int(acc.max())) == accumulator_range(w, b, in_bits=3)


def test_linear_by_hand():
    w = np.array([[3, -2], [1, 1]])
    b = np.array([5, -4])
    x = np.array([[15, 0], [0, 15], [2, 7]])
    assert linear(x, w, b, in_bits=4, weight_bits=4).tolist() == [[50, 11], [-25, 11], [-3, 5]]


def test_linear_rejects_values_outside_their_format():
    w, b = np.array([[1, 1]]), np.array([0])
    with pytest.raises(ValueError, match="activation"):
        linear(np.array([[16, 0]]), w, b, in_bits=4, weight_bits=4)
    with pytest.raises(ValueError, match="activation"):
        linear(np.array([[-1, 0]]), w, b, in_bits=4, weight_bits=4)
    with pytest.raises(ValueError, match="weight"):
        linear(np.array([[1, 0]]), np.array([[8, 0]]), b, in_bits=4, weight_bits=4)


def test_relu():
    assert relu(np.array([-3, 0, 4])).tolist() == [0, 0, 4]


def test_requantize_rounds_half_up():
    # v / 4, halves rounded up: 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75
    assert requantize(np.arange(8), shift=2, out_bits=8).tolist() == [0, 0, 1, 1, 1, 1, 2, 2]


def test_requantize_saturates():
    assert requantize(np.arange(8), shift=2, out_bits=1).tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
    assert requantize(np.array([14, 15, 16, 1000]), shift=0, out_bits=4).tolist() == [14, 15, 15, 15]


def test_requantize_shift_zero_is_identity_below_saturation():
    assert requantize(np.array([0, 1, 7]), shift=0, out_bits=3).tolist() == [0, 1, 7]


def test_requantize_rejects_negative_input_and_shift():
    with pytest.raises(ValueError, match="non-negative values"):
        requantize(np.array([-1]), shift=1, out_bits=4)
    with pytest.raises(ValueError, match="shift"):
        requantize(np.array([1]), shift=-1, out_bits=4)
