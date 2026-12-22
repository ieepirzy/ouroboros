"""The bit-serial lowering, simulated clock by clock and compared bit for bit with the golden model.

Needs circt-opt and iverilog on PATH (the pinned toolchain in flake.nix); skipped without them.
"""

import shutil
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import comb, seq

from ouroboros.backend import export_systemverilog
from ouroboros.golden import Layer, QuantizedMLP
from ouroboros.lower import lower_serial, serial_timing
from ouroboros.verify import simulate_serial

MODELS = Path(__file__).resolve().parent.parent / "models"
needs_tools = pytest.mark.skipif(
    shutil.which("circt-opt") is None or shutil.which("iverilog") is None, reason="circt-opt and iverilog not on PATH"
)
# (hierarchy, adders, share_adders). The first is the default.
LAYOUTS = [
    ("neuron", "tree", None),
    ("neuron", "cells", "area"),
    ("flat", "cells", "area"),
    ("neuron", "tree", "area"),
    ("neuron", "cells", "energy"),
    ("neuron", "word", None),
    ("flat", "word", None),
]
every_layout = pytest.mark.parametrize("layout", LAYOUTS, ids=lambda x: "-".join(str(part) for part in x))


def lower(model, layout=LAYOUTS[0]):
    hierarchy, adders, share_adders = layout
    return lower_serial(model, hierarchy=hierarchy, adders=adders, share_adders=share_adders)


def run(model, inputs, tmp_path, layout=LAYOUTS[0], expected=None, late=0):
    sv = export_systemverilog(lower(model, layout), tmp_path, "dut")
    expected = model.forward(inputs) if expected is None else expected
    timing, width = serial_timing(model), model.accumulator_widths()[-1]
    return simulate_serial(sv, "mlp", inputs, model.in_bits, expected, width, timing.interval, timing.latency + late)


def random_model(rng, sizes, in_bits, shifts, out_bits, bias=200):
    layers = []
    for k, (fan_in, fan_out) in enumerate(pairwise(sizes)):
        last = k == len(sizes) - 2
        weights = rng.integers(-8, 8, size=(fan_out, fan_in))
        weights[rng.random(weights.shape) < 0.3] = 0
        layers.append(
            Layer(
                weights,
                rng.integers(-bias, bias + 1, size=fan_out),
                weight_bits=4,
                shift=0 if last else shifts[k],
                out_bits=0 if last else out_bits[k],
            )
        )
    return QuantizedMLP(in_bits=in_bits, layers=tuple(layers))


def register_bits(module):
    return sum(op.data.type.width.data for op in module.walk() if isinstance(op, seq.CompRegOp))


@needs_tools
@pytest.mark.parametrize("layout", LAYOUTS[:2], ids=str)
@pytest.mark.parametrize("name", ["digits_w4a4.json", "digits_w8a8.json"])
def test_digit_classifier_is_bit_exact(name, layout, tmp_path):
    model = QuantizedMLP.from_json((MODELS / name).read_text())
    images = np.load(MODELS / "digits_float.npz")["x_test"]
    anything = np.random.default_rng(0).integers(0, 1 << model.in_bits, size=(200, 64))
    extremes = np.array([[0] * 64, [(1 << model.in_bits) - 1] * 64])
    result = run(model, np.vstack([images, anything, extremes]), tmp_path, layout)
    assert (result.vectors, result.mismatches) == (742, 0)


@needs_tools
@every_layout
@pytest.mark.parametrize("seed", range(3))
def test_random_models_are_bit_exact(seed, layout, tmp_path):
    # Layers that take fewer, as many and more clocks than the layer before, so that some have to wait.
    in_bits, out_bits = [(1, (3, 8)), (8, (1, 4)), (4, (4, 4))][seed]
    rng = np.random.default_rng(seed)
    model = random_model(rng, (11, 7, 6, 5), in_bits, shifts=(3, 6), out_bits=out_bits)
    inputs = rng.integers(0, 1 << in_bits, size=(200, 11))
    result = run(model, inputs, tmp_path, layout)
    assert (result.vectors, result.mismatches) == (200, 0)


@needs_tools
@pytest.mark.parametrize("in_bits,shift,out_bits", list(product((1, 2, 5), (0, 1, 4, 7), (1, 3, 6))))
def test_every_way_the_activation_can_leave_the_running_total(in_bits, shift, out_bits, tmp_path):
    # Its lowest bit leaves the total before, in or after the last clock, and its register is shorter or longer.
    rng = np.random.default_rng(in_bits + 10 * shift + 100 * out_bits)
    model = random_model(rng, (3, 6, 2), in_bits, shifts=(shift,), out_bits=(out_bits,), bias=40)
    inputs = np.array(list(product(range(1 << in_bits), repeat=3)))
    inputs = inputs if len(inputs) <= 512 else rng.permutation(inputs)[:512]
    assert run(model, inputs, tmp_path).mismatches == 0


@needs_tools
@every_layout
def test_the_largest_totals_fit(layout, tmp_path):
    # Every weight of one sign, and all inputs at their largest for several inputs in a row.
    weights = np.array([[7] * 9, [-8] * 9, [7] * 4 + [-8] * 5, [0] * 9, [1] + [0] * 8])
    bias = np.array([500, -500, 0, -3, 77])
    model = QuantizedMLP(in_bits=4, layers=(Layer(weights, bias, weight_bits=4),))
    inputs = np.array([[15] * 9] * 3 + [[0] * 9] * 2 + [[15] * 4 + [0] * 5] * 2 + [[0] * 4 + [15] * 5] * 2)
    assert run(model, inputs, tmp_path, layout).mismatches == 0


@needs_tools
def test_a_wrong_expectation_and_a_wrong_clock_are_caught(tmp_path):
    rng = np.random.default_rng(4)
    model = random_model(rng, (5, 4, 3), 3, shifts=(2,), out_bits=(3,))
    inputs = rng.integers(0, 8, size=(20, 5))
    expected = model.forward(inputs)
    expected[7, 1] += 1
    result = run(model, inputs, tmp_path, expected=expected)
    assert (result.mismatches, result.first_mismatch) == (1, 7)
    for late in (-1, 1):
        assert run(model, inputs, tmp_path, late=late).mismatches > 0


def test_timing_of_the_digit_classifiers():
    # Layer 1 takes the image's bits (5 and 5), layer 2 the activations' (4 and 8).
    timings = {}
    for name in ("digits_w4a4.json", "digits_w8a8.json"):
        model = QuantizedMLP.from_json((MODELS / name).read_text())
        assert model.in_bits == 5
        timing = serial_timing(model)
        timings[name] = (timing.interval, timing.latency)
    assert timings == {"digits_w4a4.json": (5, 8), "digits_w8a8.json": (8, 12)}


def test_more_activation_bits_need_more_clocks_but_no_wider_total():
    # Bits that left the total wait in a register of their own, one for each clock but the last, and so does
    # `start`. Everything else stays the same.
    weights = np.array([[3, -5, 7, 1], [-1, -1, 2, 0]])
    bits = {
        in_bits: register_bits(lower(QuantizedMLP(in_bits, (Layer(weights, np.array([0, 0]), 4),))))
        for in_bits in (4, 8)
    }
    assert bits[8] - bits[4] == 4 * len(weights) + 4
    # Neuron 0 adds -5 to 11 in a clock, so its halved total stays in -5..10, and neuron 1's in -2..1.
    assert bits[4] == (5 + 3) + (2 + 3) + 3


def test_the_top_has_no_registers_but_the_strobes():
    model = QuantizedMLP.from_json((MODELS / "digits_w4a4.json").read_text())
    top = list(lower(model).body.block.ops)[-1]
    assert register_bits(top) == serial_timing(model).latency


@every_layout
def test_generated_hardware_has_no_multipliers(layout):
    model = random_model(np.random.default_rng(0), (6, 5, 4), 4, shifts=(3,), out_bits=(4,))
    assert not [op for op in lower(model, layout).walk() if isinstance(op, comb.MulOp)]


def test_unknown_options_are_refused():
    model = random_model(np.random.default_rng(0), (3, 2), 2, shifts=(), out_bits=())
    for options in ({"hierarchy": "tree"}, {"adders": "carry"}, {"adders": "word", "share_adders": "area"}):
        with pytest.raises(ValueError):
            lower_serial(model, **options)
