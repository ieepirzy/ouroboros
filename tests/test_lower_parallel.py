"""The parallel lowering, simulated and compared bit for bit with the golden model.

Needs circt-opt and iverilog on PATH (the pinned toolchain in flake.nix); skipped without them.
"""

import shutil
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from ouroboros.backend import export_systemverilog, print_mlir
from ouroboros.golden import Layer, QuantizedMLP
from ouroboros.lower import lower_parallel, unshared
from ouroboros.lower.layer import LayerPlan
from ouroboros.verify import simulate_combinational

MODELS = Path(__file__).resolve().parent.parent / "models"
needs_tools = pytest.mark.skipif(
    shutil.which("circt-opt") is None or shutil.which("iverilog") is None, reason="circt-opt and iverilog not on PATH"
)


HIERARCHIES = ["neuron", "flat"]
# How a layer may be laid out: (hierarchy, share_levels, adders, share_adders). The first is the default.
LAYOUTS = [
    ("neuron", 2, "tree", None),
    ("neuron", None, "tree", None),
    ("neuron", 1, "tree", "area"),
    ("neuron", 0, "tree", None),
    ("neuron", None, "word", None),
    ("neuron", 0, "word", None),
    ("flat", 2, "tree", None),
    ("neuron", 2, "cells", None),
    ("neuron", 0, "cells", None),
    ("neuron", 0, "tree", "area"),
    ("neuron", 1, "cells", "area"),
    ("flat", 1, "tree", "area"),
    ("neuron", 0, "cells", "area"),
    ("flat", 0, "cells", "area"),
    ("neuron", 0, "cells", "energy"),
    ("flat", 2, "cells", None),
    ("flat", 0, "word", None),
]
every_layout = pytest.mark.parametrize("layout", LAYOUTS, ids=lambda x: "-".join(str(part) for part in x))


def lower(model, layout):
    hierarchy, share_levels, adders, share_adders = layout
    return lower_parallel(
        model, hierarchy=hierarchy, share_levels=share_levels, adders=adders, share_adders=share_adders
    )


def run(model, inputs, tmp_path, expected=None, layout=LAYOUTS[0]):
    sv = export_systemverilog(lower(model, layout), tmp_path, "dut")
    expected = model.forward(inputs) if expected is None else expected
    return simulate_combinational(sv, "mlp", inputs, model.in_bits, expected, model.accumulator_widths()[-1])


def model_of(layers, in_bits):
    return QuantizedMLP(in_bits=in_bits, layers=tuple(layers))


@needs_tools
@pytest.mark.parametrize("layout", LAYOUTS[:3] + LAYOUTS[-2:], ids=str)
@pytest.mark.parametrize("name", ["digits_w4a4.json", "digits_w8a8.json"])
def test_digit_classifier_is_bit_exact(name, layout, tmp_path):
    # The simulator takes most of this file's time here; the smaller models below cover every layout.
    model = QuantizedMLP.from_json((MODELS / name).read_text())
    images = np.load(MODELS / "digits_float.npz")["x_test"]
    anything = np.random.default_rng(0).integers(0, 1 << model.in_bits, size=(500, 64))
    extremes = np.array([[0] * 64, [(1 << model.in_bits) - 1] * 64])
    result = run(model, np.vstack([images, anything, extremes]), tmp_path, layout=layout)
    assert (result.vectors, result.mismatches) == (1042, 0)


@needs_tools
@every_layout
@pytest.mark.parametrize("seed", range(6))
def test_random_models_are_bit_exact(seed, layout, tmp_path):
    rng = np.random.default_rng(seed)
    sizes = [int(n) for n in rng.integers(1, 9, size=int(rng.integers(2, 5)))]
    in_bits, weight_bits, act_bits = int(rng.integers(1, 9)), int(rng.integers(2, 9)), int(rng.integers(1, 9))
    layers = []
    for k in range(len(sizes) - 1):
        last = k == len(sizes) - 2
        weights = rng.integers(-(1 << (weight_bits - 1)), 1 << (weight_bits - 1), size=(sizes[k + 1], sizes[k]))
        weights[rng.random(weights.shape) < 0.3] = 0
        layers.append(
            Layer(
                weights,
                rng.integers(-300, 300, size=sizes[k + 1]),
                weight_bits,
                shift=0 if last else int(rng.integers(0, 8)),
                out_bits=0 if last else act_bits,
            )
        )
    model = model_of(layers, in_bits)
    inputs = rng.integers(0, 1 << in_bits, size=(300, sizes[0]))
    result = run(model, inputs, tmp_path, layout=layout)
    assert (result.vectors, result.mismatches) == (300, 0)


@needs_tools
@every_layout
def test_rounding_and_saturation_paths_by_hand(layout, tmp_path):
    # One input, weight 1, so the hidden accumulator equals x (0..15). Shift 2, 2-bit output:
    # round-half-up of x/4 is 0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4 and saturates at 3. The last layer multiplies by 1.
    model = model_of(
        [Layer(np.array([[1]]), np.array([0]), 2, shift=2, out_bits=2), Layer(np.array([[1]]), np.array([0]), 2)], 4
    )
    inputs = np.arange(16).reshape(16, 1)
    by_hand = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3]).reshape(16, 1)
    assert np.array_equal(model.forward(inputs), by_hand)
    assert run(model, inputs, tmp_path, expected=by_hand, layout=layout).mismatches == 0


@needs_tools
@every_layout
def test_negative_sums_bias_only_neurons_and_narrow_shift_path(layout, tmp_path):
    # Neuron 0 is always negative (ReLU gives 0), neuron 1 has only a bias, neuron 2 needs no saturation.
    first = Layer(np.array([[-3, -7], [0, 0], [1, 0]]), np.array([-5, 9, 0]), 4, shift=1, out_bits=8)
    last = Layer(np.array([[5, -6, 7], [-8, 3, 0]]), np.array([-100, 100]), 4)
    model = model_of([first, last], 3)
    inputs = np.array([[a, b] for a in range(8) for b in range(8)])
    assert run(model, inputs, tmp_path, layout=layout).mismatches == 0


@needs_tools
@every_layout
def test_every_input_of_a_small_model(layout, tmp_path):
    # Three 4-bit inputs, all 4,096 combinations. The hidden neurons share sums with either sign, one is always
    # zero after rounding, and one saturates.
    first = Layer(
        np.array([[7, -5, 3], [7, -5, -3], [-7, 5, 3], [6, 6, 6], [1, 1, 0]]),
        np.array([-9, 40, 0, 50, -20]),
        4,
        shift=5,
        out_bits=3,
    )
    last = Layer(np.array([[-8, 7, 3, 1, 5], [5, 7, 3, -1, 0]]), np.array([-3, 0]), 4)
    model = model_of([first, last], 4)
    inputs = np.array([[a, b, c] for a in range(16) for b in range(16) for c in range(16)])
    hidden = QuantizedMLP(4, (first, Layer(np.eye(5, dtype=int), np.zeros(5, dtype=int), 2))).forward(inputs)
    assert hidden[:, 4].max() == 0 and hidden[:, 3].max() == 7 and hidden.max(axis=0)[:3].min() > 0
    result = run(model, inputs, tmp_path, layout=layout)
    assert (result.vectors, result.mismatches) == (4096, 0)


def ternary_on_one_bit(seed=0, sizes=(40, 24, 10)):
    """Weights -1, 0 and 1 on one-bit activations throughout: where full adders are worth sharing."""
    rng = np.random.default_rng(seed)
    layers = []
    for fan_in, neurons in pairwise(sizes):
        weights = rng.choice([-1, 0, 1], p=[0.3, 0.4, 0.3], size=(neurons, fan_in))
        last = neurons == sizes[-1]
        layers.append(Layer(weights, rng.integers(-3, 4, size=neurons), 2, 0 if last else 1, 0 if last else 1))
    return model_of(layers, 1)


@needs_tools
@pytest.mark.parametrize("layout", [layout for layout in LAYOUTS if layout[3]], ids=str)
def test_ternary_weights_on_one_bit_are_bit_exact_with_shared_full_adders(layout, tmp_path):
    model = ternary_on_one_bit()
    inputs = np.random.default_rng(1).integers(0, 2, size=(500, 40))
    inputs[0], inputs[1] = 0, 1
    result = run(model, inputs, tmp_path, layout=layout)
    assert (result.vectors, result.mismatches) == (500, 0)


def full_adders(module):
    return sum(op.name == "hw.instance" and op.module_name.root_reference.data == "mlp_fa" for op in module.walk())


def test_with_cells_the_sums_need_no_other_adder():
    model = ternary_on_one_bit(sizes=(32, 8))
    for adders, expected in (("tree", 8), ("cells", 0)):
        module = lower_parallel(model, share_levels=0, adders=adders)
        assert sum(op.name == "comb.add" for op in module.walk()) == expected


def test_shared_full_adders_are_built_once():
    model = ternary_on_one_bit(sizes=(32, 64))
    before, after = (
        lower_parallel(model, share_levels=0, adders="cells", share_adders=shared) for shared in (None, "area")
    )
    assert full_adders(after) < 0.75 * full_adders(before)
    names = [op.sym_name.data for op in after.ops]
    assert names == ["mlp_fa", "mlp_l0_shared", *(f"mlp_l0_n{i}" for i in range(64)), "mlp"]
    # A full adder takes its bits all straight or all inverted, whichever fits at least two of them. So at most one
    # needs an inverter, and no wire needs two.
    ops = list(after.ops.first.next_op.walk())
    inverted = [op.operands[0] for op in ops if op.name == "comb.xor"]
    assert 0 < len(inverted) == len(set(inverted))
    for op in ops:
        if op.name == "hw.instance":
            assert sum(operand.owner.name == "comb.xor" for operand in op.operands) <= 1


def test_trees_expect_a_shared_cells_sum_after_its_carry():
    sums = unshared(np.ones((4, 3), dtype=int), 1)
    bits = LayerPlan(sums, 1, 3, "cells", "mlp_fa", "area", constants=(0,) * 4, widths=(3,) * 4).bits
    assert len(bits.adders) == 1
    ready = {column: bits.ready[wire] for wire, column, _ in bits.rows[0]}  # one bit of value 1 and one of value 2
    assert bits.ready[0] < ready[1] < ready[0]


@needs_tools
def test_no_line_outgrows_the_simulators_buffer(tmp_path):
    # Icarus gives up on a line of more than 16 kB. The comments CIRCT adds by default get that long here.
    weights = np.random.default_rng(0).integers(-8, 8, size=(16, 64))
    model = model_of([Layer(weights, np.zeros(16, dtype=int), 4)], 4)
    sv = export_systemverilog(lower_parallel(model, hierarchy="flat"), tmp_path, "dut")
    assert max(map(len, sv.read_text().splitlines())) < 2000


@needs_tools
def test_a_wrong_expectation_is_caught(tmp_path):
    """The comparison can fail: hardware built from one model must not match another's outputs."""
    model = QuantizedMLP.from_json((MODELS / "digits_w4a4.json").read_text())
    first = model.layers[0]
    changed = first.weights.copy()
    changed[0, 0] += 1 if changed[0, 0] < 7 else -1
    other = QuantizedMLP(model.in_bits, (Layer(changed, first.bias, 4, first.shift, first.out_bits), model.layers[1]))
    inputs = np.random.default_rng(1).integers(0, 32, size=(300, 64))
    result = run(model, inputs, tmp_path, expected=other.forward(inputs))
    assert result.mismatches > 0 and result.first_mismatch >= 0


def modules_of(model, hierarchy):
    return [op.sym_name.data for op in lower_parallel(model, hierarchy=hierarchy).ops]


def test_one_module_per_neuron_and_a_top_that_only_wires():
    model = QuantizedMLP.from_json((MODELS / "digits_w4a4.json").read_text())
    names = modules_of(model, "neuron")
    layers = [["mlp_l0_shared"], [f"mlp_l0_n{i}" for i in range(16)]]
    layers += [["mlp_l1_shared"], [f"mlp_l1_n{i}" for i in range(10)]]
    assert names == [*(name for names in layers for name in names), "mlp"]
    top = list(lower_parallel(model).ops)[-1]
    kinds = {op.name for op in top.walk()} - {"hw.module", "hw.output"}
    assert kinds == {"hw.instance", "comb.concat"}  # no arithmetic in the top module
    assert modules_of(model, "flat") == ["mlp"]


def test_unknown_options_are_refused():
    model = model_of([Layer(np.array([[1]]), np.array([0]), 2)], 4)
    with pytest.raises(ValueError, match="hierarchy"):
        lower_parallel(model, hierarchy="layer")
    with pytest.raises(ValueError, match="adders"):
        lower_parallel(model, adders="ripple")
    with pytest.raises(ValueError, match="share_adders"):
        lower_parallel(model, adders="word", share_adders="area")
    with pytest.raises(ValueError, match="share_adders"):
        lower_parallel(model, share_adders="speed")


def test_the_tree_spends_at_most_one_full_adder_per_bit_added():
    # A full adder turns three bits into two, so a sum needs fewer of them than it has bits. Extending the
    # signs of negative terms, or adding the bias in pieces, would break this.
    rng = np.random.default_rng(0)
    weights = rng.integers(-8, 8, size=(4, 32))
    model = model_of([Layer(weights, np.array([-77, 5, 1000, 0]), 4)], 4)
    module = lower_parallel(model, share_levels=0, adders="tree")
    adders = sum(op.name == "comb.or" for op in module.walk())  # one carry each
    bits = unshared(weights, 4).adder_bits()
    assert 0.5 * bits < adders < bits


def test_inverting_full_adders_need_few_inverters():
    # Full adders pass inverted bits on and take subtracted bits as they come. What is left to invert is a bit
    # whose column has too few others of its kind: a few per column, however many weights there are.
    rng = np.random.default_rng(0)
    inverters, columns = [], 0
    for fan_in in (32, 128):
        weights = rng.integers(-8, 8, size=(4, fan_in))
        model = model_of([Layer(weights, np.array([-77, 5, 1000, 0]), 4)], 4)
        full_adder, *rest = lower_parallel(model, share_levels=0, adders="cells").ops
        assert full_adder.sym_name.data == "mlp_fa"
        ops = [op for module in rest for op in module.walk()]
        instances = sum(map(full_adders, rest))
        assert 0.5 * unshared(weights, 4).adder_bits() < instances < unshared(weights, 4).adder_bits()
        inverters.append(sum(op.name == "comb.xor" and len(op.operands) == 2 for op in ops))
        columns = 4 * model.accumulator_widths()[-1]
    assert max(inverters) <= 3 * columns
    assert inverters[1] < 1.5 * inverters[0]


@every_layout
def test_generated_hardware_has_no_multipliers(layout):
    model = QuantizedMLP.from_json((MODELS / "digits_w8a8.json").read_text())
    text = print_mlir(lower(model, layout))
    assert "comb.mul" not in text
    assert ('hw.instance "fa" @mlp_fa' if layout[2] == "cells" else "comb.add") in text


def test_zero_weights_cost_nothing():
    dense = model_of([Layer(np.array([[3, 5, 7, 1]]), np.array([0]), 4)], 4)
    sparse = model_of([Layer(np.array([[3, 0, 0, 0]]), np.array([0]), 4)], 4)
    count = lambda m: sum(1 for _ in lower_parallel(m).walk())  # noqa: E731
    assert count(sparse) < count(dense)
