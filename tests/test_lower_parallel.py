"""The parallel lowering, simulated and compared bit for bit with the golden model.

Needs circt-opt and iverilog on PATH (the pinned toolchain in flake.nix); skipped without them.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from ouroboros.backend import export_systemverilog, print_mlir
from ouroboros.golden import Layer, QuantizedMLP
from ouroboros.lower import lower_parallel
from ouroboros.verify import simulate_combinational

MODELS = Path(__file__).resolve().parent.parent / "models"
needs_tools = pytest.mark.skipif(
    shutil.which("circt-opt") is None or shutil.which("iverilog") is None, reason="circt-opt and iverilog not on PATH"
)


HIERARCHIES = ["neuron", "flat"]


def run(model, inputs, tmp_path, expected=None, hierarchy="neuron"):
    sv = export_systemverilog(lower_parallel(model, hierarchy=hierarchy), tmp_path, "dut")
    expected = model.forward(inputs) if expected is None else expected
    return simulate_combinational(sv, "mlp", inputs, model.in_bits, expected, model.accumulator_widths()[-1])


def model_of(layers, in_bits):
    return QuantizedMLP(in_bits=in_bits, layers=tuple(layers))


@needs_tools
@pytest.mark.parametrize("hierarchy", HIERARCHIES)
@pytest.mark.parametrize("name", ["digits_w4a4.json", "digits_w8a8.json"])
def test_digit_classifier_is_bit_exact(name, hierarchy, tmp_path):
    model = QuantizedMLP.from_json((MODELS / name).read_text())
    images = np.load(MODELS / "digits_float.npz")["x_test"]
    anything = np.random.default_rng(0).integers(0, 1 << model.in_bits, size=(500, 64))
    extremes = np.array([[0] * 64, [(1 << model.in_bits) - 1] * 64])
    result = run(model, np.vstack([images, anything, extremes]), tmp_path, hierarchy=hierarchy)
    assert (result.vectors, result.mismatches) == (1042, 0)


@needs_tools
@pytest.mark.parametrize("hierarchy", HIERARCHIES)
@pytest.mark.parametrize("seed", range(6))
def test_random_models_are_bit_exact(seed, hierarchy, tmp_path):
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
    result = run(model, inputs, tmp_path, hierarchy=hierarchy)
    assert (result.vectors, result.mismatches) == (300, 0)


@needs_tools
@pytest.mark.parametrize("hierarchy", HIERARCHIES)
def test_rounding_and_saturation_paths_by_hand(hierarchy, tmp_path):
    # One input, weight 1, so the hidden accumulator equals x (0..15). Shift 2, 2-bit output:
    # round-half-up of x/4 is 0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4 and saturates at 3. The last layer multiplies by 1.
    model = model_of(
        [Layer(np.array([[1]]), np.array([0]), 2, shift=2, out_bits=2), Layer(np.array([[1]]), np.array([0]), 2)], 4
    )
    inputs = np.arange(16).reshape(16, 1)
    by_hand = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3]).reshape(16, 1)
    assert np.array_equal(model.forward(inputs), by_hand)
    assert run(model, inputs, tmp_path, expected=by_hand, hierarchy=hierarchy).mismatches == 0


@needs_tools
@pytest.mark.parametrize("hierarchy", HIERARCHIES)
def test_negative_sums_bias_only_neurons_and_narrow_shift_path(hierarchy, tmp_path):
    # Neuron 0 is always negative (ReLU gives 0), neuron 1 has only a bias, neuron 2 needs no saturation.
    first = Layer(np.array([[-3, -7], [0, 0], [1, 0]]), np.array([-5, 9, 0]), 4, shift=1, out_bits=8)
    last = Layer(np.array([[5, -6, 7], [-8, 3, 0]]), np.array([-100, 100]), 4)
    model = model_of([first, last], 3)
    inputs = np.array([[a, b] for a in range(8) for b in range(8)])
    assert run(model, inputs, tmp_path, hierarchy=hierarchy).mismatches == 0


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
    assert names == [f"mlp_l0_n{i}" for i in range(16)] + [f"mlp_l1_n{i}" for i in range(10)] + ["mlp"]
    top = list(lower_parallel(model).ops)[-1]
    kinds = {op.name for op in top.walk()} - {"hw.module", "hw.output"}
    assert kinds == {"hw.instance", "comb.concat"}  # no arithmetic in the top module
    assert modules_of(model, "flat") == ["mlp"]


def test_unknown_hierarchy_is_refused():
    model = model_of([Layer(np.array([[1]]), np.array([0]), 2)], 4)
    with pytest.raises(ValueError, match="hierarchy"):
        lower_parallel(model, hierarchy="layer")


@pytest.mark.parametrize("hierarchy", HIERARCHIES)
def test_generated_hardware_has_no_multipliers(hierarchy):
    model = QuantizedMLP.from_json((MODELS / "digits_w8a8.json").read_text())
    text = print_mlir(lower_parallel(model, hierarchy=hierarchy))
    assert "comb.mul" not in text
    assert "comb.add" in text and "comb.sub" in text


def test_zero_weights_cost_nothing():
    dense = model_of([Layer(np.array([[3, 5, 7, 1]]), np.array([0]), 4)], 4)
    sparse = model_of([Layer(np.array([[3, 0, 0, 0]]), np.array([0]), 4)], 4)
    count = lambda m: sum(1 for _ in lower_parallel(m).walk())  # noqa: E731
    assert count(sparse) < count(dense)
