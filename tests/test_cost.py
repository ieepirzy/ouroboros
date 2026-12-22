"""Gate counts and logic depth from Yosys. Needs circt-opt and yosys on PATH; skipped without them."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from ouroboros.backend import ModuleCost, export_systemverilog, synthesize
from ouroboros.cost import LayerCost, format_table, layer_costs, measure
from ouroboros.golden import Layer, QuantizedMLP
from ouroboros.lower import lower_parallel, lower_serial

MODELS = Path(__file__).resolve().parent.parent / "models"
needs_tools = pytest.mark.skipif(
    shutil.which("circt-opt") is None or shutil.which("yosys") is None, reason="circt-opt and yosys not on PATH"
)


def one_layer(weights, in_bits=4):
    return QuantizedMLP(in_bits=in_bits, layers=(Layer(np.array(weights), np.zeros(len(weights), dtype=int), 4),))


@needs_tools
def test_a_wire_costs_nothing_and_an_adder_costs_gates(tmp_path):
    # y = x is wiring. y = x0 + x1 is one 4-bit adder with a 5-bit result.
    (wire,), wire_depth = measure(one_layer([[1]]), tmp_path / "wire", "dut")
    (adder,), adder_depth = measure(one_layer([[1, 1]]), tmp_path / "adder", "dut")
    assert (wire.gates, wire.transistors, wire.depth) == (0, 0, 0)
    assert 20 <= adder.gates <= 60  # a ripple-carry adder in NAND/NOR/NOT is about 9 gates a bit
    assert adder.depth > 0
    assert (wire_depth, adder_depth) == (0, adder.depth)  # one neuron is the whole model


@needs_tools
def test_transistors_follow_from_the_gates_and_zero_weights_are_free(tmp_path):
    dense = one_layer([[3, 5, 7, 1], [1, -2, 3, -4]])
    sparse = one_layer([[3, 0, 0, 0], [1, -2, 3, -4]])
    sv = export_systemverilog(lower_parallel(dense, share_levels=0), tmp_path / "dense", "dut")
    modules, _ = synthesize(sv, "mlp")
    assert set(modules) == {"mlp", "mlp_l0_n0", "mlp_l0_n1"}
    assert modules["mlp"].gates == 0
    for cost in modules.values():
        assert 2 * cost.gates <= cost.transistors <= 4 * cost.gates
    (dense_row,) = layer_costs(dense, modules)
    (sparse_row,), _ = measure(sparse, tmp_path / "sparse", "dut", share_levels=0)
    assert dense_row.gates == modules["mlp_l0_n0"].gates + modules["mlp_l0_n1"].gates
    assert (dense_row.weights, dense_row.nonzero, sparse_row.nonzero) == (8, 8, 5)
    assert sparse_row.gates < dense_row.gates


@needs_tools
def test_shared_sums_are_counted_once_and_in_front_of_the_neurons(tmp_path):
    model = one_layer([[3, 5, 7, 1], [3, 5, 7, -4], [3, 5, -7, 2]], in_bits=8)
    modules, depth = synthesize(export_systemverilog(lower_parallel(model), tmp_path, "dut"), "mlp")
    shared, neurons = modules["mlp_l0_shared"], [modules[f"mlp_l0_n{i}"] for i in range(3)]
    (row,) = layer_costs(model, modules)
    assert row.shared == shared.transistors > 0
    assert row.transistors == shared.transistors + sum(n.transistors for n in neurons)
    assert max(n.depth for n in neurons) < depth <= row.depth == shared.depth + max(n.depth for n in neurons)


@needs_tools
@pytest.mark.parametrize(
    ("share_levels", "adders", "transistors", "depth"),
    # Measured 2026-12-22. The bounds below allow for tool-version drift, and are narrower than the gaps.
    [(0, "word", 301_334, 109), (0, "tree", 284_842, 82), (2, "tree", 181_470, 106)],
)
def test_digit_classifier_cost_is_in_the_measured_range(share_levels, adders, transistors, depth, tmp_path):
    model = QuantizedMLP.from_json((MODELS / "digits_w4a4.json").read_text())
    (first, last), measured = measure(model, tmp_path, "dut", share_levels=share_levels, adders=adders)
    assert (first.neurons, first.weights, last.neurons, last.weights) == (16, 1024, 10, 160)
    assert first.transistors + last.transistors == pytest.approx(transistors, rel=0.025)
    assert measured == pytest.approx(depth, rel=0.1)


@needs_tools
def test_registers_are_counted_one_by_one(tmp_path):
    # The sum of one clock is -5..11, so the halved total stays in -5..10: 5 bits. Three more bits have left it by
    # the last of the four clocks. The top's own three registers, which time the layer, are in no layer's cost.
    model = one_layer([[3, -5, 7, 1]])
    sv = export_systemverilog(lower_serial(model), tmp_path, "dut")
    modules, _ = synthesize(sv, "mlp")
    assert (modules["mlp"].gates, modules["mlp"].registers, modules["mlp_l0_n0"].registers) == (0, 3, 8)
    (row,) = layer_costs(model, modules)
    assert row.registers == 8
    gates_alone = row.transistors - 24 * row.registers
    assert 2 * row.gates <= gates_alone <= 4 * row.gates


@needs_tools
def test_bit_serial_digit_classifier_cost_is_in_the_measured_range(tmp_path):
    model = QuantizedMLP.from_json((MODELS / "digits_w4a4.json").read_text())
    rows, depth = measure(model, tmp_path, "dut", share_adders="area", serial=True)
    assert [r.registers for r in rows] == [177, 88]
    # Measured 2026-12-22: under a third of the parallel design's 181,470 transistors.
    assert sum(r.transistors for r in rows) == pytest.approx(56_890, rel=0.025)
    assert depth == pytest.approx(42, rel=0.1)


def test_full_adder_cells_are_not_counted_in_gates(tmp_path):
    with pytest.raises(ValueError, match="cells"):
        measure(one_layer([[1, 1]]), tmp_path, "dut", adders="cells")


def test_layer_costs_refuses_a_top_module_with_logic():
    model = one_layer([[1, 1]])
    flat = {"mlp": ModuleCost(gates=30, transistors=100, depth=9)}
    with pytest.raises(ValueError, match="hierarchy"):
        layer_costs(model, flat)


def test_table_totals_add_up_and_depth_is_the_measured_one():
    rows = [LayerCost(16, 1024, 770, 1000, 5400, 700, 60, 177), LayerCost(10, 160, 142, 500, 2600, 200, 40, 88)]
    lines = format_table(rows, 90).splitlines()
    assert lines[-1].split() == ["all", "26", "1,184", "912", "1,500", "265", "8,000", "900", "7", "90"]
