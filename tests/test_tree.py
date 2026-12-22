"""Which bits an adder tree of full-adder cells adds next. That the sums are right is checked in test_lower_*.py."""

from xdsl.dialects.builtin import IntegerType
from xdsl.ir import Block

from ouroboros.lower.layer import Builder
from ouroboros.lower.tree import Columns


def trace(width, *bits):
    """Sum bits given as (name, column, inverted, ready). Returns the inputs of each full-adder cell, by name."""
    wires = Block(arg_types=[IntegerType(1)] * (len(bits) + 2 * len(bits))).args
    names = {wire: name for wire, (name, *_) in zip(wires, bits, strict=False)}
    spare, cells = iter(wires[len(bits) :]), []

    def cell(*inputs):
        cells.append({names.get(wire, "?") for wire in inputs})
        carry, total = next(spare), next(spare)
        names[carry], names[total] = f"carry{len(cells)}", f"sum{len(cells)}"
        return carry, total

    columns = Columns(Builder(), width, 0, cell)
    for wire, (_, column, inverted, ready) in zip(wires, bits, strict=False):
        columns.add_bit(wire, column, inverted, ready)
    columns.sum()
    return cells


START = [("a", 0, False, 0), ("b", 0, False, 0), ("c", 0, False, 0)]  # sum and carry come out inverted


def test_a_sum_is_later_than_bits_that_are_ready_after_three_units():
    cells = trace(3, *START, *((f"late{n}", 0, True, 3) for n in range(3)))
    assert cells[:2] == [{"a", "b", "c"}, {"late0", "late1", "late2"}]


def test_a_carry_is_earlier_than_them():
    cells = trace(3, *START, *((f"late{n}", 1, True, 3) for n in range(3)))
    assert cells[0] == {"a", "b", "c"}
    assert "carry1" in cells[1]


def test_both_outputs_wait_for_the_last_input():
    cells = trace(3, START[0], START[1], ("c", 0, False, 9), *((f"late{n}", 1, True, 10) for n in range(3)))
    assert cells[:2] == [{"a", "b", "c"}, {"late0", "late1", "late2"}]
