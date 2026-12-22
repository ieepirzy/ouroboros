"""Adder trees built bit by bit: many shifted, signed values and a constant, summed exactly.

A sum is laid out as columns of bits, one column per power of two. Full adders take three bits of a
column and return one there and one in the next column, until no column holds more than two. The two
rows left go through one ordinary adder.

With `cell` set (below), full adders go on until every column holds one bit. That makes the ordinary adder a chain of
the same cells, whose late bits join last. In 7 nm layouts it wastes less energy than an adder made for speed.

Two things keep the tree small:

- **Nothing is sign-extended.** A bit `d` that counts as `-2**c` is the same as `(1 - d) * 2**c - 2**c`,
  so it goes in inverted and the caller takes `2**c` off the constant.
- **There is one constant per sum.** Those corrections, the bias and the rounding offset are all known at
  compile time, so they are added up here and enter the tree as a single number.

Which three bits to add next is decided by when they are ready: always the earliest. Late bits, such as
those of a shared sum, then join near the end of the tree instead of holding up all of it. It also saves energy. An
adder whose inputs arrive at different times flips its outputs several times per clock, and every flip goes on down
the tree. That only works if the times are right, and a cell's sum takes twice as long as its carry.

**Inverting full adders.** The full-adder cell of some libraries, ASAP7 among them, gives both outputs inverted.
Two inverters to turn them back add 43% to its area there. They are rarely needed: a full adder whose three
inputs are all inverted gives the outputs inverted once more, so upright. So with `cell` set, every waiting bit
remembers whether its wire is inverted, adders take three bits of the same kind, and their outputs are bits of
the other kind. A subtracted input is an inverted bit from the start, so it costs no inverter either.
"""

import heapq
from collections.abc import Callable

from xdsl.dialects.builtin import IntegerType
from xdsl.dialects.comb import AndOp, OrOp, XorOp
from xdsl.ir import SSAValue

BIT = IntegerType(1)
Heap = list[tuple[int, int, SSAValue]]
Cell = Callable[[SSAValue, SSAValue, SSAValue], tuple[SSAValue, SSAValue]]

# How long a full-adder cell takes for each output, in units of about 22 ps. Measured in placed ASAP7 blocks, with the
# wires (experiments/wide-layer-layout). Only the proportions matter.
CELL_CARRY, CELL_SUM = 2, 4


def full_adder(builder, x: SSAValue, y: SSAValue, z: SSAValue) -> tuple[SSAValue, SSAValue]:
    """(carry, sum) of three bits. x and y pass through two gate levels, z through one."""
    half = builder.emit(XorOp([x, y], BIT))
    total = builder.emit(XorOp([half, z], BIT))
    carry = builder.emit(OrOp([builder.emit(AndOp([x, y], BIT)), builder.emit(AndOp([half, z], BIT))], BIT))
    return carry, total


class Columns:
    """Bits waiting to be summed, modulo 2**width, together with `constant`.

    `builder` is the lowering's op builder: `emit`, `const`, `pack` and `add`. `cell`, if given, makes one
    inverting full adder: (x, y, z) to (inverted carry, inverted sum).
    """

    def __init__(self, builder, width: int, constant: int = 0, cell: Cell | None = None) -> None:
        self.b, self.width, self.constant, self.cell = builder, width, constant, cell
        # Per column two heaps of (ready time, order of arrival, wire): wires that carry their bit, and wires
        # that carry its inverse. The order of arrival makes ties deterministic.
        self.columns: list[tuple[Heap, Heap]] = [([], []) for _ in range(width)]
        self.count = 0

    def add_bit(self, wire: SSAValue, column: int, inverted: bool = False, ready: int = 0) -> None:
        """Add the bit on `wire`, or its inverse, times `2**column`."""
        if inverted and self.cell is None:
            wire, inverted = self._not(wire), False
        if column < self.width:  # anything beyond is a multiple of 2**width
            heapq.heappush(self.columns[column][inverted], (ready, self.count, wire))
            self.count += 1

    def _not(self, wire: SSAValue) -> SSAValue:
        return self.b.emit(XorOp([wire, self.b.const(1, 1)], BIT))

    def _pop(self, column: tuple[Heap, Heap]) -> tuple[int, SSAValue]:
        """The earliest bit of a column, on a wire that is not inverted."""
        inverted = not column[0] or (bool(column[1]) and column[1][0] < column[0][0])
        ready, _, wire = heapq.heappop(column[inverted])
        return ready, self._not(wire) if inverted else wire

    def _add_with_cell(self, c: int) -> None:
        """One inverting full adder in column c, on the three bits of one kind that are ready first."""
        column = self.columns[c]
        third = [heapq.nsmallest(3, kind)[2][0] if len(kind) >= 3 else None for kind in column]
        if third == [None, None]:  # two of one kind and one or two of the other: turn one around
            few = len(column[0]) > len(column[1])
            ready, order, wire = heapq.heappop(column[few])
            heapq.heappush(column[not few], (ready, order, self._not(wire)))
            kind = not few
        else:
            kind = third[0] is None or (third[1] is not None and third[1] < third[0])
        (_, _, x), (_, _, y), (ready, _, z) = (heapq.heappop(column[kind]) for _ in range(3))
        carry, total = self.cell(x, y, z)
        self.add_bit(total, c, not kind, ready + CELL_SUM)
        self.add_bit(carry, c + 1, not kind, ready + CELL_CARRY)

    def _add_last_two(self, c: int, one: bool) -> None:
        """A half adder in column c, on its only two bits. If `one`, one of them is the constant 1."""
        ready, x = self._pop(self.columns[c])
        if one:
            total, carry = self._not(x), x
        else:
            ready, y = self._pop(self.columns[c])
            total, carry = self.b.emit(XorOp([x, y], BIT)), self.b.emit(AndOp([x, y], BIT))
        self.add_bit(total, c, ready=ready + 1)
        self.add_bit(carry, c + 1, ready=ready + 1)

    def sum(self) -> SSAValue:
        """The total as a `width`-bit two's-complement word."""
        b = self.b
        constant = self.constant % (1 << self.width)
        rows: list[list[SSAValue]] = [[], []] if self.cell is None else [[]]
        for c, column in enumerate(self.columns):
            one = bool(constant >> c & 1)
            while (count := len(column[0]) + len(column[1]) + one) > len(rows):
                if count == 2:
                    self._add_last_two(c, one)
                    one = False
                    continue
                if self.cell is not None and not one:
                    self._add_with_cell(c)
                    continue
                _, x = self._pop(column)
                ready, y = self._pop(column)
                if one:  # x + y + 1: the sum bit is XNOR, the carry is OR
                    one = False
                    total = b.emit(XorOp([x, y, b.const(1, 1)], BIT))
                    carry = b.emit(OrOp([x, y], BIT))
                else:  # z arrives last, and has the shorter way through
                    latest, z = self._pop(column)
                    ready = max(ready + 1, latest)
                    carry, total = full_adder(b, x, y, z)
                self.add_bit(total, c, ready=ready + 1)
                self.add_bit(carry, c + 1, ready=ready + 1)
            left = [self._pop(column)[1] for _ in range(len(column[0]) + len(column[1]))]
            left += [b.const(1, 1)] if one else []
            for row in rows:
                row.append(left.pop(0) if left else b.const(0, 1))
        return b.add([b.pack(row, 1) for row in rows], self.width)
