"""Adder trees built bit by bit: many shifted, signed values and a constant, summed exactly.

A sum is laid out as columns of bits, one column per power of two. Full adders take three bits of a
column and return one there and one in the next column, until no column holds more than two. The two
rows left go through one ordinary adder.

Two things keep the tree small:

- **Nothing is sign-extended.** A bit `d` that counts as `-2**c` is the same as `(1 - d) * 2**c - 2**c`,
  so it goes in inverted and `-2**c` joins the constant.
- **There is one constant per sum.** Those corrections, the bias and the rounding offset are all known at
  compile time, so they are added up here and enter the tree as a single number.

Which three bits to add next is decided by when they are ready: always the earliest. Late bits, such as
those of a shared sum, then join near the end of the tree instead of holding up all of it.
"""

import heapq

from xdsl.dialects.builtin import IntegerType
from xdsl.dialects.comb import AndOp, OrOp, XorOp
from xdsl.ir import SSAValue

BIT = IntegerType(1)


class Columns:
    """Bits waiting to be summed, modulo 2**width, together with `constant`.

    `builder` is the lowering's op builder: `emit`, `const`, `pack` and `add`.
    """

    def __init__(self, builder, width: int, constant: int = 0) -> None:
        self.b, self.width, self.constant = builder, width, constant
        # Per column a heap of (ready time, order of arrival, bit). The order makes ties deterministic.
        self.columns: list[list[tuple[int, int, SSAValue]]] = [[] for _ in range(width)]
        self.count = 0

    def add_bit(self, bit: SSAValue, column: int, negative: bool, ready: int = 0) -> None:
        """Add `bit * 2**column`, or subtract it."""
        if column >= self.width:
            return  # a multiple of 2**width
        if negative:
            bit = self.b.emit(XorOp([bit, self.b.const(1, 1)], BIT))
            self.constant -= 1 << column
        self._push(column, ready, bit)

    def _push(self, column: int, ready: int, bit: SSAValue) -> None:
        if column < self.width:
            heapq.heappush(self.columns[column], (ready, self.count, bit))
            self.count += 1

    def sum(self) -> SSAValue:
        """The total as a `width`-bit two's-complement word."""
        b = self.b
        constant = self.constant % (1 << self.width)
        rows: tuple[list[SSAValue], list[SSAValue]] = ([], [])
        for c, column in enumerate(self.columns):
            one = bool(constant >> c & 1)
            while len(column) + one > 2:
                _, _, x = heapq.heappop(column)
                ready, _, y = heapq.heappop(column)
                if one:  # x + y + 1: the sum bit is XNOR, the carry is OR
                    one = False
                    total = b.emit(XorOp([x, y, b.const(1, 1)], BIT))
                    carry = b.emit(OrOp([x, y], BIT))
                else:  # z arrives last, and passes through one gate level where x and y pass through two
                    latest, _, z = heapq.heappop(column)
                    ready = max(ready + 1, latest)
                    half = b.emit(XorOp([x, y], BIT))
                    total = b.emit(XorOp([half, z], BIT))
                    carry = b.emit(OrOp([b.emit(AndOp([x, y], BIT)), b.emit(AndOp([half, z], BIT))], BIT))
                self._push(c, ready + 1, total)
                self._push(c + 1, ready + 1, carry)
            left = [bit for _, _, bit in sorted(column)] + ([b.const(1, 1)] if one else [])
            for row in rows:
                row.append(left.pop(0) if left else b.const(0, 1))
        return b.add([b.pack(rows[0], 1), b.pack(rows[1], 1)], self.width)
