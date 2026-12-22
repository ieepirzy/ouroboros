"""Shared full adders (`OPT-02`, on bits): one full adder serves every neuron that adds the same three bits.

Shared pairs (sharing.py) save nothing on one-bit values, because two of them add up to a two-bit value. Three
add up to two bits as well. So a full adder in front of the neurons replaces one full adder in every neuron that
reads it, for any width of activation, and it brings no carry chain with it.

This pass works on bits. Each neuron is a set of bits in columns, one column per power of two. A subtracted bit is
an inverted bit (tree.py), so each use of a wire is a wire, a column and whether it is inverted. Two facts make
the sharing go far:

- A full adder with all three inputs inverted gives both outputs inverted. So `x + y - z` in one neuron and
  `z - x - y` in another read the same full adder.
- Its outputs are bits like any other. Later full adders can take them as inputs.

**For area or for energy.** For the least area, every full adder that two neurons need is worth it, and they may follow
each other. That costs energy in two ways. A shared full adder drives long wires, which only pays with enough readers.
And the deeper they follow each other, the more the neurons' bits differ in when they arrive, so the trees behind them
flip several times per clock. For the least energy, a full adder needs three readers and reads only given wires.

The search is greedy: always the three bits most neurons still have in common. Three wires can agree in no more
places than two of them do, which gives a cheap upper bound. Only the triples whose bound is the highest are
counted, and since a use, once replaced, never comes back, old counts stay valid as bounds.

The rewrite is checked exactly on every call: putting each full adder's three inputs back in place of its two
outputs, last one first, must give back the bits the pass was given.
"""

import heapq
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

Use = tuple[int, int, bool]  # wire, column, inverted
Input = tuple[int, bool]  # wire, inverted

Goal = Literal["area", "energy"]


@dataclass(frozen=True)
class Limits:
    min_uses: int  # that make a full adder worth sharing
    chained: bool  # whether shared full adders may read each other


# Two uses save one full adder and need wires to two places. In 7 nm layouts of whole bit-serial neurons, the limits
# for energy take 7% more cell area and save 9% of the energy with 128 inputs, 4% with 256
# (experiments/wide-layer-layout).
LIMITS: dict[Goal, Limits] = {"area": Limits(2, True), "energy": Limits(3, False)}


@dataclass(frozen=True)
class SharedAdders:
    """Wires `0..wires-1` are given. Full adder n puts its sum on wire `wires + 2n` and its carry on the next."""

    wires: int
    adders: tuple[tuple[Input, Input, Input], ...]
    rows: tuple[tuple[Use, ...], ...]

    def expanded(self) -> list[set[Use]]:
        """The rows with every shared full adder undone. Raises ValueError if one is read only in part."""
        rows = [set(row) for row in self.rows]
        if [len(row) for row in rows] != [len(row) for row in self.rows]:
            raise ValueError("a bit appears twice in one column of a row")
        for n in reversed(range(len(self.adders))):
            total = self.wires + 2 * n
            for row in rows:
                for _, column, inverted in [use for use in row if use[0] == total]:
                    if (total + 1, column + 1, inverted) not in row:
                        raise ValueError(f"full adder {n} is read without its carry")
                    row -= {(total, column, inverted), (total + 1, column + 1, inverted)}
                    inputs = {(wire, column, flipped != inverted) for wire, flipped in self.adders[n]}
                    if len(inputs) != 3 or inputs & row:
                        raise ValueError(f"full adder {n} adds a bit that is already there")
                    row |= inputs
                if any(use[0] == total + 1 for use in row):
                    raise ValueError(f"full adder {n} is read without its sum")
        return rows


def share_adders(rows: Sequence[Sequence[Use]], groups: Sequence[int], goal: Goal = "area") -> SharedAdders:
    """Find full adders that several rows need. `groups[w]` is the group of wire w: only wires of one group mix."""
    adders: list[tuple[Input, Input, Input]] = []
    left: list[list[Use]] = [[] for _ in rows]
    members: dict[int, list[int]] = defaultdict(list)
    for wire, group in enumerate(groups):
        members[group].append(wire)
    for wires in members.values():
        part = _Group([[use for use in row if groups[use[0]] == groups[wires[0]]] for row in rows], wires, LIMITS[goal])
        part.run()
        # Wires are numbered within the group: the given ones first, then its full adders' outputs.
        place = wires + [len(groups) + 2 * len(adders) + n for n in range(2 * len(part.adders))]
        adders += [tuple((place[wire], inverted) for wire, inverted in adder) for adder in part.adders]
        for row, uses in zip(left, part.uses(), strict=True):
            row += [(place[wire], column, inverted) for wire, column, inverted in uses]
    shared = SharedAdders(len(groups), tuple(adders), tuple(tuple(row) for row in left))
    if shared.expanded() != [set(row) for row in rows]:
        raise AssertionError("shared full adders do not reproduce the bits of every neuron")
    return shared


class _Group:
    """The greedy search over one group of wires.

    `bits[w, p]` is 1 where wire w is used in place p, -1 where it is used inverted and 0 elsewhere. A place is a
    column of a row. `queue` holds pairs of wires, each with the sign one has relative to the other and an upper bound
    on the places where a third, older wire can join them.
    """

    def __init__(self, rows: Sequence[Sequence[Use]], wires: list[int], limits: Limits) -> None:
        self.min_uses, self.chained = limits.min_uses, limits.chained
        self.adders: list[tuple[Input, Input, Input]] = []
        # Three bits of value 2**c become one of 2**c and one of 2**(c+1), so a row's total never grows.
        self.columns = max((sum(1 << c for _, c, _ in row) for row in rows), default=0).bit_length() + 1
        self.rows = len(rows)
        self.count = len(wires)
        self.bits = np.zeros((2 * self.count + 2, self.rows * self.columns), dtype=np.float32)
        local = {wire: n for n, wire in enumerate(wires)}
        for i, row in enumerate(rows):
            for wire, column, inverted in row:
                self.bits[local[wire], i * self.columns + column] = -1 if inverted else 1
        self.depth = [0] * self.count
        self.queue: list[tuple[int, int, int, int, int]] = []
        for wire in range(1, self.count):
            self._offer(wire)

    def run(self) -> None:
        while self.queue:
            bound, _, new, old, sign = heapq.heappop(self.queue)
            uses, third, third_sign = self._best_third(new, old, sign)
            if uses < self.min_uses:
                continue
            if self.queue and -uses > self.queue[0][0]:  # another pair may do better: come back to this one later
                self._enqueue(uses, new, old, sign)
                continue
            self._share(third, old, new, third_sign, sign)
            self._enqueue(uses, new, old, sign)  # the same two may agree elsewhere, with a different third

    def uses(self) -> list[list[Use]]:
        out: list[list[Use]] = [[] for _ in range(self.rows)]
        for wire, place in zip(*np.nonzero(self.bits[: self.count]), strict=True):
            row, column = divmod(int(place), self.columns)
            out[row].append((int(wire), column, bool(self.bits[wire, place] < 0)))
        return out

    def _enqueue(self, bound: int, new: int, old: int, sign: int) -> None:
        # Among equals, the pair whose bits are ready first: it keeps the tree shallow.
        heapq.heappush(self.queue, (-bound, max(self.depth[new], self.depth[old]), new, old, sign))

    def _offer(self, new: int) -> None:
        """Queue `new` with every older wire."""
        places = np.flatnonzero(self.bits[new])
        others = self.bits[:new, places]
        difference, total = others @ self.bits[new, places], np.abs(others).sum(axis=1)
        for sign in (1, -1):
            bounds = (total + sign * difference) / 2
            for old in np.flatnonzero(bounds >= self.min_uses):
                self._enqueue(int(bounds[old]), new, int(old), sign)

    def _best_third(self, new: int, old: int, sign: int) -> tuple[int, int, int]:
        """(uses, wire, sign) of the wire older than both that is most often with them, relative to `old`."""
        places = np.flatnonzero(self.bits[old] * self.bits[new] == sign)
        if len(places) < self.min_uses or old == 0:
            return 0, 0, 1
        others = self.bits[:old, places]
        difference, total = others @ self.bits[old, places], np.abs(others).sum(axis=1)
        uses = (total + np.abs(difference)) / 2
        wire = int(uses.argmax())
        return int(uses[wire]), wire, 1 if difference[wire] >= 0 else -1

    def _share(self, third: int, old: int, new: int, third_sign: int, sign: int) -> None:
        first = self.bits[old]
        hit = np.flatnonzero((first != 0) & (self.bits[new] == sign * first) & (self.bits[third] == third_sign * first))
        polarity = first[hit].copy()
        self.bits[np.ix_([third, old, new], hit)] = 0
        if self.count + 2 > len(self.bits):
            self.bits = np.concatenate([self.bits, np.zeros_like(self.bits)])
        self.adders.append(((old, False), (third, third_sign < 0), (new, sign < 0)))
        self.bits[self.count, hit] = polarity
        self.bits[self.count + 1, hit + 1] = polarity  # the carry counts double: the next column of the same row
        self.depth += [max(self.depth[third], self.depth[old], self.depth[new]) + 1] * 2
        for wire in (self.count, self.count + 1):
            self.count += 1
            if self.chained:
                self._offer(wire)
