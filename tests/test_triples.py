"""Shared full adders: every row still adds up to the same number, and the full adders found are worth having."""

from itertools import combinations

import numpy as np
import pytest

from ouroboros.lower import triples
from ouroboros.lower.triples import SharedAdders, share_adders


def random_rows(rng, rows, wires, columns, zeros=0.4):
    """Each row uses each wire in each column at most once, straight or inverted."""
    use = rng.random((rows, wires, columns)) > zeros
    inverted = rng.random((rows, wires, columns)) < 0.5
    return [
        [(int(w), int(c), bool(inverted[i, w, c])) for w, c in zip(*np.nonzero(use[i]), strict=True)]
        for i in range(rows)
    ]


def evaluate(shared, bits):
    """Run it as written: every full adder in order, then every row. `bits` is (vectors, wires)."""
    values = list(bits.T)
    for adder in shared.adders:
        total = sum(values[wire] ^ inverted for wire, inverted in adder)
        values += [total & 1, total >> 1]
    zero = np.zeros(len(bits), dtype=np.int64)
    return np.stack([sum(((values[w] ^ inv) << c for w, c, inv in row), zero) for row in shared.rows], axis=1)


@pytest.mark.parametrize(("goal", "readers"), [("area", 2), ("energy", 3)])
@pytest.mark.parametrize("seed", range(6))
def test_rows_add_up_to_the_same_numbers(seed, goal, readers):
    rng = np.random.default_rng(seed)
    wires, columns = int(rng.integers(3, 30)), int(rng.integers(1, 4))
    rows = random_rows(rng, int(rng.integers(2, 40)), wires, columns)
    shared = share_adders(rows, [0] * wires, goal)
    bits = rng.integers(0, 2, size=(100, wires))
    assert np.array_equal(evaluate(shared, bits), evaluate(SharedAdders(wires, (), tuple(map(tuple, rows))), bits))
    # Each full adder leaves its readers one bit less each, and has at least so many of them.
    saved = sum(map(len, rows)) - sum(map(len, shared.rows))
    assert saved >= readers * len(shared.adders)


def test_one_full_adder_serves_a_sum_and_its_negative():
    # x + y - z, and four times -x - y + z: opposite in every bit.
    rows = [[(0, 0, False), (1, 0, False), (2, 0, True)], [(0, 2, True), (1, 2, True), (2, 2, False)]]
    shared = share_adders(rows, [0, 0, 0])
    assert len(shared.adders) == 1
    total, carry = 3, 4
    straight, inverted = (sorted(row) for row in shared.rows)
    flipped = straight[0][2]  # which of the two the full adder computes is up to the search
    assert straight == [(total, 0, flipped), (carry, 1, flipped)]
    assert inverted == [(total, 2, not flipped), (carry, 3, not flipped)]


def test_different_signs_do_not_share():
    # x + y + z and x + y - z have nothing in common but a pair, and a pair saves nothing.
    rows = [[(0, 0, False), (1, 0, False), (2, 0, False)], [(0, 0, False), (1, 0, False), (2, 0, True)]]
    assert share_adders(rows, [0, 0, 0]).adders == ()


def test_the_same_two_wires_can_be_in_several_full_adders():
    # x + y + z twice and x + y + w twice, whichever two of the four wires x and y are.
    for x, y in combinations(range(4), 2):
        rows = [[(x, 0, False), (y, 0, False), (w, 0, False)] for w in range(4) if w not in (x, y) for _ in range(2)]
        assert len(share_adders(rows, [0] * 4).adders) == 2


def test_the_most_needed_full_adder_comes_first():
    # Two rows need x + y + z, three others z + w + v. The rows that need both can only have one of them.
    rows = [[(w, 0, False) for w in (0, 1, 2)], [(w, 0, False) for w in (2, 3, 4)], [(w, 0, False) for w in range(5)]]
    shared = share_adders([rows[0], rows[1], rows[1], rows[2]], [0] * 5)
    assert {wire for wire, _ in shared.adders[0]} == {2, 3, 4}
    assert len(shared.adders) == 1


def test_outputs_are_shared_again():
    # Nine inputs in ten rows: three full adders on the inputs, then one on their sums and one on their carries.
    shared = share_adders([[(w, 0, False) for w in range(9)]] * 10, [0] * 9)
    assert len(shared.adders) >= 5
    assert max(wire for adder in shared.adders for wire, _ in adder) >= 9


def test_for_energy_shared_full_adders_read_only_given_wires():
    shared = share_adders([[(w, 0, False) for w in range(9)]] * 10, [0] * 9, "energy")
    assert len(shared.adders) == 3
    assert max(wire for adder in shared.adders for wire, _ in adder) < 9


def test_for_energy_a_full_adder_needs_three_readers():
    row = [(0, 0, False), (1, 0, False), (2, 0, False)]
    assert [len(share_adders([row] * n, [0] * 3, "energy").adders) for n in (2, 3)] == [0, 1]
    assert len(share_adders([row] * 2, [0] * 3, "area").adders) == 1


def test_groups_do_not_mix():
    rng = np.random.default_rng(0)
    group = [w // 6 for w in range(12)]
    shared = share_adders(random_rows(rng, 30, 12, 2), group)
    assert len(shared.adders) > 4
    for adder in shared.adders:
        (common,) = {group[wire] for wire, _ in adder}
        group += [common, common]


def test_ternary_weights_on_one_bit_need_a_quarter_fewer_full_adders():
    # Shared sums of two save nothing here (test_sharing.py).
    weights = np.random.default_rng(1).choice([-1, 0, 1], p=[0.3, 0.4, 0.3], size=(64, 32))
    rows = [[(j, 0, bool(w < 0)) for j, w in enumerate(row) if w] for row in weights]
    shared = share_adders(rows, [0] * 32)
    before, after = sum(map(len, rows)), sum(map(len, shared.rows)) + len(shared.adders)
    # Bits left over per row do not change much, so the difference in bits is the difference in full adders.
    assert before - after > 0.2 * before


@pytest.mark.parametrize("part", ["polarity", "carry"])
def test_a_wrong_rewrite_is_refused(part, monkeypatch):
    uses = triples._Group.uses

    def broken(self):
        rows = uses(self)
        row = next(row for row in rows if any(wire >= 12 for wire, _, _ in row))
        k = next(k for k, (wire, _, _) in enumerate(row) if wire >= 12)
        wire, column, inverted = row[k]
        row[k] = (wire, column, not inverted) if part == "polarity" else (wire, column + 1, inverted)
        return rows

    monkeypatch.setattr(triples._Group, "uses", broken)
    with pytest.raises((AssertionError, ValueError)):
        share_adders(random_rows(np.random.default_rng(3), 30, 12, 1), [0] * 12)
