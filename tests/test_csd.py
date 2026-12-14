"""Canonical signed digit decomposition."""

from ouroboros.lower import csd


def test_reconstructs_every_value():
    for value in range(0, 1 << 12):
        assert sum(sign << shift for shift, sign in csd(value)) == value


def test_digits_are_signed_units_and_never_adjacent():
    for value in range(0, 1 << 12):
        digits = csd(value)
        assert all(sign in (1, -1) for _, sign in digits)
        shifts = [shift for shift, _ in digits]
        assert all(later - earlier >= 2 for earlier, later in zip(shifts, shifts[1:], strict=False))


def test_known_values():
    assert csd(0) == []
    assert csd(1) == [(0, 1)]
    assert csd(7) == [(0, -1), (3, 1)]  # 8 - 1, two terms where binary needs three
    assert csd(5) == [(0, 1), (2, 1)]
    assert csd(6) == [(1, -1), (3, 1)]


def test_never_more_terms_than_binary():
    for value in range(1, 1 << 12):
        assert len(csd(value)) <= bin(value).count("1")
