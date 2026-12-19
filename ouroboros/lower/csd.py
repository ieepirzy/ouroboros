"""Canonical signed digit form of a constant.

A constant times x becomes a few shifted copies of x, added or subtracted. CSD is the signed-digit
form with no two adjacent nonzero digits, which has the fewest nonzero digits of any such form.
"""


def csd(value: int) -> list[tuple[int, int]]:
    """Return [(shift, sign), ...] with sign in {+1, -1} such that value == sum(sign << shift)."""
    digits: list[tuple[int, int]] = []
    v, shift = value, 0
    while v != 0:
        if v & 1:
            digit = 2 - (v & 3)  # +1 if v % 4 == 1, -1 if v % 4 == 3
            digits.append((shift, digit))
            v -= digit
        v >>= 1
        shift += 1
    return digits
