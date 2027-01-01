"""Mathematical oracle derived from the six balanced-base-three digits.

This module intentionally does not import or call any S3 compiler code.  The
finite representation table is generated from the polynomial definition
sum(t[i] * 3**i), not from the implementation being checked.
"""

from __future__ import annotations

from itertools import product
from typing import Iterable

TRIT_VALUES = (-1, 0, 1)
TRYTE_WIDTH = 6
TRYTE_MIN = -364
TRYTE_MAX = 364
TRYTE_DOMAIN = tuple(range(TRYTE_MIN, TRYTE_MAX + 1))
TRIT_DOMAIN = TRIT_VALUES


class DomainError(ValueError):
    """An input is outside the mathematical domain of the model."""


def _value_of_digits(digits: tuple[int, ...]) -> int:
    return sum(digit * (3**position) for position, digit in enumerate(digits))


# Enumerating all 3**6 tuples gives an independent, bijective finite oracle.
_DIGITS_BY_VALUE: dict[int, tuple[int, ...]] = {}
for _digits in product(TRIT_VALUES, repeat=TRYTE_WIDTH):
    _number = _value_of_digits(_digits)
    if _number in _DIGITS_BY_VALUE:
        raise RuntimeError(f"balanced representation is not unique at {_number}")
    _DIGITS_BY_VALUE[_number] = _digits

if tuple(sorted(_DIGITS_BY_VALUE)) != TRYTE_DOMAIN:
    raise RuntimeError("balanced tryte table does not cover exactly [-364, 364]")


def validate_tryte(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DomainError(f"tryte must be an integer, got {value!r}")
    if not TRYTE_MIN <= value <= TRYTE_MAX:
        raise DomainError(f"tryte {value} is outside [{TRYTE_MIN}, {TRYTE_MAX}]")
    return value


def validate_trit(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DomainError(f"trit must be an integer, got {value!r}")
    if value not in TRIT_VALUES:
        raise DomainError(f"trit {value} is outside {-1, 0, 1}")
    return value


def digits_of(value: int) -> tuple[int, ...]:
    """Return six least-significant-first digits for a valid tryte."""

    return _DIGITS_BY_VALUE[validate_tryte(value)]


def value_of(digits: Iterable[int]) -> int:
    """Evaluate exactly six least-significant-first balanced ternary digits."""

    digits_tuple = tuple(digits)
    if len(digits_tuple) != TRYTE_WIDTH:
        raise DomainError(f"a tryte requires {TRYTE_WIDTH} trits")
    for digit in digits_tuple:
        validate_trit(digit)
    value = _value_of_digits(digits_tuple)
    return validate_tryte(value)


def invert(value: int) -> int:
    return -validate_tryte(value)


def checked_add(left: int, right: int) -> int | None:
    """Return the exact sum, or None when tryte addition overflows.

    Both operands must satisfy the tryte precondition.  No wraparound or
    saturation is defined.
    """

    left = validate_tryte(left)
    right = validate_tryte(right)
    result = left + right
    return result if TRYTE_MIN <= result <= TRYTE_MAX else None


def compare(left: int, right: int) -> int:
    left = validate_tryte(left)
    right = validate_tryte(right)
    return (left > right) - (left < right)


def tritwise_min(left: int, right: int) -> int:
    left_digits = digits_of(left)
    right_digits = digits_of(right)
    return value_of(tuple(min(a, b) for a, b in zip(left_digits, right_digits)))


def tritwise_max(left: int, right: int) -> int:
    left_digits = digits_of(left)
    right_digits = digits_of(right)
    return value_of(tuple(max(a, b) for a, b in zip(left_digits, right_digits)))
