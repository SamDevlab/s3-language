from __future__ import annotations

import unittest

import pytest

from formal_lab import model


@pytest.mark.parametrize("value", model.TRYTE_DOMAIN, ids=lambda value: f"tryte-{value}")
def test_finite_representation_is_bijective_for_each_tryte(value: int) -> None:
    digits = model.digits_of(value)
    assert len(digits) == 6
    assert all(digit in {-1, 0, 1} for digit in digits)
    assert model.value_of(digits) == value
    assert model.digits_of(model.value_of(digits)) == digits


class MathematicalOracleTests(unittest.TestCase):
    def test_endpoints_and_explicit_overflow(self) -> None:
        self.assertEqual(model.value_of((-1, -1, -1, -1, -1, -1)), -364)
        self.assertEqual(model.value_of((1, 1, 1, 1, 1, 1)), 364)
        self.assertIsNone(model.checked_add(364, 1))
        self.assertIsNone(model.checked_add(-364, -1))
        self.assertEqual(model.checked_add(363, 1), 364)
        self.assertEqual(model.checked_add(-363, -1), -364)

    def test_tritwise_operations_are_digitwise_not_numeric(self) -> None:
        left, right = 364, -364
        self.assertEqual(model.tritwise_min(left, right), -364)
        self.assertEqual(model.tritwise_max(left, right), 364)
        # This pair makes the per-digit result visibly different from numeric
        # min/max: 2 is (-1, 1, 0, 0, 0, 0), while 1 is (1, 0, 0, 0, 0, 0).
        self.assertEqual(model.tritwise_min(2, 1), -1)
        self.assertEqual(model.tritwise_max(2, 1), 4)

    def test_invalid_values_and_bool_are_rejected(self) -> None:
        for invalid in (-365, 365, True, 1.0):
            with self.subTest(invalid=invalid), self.assertRaises(model.DomainError):
                model.validate_tryte(invalid)  # type: ignore[arg-type]
        with self.assertRaises(model.DomainError):
            model.value_of((0, 0, 0, 0, 0))
        with self.assertRaises(model.DomainError):
            model.value_of((True, 0, 0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
