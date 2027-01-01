"""Deterministic unary and exhaustive binary properties of trytes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import Any

from labs._shared.compiler import current_compiler_sha

from . import MODEL_VERSION
from .counterexample import counterexample_record, minimize_inputs
from . import model

Evaluation = tuple[bool, Any, Any] | None
Evaluator = Callable[[tuple[int, ...]], Evaluation]


@dataclass(frozen=True)
class Property:
    property_id: str
    arity: int
    evaluator: Evaluator
    precondition: str


def _equal(actual: Any, expected: Any) -> tuple[bool, Any, Any]:
    return actual == expected, expected, actual


def _property_set() -> tuple[Property, ...]:
    unary: list[Property] = [
        Property("tryte.decode_encode", 1, lambda v: _equal(model.value_of(model.digits_of(v[0])), v[0]), "-364 <= x <= 364"),
        Property("tryte.invert_involution", 1, lambda v: _equal(model.invert(model.invert(v[0])), v[0]), "-364 <= x <= 364"),
        Property("tryte.invert_additive_inverse", 1, lambda v: _equal(model.checked_add(v[0], model.invert(v[0])), 0), "-364 <= x <= 364; intermediate sum is representable"),
        Property("tryte.add_zero_identity", 1, lambda v: _equal(model.checked_add(v[0], 0), v[0]), "-364 <= x <= 364; x + 0 is representable"),
        Property("tryte.compare_reflexive", 1, lambda v: _equal(model.compare(v[0], v[0]), 0), "-364 <= x <= 364"),
        Property("tryte.tritwise_min_idempotent", 1, lambda v: _equal(model.tritwise_min(v[0], v[0]), v[0]), "-364 <= x <= 364"),
        Property("tryte.tritwise_max_idempotent", 1, lambda v: _equal(model.tritwise_max(v[0], v[0]), v[0]), "-364 <= x <= 364"),
    ]

    def add_commutative(values: tuple[int, ...]) -> Evaluation:
        left, right = values
        forward = model.checked_add(left, right)
        reverse = model.checked_add(right, left)
        if forward is None or reverse is None:
            return None
        return _equal(forward, reverse)

    def add_overflow_contract(values: tuple[int, ...]) -> Evaluation:
        left, right = values
        exact = left + right
        expected = exact if model.TRYTE_MIN <= exact <= model.TRYTE_MAX else "OVERFLOW"
        checked = model.checked_add(left, right)
        actual = checked if checked is not None else "OVERFLOW"
        return _equal(actual, expected)

    binary: list[Property] = [
        Property("tryte.compare_antisymmetry", 2, lambda v: _equal(model.compare(v[0], v[1]), -model.compare(v[1], v[0])), "both operands are trytes"),
        Property("tryte.tritwise_min_commutative", 2, lambda v: _equal(model.tritwise_min(v[0], v[1]), model.tritwise_min(v[1], v[0])), "both operands are trytes; operation is per digit, not numeric min"),
        Property("tryte.tritwise_max_commutative", 2, lambda v: _equal(model.tritwise_max(v[0], v[1]), model.tritwise_max(v[1], v[0])), "both operands are trytes; operation is per digit, not numeric max"),
        Property("tryte.add_commutative_when_defined", 2, add_commutative, "both operands are trytes and x+y is in [-364, 364]; partial addition is not evaluated outside its result domain"),
        Property("tryte.add_overflow_contract", 2, add_overflow_contract, "both operands are trytes; exact integer sum must either be representable or classified as overflow"),
    ]
    return tuple(unary + binary)


PROPERTIES = _property_set()
PROPERTY_BY_ID = {spec.property_id: spec for spec in PROPERTIES}


def evaluate_property(spec: Property, inputs: tuple[int, ...]) -> Evaluation:
    if len(inputs) != spec.arity:
        raise ValueError(f"{spec.property_id} expects {spec.arity} inputs")
    return spec.evaluator(inputs)


def run_model_properties() -> list[dict[str, Any]]:
    """Run all unary cases and all 729**2 ordered pairs in stable order."""

    compiler_revision = current_compiler_sha()
    results: list[dict[str, Any]] = []
    for spec in PROPERTIES:
        domains = (model.TRYTE_DOMAIN,) * spec.arity
        domain_size = len(model.TRYTE_DOMAIN) ** spec.arity
        checked = 0
        excluded = 0
        counterexample = None
        for inputs in product(*domains):
            outcome = evaluate_property(spec, tuple(inputs))
            if outcome is None:
                excluded += 1
                continue
            checked += 1
            passed, expected, actual = outcome
            if not passed:
                def still_fails(candidate: tuple[int, ...]) -> bool:
                    reduced = evaluate_property(spec, candidate)
                    return reduced is not None and not reduced[0]

                minimized = minimize_inputs(inputs, still_fails)
                reduced_outcome = evaluate_property(spec, minimized)
                assert reduced_outcome is not None
                counterexample = counterexample_record(
                    property_id=spec.property_id,
                    inputs=inputs,
                    expected=expected,
                    actual=actual,
                    minimized_inputs=minimized,
                    model_version=MODEL_VERSION,
                    compiler_sha=compiler_revision,
                    reproducer=f"python -m formal_lab reproduce --property {spec.property_id} --inputs {','.join(map(str, minimized))}",
                )
                counterexample["minimized_expected"] = reduced_outcome[1]
                counterexample["minimized_actual"] = reduced_outcome[2]
                break
        results.append({
            "property_id": spec.property_id,
            "status": "COUNTEREXAMPLE_FOUND" if counterexample else "PASS",
            "domain_size": domain_size,
            "checked_cases": checked,
            "precondition_excluded_cases": excluded,
            "precondition": spec.precondition,
            "counterexample": counterexample,
        })
    return results
