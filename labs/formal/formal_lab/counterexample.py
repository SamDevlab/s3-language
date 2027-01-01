"""Deterministic finite-domain counterexample reduction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product
from typing import Any

FailurePredicate = Callable[[tuple[int, ...]], bool]


def minimize_inputs(
    inputs: Sequence[int],
    fails: FailurePredicate,
) -> tuple[int, ...]:
    """Find a globally minimum-L1 failing tuple within each input's range.

    Search is deterministic, ordered by total absolute magnitude and then
    lexicographically.  Unary and binary tryte counterexamples need at most
    729 and 531,441 candidates respectively, and minimization runs only after
    a failure has been observed.
    """

    original = tuple(inputs)
    if not original or not fails(original):
        return original
    bounds = tuple(abs(value) for value in original)
    max_total = sum(bounds)
    for total in range(max_total + 1):
        ranges = tuple(range(-bound, bound + 1) for bound in bounds)
        for candidate in product(*ranges):
            if sum(abs(value) for value in candidate) == total and fails(candidate):
                return tuple(candidate)
    return original


def counterexample_record(
    *,
    property_id: str,
    inputs: Sequence[int],
    expected: Any,
    actual: Any,
    minimized_inputs: Sequence[int],
    model_version: str,
    compiler_sha: str | None,
    reproducer: str,
    classification: str | None = None,
    minimization: str = "GLOBAL_MINIMUM_L1_WITHIN_INPUT_BOUNDS",
) -> dict[str, Any]:
    result = {
        "property_id": property_id,
        "inputs": list(inputs),
        "expected": expected,
        "actual": actual,
        "minimized_inputs": list(minimized_inputs),
        "minimization": minimization,
        "model_version": model_version,
        "compiler_sha": compiler_sha,
        "reproducer": reproducer,
    }
    if classification is not None:
        result["classification"] = classification
    return result
