from __future__ import annotations

import pytest

from formal_lab.counterexample import minimize_inputs
from formal_lab.properties import PROPERTY_BY_ID, run_model_properties


@pytest.fixture(scope="module")
def model_results() -> dict[str, dict[str, object]]:
    return {item["property_id"]: item for item in run_model_properties()}


@pytest.mark.parametrize("property_id", sorted(PROPERTY_BY_ID))
def test_each_finite_domain_property_passes_exhaustively(
    property_id: str,
    model_results: dict[str, dict[str, object]],
) -> None:
    item = model_results[property_id]
    assert item["status"] == "PASS", item
    assert item["checked_cases"] + item["precondition_excluded_cases"] == item["domain_size"]


def test_partial_addition_preconditions_are_visible(
    model_results: dict[str, dict[str, object]],
) -> None:
    item = model_results["tryte.add_commutative_when_defined"]
    assert item["status"] == "PASS"
    assert item["checked_cases"] > 0
    assert item["precondition_excluded_cases"] > 0
    overflow = model_results["tryte.add_overflow_contract"]
    assert overflow["checked_cases"] == 729**2


def test_minimizer_finds_reproducible_global_minimum() -> None:
    failure = lambda values: values[0] == values[1]
    reduced = minimize_inputs((50, 50), failure)
    assert reduced == (0, 0)
    assert failure(reduced)
