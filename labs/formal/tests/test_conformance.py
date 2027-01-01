from __future__ import annotations

import re

import pytest

from labs._shared.compiler import current_compiler_sha
from formal_lab.conformance import CONFORMANCE_PROPERTY_IDS, run_conformance


@pytest.fixture(scope="module")
def conformance_report() -> dict[str, object]:
    return run_conformance()


def test_report_identifies_current_compiler_and_read_only_run(
    conformance_report: dict[str, object],
) -> None:
    assert conformance_report["compiler_sha"] == current_compiler_sha()
    assert re.fullmatch(r"[0-9a-f]{64}", conformance_report["source_sha256"])
    assert conformance_report["read_only_validation"] == "PASS"
    assert conformance_report["status"] == "PASS", conformance_report


@pytest.mark.parametrize("property_id", CONFORMANCE_PROPERTY_IDS)
def test_current_compiler_property_conforms_to_independent_model(
    property_id: str,
    conformance_report: dict[str, object],
) -> None:
    properties = conformance_report["properties"]
    item = next(result for result in properties if result["property_id"] == property_id)
    assert item["status"] == "PASS", item
    assert item["checked_cases"] > 0
