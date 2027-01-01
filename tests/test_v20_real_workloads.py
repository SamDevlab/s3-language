from __future__ import annotations

import platform
from pathlib import Path

import pytest

from bootstrap.s3.test_runner import run_test_manifest


FIXTURES = Path(__file__).parent / "fixtures" / "v20"


@pytest.mark.parametrize("manifest", ("workloads-o0.toml", "workloads-o1.toml"))
def test_v20_arrays_and_imported_module_match_hosted_native(manifest: str) -> None:
    report = run_test_manifest(FIXTURES / manifest)

    if platform.system() == "Linux":
        assert report["summary"]["status"] == "PASS"
        assert report["summary"]["passed"] == 2
        assert report["summary"]["skipped"] == 0
    else:
        assert report["summary"]["status"] == "SKIP"
        assert report["summary"]["skipped"] == 2
    assert report["summary"]["failed"] == 0
    for case in report["tests"]:
        assert case["hosted"]["status"] == "PASS"
        assert case["hosted"]["value"] == case["expected"]
        assert case["native"]["status"] in {"PASS", "SKIP"}
        if case["native"]["status"] == "PASS":
            assert case["native"]["value"] == case["hosted"]["value"]


@pytest.mark.parametrize("manifest", ("bounds-o0.toml", "bounds-o1.toml"))
def test_v20_controlled_bounds_failure_matches_hosted_native_status(manifest: str) -> None:
    report = run_test_manifest(FIXTURES / manifest)
    case = report["tests"][0]

    assert report["summary"]["status"] == "FAIL"
    assert case["hosted"]["status"] == "FAIL"
    assert "bound" in case["hosted"]["error"].lower()
    assert case["native"]["status"] in {"FAIL", "SKIP"}
    if platform.system() == "Linux":
        assert case["native"]["status"] == "FAIL"
