"""Tests for tools/check.py, the local verification runner."""

from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.s3_fast

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "check.py"


def _load():
    spec = importlib.util.spec_from_file_location("s3_check_tool", _TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["s3_check_tool"] = module
    spec.loader.exec_module(module)
    return module


def test_summary_parses_counts():
    check = _load()
    assert check.parse_summary("3 failed, 10 passed, 2 skipped in 1.20s") == (10, 3, 2)
    assert check.parse_summary("== 4 passed, 1 error in 0.5s ==") == (4, 1, 0)
    assert check.parse_summary("no tests ran in 0.01s") == (0, 0, 0)


def test_lab_with_zero_passed_fails():
    check = _load()
    result = check.result_from_output("lab", "5 skipped in 0.10s", returncode=0, require_passed=True)
    assert (result.passed, result.skipped, result.status) == (0, 5, "FAIL")


def test_core_without_failures_passes():
    check = _load()
    result = check.result_from_output("core", "12 passed, 3 skipped in 2.00s", returncode=0, require_passed=False)
    assert result.status == "PASS"


def test_timeout_reports_timeout_status(tmp_path: Path):
    check = _load()
    (tmp_path / "test_sleep.py").write_text(
        textwrap.dedent(
            """
            import time

            def test_sleeps():
                time.sleep(30)
            """
        ),
        encoding="utf-8",
    )
    result = check.run_target("slow", ["-q", "-p", "no:cacheprovider", "test_sleep.py"], timeout_s=5, cwd=tmp_path)
    assert result.status == "TIMEOUT"
    assert check.exit_code([result]) != 0


def test_failures_are_listed():
    check = _load()
    output = (
        "FAILED tests/test_a.py::test_one - AssertionError: boom\n"
        "ERROR tests/test_b.py - ImportError: nope\n"
        "1 failed, 3 passed, 1 error in 0.40s\n"
    )
    result = check.result_from_output("core", output, returncode=1, require_passed=False)
    assert result.failures == ("tests/test_a.py::test_one", "tests/test_b.py")
    assert check.format_failures(result) == ["  FAILED tests/test_a.py::test_one", "  FAILED tests/test_b.py"]


def test_lab_env_puts_repository_root_on_path():
    check = _load()
    env = check.lab_env({"PYTHONPATH": "C:/elsewhere"})
    first = env["PYTHONPATH"].split(__import__("os").pathsep)[0]
    assert Path(first) == check.ROOT
    assert "C:/elsewhere" in env["PYTHONPATH"]


def test_format_line():
    check = _load()
    line = check.format_result(check.TargetResult("core", passed=7, failed=1, skipped=2, status="FAIL"))
    assert line == "CHECK core: passed=7 failed=1 skipped=2 status=FAIL"
