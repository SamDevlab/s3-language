"""A build that fails must not discard the whole measured run.

The defect these tests stand against: ``validate_result_document`` rejects any
result carrying a personal absolute path, and a compiler that fails to build
prints the paths it was handed. On a machine whose checkout lives under ``/home``
or ``/Users``, which is nearly every machine, one implementation failing to build
therefore threw away every other measurement in the same run, at write time,
after the measuring was already done.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.s3_benchmark

from benchmarks.s3bench import redact_paths
from benchmarks.s3bench.core import _contains_personal_path


ZIG_DIAGNOSTIC = (
    "/home/alice/s3/benchmarks/implementations/zig/portable.zig:63:32: error: "
    "root source file struct 'process' has no member named 'args'; note declared at "
    "/home/alice/.local/lib/zig/std/process.zig:1:1"
)


def test_the_repository_root_is_named_rather_than_erased():
    redacted = redact_paths(ZIG_DIAGNOSTIC, repository_root=Path("/home/alice/s3"))
    assert redacted.startswith("<repository>/benchmarks/implementations/zig/portable.zig:63:32")


def test_a_toolchain_path_outside_the_checkout_is_also_redacted():
    redacted = redact_paths(ZIG_DIAGNOSTIC, repository_root=Path("/home/alice/s3"))
    assert "/home/alice" not in redacted
    assert not _contains_personal_path(redacted)


def test_what_the_compiler_actually_complained_about_survives():
    """Redacting is not deleting: the reader still needs the line and the reason."""
    redacted = redact_paths(ZIG_DIAGNOSTIC, repository_root=Path("/home/alice/s3"))
    assert "has no member named 'args'" in redacted
    assert "63:32" in redacted


@pytest.mark.parametrize("message", [
    "/Users/alice/code/s3/a.c:2:2: warning: unused variable",
    "C:\\Users\\alice\\s3\\a.c:1:1: error: boom",
    "/home/other-person/x/y.c:1:1: error: boom",
])
def test_every_shape_of_personal_path_is_redacted(message):
    assert not _contains_personal_path(redact_paths(message))


def test_a_message_with_no_path_is_left_alone():
    assert redact_paths("zig toolchain is unavailable") == "zig toolchain is unavailable"
    assert redact_paths("") == ""


def test_a_failed_build_still_produces_a_writable_document():
    from benchmarks.s3bench import Case, failed_result, validate_result_document

    case = Case(
        campaign="test", benchmark_id="runtime.scalar.accumulate.v1",
        workload_version="1.0.0", category="runtime-scalar", suite="portable",
        implementation="zig", adapter="zig", execution_mode="native",
        optimization_mode="ReleaseFast", input_id="fixed-scalars", input_size=3,
        expected_checksum="42", timeout_seconds=30.0, build_timeout_seconds=120.0,
        timed_region="kernel", source=None,
    )
    result = failed_result(
        case,
        repository_root=Path("/home/alice/s3"),
        reason=f"functional failure: Zig build failed with status 1: {ZIG_DIAGNOSTIC}",
        runner_type="local",
    )
    result["runner_type"] = "local"
    validate_result_document(result)  # the defect: this used to raise
    assert "<repository>" in json.dumps(result["notes"])
    assert "has no member named 'args'" in json.dumps(result["notes"])
