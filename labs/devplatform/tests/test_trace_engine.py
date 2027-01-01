from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from s3devplatform.compiler import compiler_status, compiler_root, current_compiler_sha
from s3devplatform.trace import TraceDocument, TraceLimits, TraceValidationError, trace_source
from s3devplatform.trace.engine import TraceError


@pytest.fixture(scope="module", autouse=True)
def current_compiler_required():
    if not compiler_status()["available"]:
        pytest.skip("current S3 compiler sources must be available in this checkout")


def _example(name: str) -> str:
    return (compiler_root() / "examples" / name).read_text(encoding="utf-8")


def test_real_nested_call_trace_is_deterministic_and_source_mapped() -> None:
    source = _example("nested_calls.s3")
    first = trace_source(source, source_name="nested_calls.s3")
    second = trace_source(source, source_name="nested_calls.s3")

    assert first.termination == "completed"
    assert first.compiler_sha == current_compiler_sha()
    assert first.program_source_sha256 == hashlib.sha256(source.encode()).hexdigest()
    assert first.json == second.json
    assert any(event.kind == "FUNCTION_ENTERED" and event.function == "double" for event in first.events)
    assert any(event.kind == "FUNCTION_RETURNED" and event.function == "double" for event in first.events)
    executed = [event for event in first.events if event.kind == "INSTRUCTION_EXECUTED"]
    assert executed
    assert all(event.source_location and event.source_location["file"] == "nested_calls.s3" for event in executed)
    assert all(event.source_location["line"] >= 1 and event.source_location["column"] >= 1 for event in executed)


def test_real_recursive_trace_reports_true_call_depth() -> None:
    trace = trace_source(_example("recursive_sum.s3"), source_name="recursive_sum.s3")
    depths = [event.call_depth for event in trace.events if event.kind == "FUNCTION_ENTERED" and event.function == "sum_to"]
    assert trace.termination == "completed"
    assert depths == [1, 2, 3, 4, 5]


def test_real_runtime_failure_identifies_the_failing_instruction() -> None:
    source = "fn main() -> i64:\n    a: i64 = 1\n    b: i64 = 0\n    return a / b\n"
    trace = trace_source(source, source_name="divide.s3")

    assert trace.termination == "runtime_error"
    failed = next(event for event in trace.events if event.kind == "INSTRUCTION_FAILED")
    error = next(event for event in trace.events if event.kind == "RUNTIME_ERROR")
    assert failed.opcode == "divide"
    assert failed.source_location == {"file": "divide.s3", "offset": 61, "line": 4, "column": 14}
    assert error.detail == "NumericError: i64 division by zero"


def test_instruction_and_call_depth_limits_stop_real_execution() -> None:
    source = _example("recursive_sum.s3")
    instruction_limited = trace_source(source, limits=TraceLimits(max_instructions=8))
    depth_limited = trace_source(source, limits=TraceLimits(max_call_depth=3))

    assert instruction_limited.truncated and instruction_limited.termination == "instruction_limit"
    assert any(event.kind == "INSTRUCTION_LIMIT_REACHED" for event in instruction_limited.events)
    assert depth_limited.truncated and depth_limited.termination == "call_depth_limit"
    assert any(event.kind == "CALL_DEPTH_LIMIT_REACHED" for event in depth_limited.events)


def test_event_and_serialized_byte_budgets_are_enforced() -> None:
    source = _example("recursive_sum.s3")
    event_limited = trace_source(source, limits=TraceLimits(max_events=12))
    byte_limited = trace_source(source, limits=TraceLimits(max_serialized_bytes=2048))

    assert event_limited.truncated and event_limited.termination == "event_limit"
    assert len(event_limited.events) <= 12
    assert event_limited.events[-1].kind == "TRACE_TRUNCATED"
    assert byte_limited.truncated and byte_limited.termination == "byte_limit"
    assert len(byte_limited.compact_json) <= 2048
    assert byte_limited.events[-1].kind == "TRACE_TRUNCATED"


def test_trace_reader_rejects_tampering_and_oversize(tmp_path: Path) -> None:
    trace = trace_source(_example("first.s3"))
    trace_path = tmp_path / "first.trace.json"
    trace_path.write_text(trace.json, encoding="utf-8")
    assert TraceDocument.read(trace_path) == trace

    raw = json.loads(trace_path.read_text(encoding="utf-8"))
    raw["trace_id"] = "0" * 64
    trace_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(TraceValidationError, match="digest mismatch"):
        TraceDocument.read(trace_path)
    with pytest.raises(TraceValidationError, match="size limit"):
        TraceDocument.read(trace_path, max_bytes=1)


def test_source_size_is_rejected_before_compilation() -> None:
    with pytest.raises(TraceError, match="source exceeds"):
        trace_source("source too long", limits=TraceLimits(max_source_bytes=4))
