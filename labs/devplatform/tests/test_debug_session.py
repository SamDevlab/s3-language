from __future__ import annotations

import pytest

from s3devplatform.compiler import compiler_status, compiler_root, current_compiler_sha
from s3devplatform.debugger import DebugSessionError, SessionState, TraceSession
from s3devplatform.trace import trace_source


@pytest.fixture(scope="module", autouse=True)
def current_compiler_required():
    if not compiler_status()["available"]:
        pytest.skip("current S3 compiler sources must be available in this checkout")


def test_postmortem_session_enforces_states_and_never_claims_live_stepping() -> None:
    source = (compiler_root() / "examples" / "nested_calls.s3").read_text(encoding="utf-8")
    session = TraceSession(trace_source(source, source_name="nested_calls.s3"))

    with pytest.raises(DebugSessionError, match="CREATED"):
        session.step_in()
    session.initialize()
    assert session.state is SessionState.INITIALIZED
    first = session.launch()
    assert session.state is SessionState.PAUSED
    assert first.kind == "FUNCTION_ENTERED" and first.function == "main"
    assert session.live_stepping_supported is False
    assert session.variable_snapshots_supported is False

    breakpoints = session.set_source_breakpoints("nested_calls.s3", [2, 999])
    assert [item.verified for item in breakpoints] == [True, False]
    function_breakpoints = session.set_function_breakpoints(["double", "missing"])
    assert [item.verified for item in function_breakpoints] == [True, False]
    session.set_function_breakpoints([])

    moved = session.step_in()
    assert moved.sequence > first.sequence
    assert session.step_back().sequence == first.sequence
    breakpoint = session.continue_to_breakpoint()
    assert session.state is SessionState.PAUSED
    assert breakpoint.source_location["line"] == 2
    assert session.stack_trace()[0]["name"] == "double"
    for _ in range(8):
        if session.state is SessionState.TERMINATED:
            break
        session.continue_to_breakpoint()
    assert session.state is SessionState.TERMINATED
    with pytest.raises(DebugSessionError, match="TERMINATED"):
        session.step_in()


def test_real_loop_and_ternary_control_flow_emit_revisited_ir_positions() -> None:
    loop = (
        "fn main() -> i64:\n"
        "    mut index: i64 = 0\n"
        "    mut total: i64 = 0\n"
        "    while index < 4:\n"
        "        total = total + index\n"
        "        index = index + 1\n"
        "    return total\n"
    )
    traced_loop = trace_source(loop, source_name="loop.s3")
    branch_events = [event for event in traced_loop.events if event.opcode == "branch3" and event.kind == "INSTRUCTION_EXECUTED"]
    assert traced_loop.termination == "completed"
    assert len(branch_events) >= 4
    positions = [(event.function, event.basic_block, event.instruction_index) for event in branch_events]
    assert len(positions) > 1
    assert max(positions.count(position) for position in set(positions)) >= 4

    recursive = (compiler_root() / "examples" / "recursive_sum.s3").read_text(encoding="utf-8")
    traced_match = trace_source(recursive, source_name="recursive_sum.s3")
    assert any(event.opcode == "branch3" and event.kind == "INSTRUCTION_EXECUTED" for event in traced_match.events)
    assert any(event.kind == "BLOCK_ENTERED" for event in traced_match.events)
