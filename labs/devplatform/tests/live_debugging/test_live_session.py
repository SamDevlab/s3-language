from __future__ import annotations

from pathlib import Path

import pytest

from s3devplatform.compiler import compiler_status, current_compiler_sha
from s3devplatform.live import LiveLimits, LiveSession, LiveSessionError, LiveState


FIXTURE = Path(__file__).parent / "fixtures" / "nested_calls.s3"
SOURCE = FIXTURE.read_text(encoding="utf-8")


@pytest.fixture(scope="module", autouse=True)
def current_compiler_required():
    if not compiler_status()["available"]:
        pytest.skip("run the test with this S3 checkout on PYTHONPATH")


def _session(**kwargs) -> LiveSession:
    return LiveSession(SOURCE, **kwargs)


def test_real_instruction_step_in_next_and_step_out_keep_observer_call_stack() -> None:
    with _session() as session:
        prepared = session.prepare()
        assert prepared.state is LiveState.PREPARED
        assert 2 in session.executable_lines
        assert {"main", "double"} <= session.functions

        entry = session.start()
        assert entry.state is LiveState.PAUSED
        assert entry.stop_reason == "entry"
        assert entry.position is not None and entry.position.function == "main"
        initial_progress = entry.progress_count

        session.step_in()
        into_call = _wait_for_stop(session)
        assert into_call.state is LiveState.PAUSED
        assert into_call.progress_count == initial_progress + 1
        assert into_call.position is not None and into_call.position.line == 5

        session.step_in()
        into_callee = _wait_for_stop(session)
        assert into_callee.state is LiveState.PAUSED
        assert into_callee.position is not None and into_callee.position.function == "double"
        assert into_callee.position.line == 2
        assert [frame.name for frame in into_callee.call_stack] == ["double", "main"]
        assert all(frame.call_depth >= 0 for frame in into_callee.call_stack)

        session.step_out()
        back_to_caller = _wait_for_stop(session)
        assert back_to_caller.state is LiveState.PAUSED
        assert back_to_caller.stop_reason == "step"
        assert back_to_caller.position is not None and back_to_caller.position.function == "main"
        assert back_to_caller.position.line == 5
        assert [frame.name for frame in back_to_caller.call_stack] == ["main"]

        session.continue_()
        done = session.wait_for_state(terminal_states(), timeout=5)
        assert done.state is LiveState.EXITED
        assert done.progress_count > back_to_caller.progress_count


def test_next_steps_over_real_nested_call() -> None:
    with _session() as session:
        session.prepare()
        session.start()
        session.step_in()
        _wait_for_stop(session)
        at_call = session.snapshot
        assert at_call.position is not None and at_call.position.line == 5

        session.next()
        after_call = _wait_for_stop(session)
        assert after_call.state is LiveState.PAUSED
        assert after_call.position is not None
        assert after_call.position.function == "main"
        assert after_call.position.line == 6
        assert [frame.name for frame in after_call.call_stack] == ["main"]


def test_source_and_function_breakpoints_are_verified_and_replace_all() -> None:
    with _session() as session:
        session.prepare()
        source_results = session.set_source_breakpoints([2, 400, True])
        assert [(item.verified, item.line) for item in source_results] == [
            (True, 2),
            (False, 400),
            (False, None),
        ]
        function_results = session.set_function_breakpoints(["double", "missing"])
        assert [(item.verified, item.function) for item in function_results] == [
            (True, "double"),
            (False, "missing"),
        ]

        stopped = session.start(stop_on_entry=False)
        assert stopped.state is LiveState.PAUSED
        assert stopped.stop_reason == "breakpoint"
        assert stopped.position is not None and stopped.position.line == 2
        assert [frame.name for frame in stopped.call_stack] == ["double", "main"]

        cleared = session.set_source_breakpoints([])
        assert cleared == ()
        session.continue_()
        exited = session.wait_for_state(terminal_states(), timeout=5)
        assert exited.state is LiveState.EXITED


def test_invalid_operations_and_limits_are_explicit() -> None:
    session = _session()
    with pytest.raises(LiveSessionError, match="continue is invalid while session is created"):
        session.continue_()
    with pytest.raises(ValueError, match="max_instructions"):
        LiveLimits(max_instructions=0)
    with pytest.raises(ValueError, match="source exceeds"):
        LiveSession(SOURCE, limits=LiveLimits(max_source_bytes=4))

    with _session(limits=LiveLimits(max_instructions=1)) as limited:
        limited.prepare()
        limited.start()
        limited.continue_()
        result = limited.wait_for_state(terminal_states(), timeout=5)
        assert result.state is LiveState.LIMITED
        assert "instruction count" in result.error

    with _session(limits=LiveLimits(max_call_depth=1)) as depth_limited:
        depth_limited.prepare()
        depth_limited.start()
        depth_limited.continue_()
        result = depth_limited.wait_for_state(terminal_states(), timeout=5)
        assert result.state is LiveState.LIMITED
        assert "call depth" in result.error


def test_worker_timeout_is_synchronized_and_terminates_the_process() -> None:
    with _session() as session:
        session.prepare()
        session.start()
        timed_out = session.continue_(timeout=0)
        assert timed_out.state is LiveState.TIMED_OUT
        assert "timed out" in timed_out.error
        assert not session.worker_alive


def test_worker_termination_and_abrupt_crash_are_distinguished() -> None:
    with _session() as graceful:
        graceful.prepare()
        graceful.start()
        terminated = graceful.terminate()
        assert terminated.state is LiveState.TERMINATED
        assert not graceful.worker_alive

    with _session() as crashed:
        crashed.prepare()
        crashed.start()
        process = crashed._process
        assert process is not None
        process.terminate()
        process.join(timeout=2)
        terminal = crashed.wait_for_state(terminal_states(), timeout=5)
        assert terminal.state is LiveState.CRASHED
        assert not crashed.worker_alive


def test_operations_after_exit_are_rejected() -> None:
    with _session() as session:
        session.prepare()
        session.start()
        session.continue_()
        exited = session.wait_for_state(terminal_states(), timeout=5)
        assert exited.state is LiveState.EXITED
        with pytest.raises(LiveSessionError, match="pause is invalid while session is exited"):
            session.pause()
        with pytest.raises(LiveSessionError, match="next is invalid while session is exited"):
            session.next()


def terminal_states() -> set[LiveState]:
    return {
        LiveState.EXITED,
        LiveState.TERMINATED,
        LiveState.LIMITED,
        LiveState.TIMED_OUT,
        LiveState.CRASHED,
        LiveState.FAILED,
    }


def _wait_for_stop(session: LiveSession):
    return session.wait_for_state({LiveState.PAUSED, *terminal_states()}, timeout=5)
