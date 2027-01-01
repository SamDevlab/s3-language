"""Bounded live sessions driven by the current compiler's synchronous observer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import multiprocessing
from multiprocessing.connection import Connection
import threading
import time
from typing import Any, Iterable


class LiveSessionError(RuntimeError):
    """A live-session operation is invalid or the worker could not comply."""


class LiveState(str, Enum):
    CREATED = "created"
    PREPARING = "preparing"
    PREPARED = "prepared"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    TERMINATING = "terminating"
    EXITED = "exited"
    TERMINATED = "terminated"
    LIMITED = "limited"
    TIMED_OUT = "timed_out"
    CRASHED = "crashed"
    FAILED = "failed"


_TERMINAL_STATES = {
    LiveState.EXITED,
    LiveState.TERMINATED,
    LiveState.LIMITED,
    LiveState.TIMED_OUT,
    LiveState.CRASHED,
    LiveState.FAILED,
}


@dataclass(frozen=True, slots=True)
class LiveLimits:
    max_source_bytes: int = 256 * 1024
    max_instructions: int = 50_000
    max_call_depth: int = 128
    prepare_timeout_seconds: float = 30.0
    run_timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        for name in ("max_source_bytes", "max_instructions", "max_call_depth"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("prepare_timeout_seconds", "run_timeout_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")


@dataclass(frozen=True, slots=True)
class LivePosition:
    function: str
    block: str
    instruction_index: int
    opcode: str
    call_depth: int
    line: int | None = None
    column: int | None = None
    offset: int | None = None


@dataclass(frozen=True, slots=True)
class LiveFrame:
    id: int
    name: str
    call_depth: int
    position: LivePosition | None


@dataclass(frozen=True, slots=True)
class LiveSnapshot:
    state: LiveState
    revision: int
    progress_count: int
    position: LivePosition | None
    call_stack: tuple[LiveFrame, ...]
    stop_reason: str | None
    error: str | None


@dataclass(frozen=True, slots=True)
class BreakpointResult:
    verified: bool
    line: int | None = None
    function: str | None = None
    message: str | None = None


@dataclass(slots=True)
class _ObservedFrame:
    id: int
    name: str
    depth: int
    position: LivePosition | None = None
    entry_pending: bool = True


class _WorkerStop(Exception):
    def __init__(self, state: LiveState, detail: str | None = None) -> None:
        self.state = state
        self.detail = detail


class LiveSession:
    """Control a real IR execution paused at observed instruction boundaries.

    Source is compiled and executed by a separate spawned process using the
    current compiler. This process boundary coordinates the debugger and worker;
    it does not sandbox source. The call stack contains observer-reported
    function names and positions only; frame values are not available.
    """

    def __init__(
        self,
        source: str,
        *,
        entry: str = "main",
        optimization: str = "O0",
        limits: LiveLimits | None = None,
    ) -> None:
        self.limits = limits or LiveLimits()
        if not isinstance(source, str):
            raise TypeError("source must be a string")
        if len(source.encode("utf-8")) > self.limits.max_source_bytes:
            raise ValueError(f"source exceeds {self.limits.max_source_bytes} byte limit")
        if not isinstance(entry, str) or not entry:
            raise ValueError("entry must be a non-empty function name")
        if optimization not in {"O0", "O1"}:
            raise ValueError("optimization must be O0 or O1")

        self._source = source
        self._entry = entry
        self._optimization = optimization
        self._condition = threading.Condition(threading.RLock())
        self._state = LiveState.CREATED
        self._revision = 0
        self._progress_count = 0
        self._position: LivePosition | None = None
        self._frames: list[_ObservedFrame] = []
        self._next_frame_id = 1
        self._stop_reason: str | None = None
        self._error: str | None = None
        self._lines: set[int] = set()
        self._functions: set[str] = set()
        self._source_breakpoints: set[int] = set()
        self._function_breakpoints: set[str] = set()
        self._process: multiprocessing.Process | None = None
        self._connection: Connection | None = None
        self._driver: threading.Thread | None = None
        self._prepare_deadline: float | None = None
        self._run_deadline: float | None = None
        self._run_mode = "entry"
        self._stop_on_entry = True
        self._pause_requested = False
        self._step_origin_count = 0
        self._step_origin_depth = 0
        self._step_origin_key: tuple[object, ...] | None = None
        self._step_origin_line: int | None = None
        self._terminate_sent = False
        self._closing = False

    @property
    def snapshot(self) -> LiveSnapshot:
        with self._condition:
            return self._snapshot_locked()

    @property
    def executable_lines(self) -> frozenset[int]:
        with self._condition:
            return frozenset(self._lines)

    @property
    def functions(self) -> frozenset[str]:
        with self._condition:
            return frozenset(self._functions)

    @property
    def worker_pid(self) -> int | None:
        process = self._process
        return None if process is None else process.pid

    @property
    def worker_alive(self) -> bool:
        process = self._process
        return process is not None and process.is_alive()

    def prepare(self, *, timeout: float | None = None) -> LiveSnapshot:
        active_timeout = self.limits.prepare_timeout_seconds if timeout is None else _validate_timeout(timeout)
        with self._condition:
            self._require_locked({LiveState.CREATED}, "prepare")
            self._state = LiveState.PREPARING
            self._prepare_deadline = time.monotonic() + active_timeout
            self._revision += 1

        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        process = context.Process(
            target=_live_worker,
            args=(
                child,
                self._source,
                self._entry,
                self._optimization,
                self.limits.max_instructions,
                self.limits.max_call_depth,
            ),
            name="s3-live-debug-worker",
            daemon=True,
        )
        self._connection = parent
        self._process = process
        try:
            process.start()
        except Exception as error:
            parent.close()
            child.close()
            with self._condition:
                self._set_terminal_locked(LiveState.FAILED, f"could not start worker: {error}")
            return self.snapshot
        child.close()
        self._driver = threading.Thread(target=self._drive, name="s3-live-debug-driver", daemon=True)
        self._driver.start()
        self.wait_for_state({LiveState.PREPARED, *_TERMINAL_STATES}, timeout=active_timeout + 0.5)
        with self._condition:
            if self._state is LiveState.PREPARING:
                self._expire_locked("worker did not prepare before the deadline")
            return self._snapshot_locked()

    def start(self, *, stop_on_entry: bool = True, timeout: float | None = None) -> LiveSnapshot:
        if self.snapshot.state is LiveState.CREATED:
            self.prepare()
        active_timeout = self.limits.run_timeout_seconds if timeout is None else _validate_timeout(timeout, allow_zero=True)
        with self._condition:
            self._require_locked({LiveState.PREPARED}, "start")
            self._stop_on_entry = bool(stop_on_entry)
            self._run_mode = "entry"
            self._pause_requested = False
            self._run_deadline = time.monotonic() + active_timeout
            self._state = LiveState.STARTING
            self._revision += 1
            self._condition.notify_all()
            self._send_locked({"op": "execute"})
        self.wait_for_state({LiveState.PAUSED, *_TERMINAL_STATES}, timeout=active_timeout + 0.5)
        with self._condition:
            if self._state in {LiveState.STARTING, LiveState.RUNNING}:
                self._expire_locked("worker did not reach a stop before the deadline")
            return self._snapshot_locked()

    def set_source_breakpoints(self, lines: Iterable[object]) -> tuple[BreakpointResult, ...]:
        requested = list(lines)
        with self._condition:
            self._require_locked(
                {LiveState.PREPARED, LiveState.STARTING, LiveState.RUNNING, LiveState.PAUSED},
                "set source breakpoints",
            )
            accepted: set[int] = set()
            results: list[BreakpointResult] = []
            for value in requested:
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    results.append(BreakpointResult(False, message="line must be a positive integer"))
                elif value not in self._lines:
                    results.append(BreakpointResult(False, line=value, message="no observed instruction has source metadata at this line"))
                else:
                    accepted.add(value)
                    results.append(BreakpointResult(True, line=value))
            self._source_breakpoints = accepted
            return tuple(results)

    def set_function_breakpoints(self, names: Iterable[object]) -> tuple[BreakpointResult, ...]:
        requested = list(names)
        with self._condition:
            self._require_locked(
                {LiveState.PREPARED, LiveState.STARTING, LiveState.RUNNING, LiveState.PAUSED},
                "set function breakpoints",
            )
            accepted: set[str] = set()
            results: list[BreakpointResult] = []
            for value in requested:
                if not isinstance(value, str) or not value:
                    results.append(BreakpointResult(False, message="function name must be a non-empty string"))
                elif value not in self._functions:
                    results.append(BreakpointResult(False, function=value, message="function does not exist in the compiled program"))
                else:
                    accepted.add(value)
                    results.append(BreakpointResult(True, function=value))
            self._function_breakpoints = accepted
            return tuple(results)

    def continue_(self, *, timeout: float | None = None) -> LiveSnapshot:
        return self._resume("continue", timeout)

    def step_in(self, *, timeout: float | None = None) -> LiveSnapshot:
        return self._resume("step_in", timeout)

    def next(self, *, timeout: float | None = None) -> LiveSnapshot:
        return self._resume("next", timeout)

    def step_out(self, *, timeout: float | None = None) -> LiveSnapshot:
        return self._resume("step_out", timeout)

    def pause(self) -> LiveSnapshot:
        with self._condition:
            self._require_locked({LiveState.RUNNING, LiveState.STARTING}, "pause")
            self._pause_requested = True
            return self._snapshot_locked()

    def terminate(self, *, timeout: float = 5.0) -> LiveSnapshot:
        active_timeout = _validate_timeout(timeout)
        with self._condition:
            if self._state in _TERMINAL_STATES:
                return self._snapshot_locked()
            if self._state is LiveState.CREATED:
                self._set_terminal_locked(LiveState.TERMINATED, "terminated before worker start")
                return self._snapshot_locked()
            self._state = LiveState.TERMINATING
            self._run_deadline = time.monotonic() + active_timeout
            self._revision += 1
            if not self._terminate_sent:
                self._terminate_sent = self._send_locked({"op": "terminate"})
            self._condition.notify_all()
            self._condition.wait_for(lambda: self._state in _TERMINAL_STATES, timeout=active_timeout)
            if self._state not in _TERMINAL_STATES:
                self._hard_stop_locked(LiveState.TERMINATED, "worker was forcefully stopped after termination timeout")
            return self._snapshot_locked()

    def wait_for_state(self, states: Iterable[LiveState], *, timeout: float | None = None) -> LiveSnapshot:
        wanted = set(states)
        if not wanted:
            raise ValueError("states must not be empty")
        active_timeout = None if timeout is None else _validate_timeout(timeout, allow_zero=True)
        with self._condition:
            self._condition.wait_for(lambda: self._state in wanted, timeout=active_timeout)
            return self._snapshot_locked()

    def wait_for_change(self, revision: int, *, timeout: float | None = None) -> LiveSnapshot:
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("revision must be a non-negative integer")
        active_timeout = None if timeout is None else _validate_timeout(timeout, allow_zero=True)
        with self._condition:
            self._condition.wait_for(
                lambda: self._revision != revision or self._state in _TERMINAL_STATES,
                timeout=active_timeout,
            )
            return self._snapshot_locked()

    def close(self) -> None:
        if self.snapshot.state not in _TERMINAL_STATES and self.snapshot.state is not LiveState.CREATED:
            self.terminate()
        elif self.snapshot.state is LiveState.CREATED:
            self.terminate()
        driver = self._driver
        if driver is not None and driver is not threading.current_thread():
            driver.join(timeout=1.0)
        connection = self._connection
        if connection is not None:
            connection.close()
            self._connection = None

    def __enter__(self) -> LiveSession:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def _resume(self, mode: str, timeout: float | None) -> LiveSnapshot:
        active_timeout = self.limits.run_timeout_seconds if timeout is None else _validate_timeout(timeout, allow_zero=True)
        with self._condition:
            self._require_locked({LiveState.PAUSED}, mode)
            self._run_mode = mode
            self._step_origin_count = self._progress_count
            self._step_origin_depth = 0 if self._position is None else self._position.call_depth
            self._step_origin_key = _position_key(self._position)
            self._step_origin_line = None if self._position is None else self._position.line
            self._pause_requested = False
            self._stop_reason = None
            self._run_deadline = time.monotonic() + active_timeout
            self._state = LiveState.RUNNING
            self._revision += 1
            self._condition.notify_all()
            if active_timeout == 0:
                self._expire_locked("run operation timed out before resuming")
            else:
                self._send_locked({"op": "proceed"})
            return self._snapshot_locked()

    def _drive(self) -> None:
        connection = self._connection
        process = self._process
        if connection is None or process is None:
            return
        while True:
            with self._condition:
                if self._state in _TERMINAL_STATES or self._closing:
                    return
                now = time.monotonic()
                if self._state is LiveState.PREPARING and self._prepare_deadline is not None and now >= self._prepare_deadline:
                    self._expire_locked("worker preparation timed out")
                    return
                if self._state is LiveState.TERMINATING and self._run_deadline is not None and now >= self._run_deadline:
                    self._hard_stop_locked(LiveState.TERMINATED, "worker was forcefully stopped after termination timeout")
                    return
                if self._state in {LiveState.STARTING, LiveState.RUNNING} and self._run_deadline is not None and now >= self._run_deadline:
                    self._expire_locked("worker run operation timed out")
                    return
                deadlines = [item for item in (self._prepare_deadline if self._state is LiveState.PREPARING else None,
                                                self._run_deadline if self._state in {LiveState.STARTING, LiveState.RUNNING, LiveState.TERMINATING} else None)
                             if item is not None]
                wait = 0.1 if not deadlines else max(0.0, min(0.1, min(deadlines) - time.monotonic()))

            try:
                if connection.poll(wait):
                    message = connection.recv()
                    self._handle_message(message)
                elif not process.is_alive():
                    with self._condition:
                        if self._state not in _TERMINAL_STATES:
                            self._set_terminal_locked(LiveState.CRASHED, "worker exited without a terminal IPC message")
                    return
            except (EOFError, OSError) as error:
                with self._condition:
                    if self._state not in _TERMINAL_STATES:
                        self._set_terminal_locked(LiveState.CRASHED, f"worker IPC closed unexpectedly: {error}")
                return

    def _handle_message(self, message: object) -> None:
        if not isinstance(message, dict) or not isinstance(message.get("type"), str):
            with self._condition:
                self._set_terminal_locked(LiveState.CRASHED, "worker sent an invalid IPC message")
            return
        kind = message["type"]
        if kind == "compiled":
            lines = message.get("lines")
            functions = message.get("functions")
            if not isinstance(lines, list) or not isinstance(functions, list):
                with self._condition:
                    self._set_terminal_locked(LiveState.CRASHED, "worker sent invalid compilation metadata")
                return
            with self._condition:
                if self._state is LiveState.PREPARING:
                    self._lines = {item for item in lines if isinstance(item, int) and not isinstance(item, bool)}
                    self._functions = {item for item in functions if isinstance(item, str)}
                    self._state = LiveState.PREPARED
                    self._prepare_deadline = None
                    self._revision += 1
                    self._condition.notify_all()
            return
        if kind == "call":
            self._handle_call(message)
            return
        if kind == "return":
            self._handle_return(message)
            return
        if kind == "instruction":
            self._handle_instruction(message)
            return
        if kind == "terminal":
            self._handle_terminal(message)
            return
        with self._condition:
            self._set_terminal_locked(LiveState.CRASHED, "worker sent an unknown IPC message")

    def _handle_call(self, message: dict[str, object]) -> None:
        name = message.get("function")
        depth = message.get("depth")
        with self._condition:
            if not isinstance(name, str) or isinstance(depth, bool) or not isinstance(depth, int) or depth != len(self._frames):
                self._set_terminal_locked(LiveState.CRASHED, "observer call-stack order was invalid")
                return
            self._frames.append(_ObservedFrame(self._next_frame_id, name, depth))
            self._next_frame_id += 1

    def _handle_return(self, message: dict[str, object]) -> None:
        name = message.get("function")
        depth = message.get("depth")
        with self._condition:
            if (not self._frames or self._frames[-1].name != name or isinstance(depth, bool)
                    or not isinstance(depth, int) or self._frames[-1].depth != depth):
                self._set_terminal_locked(LiveState.CRASHED, "observer return-stack order was invalid")
                return
            self._frames.pop()

    def _handle_instruction(self, message: dict[str, object]) -> None:
        function = message.get("function")
        block = message.get("block")
        index = message.get("index")
        opcode = message.get("opcode")
        depth = message.get("depth")
        location = message.get("location")
        if (not isinstance(function, str) or not isinstance(block, str) or not isinstance(opcode, str)
                or isinstance(index, bool) or not isinstance(index, int) or index < 0
                or isinstance(depth, bool) or not isinstance(depth, int) or depth < 0
                or not isinstance(location, (dict, type(None)))):
            with self._condition:
                self._set_terminal_locked(LiveState.CRASHED, "observer instruction position was invalid")
            return
        point = LivePosition(
            function=function,
            block=block,
            instruction_index=index,
            opcode=opcode[:128],
            call_depth=depth,
            line=_optional_int(location, "line"),
            column=_optional_int(location, "column"),
            offset=_optional_int(location, "offset"),
        )
        connection = self._connection
        if connection is None:
            return
        with self._condition:
            if not self._frames or self._frames[-1].name != function or self._frames[-1].depth != depth:
                self._set_terminal_locked(LiveState.CRASHED, "observer instruction did not match the active call frame")
                return
            self._progress_count += 1
            self._position = point
            frame = self._frames[-1]
            frame.position = point
            at_entry = frame.entry_pending
            frame.entry_pending = False

            reason = self._stop_decision_locked(point, at_entry)
            if reason is not None:
                self._state = LiveState.PAUSED
                self._stop_reason = reason
                self._run_deadline = None
                self._revision += 1
                self._condition.notify_all()
            if self._state is LiveState.TERMINATING:
                return
            if self._state in {LiveState.RUNNING, LiveState.STARTING}:
                if self._run_deadline is not None and time.monotonic() >= self._run_deadline:
                    self._expire_locked("worker run operation timed out at an observer boundary")
                    return
                else:
                    if self._state is LiveState.STARTING:
                        self._state = LiveState.RUNNING
                        self._revision += 1
                        self._condition.notify_all()
                    self._send_locked({"op": "proceed"})
            else:
                return

    def _stop_decision_locked(self, point: LivePosition, at_entry: bool) -> str | None:
        breakpoint_hit = (
            point.line is not None and point.line in self._source_breakpoints
        ) or (at_entry and point.function in self._function_breakpoints)
        if self._state is LiveState.STARTING:
            if breakpoint_hit:
                return "breakpoint"
            return "entry" if self._stop_on_entry else None
        if self._state is not LiveState.RUNNING:
            return None
        if self._pause_requested:
            self._pause_requested = False
            return "pause"
        if breakpoint_hit:
            return "breakpoint"
        if self._progress_count <= self._step_origin_count:
            return None
        if self._run_mode == "step_in":
            return "step"
        if self._run_mode == "next" and point.call_depth <= self._step_origin_depth:
            if point.line is not None and self._step_origin_line is not None:
                if point.line != self._step_origin_line:
                    return "step"
                if _position_key(point) == self._step_origin_key:
                    return "step"
                return None
            return "step" if _position_key(point) != self._step_origin_key else None
        if self._run_mode == "step_out" and point.call_depth < self._step_origin_depth:
            return "step"
        return None

    def _handle_terminal(self, message: dict[str, object]) -> None:
        raw_state = message.get("state")
        try:
            state = LiveState(raw_state)
        except (TypeError, ValueError):
            state = LiveState.CRASHED
        mapping = {
            LiveState.EXITED: LiveState.EXITED,
            LiveState.TERMINATED: LiveState.TERMINATED,
            LiveState.LIMITED: LiveState.LIMITED,
            LiveState.FAILED: LiveState.FAILED,
        }
        terminal = mapping.get(state, LiveState.CRASHED)
        detail = message.get("error") or message.get("detail")
        process = self._process
        if process is not None:
            process.join(timeout=1.0)
        with self._condition:
            if self._state not in _TERMINAL_STATES:
                self._set_terminal_locked(terminal, detail if isinstance(detail, str) else None)

    def _send_locked(self, message: dict[str, object]) -> bool:
        connection = self._connection
        if connection is None:
            self._set_terminal_locked(LiveState.CRASHED, "worker IPC connection is unavailable")
            return False
        try:
            connection.send(message)
            return True
        except (BrokenPipeError, EOFError, OSError) as error:
            self._set_terminal_locked(LiveState.CRASHED, f"worker IPC send failed: {error}")
            return False

    def _expire_locked(self, detail: str) -> None:
        process = self._process
        if process is not None and process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
        self._set_terminal_locked(LiveState.TIMED_OUT, detail)

    def _hard_stop_locked(self, state: LiveState, detail: str) -> None:
        process = self._process
        if process is not None and process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
        self._set_terminal_locked(state, detail)

    def _set_terminal_locked(self, state: LiveState, detail: str | None) -> None:
        if self._state in _TERMINAL_STATES:
            return
        self._state = state
        self._error = None if detail is None else detail[:1024]
        self._run_deadline = None
        self._prepare_deadline = None
        self._revision += 1
        self._condition.notify_all()

    def _snapshot_locked(self) -> LiveSnapshot:
        frames = tuple(
            LiveFrame(frame.id, frame.name, frame.depth, frame.position)
            for frame in reversed(self._frames)
        )
        return LiveSnapshot(
            state=self._state,
            revision=self._revision,
            progress_count=self._progress_count,
            position=self._position,
            call_stack=frames,
            stop_reason=self._stop_reason,
            error=self._error,
        )

    def _require_locked(self, allowed: set[LiveState], operation: str) -> None:
        if self._state not in allowed:
            raise LiveSessionError(f"{operation} is invalid while session is {self._state.value}")


def _live_worker(
    connection: Connection,
    source: str,
    entry: str,
    optimization: str,
    max_instructions: int,
    max_call_depth: int,
) -> None:
    try:
        from ..compiler import load_compiler_module

        pipeline = load_compiler_module("bootstrap.s3.pipeline")
        compilation = pipeline.compile_source(source, optimization)
        if compilation.ir is None:
            raise LiveSessionError("this compilation has no ordinary hosted IR execution path")
        ir_emulator = load_compiler_module("bootstrap.s3.ir_emulator")
        host_services = load_compiler_module("bootstrap.s3.host_services")
        ir_emulator.verify_ir(compilation.ir)
        functions = {function.name: function for function in compilation.ir.functions}
        if entry not in functions:
            raise LiveSessionError(f"entry function '{entry}' does not exist")
        lines = sorted({
            int(instruction.location.line)
            for function in compilation.ir.functions
            for block in function.blocks
            for instruction in block.instructions
            if instruction.location is not None
        })
        connection.send({"type": "compiled", "lines": lines, "functions": sorted(functions)})
        command = connection.recv()
        if command == {"op": "terminate"}:
            raise _WorkerStop(LiveState.TERMINATED)
        if command != {"op": "execute"}:
            raise LiveSessionError("worker received an invalid start command")
        observer = _LiveObserver(connection, max_instructions, max_call_depth)
        static_strings = {item.id: item.value for item in compilation.ir.static_strings}
        ir_emulator._execute_function(
            functions,
            functions[entry],
            (),
            (),
            static_strings,
            host_services.HostExecutionContext(),
            observer,
        )
        connection.send({"type": "terminal", "state": LiveState.EXITED.value})
    except _WorkerStop as stop:
        connection.send({
            "type": "terminal",
            "state": stop.state.value,
            "detail": stop.detail,
        })
    except BaseException as error:
        try:
            connection.send({
                "type": "terminal",
                "state": LiveState.FAILED.value,
                "error": f"{type(error).__name__}: {error}"[:1024],
            })
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class _LiveObserver:
    def __init__(self, connection: Connection, max_instructions: int, max_call_depth: int) -> None:
        self.connection = connection
        self.max_instructions = max_instructions
        self.max_call_depth = max_call_depth
        self.instructions = 0
        self.frames: list[str] = []

    def function_call(self, caller: object, function: Any) -> None:
        depth = len(self.frames)
        if depth >= self.max_call_depth:
            raise _WorkerStop(LiveState.LIMITED, "maximum observed call depth reached")
        self.connection.send({"type": "call", "function": function.name, "depth": depth})
        self.frames.append(function.name)

    def instruction(self, function: Any, block: str, index: int) -> None:
        self.instructions += 1
        if self.instructions > self.max_instructions:
            raise _WorkerStop(LiveState.LIMITED, "maximum observed instruction count reached")
        block_ir = next((item for item in function.blocks if item.name == block), None)
        if block_ir is None or isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(block_ir.instructions):
            raise LiveSessionError("observer reported an invalid instruction position")
        instruction = block_ir.instructions[index]
        location = getattr(instruction, "location", None)
        self.connection.send({
            "type": "instruction",
            "function": function.name,
            "block": block,
            "index": index,
            "opcode": str(getattr(instruction.opcode, "value", instruction.opcode)),
            "depth": len(self.frames) - 1,
            "location": None if location is None else {
                "line": int(location.line),
                "column": int(location.column),
                "offset": int(location.offset),
            },
        })
        try:
            command = self.connection.recv()
        except (EOFError, OSError) as error:
            raise _WorkerStop(LiveState.TERMINATED) from error
        if command == {"op": "proceed"}:
            return
        if command == {"op": "terminate"}:
            raise _WorkerStop(LiveState.TERMINATED)
        raise LiveSessionError("worker received an invalid observer command")

    def function_return(self, caller: object, function: Any, result: object) -> None:
        if not self.frames or self.frames[-1] != function.name:
            raise LiveSessionError("observer return order changed")
        depth = len(self.frames) - 1
        self.connection.send({"type": "return", "function": function.name, "depth": depth})
        self.frames.pop()


def _validate_timeout(value: object, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("timeout must be a finite number of seconds")
    if value < 0 or (value == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"timeout must be a {qualifier} number of seconds")
    return float(value)


def _optional_int(location: dict[str, object] | None, key: str) -> int | None:
    if location is None:
        return None
    value = location.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _position_key(position: LivePosition | None) -> tuple[object, ...] | None:
    if position is None:
        return None
    return (position.function, position.block, position.instruction_index)
