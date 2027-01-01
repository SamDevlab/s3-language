"""Prove instruction-boundary suspension through a real worker and IPC.

This is a local development primitive, not an operating-system sandbox.
Only run source that is trusted by the current user.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import multiprocessing
from multiprocessing.connection import Connection
import math
import time
from typing import Any


class ProbeError(RuntimeError):
    """The worker probe could not perform the requested operation."""


class ProbeState(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    TERMINATED = "terminated"
    TIMED_OUT = "timed_out"
    CRASHED = "crashed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class InstructionPoint:
    function: str
    block: str
    index: int
    opcode: str
    line: int | None


@dataclass(frozen=True, slots=True)
class ProbeSnapshot:
    state: ProbeState
    instructions_seen: int
    current_instruction: InstructionPoint | None
    result: object | None
    error: str | None
    worker_pid: int | None


class _WorkerStop(Exception):
    def __init__(self, state: ProbeState) -> None:
        self.state = state


class ObserverIPCProbe:
    """Step current-compiler IR through a synchronous worker observer.

    ``start`` returns at the first pre-instruction observer callback. Each
    ``resume`` acknowledges exactly that callback and returns at the next one
    (or at program completion). The worker runs in a separate process; this
    boundary is for lifecycle isolation and coordination, not sandboxing.
    """

    def __init__(
        self,
        source: str,
        *,
        entry: str = "main",
        optimization: str = "O0",
        max_source_bytes: int = 256 * 1024,
        max_instructions: int = 50_000,
    ) -> None:
        if not isinstance(source, str):
            raise TypeError("source must be a string")
        if not isinstance(entry, str) or not entry:
            raise ValueError("entry must be a non-empty function name")
        if optimization not in {"O0", "O1"}:
            raise ValueError("optimization must be O0 or O1")
        if isinstance(max_source_bytes, bool) or not isinstance(max_source_bytes, int) or max_source_bytes <= 0:
            raise ValueError("max_source_bytes must be a positive integer")
        if isinstance(max_instructions, bool) or not isinstance(max_instructions, int) or max_instructions <= 0:
            raise ValueError("max_instructions must be a positive integer")
        if len(source.encode("utf-8")) > max_source_bytes:
            raise ValueError(f"source exceeds {max_source_bytes} byte limit")

        self._source = source
        self._entry = entry
        self._optimization = optimization
        self._max_instructions = max_instructions
        self._state = ProbeState.CREATED
        self._instructions_seen = 0
        self._current_instruction: InstructionPoint | None = None
        self._result: object | None = None
        self._error: str | None = None
        self._process: multiprocessing.Process | None = None
        self._connection: Connection | None = None

    @property
    def snapshot(self) -> ProbeSnapshot:
        return self._snapshot()

    @property
    def worker_alive(self) -> bool:
        return self._process is not None and self._process.is_alive()

    def start(self, *, timeout: float = 15.0) -> ProbeSnapshot:
        if self._state is not ProbeState.CREATED:
            raise ProbeError(f"start requires created state; current state is {self._state.value}")
        deadline = _deadline(timeout)
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        process = context.Process(
            target=_worker_main,
            args=(child, self._source, self._entry, self._optimization, self._max_instructions),
            name="s3-live-observer-probe",
            daemon=True,
        )
        self._connection = parent
        self._process = process
        self._state = ProbeState.RUNNING
        try:
            process.start()
        except Exception:
            parent.close()
            child.close()
            self._connection = None
            self._process = None
            self._state = ProbeState.FAILED
            raise
        child.close()
        return self._receive_until_boundary(deadline)

    def resume(self, *, timeout: float = 15.0) -> ProbeSnapshot:
        if self._state is not ProbeState.PAUSED:
            raise ProbeError(f"resume requires paused state; current state is {self._state.value}")
        deadline = _deadline(timeout)
        connection = self._require_connection()
        try:
            connection.send({"op": "resume"})
        except (BrokenPipeError, EOFError, OSError) as error:
            return self._mark_crashed(f"worker IPC failed: {error}")
        self._state = ProbeState.RUNNING
        return self._receive_until_boundary(deadline)

    def terminate(self, *, timeout: float = 5.0) -> ProbeSnapshot:
        if self._state is not ProbeState.PAUSED:
            raise ProbeError(f"terminate requires paused state; current state is {self._state.value}")
        deadline = _deadline(timeout)
        connection = self._require_connection()
        try:
            connection.send({"op": "terminate"})
        except (BrokenPipeError, EOFError, OSError) as error:
            return self._mark_crashed(f"worker IPC failed: {error}")
        self._state = ProbeState.RUNNING
        return self._receive_until_boundary(deadline)

    def close(self) -> None:
        if self._state is ProbeState.PAUSED:
            try:
                self.terminate()
            except ProbeError:
                self._stop_process()
        elif self._state in {ProbeState.RUNNING, ProbeState.CREATED}:
            self._stop_process()
            if self._state is ProbeState.CREATED:
                self._state = ProbeState.TERMINATED
        self._close_connection()

    def __enter__(self) -> ObserverIPCProbe:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def _receive_until_boundary(self, deadline: float) -> ProbeSnapshot:
        connection = self._require_connection()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not connection.poll(remaining):
                self._stop_process()
                self._state = ProbeState.TIMED_OUT
                self._error = "worker did not reach an observer boundary before the deadline"
                return self._snapshot()
            try:
                message = connection.recv()
            except (EOFError, OSError):
                process = self._process
                if process is not None:
                    process.join(timeout=0.2)
                return self._mark_crashed("worker exited without a terminal message")

            kind = message.get("type") if isinstance(message, dict) else None
            if kind in {"call", "return"}:
                continue
            if kind == "instruction":
                self._instructions_seen = message["count"]
                self._current_instruction = InstructionPoint(
                    function=message["function"],
                    block=message["block"],
                    index=message["index"],
                    opcode=message["opcode"],
                    line=message["line"],
                )
                self._state = ProbeState.PAUSED
                return self._snapshot()
            if kind == "terminal":
                self._state = ProbeState(message["state"])
                self._result = message.get("result")
                self._error = message.get("error")
                process = self._process
                if process is not None:
                    process.join(timeout=1.0)
                return self._snapshot()
            return self._mark_crashed("worker sent an invalid IPC message")

    def _snapshot(self) -> ProbeSnapshot:
        return ProbeSnapshot(
            state=self._state,
            instructions_seen=self._instructions_seen,
            current_instruction=self._current_instruction,
            result=self._result,
            error=self._error,
            worker_pid=None if self._process is None else self._process.pid,
        )

    def _require_connection(self) -> Connection:
        if self._connection is None:
            raise ProbeError("worker has not been started")
        return self._connection

    def _mark_crashed(self, detail: str) -> ProbeSnapshot:
        self._state = ProbeState.CRASHED
        self._error = detail[:1024]
        return self._snapshot()

    def _stop_process(self) -> None:
        process = self._process
        if process is not None and process.is_alive():
            process.terminate()
            process.join(timeout=1.0)

    def _close_connection(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None


def _deadline(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number of seconds")
    return time.monotonic() + timeout


def _worker_main(
    connection: Connection,
    source: str,
    entry: str,
    optimization: str,
    max_instructions: int,
) -> None:
    try:
        from ..compiler import load_compiler_module

        pipeline = load_compiler_module("bootstrap.s3.pipeline")
        compilation = pipeline.compile_source(source, optimization)
        if compilation.ir is None:
            raise ProbeError("this compilation has no ordinary hosted IR execution path")
        ir_emulator = load_compiler_module("bootstrap.s3.ir_emulator")
        host_services = load_compiler_module("bootstrap.s3.host_services")
        ir_emulator.verify_ir(compilation.ir)
        functions = {function.name: function for function in compilation.ir.functions}
        if entry not in functions:
            raise ProbeError(f"entry function '{entry}' does not exist")
        static_strings = {item.id: item.value for item in compilation.ir.static_strings}
        observer = _WorkerObserver(connection, max_instructions)
        result = ir_emulator._execute_function(
            functions,
            functions[entry],
            (),
            (),
            static_strings,
            host_services.HostExecutionContext(),
            observer,
        )
        connection.send({"type": "terminal", "state": ProbeState.COMPLETED.value, "result": _result_value(result)})
    except _WorkerStop as stop:
        connection.send({"type": "terminal", "state": stop.state.value})
    except BaseException as error:
        try:
            connection.send({
                "type": "terminal",
                "state": ProbeState.FAILED.value,
                "error": f"{type(error).__name__}: {error}"[:1024],
            })
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class _WorkerObserver:
    def __init__(self, connection: Connection, max_instructions: int) -> None:
        self.connection = connection
        self.max_instructions = max_instructions
        self.instructions = 0
        self.frames: list[str] = []

    def function_call(self, caller: object, function: Any) -> None:
        self.frames.append(function.name)
        self.connection.send({"type": "call", "function": function.name})

    def instruction(self, function: Any, block: str, index: int) -> None:
        self.instructions += 1
        if self.instructions > self.max_instructions:
            raise _WorkerStop(ProbeState.FAILED)
        block_ir = next((candidate for candidate in function.blocks if candidate.name == block), None)
        if block_ir is None or not 0 <= index < len(block_ir.instructions):
            raise ProbeError("observer reported an invalid instruction position")
        instruction = block_ir.instructions[index]
        location = getattr(instruction, "location", None)
        self.connection.send({
            "type": "instruction",
            "count": self.instructions,
            "function": function.name,
            "block": block,
            "index": index,
            "opcode": str(getattr(instruction.opcode, "value", instruction.opcode)),
            "line": None if location is None else int(location.line),
        })
        try:
            message = self.connection.recv()
        except (EOFError, OSError) as error:
            raise _WorkerStop(ProbeState.TERMINATED) from error
        if message == {"op": "resume"}:
            return
        if message == {"op": "terminate"}:
            raise _WorkerStop(ProbeState.TERMINATED)
        raise ProbeError("worker received an invalid observer command")

    def function_return(self, caller: object, function: Any, result: object) -> None:
        if not self.frames or self.frames[-1] != function.name:
            raise ProbeError("observer function-return order changed")
        self.frames.pop()
        self.connection.send({"type": "return", "function": function.name})


def _result_value(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, str):
            return value[:1024]
        return value
    return {"type": type(value).__name__}
