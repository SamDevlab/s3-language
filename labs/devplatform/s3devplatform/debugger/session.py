"""Explicit postmortem session state and trace-cursor controls."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import PurePath, PureWindowsPath

from ..trace.schema import TraceDocument, TraceEvent


class DebugSessionError(RuntimeError):
    pass


class SessionState(str, Enum):
    CREATED = "CREATED"
    INITIALIZED = "INITIALIZED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    TERMINATED = "TERMINATED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class Breakpoint:
    verified: bool
    line: int | None = None
    function: str | None = None
    message: str | None = None


class TraceSession:
    """Navigate a completed trace; methods never resume the executed program."""

    mode = "POSTMORTEM_TRACE_DEBUGGER"
    live_stepping_supported = False
    variable_snapshots_supported = False

    def __init__(self, trace: TraceDocument) -> None:
        trace.validate()
        self.trace = trace
        self.state = SessionState.CREATED
        self.cursor = 0
        self._source_breakpoints: dict[str, set[int]] = {}
        self._function_breakpoints: set[str] = set()

    @property
    def current_event(self) -> TraceEvent:
        return self.trace.events[self.cursor]

    def initialize(self) -> None:
        self._require(SessionState.CREATED)
        self.state = SessionState.INITIALIZED

    def launch(self) -> TraceEvent:
        self._require(SessionState.INITIALIZED)
        self.cursor = next(
            (index for index, event in enumerate(self.trace.events) if event.kind == "FUNCTION_ENTERED"),
            0,
        )
        self.state = SessionState.PAUSED
        return self.current_event

    def set_source_breakpoints(self, source: str, lines: list[int]) -> tuple[Breakpoint, ...]:
        self._require(SessionState.PAUSED, SessionState.INITIALIZED)
        if not isinstance(source, str) or not source:
            raise DebugSessionError("source breakpoint requires a source identity")
        requested = []
        for line in lines:
            if isinstance(line, bool) or not isinstance(line, int) or line < 1:
                requested.append(Breakpoint(False, line=line if isinstance(line, int) else None, message="line must be a positive integer"))
                continue
            requested.append(Breakpoint(False, line=line, message="no recorded instruction at this source line"))
        source_key = _basename(source)
        verified = {
            event.source_location.get("line")
            for event in self.trace.events
            if event.kind in {"INSTRUCTION_STARTED", "INSTRUCTION_EXECUTED", "INSTRUCTION_FAILED"}
            and event.source_location is not None
            and event.source_location.get("file") is not None
            and _basename(str(event.source_location["file"])) == source_key
            and isinstance(event.source_location.get("line"), int)
        }
        accepted: set[int] = set()
        results: list[Breakpoint] = []
        for breakpoint in requested:
            if breakpoint.line is not None and breakpoint.line in verified:
                accepted.add(breakpoint.line)
                results.append(Breakpoint(True, line=breakpoint.line))
            else:
                results.append(breakpoint)
        self._source_breakpoints[source_key] = accepted
        return tuple(results)

    def set_function_breakpoints(self, names: list[str]) -> tuple[Breakpoint, ...]:
        self._require(SessionState.PAUSED, SessionState.INITIALIZED)
        available = {event.function for event in self.trace.events if event.kind == "FUNCTION_ENTERED"}
        accepted: set[str] = set()
        results = []
        for name in names:
            if not isinstance(name, str) or not name:
                results.append(Breakpoint(False, function=None, message="function name must be non-empty"))
            elif name in available:
                accepted.add(name)
                results.append(Breakpoint(True, function=name))
            else:
                results.append(Breakpoint(False, function=name, message="function does not occur in the recorded trace"))
        self._function_breakpoints = accepted
        return tuple(results)

    def step_in(self) -> TraceEvent:
        self._require(SessionState.PAUSED)
        return self._move_to(self.cursor + 1)

    def step_over(self) -> TraceEvent:
        self._require(SessionState.PAUSED)
        depth = self.current_event.call_depth
        target = next(
            (index for index in range(self.cursor + 1, len(self.trace.events))
             if self.trace.events[index].call_depth is None or depth is None or self.trace.events[index].call_depth <= depth),
            len(self.trace.events) - 1,
        )
        return self._move_to(target)

    def step_out(self) -> TraceEvent:
        self._require(SessionState.PAUSED)
        depth = self.current_event.call_depth
        if depth is None or depth == 0:
            return self._move_to(len(self.trace.events) - 1)
        target = next(
            (index for index in range(self.cursor + 1, len(self.trace.events))
             if self.trace.events[index].call_depth is not None and self.trace.events[index].call_depth < depth),
            len(self.trace.events) - 1,
        )
        return self._move_to(target)

    def step_back(self) -> TraceEvent:
        self._require(SessionState.PAUSED)
        return self._move_to(max(0, self.cursor - 1))

    def continue_to_breakpoint(self) -> TraceEvent:
        self._require(SessionState.PAUSED)
        for index in range(self.cursor + 1, len(self.trace.events)):
            if self._matches_breakpoint(self.trace.events[index]):
                return self._move_to(index)
        self.cursor = len(self.trace.events) - 1
        self.state = SessionState.TERMINATED
        return self.current_event

    def stack_trace(self) -> tuple[dict[str, object], ...]:
        stack: list[dict[str, object]] = []
        for event in self.trace.events[: self.cursor + 1]:
            if event.kind == "FUNCTION_ENTERED":
                stack.append({"name": event.function or "<unknown>", "call_depth": event.call_depth})
            elif event.kind == "FUNCTION_RETURNED" and stack:
                stack.pop()
        current = self.current_event
        frames: list[dict[str, object]] = []
        for ordinal, frame in enumerate(reversed(stack)):
            item = {"id": ordinal + 1, "name": frame["name"], "call_depth": frame["call_depth"]}
            if ordinal == 0 and current.source_location is not None:
                item.update({"source": current.source_location.get("file"), "line": current.source_location.get("line"), "column": current.source_location.get("column")})
            frames.append(item)
        return tuple(frames)

    def _matches_breakpoint(self, event: TraceEvent) -> bool:
        if event.kind == "FUNCTION_ENTERED" and event.function in self._function_breakpoints:
            return True
        if event.kind not in {"INSTRUCTION_STARTED", "INSTRUCTION_EXECUTED", "INSTRUCTION_FAILED"}:
            return False
        source = event.source_location
        if source is None or not isinstance(source.get("line"), int):
            return False
        file = source.get("file")
        return file is not None and source["line"] in self._source_breakpoints.get(_basename(str(file)), set())

    def _move_to(self, index: int) -> TraceEvent:
        self.cursor = min(max(index, 0), len(self.trace.events) - 1)
        self.state = SessionState.PAUSED
        return self.current_event

    def _require(self, *allowed: SessionState) -> None:
        if self.state not in allowed:
            raise DebugSessionError(f"operation is invalid while session is {self.state.value}")


def _basename(value: str) -> str:
    return PureWindowsPath(value).name or PurePath(value).name
