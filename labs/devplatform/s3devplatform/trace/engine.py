"""Real execution trace adapter for the current reference IR emulator."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import PurePath, PureWindowsPath
from typing import Any, Mapping

from ..compiler import current_compiler_sha, load_compiler_module
from .schema import TraceDocument, TraceEvent, TRACE_MODE, make_document


class TraceError(RuntimeError):
    """Compilation or trace execution is unsupported or failed."""


class _TraceStop(Exception):
    pass


@dataclass(frozen=True, slots=True)
class TraceLimits:
    max_source_bytes: int = 256 * 1024
    max_events: int = 100_000
    max_serialized_bytes: int = 8 * 1024 * 1024
    max_call_depth: int = 128
    max_instructions: int = 50_000

    def __post_init__(self) -> None:
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (
            self.max_source_bytes, self.max_events, self.max_serialized_bytes, self.max_call_depth, self.max_instructions
        )):
            raise ValueError("trace limits must be positive integers")
        if self.max_events < 4 or self.max_serialized_bytes < 2048:
            raise ValueError("trace limits must leave room for identity and terminal events")

    @property
    def payload(self) -> dict[str, int]:
        return {
            "max_source_bytes": self.max_source_bytes,
            "max_events": self.max_events,
            "max_serialized_bytes": self.max_serialized_bytes,
            "max_call_depth": self.max_call_depth,
            "max_instructions": self.max_instructions,
        }


@dataclass(slots=True)
class _FrameObservation:
    function: Any
    last_block: str | None = None
    pending: tuple[str, str | None, int, str, dict[str, object] | None, int] | None = None


class _Observer:
    def __init__(self, source_name: str | None, limits: TraceLimits, *, include_source_locations: bool = True) -> None:
        self.source_name = source_name
        self.include_source_locations = include_source_locations
        self.limits = limits
        self.events: list[TraceEvent] = []
        self.frames: list[_FrameObservation] = []
        self.instructions_started = 0
        self.truncated = False
        self.termination = "completed"
        self._append("PROGRAM_STARTED")

    def _append(
        self, kind: str, *, function: str | None = None, block: str | None = None,
        index: int | None = None, opcode: str | None = None,
        location: dict[str, object] | None = None, depth: int | None = None,
        detail: str | None = None, terminal: bool = False,
    ) -> None:
        if not terminal and len(self.events) >= self.limits.max_events - 1:
            self.truncated = True
            self.termination = "event_limit"
            raise _TraceStop("trace event limit reached")
        sequence = len(self.events) + 1
        self.events.append(TraceEvent(
            event_id=f"E{sequence:08d}", sequence=sequence, kind=kind,
            function=function, basic_block=block, instruction_index=index, opcode=opcode,
            source_location=location, call_depth=depth, execution_mode=TRACE_MODE, detail=detail,
        ))

    def function_call(self, caller: object, function: Any) -> None:
        if len(self.frames) >= self.limits.max_call_depth:
            self.truncated = True
            self.termination = "call_depth_limit"
            self._append(
                "CALL_DEPTH_LIMIT_REACHED", function=function.name,
                depth=len(self.frames), detail=f"maximum call depth {self.limits.max_call_depth} reached", terminal=True,
            )
            raise _TraceStop("trace call-depth limit reached")
        self.frames.append(_FrameObservation(function))
        location = self._location(getattr(function, "location", None))
        self._append("FUNCTION_ENTERED", function=function.name, location=location, depth=len(self.frames) - 1)

    def instruction(self, function: Any, block: str, index: int) -> None:
        if not self.frames or self.frames[-1].function is not function:
            raise TraceError("compiler observer frame order changed")
        frame = self.frames[-1]
        self._complete_pending(frame)
        if self.instructions_started >= self.limits.max_instructions:
            self.truncated = True
            self.termination = "instruction_limit"
            location, opcode = self._instruction_identity(function, block, index)
            self._append(
                "INSTRUCTION_LIMIT_REACHED", function=function.name, block=block,
                index=index, opcode=opcode, location=location, depth=len(self.frames) - 1,
                detail=f"maximum instruction count {self.limits.max_instructions} reached", terminal=True,
            )
            raise _TraceStop("trace instruction limit reached")
        if frame.last_block != block:
            frame.last_block = block
            self._append("BLOCK_ENTERED", function=function.name, block=block, depth=len(self.frames) - 1)
        location, opcode = self._instruction_identity(function, block, index)
        self.instructions_started += 1
        frame.pending = (function.name, block, index, opcode, location, len(self.frames) - 1)
        self._append(
            "INSTRUCTION_STARTED", function=function.name, block=block, index=index,
            opcode=opcode, location=location, depth=len(self.frames) - 1,
        )

    def function_return(self, caller: object, function: Any, result: object) -> None:
        if not self.frames or self.frames[-1].function is not function:
            raise TraceError("compiler observer return order changed")
        frame = self.frames[-1]
        self._complete_pending(frame)
        self._append("FUNCTION_RETURNED", function=function.name, depth=len(self.frames) - 1)
        self.frames.pop()

    def runtime_error(self, error: Exception) -> None:
        frame = self.frames[-1] if self.frames else None
        location = None
        function = None
        block = None
        index = None
        opcode = None
        depth = None
        if frame is not None:
            function, block, index, opcode, location, depth = frame.pending or (
                frame.function.name, None, None, None, None, len(self.frames) - 1
            )
            if frame.pending is not None:
                frame.pending = None
                self._append(
                    "INSTRUCTION_FAILED", function=function, block=block, index=index,
                    opcode=opcode, location=location, depth=depth,
                )
        detail = f"{type(error).__name__}: {str(error)}"[:1024]
        self.termination = "runtime_error"
        self._append(
            "RUNTIME_ERROR", function=function, block=block, index=index,
            opcode=opcode, location=location, depth=depth, detail=detail, terminal=True,
        )

    def complete(self) -> None:
        self._append("PROGRAM_COMPLETED", terminal=True)

    def _complete_pending(self, frame: _FrameObservation) -> None:
        if frame.pending is None:
            return
        function, block, index, opcode, location, depth = frame.pending
        frame.pending = None
        self._append(
            "INSTRUCTION_EXECUTED", function=function, block=block, index=index,
            opcode=opcode, location=location, depth=depth,
        )

    def _instruction_identity(self, function: Any, block_name: str, index: int) -> tuple[dict[str, object] | None, str]:
        block = next((item for item in function.blocks if item.name == block_name), None)
        if block is None or isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(block.instructions):
            raise TraceError("compiler observer reported an invalid instruction position")
        instruction = block.instructions[index]
        location = self._location(getattr(instruction, "location", None))
        opcode = getattr(instruction.opcode, "value", str(instruction.opcode))
        return location, str(opcode)[:128]

    def _location(self, raw_location: Any) -> dict[str, object] | None:
        if raw_location is None or not self.include_source_locations:
            return None
        location: dict[str, object] = {
            "offset": int(raw_location.offset),
            "line": int(raw_location.line),
            "column": int(raw_location.column),
        }
        if self.source_name is not None:
            location["file"] = self.source_name
        return location


def trace_source(
    source: str,
    *,
    source_name: str | None = None,
    entry: str = "main",
    optimization: str = "O0",
    limits: TraceLimits | None = None,
    input_identity: str | None = None,
) -> TraceDocument:
    active_limits = limits or TraceLimits()
    encoded_source = source.encode("utf-8")
    if len(encoded_source) > active_limits.max_source_bytes:
        raise TraceError(f"source exceeds {active_limits.max_source_bytes} byte limit")
    identity = None if input_identity is None else hashlib.sha256(input_identity.encode("utf-8")).hexdigest()
    display_name = _display_name(source_name)
    pipeline = load_compiler_module("bootstrap.s3.pipeline")
    compilation = pipeline.compile_source(source, optimization)
    return _trace_compilation(
        compilation,
        entry=entry,
        source_sha256=hashlib.sha256(encoded_source).hexdigest(),
        input_identity=identity,
        limits=active_limits,
        source_name=display_name,
        include_source_locations=True,
    )


def trace_sources(
    sources: Mapping[str, str],
    *,
    entry_module: str = "main",
    entry: str = "main",
    optimization: str = "O0",
    limits: TraceLimits | None = None,
    input_identity: str | None = None,
) -> TraceDocument:
    """Compile and trace a deterministic bounded multi-module source collection.

    Source locations are omitted because the current compiler's IR locations do
    not retain the originating file for multi-module compilation.
    """

    active_limits = limits or TraceLimits()
    if not isinstance(sources, Mapping) or not sources:
        raise TraceError("multi-source trace requires a non-empty source mapping")
    module_graph = load_compiler_module("bootstrap.s3.module_graph")
    normalized: dict[str, str] = {}
    source_hashes: dict[str, str] = {}
    total_source_bytes = 0
    for logical_path, source in sources.items():
        if not isinstance(logical_path, str) or not isinstance(source, str):
            raise TraceError("multi-source trace paths and sources must be strings")
        try:
            path = module_graph.normalize_logical_path(logical_path)
        except Exception as error:
            raise TraceError(f"invalid multi-source logical path: {str(error)[:256]}") from error
        if path in normalized:
            raise TraceError(f"duplicate normalized source path: {path}")
        encoded = source.encode("utf-8")
        total_source_bytes += len(encoded)
        if total_source_bytes > active_limits.max_source_bytes:
            raise TraceError(f"source collection exceeds {active_limits.max_source_bytes} byte limit")
        normalized[path] = source
        source_hashes[path] = hashlib.sha256(encoded).hexdigest()
    identity_json = json.dumps(source_hashes, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    source_sha256 = hashlib.sha256(identity_json.encode("utf-8")).hexdigest()
    pipeline = load_compiler_module("bootstrap.s3.pipeline")
    compilation = pipeline.compile_sources(normalized, optimization, entry_module=entry_module)
    identity = None if input_identity is None else hashlib.sha256(input_identity.encode("utf-8")).hexdigest()
    return _trace_compilation(
        compilation,
        entry=entry,
        source_sha256=source_sha256,
        input_identity=identity,
        limits=active_limits,
        source_name=None,
        include_source_locations=False,
    )


def _trace_compilation(
    compilation: Any,
    *,
    entry: str,
    source_sha256: str,
    input_identity: str | None,
    limits: TraceLimits,
    source_name: str | None,
    include_source_locations: bool,
) -> TraceDocument:
    compiler_sha = current_compiler_sha()
    ir_emulator = load_compiler_module("bootstrap.s3.ir_emulator")
    host_services = load_compiler_module("bootstrap.s3.host_services")
    if compilation.ir is None:
        raise TraceError("this asynchronous compilation has no ordinary IR trace path")
    functions = {function.name: function for function in compilation.ir.functions}
    if entry not in functions:
        raise TraceError(f"trace entry function '{entry}' does not exist")
    observer = _Observer(source_name, limits, include_source_locations=include_source_locations)
    try:
        ir_emulator.verify_ir(compilation.ir)
        static_strings = {item.id: item.value for item in compilation.ir.static_strings}
        ir_emulator._execute_function(
            functions, functions[entry], (), (), static_strings,
            host_services.HostExecutionContext(), observer,
        )
        observer.complete()
    except _TraceStop:
        pass
    except Exception as error:
        observer.runtime_error(error)

    return _bounded_document(
        compiler_sha=compiler_sha,
        source_sha256=source_sha256,
        input_identity=input_identity,
        limits=limits,
        observer=observer,
    )


def _bounded_document(
    *, compiler_sha: str, source_sha256: str, input_identity: str | None,
    limits: TraceLimits, observer: _Observer,
) -> TraceDocument:
    events = list(observer.events)
    truncated = observer.truncated
    termination = observer.termination
    while True:
        needs_marker = termination in {"event_limit", "byte_limit"}
        if truncated and needs_marker and (not events or events[-1].kind != "TRACE_TRUNCATED"):
            if len(events) >= limits.max_events:
                events.pop()
            sequence = len(events) + 1
            events.append(TraceEvent(
                event_id=f"E{sequence:08d}", sequence=sequence, kind="TRACE_TRUNCATED",
                function=None, basic_block=None, instruction_index=None, opcode=None,
                source_location=None, call_depth=None, execution_mode=TRACE_MODE,
                detail=f"trace stopped at {termination}",
            ))
        document = make_document(
            compiler_sha=compiler_sha,
            program_source_sha256=source_sha256,
            input_identity=input_identity,
            execution_limits=limits.payload,
            truncated=truncated,
            termination=termination,
            events=tuple(events),
        )
        if len(document.compact_json) <= limits.max_serialized_bytes:
            return document
        if events and events[-1].kind == "TRACE_TRUNCATED":
            events.pop()
        if len(events) <= 1:
            raise TraceError("serialized byte limit is too small for mandatory trace identity/events")
        events.pop()
        truncated = True
        termination = "byte_limit"


def _display_name(source_name: str | None) -> str | None:
    if source_name is None:
        return None
    if not isinstance(source_name, str) or not source_name or len(source_name) > 4096:
        raise ValueError("source name must be a non-empty string no longer than 4096 characters")
    name = PureWindowsPath(source_name).name or PurePath(source_name).name
    return name[:256]
