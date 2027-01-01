"""Versioned deterministic trace serialization and strict validation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


TRACE_FORMAT = "s3.execution-trace"
TRACE_SCHEMA_VERSION = 1
TRACE_MODE = "hosted_ir_emulator"
EVENT_KINDS = frozenset(
    {
        "PROGRAM_STARTED",
        "FUNCTION_ENTERED",
        "BLOCK_ENTERED",
        "INSTRUCTION_STARTED",
        "INSTRUCTION_EXECUTED",
        "INSTRUCTION_FAILED",
        "FUNCTION_RETURNED",
        "PROGRAM_COMPLETED",
        "RUNTIME_ERROR",
        "INSTRUCTION_LIMIT_REACHED",
        "CALL_DEPTH_LIMIT_REACHED",
        "TRACE_TRUNCATED",
    }
)
MAX_TRACE_READ_BYTES = 16 * 1024 * 1024


class TraceValidationError(ValueError):
    """A trace violates its bounded schema or identity contract."""


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _reject_duplicate_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise TraceValidationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _is_int(value: object, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


@dataclass(frozen=True, slots=True)
class TraceEvent:
    event_id: str
    sequence: int
    kind: str
    function: str | None
    basic_block: str | None
    instruction_index: int | None
    opcode: str | None
    source_location: dict[str, object] | None
    call_depth: int | None
    execution_mode: str
    detail: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "sequence": self.sequence,
            "kind": self.kind,
            "function": self.function,
            "basic_block": self.basic_block,
            "instruction_index": self.instruction_index,
            "opcode": self.opcode,
            "source_location": self.source_location,
            "call_depth": self.call_depth,
            "execution_mode": self.execution_mode,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class TraceDocument:
    compiler_sha: str
    program_source_sha256: str
    execution_mode: str
    input_identity: str | None
    execution_limits: dict[str, int]
    truncated: bool
    termination: str
    events: tuple[TraceEvent, ...]
    trace_id: str

    def _payload(self, *, include_id: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "format": TRACE_FORMAT,
            "schema_version": TRACE_SCHEMA_VERSION,
            "compiler_sha": self.compiler_sha,
            "program_source_sha256": self.program_source_sha256,
            "execution_mode": self.execution_mode,
            "input_identity": self.input_identity,
            "execution_limits": dict(self.execution_limits),
            "truncated": self.truncated,
            "termination": self.termination,
            "events": [event.to_dict() for event in self.events],
        }
        if include_id:
            payload["trace_id"] = self.trace_id
        return payload

    @property
    def json(self) -> str:
        self.validate()
        return json.dumps(self._payload(), ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False) + "\n"

    @property
    def payload(self) -> dict[str, object]:
        self.validate()
        return self._payload()

    @property
    def compact_json(self) -> bytes:
        self.validate()
        return _canonical_json(self._payload())

    def validate(self) -> None:
        if not _hex_digest(self.compiler_sha, 40) or not _hex_digest(self.program_source_sha256, 64):
            raise TraceValidationError("compiler SHA-1 and source SHA-256 identities are malformed")
        if self.execution_mode != TRACE_MODE:
            raise TraceValidationError("unknown execution mode")
        if self.input_identity is not None and not _hex_digest(self.input_identity, 64):
            raise TraceValidationError("input identity must be a lowercase SHA-256 digest")
        if not isinstance(self.truncated, bool) or self.termination not in {
            "completed", "runtime_error", "instruction_limit", "call_depth_limit", "event_limit", "byte_limit"
        }:
            raise TraceValidationError("invalid trace termination state")
        if not isinstance(self.execution_limits, dict) or not self.execution_limits:
            raise TraceValidationError("execution limits are missing")
        if set(self.execution_limits) != {
            "max_source_bytes", "max_events", "max_serialized_bytes", "max_call_depth", "max_instructions"
        }:
            raise TraceValidationError("execution limit fields do not match schema v1")
        if any(not isinstance(key, str) or not _is_int(value, 1) for key, value in self.execution_limits.items()):
            raise TraceValidationError("execution limits must be positive integers")
        if not self.events:
            raise TraceValidationError("trace contains no events")
        if self.events[0].kind != "PROGRAM_STARTED":
            raise TraceValidationError("trace must begin with PROGRAM_STARTED")
        for sequence, event in enumerate(self.events, 1):
            if not _is_int(event.sequence, 1) or event.sequence != sequence or event.event_id != f"E{sequence:08d}":
                raise TraceValidationError("event sequence or ID is not canonical")
            if event.kind not in EVENT_KINDS or event.execution_mode != TRACE_MODE:
                raise TraceValidationError("event kind or execution mode is invalid")
            if event.call_depth is not None and not _is_int(event.call_depth):
                raise TraceValidationError("call depth must be a non-negative integer or null")
            if event.instruction_index is not None and not _is_int(event.instruction_index):
                raise TraceValidationError("instruction index must be a non-negative integer or null")
            for label, value, limit in (
                ("function", event.function, 256),
                ("basic_block", event.basic_block, 256),
                ("opcode", event.opcode, 128),
                ("detail", event.detail, 1024),
            ):
                if value is not None and (not isinstance(value, str) or len(value) > limit):
                    raise TraceValidationError(f"{label} exceeds schema bounds")
            if event.source_location is not None:
                source = event.source_location
                if not isinstance(source, dict):
                    raise TraceValidationError("source location must be an object or null")
                if set(source) - {"file", "offset", "line", "column"}:
                    raise TraceValidationError("source location contains unsupported fields")
                if "file" in source and (not isinstance(source["file"], str) or len(source["file"]) > 256):
                    raise TraceValidationError("source file is invalid")
                if "offset" in source and not _is_int(source["offset"]):
                    raise TraceValidationError("source offset is invalid")
                if "line" in source and not _is_int(source["line"], 1):
                    raise TraceValidationError("source line is invalid")
                if "column" in source and not _is_int(source["column"], 1):
                    raise TraceValidationError("source column is invalid")
        last_kind = self.events[-1].kind
        terminal_kinds = {
            "completed": "PROGRAM_COMPLETED",
            "runtime_error": "RUNTIME_ERROR",
            "instruction_limit": "INSTRUCTION_LIMIT_REACHED",
            "call_depth_limit": "CALL_DEPTH_LIMIT_REACHED",
            "event_limit": "TRACE_TRUNCATED",
            "byte_limit": "TRACE_TRUNCATED",
        }
        if last_kind != terminal_kinds[self.termination]:
            raise TraceValidationError("trace termination state does not match its final event")
        if self.truncated != (self.termination not in {"completed", "runtime_error"}):
            raise TraceValidationError("trace truncation flag does not match termination state")
        expected = hashlib.sha256(_canonical_json(self._payload(include_id=False))).hexdigest()
        if self.trace_id != expected:
            raise TraceValidationError("trace identity digest mismatch")

    @classmethod
    def from_payload(cls, raw: object) -> "TraceDocument":
        if not isinstance(raw, dict):
            raise TraceValidationError("trace document must be an object")
        expected_keys = {
            "format", "schema_version", "compiler_sha", "program_source_sha256", "execution_mode",
            "input_identity", "execution_limits", "truncated", "termination", "events", "trace_id",
        }
        if set(raw) != expected_keys:
            raise TraceValidationError("trace top-level fields do not match schema v1")
        if raw["format"] != TRACE_FORMAT or raw["schema_version"] != TRACE_SCHEMA_VERSION:
            raise TraceValidationError("unsupported trace format or schema version")
        if not isinstance(raw["events"], list) or not isinstance(raw["execution_limits"], dict):
            raise TraceValidationError("trace events or limits have the wrong type")
        events: list[TraceEvent] = []
        event_keys = {
            "event_id", "sequence", "kind", "function", "basic_block", "instruction_index", "opcode",
            "source_location", "call_depth", "execution_mode", "detail",
        }
        for item in raw["events"]:
            if not isinstance(item, dict) or set(item) != event_keys:
                raise TraceValidationError("event fields do not match schema v1")
            events.append(TraceEvent(**item))
        document = cls(
            compiler_sha=raw["compiler_sha"],
            program_source_sha256=raw["program_source_sha256"],
            execution_mode=raw["execution_mode"],
            input_identity=raw["input_identity"],
            execution_limits=raw["execution_limits"],
            truncated=raw["truncated"],
            termination=raw["termination"],
            events=tuple(events),
            trace_id=raw["trace_id"],
        )
        document.validate()
        return document

    @classmethod
    def read(cls, path: str | Path, *, max_bytes: int = MAX_TRACE_READ_BYTES) -> "TraceDocument":
        source = Path(path)
        if source.stat().st_size > max_bytes:
            raise TraceValidationError("trace file exceeds the reader size limit")
        raw_bytes = source.read_bytes()
        if len(raw_bytes) > max_bytes:
            raise TraceValidationError("trace file grew beyond the reader size limit")
        try:
            raw = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
        except (UnicodeError, json.JSONDecodeError) as error:
            raise TraceValidationError("trace is not valid UTF-8 JSON") from error
        return cls.from_payload(raw)


def make_document(
    *, compiler_sha: str, program_source_sha256: str, input_identity: str | None,
    execution_limits: dict[str, int], truncated: bool, termination: str,
    events: tuple[TraceEvent, ...],
) -> TraceDocument:
    provisional = TraceDocument(
        compiler_sha=compiler_sha,
        program_source_sha256=program_source_sha256,
        execution_mode=TRACE_MODE,
        input_identity=input_identity,
        execution_limits=execution_limits,
        truncated=truncated,
        termination=termination,
        events=events,
        trace_id="0" * 64,
    )
    trace_id = hashlib.sha256(_canonical_json(provisional._payload(include_id=False))).hexdigest()
    result = TraceDocument(**{**provisional.__dict__, "trace_id": trace_id}) if hasattr(provisional, "__dict__") else TraceDocument(
        compiler_sha=provisional.compiler_sha, program_source_sha256=provisional.program_source_sha256,
        execution_mode=provisional.execution_mode, input_identity=provisional.input_identity,
        execution_limits=provisional.execution_limits, truncated=provisional.truncated,
        termination=provisional.termination, events=provisional.events, trace_id=trace_id,
    )
    result.validate()
    return result


def _hex_digest(value: str, length: int) -> bool:
    return isinstance(value, str) and len(value) == length and all(character in "0123456789abcdef" for character in value)
