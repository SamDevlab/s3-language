"""Compile-only browser analysis and allowlisted curated example execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..compiler import current_compiler_sha, load_compiler_module, require_compiler_checkout
from ..trace import TraceLimits, trace_source


MAX_SOURCE_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
CURATED_EXAMPLES = ("first.s3", "nested_calls.s3", "recursive_sum.s3")


class PlaygroundError(ValueError):
    pass


class PlaygroundApplication:
    """No API method accepts or executes browser-provided source."""

    def __init__(self) -> None:
        self.compiler_root = require_compiler_checkout()
        self.pipeline = load_compiler_module("bootstrap.s3.pipeline")
        self.diagnostics_module = load_compiler_module("bootstrap.s3.diagnostics")

    def examples(self) -> list[dict[str, object]]:
        entries = []
        root = (self.compiler_root / "examples").resolve()
        for name in CURATED_EXAMPLES:
            path = (root / name).resolve()
            if not path.is_relative_to(root) or path.is_symlink() or not path.is_file():
                raise PlaygroundError(f"curated example is missing or unsafe: {name}")
            source_bytes = path.read_bytes()
            if len(source_bytes) > MAX_SOURCE_BYTES:
                raise PlaygroundError(f"curated example exceeds source limit: {name}")
            source = source_bytes.decode("utf-8")
            entries.append({
                "id": name,
                "source": source,
                "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
                "compiler_sha": current_compiler_sha(),
            })
        return entries

    def analyze(self, source: object) -> dict[str, object]:
        source_text = _source_text(source)
        try:
            compilation = self.pipeline.compile_source(source_text, "O0")
        except Exception as error:
            diagnostic = self.diagnostics_module.diagnostic_from_exception(error, file="playground.s3")
            response: dict[str, object] = {
                "ok": False,
                "compiler_sha": current_compiler_sha(),
                "diagnostics": [diagnostic.to_dict()],
                "ir": None,
                "assembly": None,
                "artifacts_unavailable": "compilation failed",
            }
            return _bounded_response(response)
        if compilation.ir is None or compilation.assembly is None:
            return _bounded_response({
                "ok": True,
                "compiler_sha": current_compiler_sha(),
                "diagnostics": [],
                "ir": None,
                "assembly": None,
                "artifacts_unavailable": "this source form does not produce ordinary IR/assembly in the current compiler",
            })
        ir = compilation.ir.to_dict()
        assembly = compilation.assembly.render()
        return _bounded_response({
            "ok": True,
            "compiler_sha": current_compiler_sha(),
            "source_sha256": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
            "diagnostics": [],
            "ir": ir,
            "assembly": assembly,
            "artifacts_unavailable": None,
        })

    def run_curated(self, example_id: object) -> dict[str, object]:
        source, source_hash = self._curated_source(example_id)
        try:
            result = self.pipeline.run_source(source, "main", "O0", max_frames=64, max_instructions=2_000)
        except Exception as error:
            return _bounded_response({
                "ok": False,
                "mode": "CURATED_EXECUTION",
                "example": example_id,
                "source_sha256": source_hash,
                "compiler_sha": current_compiler_sha(),
                "error_type": type(error).__name__,
                "error": str(error)[:512],
            })
        return _bounded_response({
            "ok": True,
            "mode": "CURATED_EXECUTION",
            "example": example_id,
            "source_sha256": source_hash,
            "compiler_sha": current_compiler_sha(),
            "execution_mode": "hosted_reference_run_source",
            "result": _scalar_result(result),
        })

    def trace_curated(self, example_id: object) -> dict[str, object]:
        source, source_hash = self._curated_source(example_id)
        trace = trace_source(
            source,
            source_name=str(example_id),
            limits=TraceLimits(max_source_bytes=MAX_SOURCE_BYTES, max_events=5_000, max_serialized_bytes=512 * 1024,
                               max_call_depth=32, max_instructions=2_000),
        )
        if trace.program_source_sha256 != source_hash:
            raise PlaygroundError("curated source identity changed during trace creation")
        return _bounded_response({"ok": True, "trace": trace.payload})

    def _curated_source(self, example_id: object) -> tuple[str, str]:
        if not isinstance(example_id, str) or example_id not in CURATED_EXAMPLES:
            raise PlaygroundError("only an allowlisted curated example ID can be executed or traced")
        item = next(value for value in self.examples() if value["id"] == example_id)
        return str(item["source"]), str(item["source_sha256"])


def _source_text(source: object) -> str:
    if not isinstance(source, str):
        raise PlaygroundError("source must be a UTF-8 string")
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise PlaygroundError(f"source exceeds {MAX_SOURCE_BYTES} bytes")
    return source


def _scalar_result(result: object) -> dict[str, object]:
    if isinstance(result, (str, int, float, bool)) or result is None:
        return {"type": type(result).__name__, "value": result}
    if hasattr(result, "value") and isinstance(result.value, (str, int, float, bool)):
        return {"type": type(result).__name__, "value": result.value}
    return {"type": type(result).__name__, "value": "<non-scalar result omitted>"}


def _bounded_response(value: dict[str, object]) -> dict[str, object]:
    encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_RESPONSE_BYTES:
        raise PlaygroundError("compiler response exceeds the Playground output limit")
    return value
