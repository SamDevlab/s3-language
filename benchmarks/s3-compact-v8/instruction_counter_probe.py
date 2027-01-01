"""Measure the native S3 FFI instruction budget without changing its limit.

Each case runs in a child process so a kernel limit failure cannot terminate
the orchestrator. A diagnostic getter is appended only to the generated shared
object used by this harness; it exposes the existing per-library remaining
counter and does not alter counter updates or the 50-billion instruction cap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MAX_BLOCK = 1 << 20
REAL_BUDGET = 50_000_000_000
PROBE_ASSEMBLY = r"""
.section .text
.globl s3c_v8_probe_budget_remaining
.type s3c_v8_probe_budget_remaining, @function
s3c_v8_probe_budget_remaining:
    mov rax, qword ptr [rip + __s3_instruction_remaining]
    ret
.size s3c_v8_probe_budget_remaining, .-s3c_v8_probe_budget_remaining
"""


def _source_bytes(size: int) -> bytes:
    source = (ROOT / "s3_compact" / "native_engine.py").read_bytes()
    return (source * ((size + len(source) - 1) // len(source)))[:size]


def _cpython_bytes(size: int) -> bytes:
    root = ROOT / "benchmarks" / "s3-compact-v4" / "corpus-data" / "files" / "projects" / "cpython-3.12.3"
    if not root.is_dir():
        raise FileNotFoundError(
            "the pinned CPython corpus is missing; run benchmarks/s3-compact-v4/fetch_corpus.py"
        )
    output = bytearray()
    for path in sorted((entry for entry in root.rglob("*") if entry.is_file()), key=lambda item: item.relative_to(root).as_posix()):
        with path.open("rb") as source:
            while len(output) < size:
                chunk = source.read(size - len(output))
                if not chunk:
                    break
                output.extend(chunk)
        if len(output) >= size:
            break
    if len(output) < size:
        raise ValueError(f"CPython corpus yielded only {len(output)} bytes; {size} requested")
    return bytes(output)


def _incompressible_bytes(size: int) -> bytes:
    chunks: list[bytes] = []
    counter = 0
    total = 0
    while total < size:
        block = hashlib.sha256(b"s3-compact-v8-incompressible" + counter.to_bytes(8, "little")).digest()
        chunks.append(block)
        total += len(block)
        counter += 1
    return b"".join(chunks)[:size]


def _adversarial_bytes(size: int) -> bytes:
    # Repeated three-byte prefixes create dense hash chains with short matches.
    pattern = b"".join(b"abc" + bytes((suffix,)) for suffix in range(256))
    return (pattern * ((size + len(pattern) - 1) // len(pattern)))[:size]


def make_input(pattern: str, size: int) -> bytes:
    if pattern == "repetitive":
        return b"Z" * size
    if pattern == "incompressible":
        return _incompressible_bytes(size)
    if pattern == "source":
        return _source_bytes(size)
    if pattern == "cpython":
        return _cpython_bytes(size)
    if pattern == "adversarial":
        return _adversarial_bytes(size)
    raise ValueError(f"unknown input pattern {pattern!r}")


def _install_counter_getter(native_engine_module: Any) -> None:
    original = native_engine_module.generate_ffi_assembly

    def generate_with_diagnostic_getter(program, **kwargs):
        assembly = original(program, **kwargs)
        if "__s3_instruction_remaining:" not in assembly:
            raise RuntimeError("generated assembly has no remaining-budget state")
        return assembly + PROBE_ASSEMBLY

    native_engine_module.generate_ffi_assembly = generate_with_diagnostic_getter


def child(args: argparse.Namespace) -> int:
    if args.size < 1 or args.size > MAX_BLOCK:
        raise ValueError(f"size must be in [1, {MAX_BLOCK}]")
    if args.calls < 1 or args.calls > 10_000:
        raise ValueError("calls must be in [1, 10000]")
    os.environ["S3_COMPACT_NATIVE_CACHE_DIR"] = args.cache_dir
    os.environ["S3_COMPACT_NATIVE_CACHE"] = "1"

    import ctypes

    import s3_compact.native_engine as native_engine

    # Preserve the real ceiling. The value is reported from the generated DSO.
    if native_engine.NATIVE_INSTRUCTION_BUDGET != REAL_BUDGET:
        raise RuntimeError("unexpected native instruction budget")
    _install_counter_getter(native_engine)
    engine = native_engine.NativeS3Engine(max_block_bytes=args.size)
    getter = engine._native.library.s3c_v8_probe_budget_remaining
    getter.argtypes = []
    getter.restype = ctypes.c_int64
    raw = make_input(args.pattern, args.size)
    records: list[dict[str, Any]] = []
    for index in range(args.calls):
        operation = args.operation
        if operation == "alternating":
            operation = "rle" if index % 2 == 0 else "lz"
        before = int(getter())
        cpu_before = resource.getrusage(resource.RUSAGE_SELF)
        started = time.perf_counter()
        if operation == "rle":
            codec_id, payload = engine.encode_rle(raw)
        elif operation == "lz":
            codec_id, payload = engine.encode_lz_extended(raw)
        else:
            raise ValueError(f"unknown operation {operation!r}")
        elapsed = time.perf_counter() - started
        cpu_after = resource.getrusage(resource.RUSAGE_SELF)
        after = int(getter())
        record = {
            "call": index + 1,
            "operation": operation,
            "pattern": args.pattern,
            "input_bytes": len(raw),
            "codec_id": codec_id,
            "payload_bytes": len(payload),
            "budget_before": before,
            "budget_after": after,
            "logical_instructions_consumed": before - after,
            "logical_instructions_per_byte": (before - after) / len(raw),
            "elapsed_seconds": elapsed,
            "process_user_cpu_seconds": cpu_after.ru_utime - cpu_before.ru_utime,
            "process_system_cpu_seconds": cpu_after.ru_stime - cpu_before.ru_stime,
        }
        records.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)
    return 0


def default_cases(quick: bool, stress: bool) -> list[dict[str, Any]]:
    sizes = [1024, 4096, 16384, 65536, 262144, MAX_BLOCK]
    cases: list[dict[str, Any]] = []
    for size in sizes:
        cases.append({"size": size, "calls": 1, "operation": "rle", "pattern": "repetitive"})
        cases.append({"size": size, "calls": 1, "operation": "rle", "pattern": "incompressible"})
        cases.append({"size": size, "calls": 1, "operation": "lz", "pattern": "repetitive"})
    cases.extend(
        [
            {"size": 16384, "calls": 1, "operation": "lz", "pattern": "source"},
            {"size": 65536, "calls": 1, "operation": "rle", "pattern": "source"},
            {"size": 16384, "calls": 1, "operation": "lz", "pattern": "adversarial"},
            {"size": 65536, "calls": 1, "operation": "lz", "pattern": "adversarial"},
            {"size": MAX_BLOCK, "calls": 1, "operation": "lz", "pattern": "adversarial"},
            {"size": 65536, "calls": 1, "operation": "lz", "pattern": "incompressible"},
            {"size": MAX_BLOCK, "calls": 1, "operation": "lz", "pattern": "incompressible"},
            {"size": MAX_BLOCK, "calls": 1, "operation": "lz", "pattern": "cpython"},
            {"size": 65536, "calls": 1, "operation": "rle", "pattern": "cpython"},
        ]
    )
    if stress:
        return [
            {"size": MAX_BLOCK, "calls": 1, "operation": "lz", "pattern": pattern}
            for pattern in ("repetitive", "source", "cpython", "incompressible", "adversarial")
        ] + [
            {"size": 65536, "calls": 1, "operation": "rle", "pattern": "cpython"},
            {"size": 65536, "calls": 1, "operation": "rle", "pattern": "incompressible"},
            {"size": 1024, "calls": 100, "operation": "alternating", "pattern": "source"},
        ]
    for calls in (1, 10, 100):
        cases.extend(
            [
                {"size": 4096, "calls": calls, "operation": "rle", "pattern": "incompressible"},
                {"size": 4096, "calls": calls, "operation": "lz", "pattern": "repetitive"},
                {"size": 1024, "calls": calls, "operation": "alternating", "pattern": "source"},
            ]
        )
    if quick:
        return [
            case
            for case in cases
            if case["size"] in {1024, 4096, 16384, 65536, MAX_BLOCK}
            and (case["calls"] <= 10 or case["operation"] == "alternating")
            and case["pattern"] != "adversarial"
            and not (case["operation"] == "lz" and case["pattern"] == "incompressible")
            and not (case["size"] == MAX_BLOCK and case["pattern"] == "cpython")
        ]
    return cases


def run_parent(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    output_dir = Path(args.output).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="s3c-v8-budget-cache-") as cache_dir:
        results: list[dict[str, Any]] = []
        for case in default_cases(args.quick, args.stress):
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child",
                "--cache-dir",
                cache_dir,
                "--size",
                str(case["size"]),
                "--calls",
                str(case["calls"]),
                "--operation",
                str(case["operation"]),
                "--pattern",
                str(case["pattern"]),
            ]
            case_started = time.perf_counter()
            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                    check=False,
                )
                stdout = completed.stdout
                stderr = completed.stderr
                returncode = completed.returncode
                classification = "PASS" if returncode == 0 else "NATIVE_CALL_FAILED"
            except subprocess.TimeoutExpired as error:
                stdout = error.stdout or ""
                stderr = error.stderr or ""
                returncode = None
                classification = "TIMEOUT"
            call_records: list[dict[str, Any]] = []
            for line in stdout.splitlines():
                try:
                    value = json.loads(line)
                except (TypeError, json.JSONDecodeError):
                    continue
                if isinstance(value, dict) and "logical_instructions_consumed" in value:
                    call_records.append(value)
            results.append(
                {
                    **case,
                    "status": classification,
                    "returncode": returncode,
                    "completed_calls": len(call_records),
                    "failed_call_position": None if classification == "PASS" else len(call_records) + 1,
                    "call_records": call_records,
                    "stderr": stderr[-4000:],
                    "case_elapsed_seconds": time.perf_counter() - case_started,
                }
            )
    report = {
        "campaign": "S3_COMPACT_V8",
        "experiment": "native_instruction_counter_semantics",
        "status": "COMPLETE",
        "instruction_budget": REAL_BUDGET,
        "counter_observation": "read-only getter appended to isolated diagnostic shared object",
        "instrumentation": "existing native logical-instruction decrement sites; no budget increase or bypass",
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": sys.version,
        },
        "cases": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="benchmarks/s3-compact-v8/results_instruction_counter_probe.json")
    parser.add_argument("--quick", action="store_true", help="run a reduced semantic probe")
    parser.add_argument("--stress", action="store_true", help="run bounded large/adversarial kernel probes")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cache-dir", default="", help=argparse.SUPPRESS)
    parser.add_argument("--size", type=int, default=4096, help=argparse.SUPPRESS)
    parser.add_argument("--calls", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--operation", choices=("rle", "lz", "alternating"), default="rle", help=argparse.SUPPRESS)
    parser.add_argument("--pattern", choices=("repetitive", "incompressible", "source", "cpython", "adversarial"), default="repetitive", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.child:
        return child(args)
    report = run_parent(args)
    print(json.dumps({"status": report["status"], "cases": len(report["cases"]), "elapsed_seconds": report["elapsed_seconds"], "output": str(Path(args.output).resolve())}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
