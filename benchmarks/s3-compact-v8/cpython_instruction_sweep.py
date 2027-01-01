"""Replay CPython solid-group codec calls under the production process budget.

The parent starts one bounded child per profile/group-size pair, matching one
archive-pack process. The child streams the pinned corpus in canonical path
order and applies the real V6 selector. A read-only counter getter is appended
to the diagnostic DSO so group and kernel costs can be measured. The 50-billion
logical-instruction budget is not raised, reset, or otherwise bypassed.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CORPUS = ROOT / "benchmarks" / "s3-compact-v4" / "corpus-data" / "files" / "projects" / "cpython-3.12.3"
MAX_INSTRUCTIONS = 50_000_000_000
MAX_GROUP_BYTES = 1 << 20
GETTER = r"""
.section .text
.globl s3c_v8_probe_budget_remaining
.type s3c_v8_probe_budget_remaining, @function
s3c_v8_probe_budget_remaining:
    mov rax, qword ptr [rip + __s3_instruction_remaining]
    ret
.size s3c_v8_probe_budget_remaining, .-s3c_v8_probe_budget_remaining
"""


def source_files() -> list[Path]:
    if not CORPUS.is_dir():
        raise FileNotFoundError(
            "pinned CPython corpus missing; run benchmarks/s3-compact-v4/fetch_corpus.py"
        )
    return sorted(
        (path for path in CORPUS.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(CORPUS).as_posix(),
    )


def iter_groups(files: list[Path], group_bytes: int) -> Iterator[tuple[int, bytes]]:
    group = bytearray()
    group_id = 0
    for path in files:
        with path.open("rb") as stream:
            while True:
                chunk = stream.read(group_bytes - len(group))
                if not chunk:
                    break
                group.extend(chunk)
                if len(group) == group_bytes:
                    yield group_id, bytes(group)
                    group_id += 1
                    group.clear()
    if group:
        yield group_id, bytes(group)


def install_getter(native_engine_module: Any) -> None:
    original = native_engine_module.generate_ffi_assembly

    def generate_with_getter(program, **kwargs):
        assembly = original(program, **kwargs)
        if "__s3_instruction_remaining:" not in assembly:
            raise RuntimeError("generated assembly has no remaining-budget state")
        return assembly + GETTER

    native_engine_module.generate_ffi_assembly = generate_with_getter


def child(args: argparse.Namespace) -> int:
    os.environ["S3_COMPACT_NATIVE_CACHE_DIR"] = args.cache_dir
    os.environ["S3_COMPACT_NATIVE_CACHE"] = "1"
    import s3_compact.native_engine as native_engine
    from s3_compact.native_engine import NativeS3Engine, NativeS3Codec

    if native_engine.NATIVE_INSTRUCTION_BUDGET != MAX_INSTRUCTIONS:
        raise RuntimeError("native instruction budget differs from V7 baseline")
    install_getter(native_engine)
    files = source_files()
    total_bytes = sum(path.stat().st_size for path in files)
    input_digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(CORPUS).as_posix().encode("utf-8")
        data = path.read_bytes()
        input_digest.update(len(relative).to_bytes(4, "little"))
        input_digest.update(relative)
        input_digest.update(len(data).to_bytes(8, "little"))
        input_digest.update(hashlib.sha256(data).digest())

    engine = NativeS3Engine(max_block_bytes=MAX_GROUP_BYTES)
    getter = engine._native.library.s3c_v8_probe_budget_remaining
    getter.argtypes = []
    getter.restype = ctypes.c_int64

    class ObservedEngine(NativeS3Engine):
        group_id = -1

        def encode_rle(self, raw: bytes):
            before = int(getter())
            emit({"event": "kernel_start", "group": self.group_id, "codec": "rle", "bytes": len(raw), "budget_before": before})
            result = super().encode_rle(raw)
            after = int(getter())
            emit({"event": "kernel_done", "group": self.group_id, "codec": "rle", "bytes": len(raw), "budget_before": before, "budget_after": after, "logical_instructions": before - after})
            return result

        def encode_lz_extended(self, raw: bytes, *, window_size: int = native_engine.DEFAULT_WINDOW_SIZE, chain_limit: int = native_engine.DEFAULT_CHAIN_LIMIT):
            before = int(getter())
            emit({"event": "kernel_start", "group": self.group_id, "codec": "lz", "bytes": len(raw), "window_size": window_size, "chain_limit": chain_limit, "budget_before": before})
            result = super().encode_lz_extended(raw, window_size=window_size, chain_limit=chain_limit)
            after = int(getter())
            emit({"event": "kernel_done", "group": self.group_id, "codec": "lz", "bytes": len(raw), "window_size": window_size, "chain_limit": chain_limit, "budget_before": before, "budget_after": after, "logical_instructions": before - after})
            return result

    observed_engine = ObservedEngine(max_block_bytes=MAX_GROUP_BYTES)
    codec = NativeS3Codec(max_block_bytes=MAX_GROUP_BYTES, profile=args.profile, engine=observed_engine)
    group_count = 0
    total_instructions = 0
    for group_id, raw in iter_groups(files, args.group_bytes):
        observed_engine.group_id = group_id
        emit({"event": "group_start", "group": group_id, "bytes": len(raw), "budget_before": int(getter())})
        started = time.perf_counter()
        choice = codec.encode_block_with_reason(raw)
        elapsed = time.perf_counter() - started
        group_count += 1
        remaining = int(getter())
        consumed = MAX_INSTRUCTIONS - remaining - total_instructions
        total_instructions += consumed
        emit({
            "event": "group_done",
            "group": group_id,
            "bytes": len(raw),
            "codec_id": choice.codec_id,
            "reason": choice.reason,
            "payload_bytes": len(choice.payload),
            "budget_after": remaining,
            "logical_instructions_cumulative": MAX_INSTRUCTIONS - remaining,
            "elapsed_seconds": elapsed,
        })
    print(json.dumps({
        "event": "sweep_complete",
        "profile": args.profile,
        "group_bytes": args.group_bytes,
        "file_count": len(files),
        "raw_bytes": total_bytes,
        "manifest_sha256": input_digest.hexdigest(),
        "groups": group_count,
        "remaining_budget": int(getter()),
        "instructions_consumed": MAX_INSTRUCTIONS - int(getter()),
    }, sort_keys=True), flush=True)
    return 0


def emit(record: dict[str, Any]) -> None:
    print(json.dumps(record, sort_keys=True), flush=True)


def run_parent(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    configurations = [
        ("balanced", MAX_GROUP_BYTES),
        ("fast", 65536),
        ("extreme", MAX_GROUP_BYTES),
    ]
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="s3c-v8-cpython-budget-cache-") as cache_dir:
        for profile, group_bytes in configurations:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child",
                "--cache-dir",
                cache_dir,
                "--profile",
                profile,
                "--group-bytes",
                str(group_bytes),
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
            events = []
            completion = None
            for line in stdout.splitlines():
                try:
                    record = json.loads(line)
                except (TypeError, json.JSONDecodeError):
                    continue
                if isinstance(record, dict) and "event" in record:
                    if record["event"] == "sweep_complete":
                        completion = record
                    else:
                        events.append(record)
            failed_groups = [event for event in events if event["event"] == "group_start"]
            completed_groups = [event for event in events if event["event"] == "group_done"]
            pending_kernels = [event for event in events if event["event"] == "kernel_start"]
            kernel_done = [event for event in events if event["event"] == "kernel_done"]
            results.append({
                "profile": profile,
                "group_bytes": group_bytes,
                "status": classification,
                "returncode": returncode,
                "completed_groups": len(completed_groups),
                "next_group": len(completed_groups) if classification != "PASS" else None,
                "failing_kernel_call": pending_kernels[-1] if classification != "PASS" and pending_kernels else None,
                "last_group_start": failed_groups[-1] if classification != "PASS" and failed_groups else None,
                "kernel_calls_completed": len(kernel_done),
                "completion": completion,
                "group_events": events,
                "stderr": stderr[-4000:],
                "elapsed_seconds": time.perf_counter() - case_started,
            })
    report = {
        "campaign": "S3_COMPACT_V8",
        "experiment": "cpython_native_group_instruction_sweep",
        "status": "COMPLETE",
        "budget": MAX_INSTRUCTIONS,
        "accounting": "logical S3 Assembly instruction count; per loaded artifact execution lifetime",
        "grouping": "canonical relative POSIX path order; byte stream concatenated and sliced at group capacity as solid_archive.py does",
        "failure_isolation": "one child process per complete archive-pack simulation; failures do not touch input or create an archive",
        "host": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(), "python": sys.version},
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="benchmarks/s3-compact-v8/results_cpython_instruction_sweep.json")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cache-dir", default="", help=argparse.SUPPRESS)
    parser.add_argument("--profile", choices=("fast", "balanced", "extreme"), default="balanced", help=argparse.SUPPRESS)
    parser.add_argument("--group-bytes", type=int, default=MAX_GROUP_BYTES, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.child:
        if not 1 <= args.group_bytes <= MAX_GROUP_BYTES:
            raise ValueError("group bytes outside native maximum")
        return child(args)
    report = run_parent(args)
    print(json.dumps({"status": report["status"], "profiles": len(report["results"]), "elapsed_seconds": report["elapsed_seconds"], "output": str(Path(args.output).resolve())}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
