"""Benchmark CPython archive operations with the documented process budget.

Each complete pack, full verify, and full extraction runs in its own child
process. Each child retains one 50-billion logical-instruction budget across
all S3 codec calls made by that operation. This mirrors separate CLI invocations
and avoids charging independent format variants and phases to one benchmark
process. No kernel call or group gets a fresh budget inside an operation.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CORPUS = ROOT / "benchmarks" / "s3-compact-v4" / "corpus-data" / "files" / "projects" / "cpython-3.12.3"
MAX_INSTRUCTIONS = 50_000_000_000
MAX_GROUP_BYTES = 1 << 20
POLICY_MODEL = {
    # Measured CPython candidate-call counts from results_cpython_instruction_sweep.json.
    # CPU seconds per byte come from the uninstrumented pack rows in
    # results_cpython_pack_test_extract.json from the same Linux session.
    "balanced": {"rle_instructions_per_byte": 2_714_689_632 / 21_557_119, "lz_instructions_per_byte": 16_566_638_126 / 21_557_119, "cpu_seconds_per_byte": 24.906 / 21_557_119},
    "fast": {"rle_instructions_per_byte": 2_719_653_998 / 21_557_119, "lz_instructions_per_byte": 8_943_360_170 / 21_557_119, "cpu_seconds_per_byte": 17.734 / 21_557_119},
    "extreme": {"rle_instructions_per_byte": 2_714_689_632 / 21_557_119, "lz_instructions_per_byte": 35_417_989_073 / 21_557_119, "cpu_seconds_per_byte": 50.812 / 21_557_119},
}
GETTER = r"""
.section .text
.globl s3c_v8_probe_budget_remaining
.type s3c_v8_probe_budget_remaining, @function
s3c_v8_probe_budget_remaining:
    mov rax, qword ptr [rip + __s3_instruction_remaining]
    ret
.size s3c_v8_probe_budget_remaining, .-s3c_v8_probe_budget_remaining
"""


def install_read_only_budget_getter(native_engine_module: Any) -> None:
    """Expose the existing counter in this diagnostic artifact without changing it."""

    original = native_engine_module.generate_ffi_assembly

    def generate_with_getter(program, **kwargs):
        assembly = original(program, **kwargs)
        if "__s3_instruction_remaining:" not in assembly:
            raise RuntimeError("generated assembly has no remaining-budget state")
        return assembly + GETTER

    native_engine_module.generate_ffi_assembly = generate_with_getter


class BudgetAwareCodec:
    """Isolated V8 experiment; production selector and hard limits stay intact."""

    format_version = 3

    def __init__(
        self,
        codec: Any,
        budget_getter: Any,
        *,
        profile: str,
        total_raw_bytes: int,
        cpu_start: float,
        cpu_budget_seconds: float,
        memory_budget_bytes: int,
        safety_factor: float = 1.25,
    ) -> None:
        self.codec = codec
        self.engine = codec.engine
        self.max_block_bytes = codec.max_block_bytes
        self.profile = profile
        self.model = POLICY_MODEL[profile]
        self.budget_getter = budget_getter
        self.remaining_raw_bytes = total_raw_bytes
        self.cpu_start = cpu_start
        self.cpu_budget_seconds = cpu_budget_seconds
        self.memory_budget_bytes = memory_budget_bytes
        self.safety_factor = safety_factor
        self.decisions: list[dict[str, Any]] = []

    def encode_block(self, raw: bytes) -> tuple[int, bytes]:
        from s3_compact.codec import RAW_CODEC
        from s3_compact.native_engine import _predicts_incompressible

        if len(raw) > self.max_block_bytes:
            raise ValueError("policy input exceeds configured block memory")
        before = int(self.budget_getter())
        left_bytes = self.remaining_raw_bytes
        projected_rle = math.ceil(self.model["rle_instructions_per_byte"] * left_bytes * self.safety_factor)
        projected_lz = math.ceil(self.model["lz_instructions_per_byte"] * left_bytes * self.safety_factor)
        projected_cpu = self.model["cpu_seconds_per_byte"] * left_bytes * self.safety_factor
        instruction_reserve = int(0.05 * MAX_INSTRUCTIONS)
        cpu_elapsed = time.process_time() - self.cpu_start
        cpu_remaining = max(0.0, self.cpu_budget_seconds - cpu_elapsed)
        peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        decision_reason = "measured_cost_fits_remaining_instruction_cpu_and_memory_budgets"
        if _predicts_incompressible(raw):
            codec_id, payload, decision_reason = RAW_CODEC, raw, "existing_selector_entropy_sample_predicts_no_gain"
        elif peak_rss_bytes > self.memory_budget_bytes:
            codec_id, payload, decision_reason = RAW_CODEC, raw, "memory_budget_reserve"
        elif before < instruction_reserve + projected_rle + projected_lz:
            codec_id, payload, decision_reason = RAW_CODEC, raw, "projected_measured_instruction_cost_exceeds_remaining_budget"
        elif cpu_remaining < projected_cpu:
            codec_id, payload, decision_reason = RAW_CODEC, raw, "projected_measured_cpu_cost_exceeds_configured_budget"
        else:
            choice = self.codec.encode_block_with_reason(raw)
            codec_id, payload, decision_reason = choice.codec_id, choice.payload, choice.reason
        after = int(self.budget_getter())
        self.remaining_raw_bytes -= len(raw)
        self.decisions.append({
            "group": len(self.decisions),
            "raw_bytes": len(raw),
            "remaining_raw_bytes_before": left_bytes,
            "measured_rle_cost_estimate": projected_rle,
            "measured_lz_cost_estimate": projected_lz,
            "measured_cpu_cost_estimate_seconds": projected_cpu,
            "budget_before": before,
            "budget_after": after,
            "instructions_consumed": before - after,
            "cpu_budget_remaining_seconds": cpu_remaining,
            "peak_rss_bytes": peak_rss_bytes,
            "codec_id": codec_id,
            "payload_bytes": len(payload),
            "reason": decision_reason,
        })
        return codec_id, payload

    def decode_block(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        return self.codec.decode_block(codec_id, payload, expected_length)

    def report(self) -> dict[str, Any]:
        raw_groups = sum(item["codec_id"] == 0 for item in self.decisions)
        return {
            "policy": "V8 measured-cost guard; uses existing exact instruction ceiling and V6 codec choice",
            "profile": self.profile,
            "safety_factor": self.safety_factor,
            "cpu_budget_seconds": self.cpu_budget_seconds,
            "memory_budget_bytes": self.memory_budget_bytes,
            "model": self.model,
            "decisions": self.decisions,
            "raw_group_count": raw_groups,
            "compressed_group_count": len(self.decisions) - raw_groups,
            "projected_huffman_cost": "unavailable; codec 0x80 remains opt-in and is excluded",
        }


def inventory(root: Path) -> dict[str, Any]:
    files = sorted(
        (path for path in root.rglob("*") if path.is_file() and not path.is_symlink()),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    tree = hashlib.sha256()
    manifest = []
    total_bytes = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        encoded = relative.encode("utf-8")
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
        file_hash = digest.digest()
        tree.update(len(encoded).to_bytes(4, "little"))
        tree.update(encoded)
        tree.update(size.to_bytes(8, "little"))
        tree.update(file_hash)
        total_bytes += size
        manifest.append({"path": relative, "size_bytes": size, "sha256": digest.hexdigest()})
    return {
        "file_count": len(files),
        "raw_bytes": total_bytes,
        "tree_sha256": tree.hexdigest(),
        "files": manifest,
    }


def child(args: argparse.Namespace) -> int:
    os.environ["S3_COMPACT_NATIVE_CACHE_DIR"] = args.cache_dir
    os.environ["S3_COMPACT_NATIVE_CACHE"] = "1"
    import s3_compact.native_engine as native_engine
    from s3_compact.native_engine import NativeS3Codec, NativeS3Engine, NATIVE_INSTRUCTION_BUDGET
    from s3_compact.solid_archive import (
        MAX_TOTAL_BYTES,
        SolidExtractionProfile,
        extract_solid_archive,
        list_solid_archive,
        pack_solid_directory,
        test_solid_archive,
    )

    if NATIVE_INSTRUCTION_BUDGET != MAX_INSTRUCTIONS:
        raise RuntimeError("unexpected native instruction budget")
    install_read_only_budget_getter(native_engine)
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    peak_rss_start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.phase != "list":
        engine = NativeS3Engine(max_block_bytes=MAX_GROUP_BYTES)
        budget_getter = engine._native.library.s3c_v8_probe_budget_remaining
        budget_getter.argtypes = []
        budget_getter.restype = ctypes.c_int64
        budget_before = int(budget_getter())
        codec = NativeS3Codec(max_block_bytes=MAX_GROUP_BYTES, profile=args.profile, engine=engine)
    else:
        budget_getter = None
        budget_before = MAX_INSTRUCTIONS
        codec = None
    if args.budget_policy:
        if budget_getter is None or codec is None:
            raise ValueError("budget-aware selector requires a native codec artifact")
        codec = BudgetAwareCodec(
            codec,
            budget_getter,
            profile=args.profile,
            total_raw_bytes=args.policy_total_raw_bytes,
            cpu_start=cpu_start,
            cpu_budget_seconds=args.policy_cpu_budget_seconds,
            memory_budget_bytes=args.policy_memory_budget_mib * 1024 * 1024,
        )

    if args.phase == "pack":
        archive_path, info = pack_solid_directory(
            args.source,
            args.archive,
            max_group_bytes=args.group_bytes,
            max_total_bytes=MAX_TOTAL_BYTES,
            force=True,
            codec=codec,
            compress=True,
            profile=args.profile,
            format_version=args.version,
            integrity_mode=args.integrity_mode or None,
            index_codec="auto",
        )
        histogram: dict[int, int] = {}
        for group in info.groups:
            histogram[group.codec_id] = histogram.get(group.codec_id, 0) + 1
        result: dict[str, Any] = {
            "archive": str(archive_path),
            "archive_bytes": info.container_bytes,
            "raw_bytes": info.original_bytes,
            "ratio": info.container_bytes / max(1, info.original_bytes),
            "archive_sha256": _sha256_file(archive_path),
            "metadata_bytes": info.metadata_bytes,
            "payload_bytes": info.payload_bytes,
            "file_count": len(info.files),
            "group_count": len(info.groups),
            "codec_counts": histogram,
            "version": info.version,
            "integrity_mode": info.integrity_mode,
        }
    elif args.phase in ("list", "test"):
        operation = list_solid_archive if args.phase == "list" else test_solid_archive
        if args.phase == "test":
            info = operation(args.archive, max_total_bytes=MAX_TOTAL_BYTES, codec=codec)
        else:
            info = operation(args.archive, max_total_bytes=MAX_TOTAL_BYTES)
        result = {
            "archive_bytes": info.container_bytes,
            "raw_bytes": info.original_bytes,
            "file_count": len(info.files),
            "group_count": len(info.groups),
            "version": info.version,
            "integrity_mode": info.integrity_mode,
            "metadata_sha256": info.metadata_sha256,
        }
    elif args.phase == "extract":
        profile = SolidExtractionProfile()
        output, files = extract_solid_archive(
            args.archive,
            args.destination,
            max_output_size=MAX_TOTAL_BYTES,
            codec=codec,
            profile=profile,
        )
        recovered = inventory(output)
        result = {
            "destination": str(output),
            "file_count": len(files),
            "raw_bytes": sum(entry.size for entry in files),
            "tree_sha256": recovered["tree_sha256"],
            "profile": profile.to_dict(),
        }
    else:
        raise ValueError(f"unknown operation phase {args.phase!r}")
    result.update({
        "phase": args.phase,
        "profile": args.profile,
        "group_bytes": args.group_bytes,
        "wall_seconds": time.perf_counter() - wall_start,
        "cpu_seconds": time.process_time() - cpu_start,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_rss_before_bytes": peak_rss_start * 1024,
        "instruction_budget": MAX_INSTRUCTIONS,
    })
    if isinstance(codec, BudgetAwareCodec):
        result["budget_policy"] = codec.report()
    if budget_getter is not None:
        budget_after = int(budget_getter())
        result["logical_instructions"] = budget_before - budget_after
        result["budget_remaining"] = budget_after
        result["counter_scope"] = "read-only before/after snapshot of one unchanged artifact counter"
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_child(
    *,
    phase: str,
    profile: str,
    group_bytes: int,
    version: int,
    integrity_mode: str,
    source: Path,
    archive: Path,
    destination: Path,
    cache_dir: Path,
    timeout: float,
    budget_policy: bool = False,
    policy_total_raw_bytes: int = 0,
    policy_cpu_budget_seconds: float = 60.0,
    policy_memory_budget_mib: int = 128,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--phase", phase,
        "--profile", profile,
        "--group-bytes", str(group_bytes),
        "--version", str(version),
        "--integrity-mode", integrity_mode,
        "--source", str(source),
        "--archive", str(archive),
        "--destination", str(destination),
        "--cache-dir", str(cache_dir),
    ]
    if budget_policy:
        command.extend([
            "--budget-policy",
            "--policy-total-raw-bytes", str(policy_total_raw_bytes),
            "--policy-cpu-budget-seconds", str(policy_cpu_budget_seconds),
            "--policy-memory-budget-mib", str(policy_memory_budget_mib),
        ])
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        stdout = completed.stdout
        stderr = completed.stderr
        returncode = completed.returncode
        status = "PASS" if returncode == 0 else "NATIVE_CALL_FAILED"
    except subprocess.TimeoutExpired as error:
        stdout = _decode_output(error.stdout)
        stderr = _decode_output(error.stderr)
        returncode = None
        status = "TIMEOUT"
    result = None
    for line in stdout.splitlines():
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed.get("phase") == phase:
            result = parsed
    return {
        "phase": phase,
        "status": status,
        "returncode": returncode,
        "elapsed_seconds": time.perf_counter() - started,
        "result": result,
        "stderr": stderr[-5000:],
        "stdout_tail": stdout[-2000:] if status != "PASS" else "",
    }


def _decode_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value


def run_parent(args: argparse.Namespace) -> dict[str, Any]:
    source = Path(args.source).resolve(strict=True)
    if source.is_symlink() or not source.is_dir():
        raise ValueError("source must be a regular directory")
    input_manifest = inventory(source)
    if input_manifest["file_count"] != 951 or input_manifest["raw_bytes"] != 21_557_119:
        raise ValueError("pinned CPython source subset does not match 951 files / 21,557,119 bytes")

    scenarios = [
        {"label": "balanced-v2", "profile": "balanced", "group_bytes": MAX_GROUP_BYTES, "version": 2, "integrity_mode": ""},
        {"label": "balanced-v3-file", "profile": "balanced", "group_bytes": MAX_GROUP_BYTES, "version": 3, "integrity_mode": "file-sha256"},
        {"label": "balanced-v3-group", "profile": "balanced", "group_bytes": MAX_GROUP_BYTES, "version": 3, "integrity_mode": "group-sha256"},
        {"label": "fast-v3-group", "profile": "fast", "group_bytes": 65536, "version": 3, "integrity_mode": "group-sha256"},
        {"label": "extreme-v3-group", "profile": "extreme", "group_bytes": MAX_GROUP_BYTES, "version": 3, "integrity_mode": "group-sha256"},
    ]
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="s3c-v8-cpython-run-") as workspace_name:
        workspace = Path(workspace_name)
        cache_dir = workspace / "native-cache"
        cache_dir.mkdir()
        archive_dir = workspace / "archives"
        archive_dir.mkdir()
        for scenario in scenarios:
            label = scenario["label"]
            archive = archive_dir / f"{label}.s3solid"
            destination = workspace / f"extract-{label}"
            row: dict[str, Any] = {
                **scenario,
                "input_manifest_sha256": input_manifest["tree_sha256"],
                "process_budget_scope": "one complete pack/test/extract operation per child; no reset within that operation",
            }
            pack = run_child(
                phase="pack", profile=scenario["profile"], group_bytes=scenario["group_bytes"],
                version=scenario["version"], integrity_mode=scenario["integrity_mode"],
                source=source, archive=archive, destination=destination, cache_dir=cache_dir,
                timeout=args.timeout,
            )
            row["pack"] = pack
            if pack["status"] != "PASS":
                _cleanup_archive_temps(archive)
                archive.unlink(missing_ok=True)
                row["list"] = {"phase": "list", "status": "NOT_RUN"}
                row["test"] = {"phase": "test", "status": "NOT_RUN"}
                row["extract"] = {"phase": "extract", "status": "NOT_RUN"}
                records.append(row)
                continue

            listing = run_child(
                phase="list", profile=scenario["profile"], group_bytes=scenario["group_bytes"],
                version=scenario["version"], integrity_mode=scenario["integrity_mode"],
                source=source, archive=archive, destination=destination, cache_dir=cache_dir,
                timeout=args.timeout,
            )
            row["list"] = listing
            if listing["status"] != "PASS":
                _cleanup_archive_temps(archive)
                archive.unlink(missing_ok=True)
                row["test"] = {"phase": "test", "status": "NOT_RUN"}
                row["extract"] = {"phase": "extract", "status": "NOT_RUN"}
                records.append(row)
                continue

            test = run_child(
                phase="test", profile=scenario["profile"], group_bytes=scenario["group_bytes"],
                version=scenario["version"], integrity_mode=scenario["integrity_mode"],
                source=source, archive=archive, destination=destination, cache_dir=cache_dir,
                timeout=args.timeout,
            )
            row["test"] = test
            if test["status"] == "PASS":
                extract = run_child(
                    phase="extract", profile=scenario["profile"], group_bytes=scenario["group_bytes"],
                    version=scenario["version"], integrity_mode=scenario["integrity_mode"],
                    source=source, archive=archive, destination=destination, cache_dir=cache_dir,
                    timeout=args.timeout,
                )
                if extract["status"] == "PASS" and extract["result"] is not None:
                    extract["output_matches_input"] = (
                        extract["result"].get("tree_sha256") == input_manifest["tree_sha256"]
                    )
                row["extract"] = extract
                shutil.rmtree(destination, ignore_errors=True)
            else:
                row["extract"] = {"phase": "extract", "status": "NOT_RUN"}
            if test["status"] != "PASS" or row["extract"]["status"] != "PASS":
                _cleanup_archive_temps(archive)
                archive.unlink(missing_ok=True)
                shutil.rmtree(destination, ignore_errors=True)
            records.append(row)

    report = {
        "campaign": "S3_COMPACT_V8",
        "experiment": "cpython_pack_test_extract_process_isolation",
        "status": "COMPLETE",
        "source": {
            "path": str(source),
            "file_count": input_manifest["file_count"],
            "raw_bytes": input_manifest["raw_bytes"],
            "tree_sha256": input_manifest["tree_sha256"],
            "license": "PSF-2.0 for CPython 3.12.3 core sources/documentation; top-level license notices retained",
            "source_archive_sha256": "56bfef1fdfc1221ce6720e43a661e3eb41785dd914ce99698d8c7896af4bdaa1",
        },
        "instruction_budget": MAX_INSTRUCTIONS,
        "budget_semantics": "per loaded native artifact execution lifetime; each child is one separate complete archive operation, and all codec calls inside that operation share the limit",
        "host": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(), "python": sys.version},
        "scenarios": records,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _cleanup_archive_temps(archive: Path) -> None:
    for path in archive.parent.glob(f".{archive.name}.*.tmp"):
        if path.is_file() and not path.is_symlink():
            path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(CORPUS))
    parser.add_argument("--output", default="benchmarks/s3-compact-v8/results_cpython_pack_test_extract.json")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--phase", choices=("pack", "list", "test", "extract"), default="pack", help=argparse.SUPPRESS)
    parser.add_argument("--budget-policy", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--policy-total-raw-bytes", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--policy-cpu-budget-seconds", type=float, default=60.0, help=argparse.SUPPRESS)
    parser.add_argument("--policy-memory-budget-mib", type=int, default=128, help=argparse.SUPPRESS)
    parser.add_argument("--profile", choices=("fast", "balanced", "extreme"), default="balanced", help=argparse.SUPPRESS)
    parser.add_argument("--group-bytes", type=int, default=MAX_GROUP_BYTES, help=argparse.SUPPRESS)
    parser.add_argument("--version", type=int, choices=(2, 3), default=3, help=argparse.SUPPRESS)
    parser.add_argument("--integrity-mode", choices=("", "file-sha256", "group-sha256"), default="group-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--archive", default="", help=argparse.SUPPRESS)
    parser.add_argument("--destination", default="", help=argparse.SUPPRESS)
    parser.add_argument("--cache-dir", default="", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.child:
        if args.group_bytes < 1 or args.group_bytes > MAX_GROUP_BYTES:
            raise ValueError("group size outside native limit")
        if not args.archive or not args.cache_dir:
            raise ValueError("child requires archive and cache paths")
        return child(args)
    report = run_parent(args)
    summary = []
    for row in report["scenarios"]:
        summary.append({
            "label": row["label"],
            "pack": row["pack"]["status"],
            "list": row["list"]["status"],
            "test": row["test"]["status"],
            "extract": row["extract"]["status"],
            "output_matches_input": row["extract"].get("output_matches_input"),
            "archive_bytes": row["pack"].get("result", {}).get("archive_bytes"),
        })
    print(json.dumps({"status": report["status"], "scenarios": summary, "elapsed_seconds": report["elapsed_seconds"], "output": str(Path(args.output).resolve())}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
