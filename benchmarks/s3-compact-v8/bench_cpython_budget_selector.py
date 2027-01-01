"""Exercise the isolated measured-cost budget guard on the pinned CPython tree."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
from typing import Any

from bench_cpython_process_isolation import (
    CORPUS,
    MAX_GROUP_BYTES,
    ROOT,
    inventory,
    run_child,
)


def run(args: argparse.Namespace) -> dict[str, Any]:
    source = Path(args.source).resolve(strict=True)
    manifest = inventory(source)
    if manifest["file_count"] != 951 or manifest["raw_bytes"] != 21_557_119:
        raise ValueError("pinned CPython source differs from 951 files / 21,557,119 bytes")
    profiles = args.profiles
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="s3c-v8-budget-policy-") as workspace_name:
        workspace = Path(workspace_name)
        cache = workspace / "native-cache"
        cache.mkdir()
        archives = workspace / "archives"
        archives.mkdir()
        for profile in profiles:
            group_bytes = 65536 if profile == "fast" else MAX_GROUP_BYTES
            label = f"{profile}-v3-group-budget-policy"
            archive = archives / f"{label}.s3solid"
            destination = workspace / f"extract-{label}"
            common = {
                "profile": profile,
                "group_bytes": group_bytes,
                "version": 3,
                "integrity_mode": "group-sha256",
                "source": source,
                "archive": archive,
                "destination": destination,
                "cache_dir": cache,
                "timeout": args.timeout,
            }
            pack = run_child(
                phase="pack",
                **common,
                budget_policy=True,
                policy_total_raw_bytes=manifest["raw_bytes"],
                policy_cpu_budget_seconds=args.cpu_budget_seconds,
                policy_memory_budget_mib=args.memory_budget_mib,
            )
            row: dict[str, Any] = {"label": label, "profile": profile, "group_bytes": group_bytes, "pack": pack}
            if pack["status"] == "PASS":
                row["list"] = run_child(phase="list", **common)
                row["test"] = run_child(phase="test", **common)
                row["extract"] = run_child(phase="extract", **common)
                extract_result = row["extract"].get("result") or {}
                row["output_matches_input"] = extract_result.get("tree_sha256") == manifest["tree_sha256"]
                row["source_manifest_sha256"] = manifest["tree_sha256"]
                shutil.rmtree(destination, ignore_errors=True)
            else:
                row["list"] = {"status": "NOT_RUN"}
                row["test"] = {"status": "NOT_RUN"}
                row["extract"] = {"status": "NOT_RUN"}
                archive.unlink(missing_ok=True)
            rows.append(row)
    return {
        "campaign": "S3_COMPACT_V8",
        "experiment": "measured_cost_budget_aware_selector_prototype",
        "status": "COMPLETE" if all(
            row["pack"]["status"] == row["list"]["status"] == row["test"]["status"] == row["extract"]["status"] == "PASS"
            and row.get("output_matches_input") is True
            for row in rows
        ) else "PARTIAL",
        "source": {
            "file_count": manifest["file_count"],
            "raw_bytes": manifest["raw_bytes"],
            "tree_sha256": manifest["tree_sha256"],
            "license": "PSF-2.0",
        },
        "policy": {
            "scope": "benchmark-only wrapper; production V6 selector remains unchanged",
            "instruction_budget": 50_000_000_000,
            "safety_factor": 1.25,
            "instruction_reserve": "5% of the exact remaining budget",
            "cpu_budget_seconds": args.cpu_budget_seconds,
            "memory_budget_mib": args.memory_budget_mib,
            "inputs": ["group size", "existing V6 incompressibility sample", "measured RLE/LZ logical instruction cost by profile", "measured CPU seconds per source byte", "current remaining exact budget", "bounded native working set"],
            "huffman": "cost unavailable because experimental codec 0x80 remains opt-in; excluded from candidate selection",
            "safety": "estimates only decide whether to skip candidate codecs and store a group as RAW; the existing 50B runtime limit remains active and is never reset or increased",
        },
        "host": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(), "python": sys.version},
        "scenarios": rows,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(CORPUS))
    parser.add_argument("--profiles", nargs="+", choices=("fast", "balanced", "extreme"), default=("fast", "balanced", "extreme"))
    parser.add_argument("--cpu-budget-seconds", type=float, default=60.0)
    parser.add_argument("--memory-budget-mib", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--output", default="benchmarks/s3-compact-v8/results_budget_selector.json")
    args = parser.parse_args()
    if args.cpu_budget_seconds <= 0 or args.memory_budget_mib < 32:
        raise ValueError("CPU budget must be positive and memory budget at least 32 MiB")
    report = run(args)
    Path(args.output).resolve().write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = []
    for row in report["scenarios"]:
        pack = row["pack"].get("result") or {}
        policy = pack.get("budget_policy") or {}
        summary.append({
            "profile": row["profile"],
            "status": row["pack"]["status"],
            "raw_groups": policy.get("raw_group_count"),
            "compressed_groups": policy.get("compressed_group_count"),
            "archive_bytes": pack.get("archive_bytes"),
            "tree_match": row.get("output_matches_input"),
        })
    print(json.dumps({"status": report["status"], "scenarios": summary, "output": str(Path(args.output).resolve())}, sort_keys=True))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
