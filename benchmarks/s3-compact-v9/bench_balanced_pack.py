"""Repeat the V8 CPython BALANCED V3 pack in isolated processes."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "s3-compact-v8"))

from bench_cpython_process_isolation import inventory, run_child


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=240.0)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    if not source.is_dir() or args.runs < 1 or args.runs > 10:
        raise ValueError("source must be a directory and runs must be in [1, 10]")

    source_manifest = inventory(source)
    if (source_manifest["file_count"], source_manifest["raw_bytes"]) != (951, 21_557_119):
        raise ValueError("source does not match the pinned 951-file CPython corpus")

    runs: list[dict] = []
    total_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="s3c-v9-balanced-") as temporary_name:
        workspace = Path(temporary_name)
        cache = workspace / "native-cache"
        cache.mkdir()
        for index in range(args.runs):
            record = run_child(
                phase="pack",
                profile="balanced",
                group_bytes=1 << 20,
                version=3,
                integrity_mode="group-sha256",
                source=source,
                archive=workspace / f"balanced-{index}.s3solid",
                destination=workspace / f"extract-{index}",
                cache_dir=cache,
                timeout=args.timeout,
            )
            result = record.get("result") or {}
            runs.append({
                "status": record["status"],
                "process_elapsed_seconds": record["elapsed_seconds"],
                "wall_seconds": result.get("wall_seconds"),
                "cpu_seconds": result.get("cpu_seconds"),
                "archive_bytes": result.get("archive_bytes"),
                "archive_sha256": result.get("archive_sha256"),
                "logical_instructions": result.get("logical_instructions"),
                "remaining_budget": result.get("budget_remaining"),
                "file_count": result.get("file_count"),
                "raw_bytes": result.get("raw_bytes"),
                "codec_counts": result.get("codec_counts"),
                "stderr": record.get("stderr", ""),
            })

    successful = [run for run in runs if run["status"] == "PASS"]
    report = {
        "campaign": "S3_COMPACT_V9",
        "experiment": "cpython_balanced_v3_group_pack",
        "configuration": {
            "profile": "balanced",
            "group_bytes": 1 << 20,
            "format_version": 3,
            "integrity_mode": "group-sha256",
            "process_budget_scope": "one complete pack per child; native 50-billion counter is not reset",
            "runs": args.runs,
        },
        "source": {
            "file_count": source_manifest["file_count"],
            "raw_bytes": source_manifest["raw_bytes"],
            "tree_sha256": source_manifest["tree_sha256"],
        },
        "host": {
            "system": __import__("platform").system(),
            "release": __import__("platform").release(),
            "machine": __import__("platform").machine(),
            "python": __import__("sys").version,
        },
        "runs_result": runs,
        "summary": {
            "successful_runs": len(successful),
            "median_wall_seconds": statistics.median(run["wall_seconds"] for run in successful) if successful else None,
            "median_cpu_seconds": statistics.median(run["cpu_seconds"] for run in successful) if successful else None,
            "median_archive_bytes": statistics.median(run["archive_bytes"] for run in successful) if successful else None,
            "median_logical_instructions": statistics.median(run["logical_instructions"] for run in successful) if successful else None,
        },
        "elapsed_seconds": time.perf_counter() - total_started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"successful_runs": len(successful), "summary": report["summary"], "output": str(args.output.resolve())}, sort_keys=True))
    return 0 if len(successful) == args.runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
