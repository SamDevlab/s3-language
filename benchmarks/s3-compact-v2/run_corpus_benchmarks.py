"""Run bounded, repeatable per-file codec comparisons over the generated corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        payload = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "little"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def _run_project(project: Path, runs: int, timeout: float, python: str) -> dict[str, object]:
    encode_times = []
    decode_times = []
    archive_bytes = 0
    expected_digest = _tree_sha256(project)
    with tempfile.TemporaryDirectory(prefix="s3c-v2-project-bench-") as directory:
        root = Path(directory)
        for index in range(runs):
            archive = root / f"project-{index}.s3c"
            start = time.perf_counter()
            subprocess.run(
                [python, "-m", "s3_compact.cli", "compress", str(project), "-o", str(archive), "--block-size", "1024"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                timeout=timeout,
            )
            encode_times.append(time.perf_counter() - start)
            archive_bytes = archive.stat().st_size
            restored = root / f"restored-{index}"
            start = time.perf_counter()
            subprocess.run(
                [python, "-m", "s3_compact.cli", "decompress", str(archive), "-o", str(restored)],
                cwd=ROOT,
                check=True,
                capture_output=True,
                timeout=timeout,
            )
            decode_times.append(time.perf_counter() - start)
            if _tree_sha256(restored) != expected_digest:
                raise AssertionError("multi-file archive round-trip SHA-256 mismatch")
    total_input = sum(path.stat().st_size for path in project.rglob("*") if path.is_file())
    return {
        "status": "complete",
        "category": "project-multifile",
        "input_path": project.relative_to(ROOT).as_posix(),
        "input_bytes": total_input,
        "input_tree_sha256": expected_digest,
        "archive_bytes": archive_bytes,
        "repetitions": runs,
        "compress_seconds_median_including_cli_startup": statistics.median(encode_times),
        "decompress_seconds_median_including_cli_startup": statistics.median(decode_times),
        "verified": True,
        "memory": "not measured",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("benchmarks/s3-compact-v2/corpus"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[1024])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=float, default=20)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/s3-compact-v2/corpus-results.json"))
    parser.add_argument("--include-project", action="store_true")
    args = parser.parse_args()
    corpus = args.corpus if args.corpus.is_absolute() else ROOT / args.corpus
    manifest_path = corpus / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    python = sys.executable
    measurements: list[dict[str, object]] = []

    for item in manifest["files"]:
        if item["category"] == "project-multifile" or item["target_size_bytes"] not in args.sizes:
            continue
        path = corpus / item["path"]
        command = [
            python,
            "-m",
            "s3_compact.cli",
            "benchmark",
            str(path),
            "--block-size",
            "1024",
            "--lz-window",
            "255",
            "--analysis-limit",
            "4096",
            "--runs",
            str(args.runs),
            "--json",
            str(args.output.with_name(f"{path.stem}.json")),
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=args.timeout_seconds,
                check=True,
            )
            case_file = args.output.with_name(f"{path.stem}.json")
            if not case_file.is_absolute():
                case_file = ROOT / case_file
            result = json.loads(case_file.read_text(encoding="utf-8"))
            measurements.append({
                "status": "complete",
                "category": item["category"],
                "target_size_bytes": item["target_size_bytes"],
                "input_path": path.relative_to(ROOT).as_posix(),
                "input_sha256": item["sha256"],
                "benchmark": result,
            })
            print(f"complete {item['category']} {path.stat().st_size} B", flush=True)
        except subprocess.TimeoutExpired:
            measurements.append({
                "status": "inconclusive_timeout",
                "category": item["category"],
                "target_size_bytes": item["target_size_bytes"],
                "input_path": path.relative_to(ROOT).as_posix(),
                "timeout_seconds": args.timeout_seconds,
            })
            print(f"timeout {item['category']} {path.stat().st_size} B", flush=True)
        except subprocess.CalledProcessError as error:
            measurements.append({
                "status": "failed",
                "category": item["category"],
                "input_path": path.relative_to(ROOT).as_posix(),
                "returncode": error.returncode,
                "stderr": (error.stderr or "")[-2000:],
            })
            print(f"failed {item['category']} exit={error.returncode}", flush=True)

    if args.include_project:
        for target_size in args.sizes:
            project = corpus / f"project-multifile-{target_size}B.project"
            try:
                measurements.append(_run_project(project, args.runs, args.timeout_seconds, python))
                print(f"complete project-multifile {target_size} B target", flush=True)
            except subprocess.TimeoutExpired:
                measurements.append({
                    "status": "inconclusive_timeout",
                    "category": "project-multifile",
                    "target_size_bytes": target_size,
                    "timeout_seconds": args.timeout_seconds,
                })
                print(f"timeout project-multifile {target_size} B target", flush=True)
            except (subprocess.CalledProcessError, AssertionError, OSError) as error:
                measurements.append({
                    "status": "failed",
                    "category": "project-multifile",
                    "target_size_bytes": target_size,
                    "detail": str(error),
                })
                print(f"failed project-multifile {target_size} B target", flush=True)

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "1.0.0",
        "origin": "synthetic deterministic corpus; no external corpus data",
        "seed": manifest["seed"],
        "runs": args.runs,
        "timeout_seconds_per_case": args.timeout_seconds,
        "memory_measurement": "not measured; benchmark timing runs contain no tracemalloc instrumentation",
        "measurements": measurements,
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"corpus report written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
