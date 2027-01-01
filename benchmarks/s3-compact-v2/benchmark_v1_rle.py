"""Run the frozen V1 RLE implementation over selected deterministic corpus files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parents[2]


def _worker(v1_root: Path, input_path: Path, runs: int) -> dict[str, object]:
    sys.path.insert(0, str(v1_root.resolve()))
    from s3_compact.archive import compress_path, extract_archive
    from s3_compact.codec import S3Codec

    raw_digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
    encode_times = []
    decode_times = []
    archive_bytes = 0
    with tempfile.TemporaryDirectory(prefix="s3c-v1-rle-bench-") as temporary:
        directory = Path(temporary)
        for run in range(runs):
            archive = directory / f"run-{run}.s3c"
            start = time.perf_counter()
            compress_path(input_path, archive, block_size=1024, codec=S3Codec())
            encode_times.append(time.perf_counter() - start)
            archive_bytes = archive.stat().st_size
            destination = directory / f"out-{run}"
            start = time.perf_counter()
            extract_archive(archive, destination, codec=S3Codec())
            decode_times.append(time.perf_counter() - start)
            restored = next(destination.rglob("*"))
            if not restored.is_file() or hashlib.sha256(restored.read_bytes()).hexdigest() != raw_digest:
                raise AssertionError("V1 round-trip SHA-256 mismatch")
    return {
        "status": "complete",
        "implementation": "V1 commit 59042772 RLE-only, V1 framing",
        "input_bytes": input_path.stat().st_size,
        "input_sha256": raw_digest,
        "archive_bytes": archive_bytes,
        "repetitions": runs,
        "compress_seconds_median": statistics.median(encode_times),
        "decompress_seconds_median": statistics.median(decode_times),
        "compress_mib_per_second": (input_path.stat().st_size / (1024 * 1024)) / statistics.median(encode_times),
        "decompress_mib_per_second": (input_path.stat().st_size / (1024 * 1024)) / statistics.median(decode_times),
        "verified": True,
        "memory": "not measured",
        "timing_scope": "in-process archive+codec; no tracemalloc and no CLI startup",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-root", type=Path, help="checkout root containing the V1 commit")
    parser.add_argument("--corpus", type=Path, default=Path("benchmarks/s3-compact-v2/corpus"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[1024])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=float, default=60)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/s3-compact-v2/v1-rle-results.json"))
    parser.add_argument("--worker-input", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_input is not None:
        if args.v1_root is None:
            parser.error("--v1-root is required for a worker run")
        print(json.dumps(_worker(args.v1_root, args.worker_input, args.runs), sort_keys=True))
        return 0
    if args.v1_root is None or not (args.v1_root / "s3_compact" / "archive.py").is_file():
        parser.error("--v1-root must point to a V1 checkout")

    corpus = args.corpus if args.corpus.is_absolute() else ROOT / args.corpus
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    measurements = []
    for item in manifest["files"]:
        if item["category"] == "project-multifile" or item["target_size_bytes"] not in args.sizes:
            continue
        input_path = corpus / item["path"]
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--v1-root",
            str(args.v1_root.resolve()),
            "--worker-input",
            str(input_path),
            "--runs",
            str(args.runs),
        ]
        try:
            child = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=args.timeout_seconds,
                check=True,
            )
            measurement = json.loads(child.stdout)
            measurement.update({
                "category": item["category"],
                "input_path": input_path.relative_to(ROOT).as_posix(),
            })
            measurements.append(measurement)
            print(f"complete {item['category']} {measurement['input_bytes']} B", flush=True)
        except subprocess.TimeoutExpired:
            measurements.append({
                "status": "inconclusive_timeout",
                "category": item["category"],
                "input_path": input_path.relative_to(ROOT).as_posix(),
                "timeout_seconds": args.timeout_seconds,
            })
            print(f"timeout {item['category']}", flush=True)
        except (subprocess.CalledProcessError, json.JSONDecodeError) as error:
            measurements.append({
                "status": "failed",
                "category": item["category"],
                "input_path": input_path.relative_to(ROOT).as_posix(),
                "detail": str(error),
                "stderr": getattr(error, "stderr", "")[-2000:],
            })
            print(f"failed {item['category']}", flush=True)

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "1.0.0",
        "v1_root": str(args.v1_root),
        "v1_commit": "590427723ac18e63bca34f9149926e1f42d4c168",
        "runs": args.runs,
        "timeout_seconds_per_case": args.timeout_seconds,
        "environment": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "not reported by OS",
            "python": sys.version.split()[0],
            "zlib": zlib.ZLIB_VERSION,
        },
        "measurements": measurements,
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"V1 RLE report written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
