#!/usr/bin/env python3
"""Compare V5 and V6 Huffman startup/call times in isolated processes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
_WORKER = r'''
import json, statistics, sys, time
from s3_compact.hybrid_experiment import NativeS3Huffman

mode, runs = sys.argv[1], int(sys.argv[2])
started = time.perf_counter()
codec = NativeS3Huffman()
init_seconds = time.perf_counter() - started
sizes = (27648, 65536)
samples = {
    27648: (b"alpha beta gamma delta " * 1024) + bytes(range(256)) * 16,
    65536: (b"abcd efgh ijkl mnop " * ((65536 + 19) // 20))[:65536],
}
results = {}
for size in sizes:
    raw = samples[size]
    payload = codec.encode(raw)
    if payload is None or codec.decode(payload, len(raw)) != raw:
        raise AssertionError("Huffman warm-up failed")
    encode_values, decode_values = [], []
    for _ in range(runs):
        started = time.perf_counter()
        current = codec.encode(raw)
        encode_values.append(time.perf_counter() - started)
        if current != payload:
            raise AssertionError("Huffman output changed")
        started = time.perf_counter()
        decoded = codec.decode(payload, len(raw))
        decode_values.append(time.perf_counter() - started)
        if decoded != raw:
            raise AssertionError("Huffman output mismatch")
    results[str(size)] = {
        "input_bytes": size,
        "payload_bytes": len(payload),
        "runs_after_warmup": runs,
        "encode_median_seconds": statistics.median(encode_values),
        "decode_median_seconds": statistics.median(decode_values),
        "encode_observations_seconds": encode_values,
        "decode_observations_seconds": decode_values,
    }
print(json.dumps({
    "mode": mode,
    "init_seconds": init_seconds,
    "cache_hit": getattr(codec, "cache_hit", None),
    "cache_lookup_seconds": getattr(codec, "cache_seconds", None),
    "build_seconds": getattr(codec, "build_seconds", None),
    "fingerprint_seconds": getattr(codec, "fingerprint_seconds", None),
    "samples": results,
}))
'''


def _run_worker(repo: Path, mode: str, runs: int, environment: dict[str, str]) -> dict[str, object]:
    child_env = environment.copy()
    child_env["PYTHONPATH"] = str(repo)
    completed = subprocess.run(
        [sys.executable, "-c", _WORKER, mode, str(runs)],
        cwd=repo,
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=180,
    )
    if completed.returncode:
        raise RuntimeError(
            f"{mode} Huffman worker failed ({completed.returncode}):\n"
            f"{completed.stdout}{completed.stderr}"
        )
    return json.loads(completed.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-root", required=True, type=Path, help="V5 worktree root at the immutable V5 head")
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--json", type=Path, help="optional JSON result path")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    v5_root = args.v5_root.resolve(strict=True)
    if not (v5_root / "s3_compact" / "hybrid_experiment.py").is_file():
        parser.error("--v5-root is not an S3 Compact worktree")

    with tempfile.TemporaryDirectory(prefix="s3c-v6-huffman-compare-") as cache_dir:
        common_env = os.environ.copy()
        common_env["S3_COMPACT_NATIVE_CACHE_DIR"] = cache_dir
        common_env["S3_COMPACT_NATIVE_CACHE"] = "1"
        legacy_env = common_env.copy()
        legacy_env.pop("S3_COMPACT_NATIVE_CACHE_DIR", None)
        legacy_env.pop("S3_COMPACT_NATIVE_CACHE", None)
        legacy = _run_worker(v5_root, "v5", args.runs, legacy_env)
        cold = _run_worker(ROOT, "v6-cold-process", args.runs, common_env)
        warm = _run_worker(ROOT, "v6-warm-process", args.runs, common_env)
        if cold["cache_hit"] is not False or warm["cache_hit"] is not True:
            raise AssertionError("V6 cold/warm subprocesses did not exercise a persistent cache hit")

    result = {
        "campaign": "S3_COMPACT_V6",
        "method": {
            "host": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version,
            "runs_after_one_warmup": args.runs,
            "process_scope": "V5, V6 cold-cache, and V6 warm-cache are separate Python processes",
            "timing": "time.perf_counter around NativeS3Huffman construction and individual encode/decode calls",
            "samples": {
                "27648": "(b'alpha beta gamma delta ' * 1024) + bytes(range(256)) * 16",
                "65536": "(b'abcd efgh ijkl mnop ' * ((65536 + 19) // 20))[:65536]",
            },
        },
        "v5": legacy,
        "v6_cold": cold,
        "v6_warm": warm,
    }
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
