#!/usr/bin/env python3
"""Measure existing V3 LZ Extended profiles on the same real corpus blocks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s3_compact.native_engine import LZ_EXT_CODEC, NativeS3Engine, PROFILES


CORPUS = ROOT / "benchmarks" / "s3-compact-v4" / "corpus-data" / "files"
SAMPLES = {
    "cpython-parser-c": Path("projects/cpython-3.12.3/Parser/parser.c"),
    "uci-white-jsonl": Path("data/winequality-white.jsonl"),
    "synthetic-log": Path("synthetic/benchmark-events.log"),
    "census-csv": Path("data/census-apportionment-history.csv"),
}
BLOCK_SIZE = 64 * 1024


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _sample_data(limit: int) -> tuple[dict[str, bytes], dict[str, str]]:
    data: dict[str, bytes] = {}
    digests: dict[str, str] = {}
    for name, relative_path in SAMPLES.items():
        path = CORPUS / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"corpus file is missing; run fetch_corpus.py first: {path}")
        raw = path.read_bytes()[:limit]
        data[name] = raw
        digests[name] = hashlib.sha256(raw).hexdigest()
    return data, digests


def run(*, runs: int, limit_bytes: int) -> dict[str, object]:
    samples, sample_hashes = _sample_data(limit_bytes)
    engine = NativeS3Engine()
    measurements: dict[str, list[dict[str, object]]] = {name: [] for name in PROFILES}
    total_input = sum(map(len, samples.values()))

    for run_index in range(runs):
        ordered_profiles = list(PROFILES.items())
        rotation = run_index % len(ordered_profiles)
        ordered_profiles = ordered_profiles[rotation:] + ordered_profiles[:rotation]
        for profile, (window_size, chain_limit) in ordered_profiles:
            per_sample_sizes: dict[str, int] = {}
            output_digest = hashlib.sha256()
            encoded_blocks: list[tuple[str, bytes, int, bytes]] = []
            started_wall = time.perf_counter()
            started_cpu = time.process_time()
            for sample_name, raw in samples.items():
                stored_size = 0
                for offset in range(0, len(raw), BLOCK_SIZE):
                    block = raw[offset:offset + BLOCK_SIZE]
                    codec_id, payload = engine.encode_lz_extended(
                        block, window_size=window_size, chain_limit=chain_limit
                    )
                    if codec_id == LZ_EXT_CODEC:
                        if len(payload) >= len(block):
                            raise AssertionError("LZ Extended profile emitted a non-beneficial block")
                    else:
                        if codec_id != 0 or payload != block:
                            raise AssertionError("LZ Extended RAW fallback changed the block")
                    stored_size += len(payload)
                    output_digest.update(bytes((codec_id,)))
                    output_digest.update(payload)
                    encoded_blocks.append((sample_name, block, codec_id, payload))
                per_sample_sizes[sample_name] = stored_size
            encode_wall_seconds = time.perf_counter() - started_wall
            encode_cpu_seconds = time.process_time() - started_cpu
            decode_started_wall = time.perf_counter()
            decode_started_cpu = time.process_time()
            for sample_name, block, codec_id, payload in encoded_blocks:
                if codec_id == LZ_EXT_CODEC:
                    decoded = engine.decode_lz_extended(codec_id, payload, len(block))
                else:
                    decoded = payload
                if decoded != block:
                    raise AssertionError(f"{profile} round-trip failed for {sample_name}")
            decode_wall_seconds = time.perf_counter() - decode_started_wall
            decode_cpu_seconds = time.process_time() - decode_started_cpu
            measurements[profile].append({
                "run": run_index + 1,
                "encode_wall_seconds": encode_wall_seconds,
                "encode_cpu_seconds": encode_cpu_seconds,
                "decode_wall_seconds": decode_wall_seconds,
                "decode_cpu_seconds": decode_cpu_seconds,
                "stored_bytes": sum(per_sample_sizes.values()),
                "per_sample_stored_bytes": per_sample_sizes,
                "encoded_stream_sha256": output_digest.hexdigest(),
            })

    profiles: dict[str, object] = {}
    for profile, runs_data in measurements.items():
        stored_sizes = {item["stored_bytes"] for item in runs_data}
        encoded_digests = {item["encoded_stream_sha256"] for item in runs_data}
        if len(stored_sizes) != 1 or len(encoded_digests) != 1:
            raise AssertionError(f"{profile} produced non-deterministic output")
        median_encode = statistics.median(float(item["encode_wall_seconds"]) for item in runs_data)
        median_decode = statistics.median(float(item["decode_wall_seconds"]) for item in runs_data)
        profiles[profile] = {
            "window_size": PROFILES[profile][0],
            "chain_limit": PROFILES[profile][1],
            "stored_bytes": next(iter(stored_sizes)),
            "ratio": next(iter(stored_sizes)) / total_input if total_input else 1.0,
            "encode_median_seconds": median_encode,
            "encode_median_cpu_seconds": statistics.median(float(item["encode_cpu_seconds"]) for item in runs_data),
            "encode_median_mib_per_second": total_input / (1024 * 1024) / median_encode if median_encode else 0.0,
            "decode_median_seconds": median_decode,
            "decode_median_cpu_seconds": statistics.median(float(item["decode_cpu_seconds"]) for item in runs_data),
            "decode_median_mib_per_second": total_input / (1024 * 1024) / median_decode if median_decode else 0.0,
            "per_sample_stored_bytes": runs_data[0]["per_sample_stored_bytes"],
            "encoded_stream_sha256": runs_data[0]["encoded_stream_sha256"],
            "runs": runs_data,
        }

    return {
        "schema_version": "1.0.0",
        "campaign": "S3_COMPACT_V4_LZ_PROFILE_SWEEP",
        "benchmark_scope": "same first-N-byte samples; independent 64 KiB V3 LZ Extended blocks; warm process; encode and decode wall and CPU times are separate",
        "runs": runs,
        "block_size_bytes": BLOCK_SIZE,
        "per_sample_limit_bytes": limit_bytes,
        "input_bytes": total_input,
        "sample_hashes": sample_hashes,
        "cache_initialization": engine.initialization_timings,
        "profiles": profiles,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=_positive_int, default=3)
    parser.add_argument("--limit-bytes", type=_positive_int, default=512 * 1024)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("results_lz_profiles.json"),
    )
    args = parser.parse_args()
    report = run(runs=args.runs, limit_bytes=args.limit_bytes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, profile in report["profiles"].items():
        print(
            f"{name}: ratio={profile['ratio']:.3f}, "
            f"encode={profile['encode_median_mib_per_second']:.2f} MiB/s, "
            f"decode={profile['decode_median_mib_per_second']:.2f} MiB/s, "
            f"stored={profile['stored_bytes']} bytes"
        )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
