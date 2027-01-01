#!/usr/bin/env python3
"""Reproduce the V5 LZ versus LZ+native-Huffman block experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s3_compact.hybrid_experiment import (  # noqa: E402
    EXPERIMENTAL_LZ_HUFFMAN_CODEC,
    HybridS3ExperimentalCodec,
)
from s3_compact.native_engine import LZ_EXT_CODEC, NativeS3Engine  # noqa: E402
from bootstrap.s3.backends.x86_64 import NativeToolchain  # noqa: E402


CORPUS = ROOT / "benchmarks" / "s3-compact-v4" / "corpus-data" / "files"
SAMPLES = {
    "cpython-parser-c": Path("projects/cpython-3.12.3/Parser/parser.c"),
    "uci-derived-jsonl": Path("data/winequality-white.jsonl"),
    "synthetic-log-fixture": Path("synthetic/benchmark-events.log"),
    "census-aggregated-csv": Path("data/census-apportionment-history.csv"),
}
BLOCK_SIZE = 64 * 1024
INPUT_LIMIT = 512 * 1024


def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def sample_data() -> tuple[dict[str, bytes], dict[str, str]]:
    data = {}
    hashes = {}
    for name, relative in SAMPLES.items():
        path = CORPUS / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing V4 corpus input: {path}; run the V4 fetch_corpus.py first")
        raw = path.read_bytes()[:INPUT_LIMIT]
        data[name] = raw
        hashes[name] = hashlib.sha256(raw).hexdigest()
    return data, hashes


def _blocks(samples: dict[str, bytes]):
    for sample_name, raw in samples.items():
        for offset in range(0, len(raw), BLOCK_SIZE):
            yield sample_name, raw[offset:offset + BLOCK_SIZE]


def run(runs: int) -> dict[str, object]:
    samples, sample_hashes = sample_data()
    native_started = time.perf_counter()
    lz = NativeS3Engine()
    native_initialization = time.perf_counter() - native_started
    hybrid_started = time.perf_counter()
    hybrid = HybridS3ExperimentalCodec(profile="balanced")
    hybrid_initialization = time.perf_counter() - hybrid_started
    input_bytes = sum(map(len, samples.values()))
    lanes = {
        "lz_extended": [],
        "adaptive_lz_huffman": [],
    }

    for run_index in range(runs):
        order = ["lz_extended", "adaptive_lz_huffman"]
        if run_index % 2:
            order.reverse()
        for lane in order:
            encoded = []
            per_sample_bytes = {name: 0 for name in samples}
            winners = 0
            output_digest = hashlib.sha256()
            candidate_totals = {"raw": 0, "rle": 0, "lz_extended": 0, "lz_huffman": 0}
            encode_started_wall = time.perf_counter()
            encode_started_cpu = time.process_time()
            for sample_name, raw in _blocks(samples):
                if lane == "lz_extended":
                    codec_id, payload = lz.encode_lz_extended(raw)
                    choice_reason = "lz_extended" if codec_id == LZ_EXT_CODEC else "raw_fallback"
                else:
                    choice = hybrid.encode_block_with_reason(raw)
                    codec_id, payload = choice.codec_id, choice.payload
                    choice_reason = choice.reason
                    for key in candidate_totals:
                        size = choice.candidate_sizes.get(key, -1)
                        if size >= 0:
                            candidate_totals[key] += size
                    winners += int(codec_id == EXPERIMENTAL_LZ_HUFFMAN_CODEC)
                encoded.append((sample_name, raw, codec_id, payload))
                per_sample_bytes[sample_name] += len(payload)
                output_digest.update(bytes((codec_id,)))
                output_digest.update(payload)
            encode_wall = time.perf_counter() - encode_started_wall
            encode_cpu = time.process_time() - encode_started_cpu

            decode_started_wall = time.perf_counter()
            decode_started_cpu = time.process_time()
            for sample_name, raw, codec_id, payload in encoded:
                if lane == "lz_extended":
                    restored = lz.decode_lz_extended(codec_id, payload, len(raw))
                else:
                    restored = hybrid.decode_block(codec_id, payload, len(raw))
                if restored != raw:
                    raise AssertionError(f"{lane} round-trip failed for {sample_name}")
            decode_wall = time.perf_counter() - decode_started_wall
            decode_cpu = time.process_time() - decode_started_cpu
            lanes[lane].append({
                "run": run_index + 1,
                "encode_wall_seconds": encode_wall,
                "encode_cpu_seconds": encode_cpu,
                "decode_wall_seconds": decode_wall,
                "decode_cpu_seconds": decode_cpu,
                "stored_bytes": sum(per_sample_bytes.values()),
                "per_sample_stored_bytes": per_sample_bytes,
                "experimental_huffman_blocks": winners,
                "block_count": len(encoded),
                "candidate_payload_totals": candidate_totals if lane != "lz_extended" else None,
                "encoded_stream_sha256": output_digest.hexdigest(),
            })

    summary: dict[str, object] = {}
    for lane, observations in lanes.items():
        sizes = {item["stored_bytes"] for item in observations}
        streams = {item["encoded_stream_sha256"] for item in observations}
        if len(sizes) != 1 or len(streams) != 1:
            raise AssertionError(f"{lane} output is not deterministic across runs")
        median_encode = statistics.median(float(item["encode_wall_seconds"]) for item in observations)
        median_decode = statistics.median(float(item["decode_wall_seconds"]) for item in observations)
        summary[lane] = {
            "stored_bytes": next(iter(sizes)),
            "ratio": next(iter(sizes)) / input_bytes if input_bytes else 1.0,
            "encode_median_seconds": median_encode,
            "encode_median_cpu_seconds": statistics.median(float(item["encode_cpu_seconds"]) for item in observations),
            "encode_median_mib_per_second": input_bytes / (1024 * 1024) / median_encode,
            "decode_median_seconds": median_decode,
            "decode_median_cpu_seconds": statistics.median(float(item["decode_cpu_seconds"]) for item in observations),
            "decode_median_mib_per_second": input_bytes / (1024 * 1024) / median_decode,
            "per_sample_stored_bytes": observations[0]["per_sample_stored_bytes"],
            "encoded_stream_sha256": observations[0]["encoded_stream_sha256"],
            "experimental_huffman_blocks": observations[0]["experimental_huffman_blocks"],
            "candidate_payload_totals": observations[0]["candidate_payload_totals"],
            "runs": observations,
        }
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    toolchain = NativeToolchain.detect()
    compiler_version = subprocess.run(
        [toolchain.compiler, "--version"], capture_output=True, text=True,
        check=False, shell=False, timeout=5.0,
    )
    return {
        "schema_version": "1.0.0",
        "campaign": "S3_COMPACT_V5_LZ_HUFFMAN_EXPERIMENT",
        "runs": runs,
        "input_bytes": input_bytes,
        "block_size_bytes": BLOCK_SIZE,
        "per_sample_limit_bytes": INPUT_LIMIT,
        "profile": "balanced (32 KiB window, chain 16)",
        "benchmark_scope": "warm in-process operation timing; native engine and experimental Huffman library initialized before measurements; all encoded blocks round-trip verified",
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version,
            "compiler": toolchain.compiler,
            "compiler_version": (compiler_version.stdout + compiler_version.stderr).strip()[:4096],
        },
        "sample_hashes": sample_hashes,
        "initialization_seconds": {
            "native_engine": native_initialization,
            "hybrid_codec_and_huffman_build": hybrid_initialization,
        },
        "peak_rss_bytes_process": peak_rss_kib * 1024,
        "max_temporary_c_buffers_bytes_per_huffman_call": 6_200_000,
        "results": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=positive_int, default=3)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results_hybrid.json"))
    args = parser.parse_args()
    result = run(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, values in result["results"].items():
        print(
            f"{name}: {values['stored_bytes']} bytes, ratio={values['ratio']:.5f}, "
            f"encode={values['encode_median_seconds']:.4f}s, decode={values['decode_median_seconds']:.4f}s"
        )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
