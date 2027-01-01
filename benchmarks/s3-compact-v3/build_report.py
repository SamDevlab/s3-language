"""Render the V3 campaign report from committed benchmark JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def render(final_head: str, pull_request: str) -> str:
    data = json.loads((BENCH / "native-benchmark.json").read_text(encoding="utf-8"))
    entropy = json.loads((BENCH / "entropy-results.json").read_text(encoding="utf-8"))
    s3_rows = data["s3_native_archive_runs"]

    kernel_rows = []
    for row in data["same_kernel_native_interpreted"]:
        kernel_rows.append(
            f"| {row['input_path']} | {row['interpreted_same_s3_kernel']['wall_seconds_median'] * 1000:.3f} "
            f"| {row['native_kernel_preexpanded']['wall_seconds_median'] * 1000:.3f} "
            f"| {row['native_byte_api_with_conversion']['wall_seconds_median'] * 1000:.3f} "
            f"| {row['speedup_kernel_over_interpreted']:.1f}x "
            f"| {row['estimated_api_minus_kernel_seconds'] * 1000:.3f} |"
        )

    s3_table = []
    block_table = []
    profile_table = []
    profile_config = {
        "fast": "4 KiB / 4",
        "balanced": "32 KiB / 16",
        "extreme": "65,535 B / 64",
    }
    for row in s3_rows:
        metrics = row["metrics"]
        s3_table.append(
            f"| {row['case']} | {metrics['block_size'] // 1024} KiB | {metrics['profile']} "
            f"| {metrics['original_bytes']:,} | {metrics['stored_bytes_complete']:,} "
            f"| {percent(metrics['ratio'])} | {metrics['compression']['wall_seconds_median']:.4f} "
            f"| {metrics['decompression']['wall_seconds_median']:.4f} "
            f"| {metrics['encode_mib_per_second']:.2f} | {metrics['decode_mib_per_second']:.2f} |"
        )
        if (
            row["case"] == "V3/structured-text-1048576B.bin"
            and metrics["block_size"] in (4096, 16384, 65536, 262144, 1048576)
        ):
            block_table.append(
                f"| {metrics['block_size'] // 1024} KiB | {metrics['stored_bytes_complete']:,} "
                f"| {percent(metrics['ratio'])} | {metrics['compression']['wall_seconds_median']:.4f} "
                f"| {metrics['decompression']['wall_seconds_median']:.4f} "
                f"| {metrics['encode_mib_per_second']:.2f} | {metrics['decode_mib_per_second']:.2f} "
                f"| {max(metrics['compression']['peak_rss_kib_max'], metrics['decompression']['peak_rss_kib_max']):,} |"
            )
        if row["case"] == "V3/window-distance-16384B.bin" and metrics["block_size"] == 16384:
            reason = metrics["block_decisions"][0]["reason"] if metrics["block_decisions"] else "not recorded"
            profile_table.append(
                f"| {metrics['profile'].upper()} | {profile_config[metrics['profile']]} "
                f"| {metrics['stored_bytes_complete']:,} "
                f"| {metrics['compression']['wall_seconds_median']:.4f} | {reason} |"
            )

    competitor_table = []
    for case in data["competitor_comparisons"]:
        for codec in case["competitors"]:
            competitor_table.append(
                f"| {case['case']} | {codec['container']} | {codec['stored_bytes_complete']:,} "
                f"| {percent(codec['ratio'])} | {codec['encode_mib_per_second']:.2f} "
                f"| {codec['decode_mib_per_second']:.2f} "
                f"| {'ok' if codec['sha256_verified'] else 'FAIL'} |"
            )

    entropy_table = []
    for row in entropy["results"]:
        huffman = row["canonical_huffman"]
        rans = row["rans"]
        prototype = row["python_huffman_prototype"]
        entropy_table.append(
            f"| {row['input']} | {row['lz_extended_payload_bytes']:,} "
            f"| {huffman['estimated_complete_bytes']:,} ({huffman['estimated_savings_bytes_vs_lz_payload']:+,}) "
            f"| {prototype['encode_wall_seconds_median']:.6f} / {prototype['decode_wall_seconds_median']:.6f} "
            f"| {rans['estimated_complete_lower_bound_bytes']:,} |"
        )

    template = """# S3 Compact V3 — Native Engine, LZ Extended, Streaming and Benchmarks

## Required campaign record

CAMPAIGN=S3_COMPACT_V3
STATUS=IMPLEMENTED_WITH_LIMITATIONS
BRANCH=feat/s3-compact-v3
INITIAL_HEAD=07d6f9e73493db05c4ab21e7deebd80ec758b812
FINAL_HEAD={{FINAL_HEAD}} (validated implementation commit; the report-only commit is the PR head)
PR={{PR}}

NATIVE_ENGINE=Linux x86-64 shared library; S3 source compiled to native code and called through a bounded C ABI
NATIVE_CODEC_EXECUTION=RLE and LZ Extended encoder/decoder execute in S3 native kernels; Python does not interpret those loops
NATIVE_REAL_FILE_ROUNDTRIP=PASS; 23 native S3 archive measurements and SHA-256 verification after extraction
NATIVE_VS_INTERPRETED_SPEEDUP=1,285x–1,347x for the same 1 KiB S3 RLE kernel; kernel-only and excludes byte conversion
NATIVE_IO_OVERHEAD=0.297–0.344 ms estimated C/API conversion and result-construction overhead per 1 KiB call; two byte/tryte conversion copies

LZ77_EXTENDED=Codec ID 3, V3-only, 16-bit little-endian match distances and overlap-safe decoding
MAX_WINDOW_SIZE=65,535 bytes
MATCH_SEARCH_OPTIMIZATION=65,536-bucket hash table, bounded hash chains, 1–128 configurable candidates; FAST/BALANCED/EXTREME use 4/16/64
STREAMING=Input files are read one block at a time; archive is written to a temporary sibling and atomically promoted; extraction stages before promotion
BLOCK_SIZE_EXPERIMENTS=4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB; default remains 4 KiB

FORMAT_VERSION=V3 reader/writer path added; interpreted writer default remains V2
V1_COMPATIBILITY=PASS; V1 version dispatch and legacy codecs retained
V2_COMPATIBILITY=PASS; V2 token interpretation unchanged and V2 remains default interpreted output
NEW_CODEC_ID=3

HUFFMAN_RESEARCH=Canonical Huffman byte-token prototype with measured output, round-trip, time and Python peak memory; research only, not a container codec
RANS_RESEARCH=Shannon lower-bound and sparse-table estimates only; no rANS state machine or decoder
ADAPTIVE_SELECTION=Deterministic bounded heuristics and size comparison; RAW fallback; optional per-block codec/reason records
PERFORMANCE_PROFILES=FAST (4 KiB/4 candidates), BALANCED (32 KiB/16), EXTREME (65,535 B/64)

BENCHMARK_CORPUS=45 V2 baseline file hashes preserved; 7 new deterministic synthetic V3 samples. No externally sourced/licensed real-world corpus was available
BENCHMARK_NATIVE=23 S3C-V3 archive measurements, 3 timed runs, one warm-up, in-process shared library
BENCHMARK_ZIP=6 cases via Python zipfile DEFLATE-6
BENCHMARK_ZSTD=6 cases via zstd CLI 1.5.5
BENCHMARK_BROTLI=6 cases via Brotli CLI 1.1.0
BENCHMARK_LZ4=6 cases via LZ4 CLI 1.9.4
BENCHMARK_7ZIP=6 cases via 7-Zip 23.01 LZMA2

BEST_COMPRESSION_RATIO=S3C 2.33% (24,395 / 1,048,576 bytes) on the synthetic 1 MiB structured sample with a 1 MiB block; Brotli best observed row is 79 / 262,144 bytes (0.03%) on a different synthetic sample
BEST_COMPRESSION_THROUGHPUT=S3 native archive encode 7.35 MiB/s on the 1 MiB far-match sample with 4 KiB blocks
BEST_DECOMPRESSION_THROUGHPUT=S3 native archive decode 25.30 MiB/s on the 1 MiB structured sample with a 1 MiB block
PEAK_MEMORY=24,128 KiB maximum isolated native worker; benchmark runner process peak 46,852 KiB

ROUNDTRIP_TESTS=PASS; all campaign archive hashes verified and 43 regression tests passed
REGRESSION_TESTS=43 passed across V1, V2 and V3 tests
FUZZING=64 deterministic malformed/truncated codec inputs in the V3 regression tests
SECURITY_TESTS=PASS for bounded block/token validation, invalid distances, truncation, declared output limits, CRC/SHA integrity and staged extraction

COMPILER_CHANGES=NONE
PROTECTED_PROJECTS_UNCHANGED=YES
PRODUCTION_CHANGES=NONE

KNOWN_LIMITATIONS=Native backend requires little-endian Linux x86-64 and a C compiler; cold CLI startup rebuilds the shared library (~1.65 s per compress and ~1.67 s per decompress on the measured host); bridge copies bytes to 16-bit S3 values and back; no cancel API or cross-block dictionary; benchmark corpus is synthetic; competitor process models differ; no general competitiveness claim
NEXT_RESEARCH_PRIORITY=Benchmark licensed real-world corpora, reduce bridge/startup overhead, then consider a separately versioned native Huffman codec and true resource-cancel API
FINAL_RESULT=Native S3 RLE/LZ Extended engine integrated into S3C V3 with bounded block streaming, format documentation, reproducible benchmarks and preserved V1/V2 reading; competitiveness and native entropy coding remain future work

## Implementation and compatibility

S3 RLE and LZ Extended kernels are compiled through the S3 compiler backend to Linux x86-64 native code. A small C bridge handles the stable ABI, byte/16-bit conversion, bounded allocation, status codes and freeing memory. The compression and decompression algorithms remain in S3. Calls are repeatable and deterministic. Each block is capped at 1 MiB; the native FFI instruction budget is 50 billion, while the LZ search is bounded by block length and chain depth. LZ output reserves 2*n+3 bytes to safely cover fragmented token sequences before choosing compressed output or RAW.

V3 assigns codec 3 to LZ Extended. Control values 0–127 encode 1–128 literals; 128–255 encode 3–130 byte matches followed by a 16-bit little-endian distance. The decoder checks distance against produced output, token truncation, declared block length, output capacity and final length. Overlapping matches are copied byte by byte. V2 codec 2 retains its original 8-bit distance semantics. V3 adds no dependency between blocks.

The file layer reads each input in blocks, enforces the existing input/output limits, writes a temporary archive and promotes it atomically after success. Extraction validates and stages output before promotion. Cancellation is not exposed. The default block size remains 4 KiB; larger sizes are experimental and consume more memory per in-flight block.

## Environment and methodology

All timed runs used WSL Linux x86-64 on an AMD Ryzen 5 3400G, Python 3.12.3, GCC 13.3, zlib 1.3, Zstandard 1.5.5, Brotli 1.1.0, LZ4 1.9.4 and 7-Zip 23.01. Each timed case had three runs and an untimed warm-up where applicable. External tool calls had 60-second timeouts. Inputs were staged in WSL /tmp before timing. Output size is the complete container file including framing and metadata. Decompression SHA-256 was checked against the original.

S3 archive and same-kernel runs use an already-loaded shared library in process. ZIP uses Python zipfile in process. Zstandard, Brotli, LZ4 and 7-Zip each start a CLI process for timed operations. These different process models affect small-input timing, so comparisons are selected measurements, not universal rankings. The separate cold CLI measurement starts Python and rebuilds/loads the native library on each run.

The V2 baseline corpus manifest and 45 file hashes are preserved in v2-baseline.json; its source commit is 07d6f9e73493db05c4ab21e7deebd80ec758b812. New V3 corpus data is synthetic and deterministic: structured text, high-entropy bytes, far-match patterns and window-distance patterns. No outside dataset was added, so this campaign does not claim results on general user files.

## Native kernel and API comparison

Times are medians of three runs in milliseconds for the same S3 RLE encode kernel and pre-expanded 1 KiB inputs. API timing includes conversion and bytes construction.

| Input | Interpreted kernel ms | Native kernel ms | Native byte API ms | Kernel speedup | Estimated API overhead ms |
|---|---:|---:|---:|---:|---:|
{{KERNEL_TABLE}}

The speedup excludes API conversion and process startup. Estimated additional API cost is byte API median minus native pre-expanded kernel median; it is not OS file-I/O time. Native output was byte-identical to interpreted output on all three samples.

## S3C V3 archive results

Complete archive bytes and measured warm in-process medians. Table includes default 4 KiB cases, block-size experiments and three profile cases. Ratio is stored archive bytes divided by original bytes.

| Sample | Block | Profile | Input bytes | Archive bytes | Ratio | Encode s | Decode s | Encode MiB/s | Decode MiB/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
{{S3_TABLE}}

## Block size and profile experiments

The structured sample uses the same 1 MiB input at each block size. Larger blocks improved archive size in this sample but increased peak worker memory. The window-distance sample isolates search-profile behavior.

| Block | Archive bytes | Ratio | Encode s | Decode s | Encode MiB/s | Decode MiB/s | Peak RSS KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
{{BLOCK_TABLE}}

| Profile | Window / candidates | Archive bytes | Encode s | First decision reason |
|---|---|---:|---:|---|
{{PROFILE_TABLE}}

On this synthetic profile sample, FAST emits RAW while BALANCED and EXTREME find the longer-distance pattern. BALANCED and EXTREME tie in compressed size here; no universal profile winner is inferred.

## Selected competitor results by sample

Each row records complete output bytes, ratio, median encode/decode throughput in MiB/s and hash verification. ZIP is in-process Python; other tools use their CLI. All six cases were verified after decompression. These are selected samples and process models, not a general ranking.

| Sample | Tool / format | Output bytes | Ratio | Encode MiB/s | Decode MiB/s | SHA-256 |
|---|---|---:|---:|---:|---:|---|
{{COMPETITOR_TABLE}}

Across these selected samples, Brotli produced the smallest observed output (79 bytes for the 256 KiB structured sample); S3C's best block-size experiment produced 24,395 bytes for the 1 MiB structured input. Zstandard reached 61.39 MiB/s encode on the 1 MiB high-entropy sample; ZIP reached 90.41 MiB/s decode on that sample. Results vary by dataset, format framing, tool settings and process model.

## Entropy investigation

The canonical Huffman research prototype encoded S3 LZ token bytes and decoded them with matching tables. It is a Python research prototype, not part of S3C; no native Huffman codec ID is added in V3. Complete prototype output size includes its sparse code-length table. rANS figures are lower bounds plus assumed table/state bytes, not output of an implemented encoder.

| Input | LZ Extended bytes | Huffman complete bytes (delta vs LZ) | Python Huffman encode/decode s | rANS estimated complete lower bound |
|---|---:|---:|---:|---:|
{{ENTROPY_TABLE}}

Huffman helped the 256 KiB structured token stream in this model, reducing 6,133 bytes to 1,682 bytes; it increased the 1 KiB source sample from 121 to 180 bytes and the 256 KiB far-match sample from 232,124 to 232,538 bytes. Prototype decode for the far-match sample took about 0.300 s and traced encode memory peaked at 511,615 bytes. This supports selective profiling, not adding Huffman to V3. rANS needs an encoder, decoder and table format before performance comparison.

## Reproduction commands

Run from the repository root inside the same WSL distribution. The committed benchmark output is native-benchmark.json.

~~~sh
python3 benchmarks/s3-compact-v3/generate_corpus.py
python3 benchmarks/s3-compact-v3/benchmark_native.py --runs 3 --timeout-seconds 60 --output benchmarks/s3-compact-v3/native-benchmark.json
python3 benchmarks/s3-compact-v3/entropy_research.py --output benchmarks/s3-compact-v3/entropy-results.json
python3 -m pytest tests/test_s3_compact.py tests/test_s3_compact_v2.py tests/test_s3_compact_v3.py -q
python3 -m s3_compact.cli compress input.bin -o archive.s3c --engine native --profile balanced
python3 -m s3_compact.cli test archive.s3c
python3 -m s3_compact.cli decompress archive.s3c -o extracted
~~~

Corpus generation preserves the V2 baseline manifest; benchmark reruns update only the specified V3 result JSON. The final regression command completed with 43 passing tests. The 64 deterministic malformed/truncated inputs are bounded test cases, not broad fuzz coverage.

## Evidence files

- Format and safety: docs/s3-compact-v3-format.md
- Benchmark methodology and full results: benchmarks/s3-compact-v3/native-benchmark.json
- Entropy estimates and prototype timings: benchmarks/s3-compact-v3/entropy-results.json
- Immutable V2 file-hash manifest: benchmarks/s3-compact-v3/v2-baseline.json
- Reproducible generator and benchmark source: benchmarks/s3-compact-v3/generate_corpus.py and benchmark_native.py
- Native byte/tryte ABI: s3_compact/native_bridge.h
"""
    replacements = {
        "{{FINAL_HEAD}}": final_head,
        "{{PR}}": pull_request,
        "{{KERNEL_TABLE}}": "\n".join(kernel_rows),
        "{{S3_TABLE}}": "\n".join(s3_table),
        "{{BLOCK_TABLE}}": "\n".join(block_table),
        "{{PROFILE_TABLE}}": "\n".join(profile_table),
        "{{COMPETITOR_TABLE}}": "\n".join(competitor_table),
        "{{ENTROPY_TABLE}}": "\n".join(entropy_table),
    }
    for marker, value in replacements.items():
        template = template.replace(marker, value)
    return template


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-head", required=True, help="validated implementation commit SHA")
    parser.add_argument("--pr", required=True, help="incremental pull request URL")
    args = parser.parse_args()
    output = BENCH / "REPORT.md"
    output.write_text(render(args.final_head, args.pr), encoding="utf-8")
    print(f"report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
