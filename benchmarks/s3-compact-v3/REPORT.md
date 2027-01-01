# S3 Compact V3 — Native Engine, LZ Extended, Streaming and Benchmarks

## Required campaign record

CAMPAIGN=S3_COMPACT_V3
STATUS=IMPLEMENTED_WITH_LIMITATIONS
BRANCH=feat/s3-compact-v3
INITIAL_HEAD=07d6f9e73493db05c4ab21e7deebd80ec758b812
FINAL_HEAD=762317465401fc5f725d05a127619c317fa9ff4a (validated implementation commit; the report-only commit is the PR head)
PR=https://github.com/SamDevlab/s3-language/pull/340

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
| source-s3-1024B.bin | 370.290 | 0.275 | 0.578 | 1347.5x | 0.303 |
| csv-repetitive-1024B.bin | 380.157 | 0.286 | 0.583 | 1328.3x | 0.297 |
| high-entropy-random-1024B.bin | 368.920 | 0.287 | 0.631 | 1285.0x | 0.344 |

The speedup excludes API conversion and process startup. Estimated additional API cost is byte API median minus native pre-expanded kernel median; it is not OS file-I/O time. Native output was byte-identical to interpreted output on all three samples.

## S3C V3 archive results

Complete archive bytes and measured warm in-process medians. Table includes default 4 KiB cases, block-size experiments and three profile cases. Ratio is stored archive bytes divided by original bytes.

| Sample | Block | Profile | Input bytes | Archive bytes | Ratio | Encode s | Decode s | Encode MiB/s | Decode MiB/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| V2-baseline/source-s3-1024B.bin | 4 KiB | balanced | 1,024 | 224 | 21.88% | 0.0080 | 0.0108 | 0.12 | 0.09 |
| V2-baseline/csv-repetitive-1024B.bin | 4 KiB | balanced | 1,024 | 377 | 36.82% | 0.0082 | 0.0107 | 0.12 | 0.09 |
| V2-baseline/high-entropy-random-1024B.bin | 4 KiB | balanced | 1,024 | 1,137 | 111.04% | 0.0064 | 0.0104 | 0.15 | 0.09 |
| V2-baseline/json-structured-1024B.bin | 4 KiB | balanced | 1,024 | 240 | 23.44% | 0.0091 | 0.0105 | 0.11 | 0.09 |
| V2-baseline/source-s3-16384B.bin | 4 KiB | balanced | 16,384 | 705 | 4.30% | 0.0139 | 0.0117 | 1.12 | 1.34 |
| V2-baseline/high-entropy-random-16384B.bin | 4 KiB | balanced | 16,384 | 16,546 | 100.99% | 0.0085 | 0.0115 | 1.83 | 1.36 |
| V2-baseline/source-s3-65536B.bin | 4 KiB | balanced | 65,536 | 2,349 | 3.58% | 0.0330 | 0.0144 | 1.90 | 4.35 |
| V2-baseline/high-entropy-random-65536B.bin | 4 KiB | balanced | 65,536 | 65,890 | 100.54% | 0.0150 | 0.0146 | 4.16 | 4.29 |
| V3/far-match-1048576B.bin | 4 KiB | balanced | 1,048,576 | 1,052,762 | 100.40% | 0.1361 | 0.0690 | 7.35 | 14.49 |
| V3/far-match-262144B.bin | 4 KiB | balanced | 262,144 | 263,257 | 100.42% | 0.0380 | 0.0251 | 6.57 | 9.95 |
| V3/high-entropy-random-1048576B.bin | 4 KiB | balanced | 1,048,576 | 1,052,772 | 100.40% | 0.1408 | 0.0648 | 7.10 | 15.43 |
| V3/high-entropy-random-262144B.bin | 4 KiB | balanced | 262,144 | 263,267 | 100.43% | 0.0377 | 0.0251 | 6.62 | 9.96 |
| V3/structured-text-1048576B.bin | 4 KiB | balanced | 1,048,576 | 49,607 | 4.73% | 0.4010 | 0.0523 | 2.49 | 19.11 |
| V3/structured-text-262144B.bin | 4 KiB | balanced | 262,144 | 12,471 | 4.76% | 0.1100 | 0.0209 | 2.27 | 11.95 |
| V3/window-distance-16384B.bin | 4 KiB | balanced | 16,384 | 16,542 | 100.96% | 0.0080 | 0.0115 | 1.96 | 1.35 |
| V3/structured-text-1048576B.bin | 4 KiB | fast | 1,048,576 | 49,607 | 4.73% | 0.4043 | 0.0510 | 2.47 | 19.60 |
| V3/structured-text-1048576B.bin | 16 KiB | fast | 1,048,576 | 30,714 | 2.93% | 0.3839 | 0.0432 | 2.60 | 23.15 |
| V3/structured-text-1048576B.bin | 64 KiB | fast | 1,048,576 | 25,894 | 2.47% | 0.3724 | 0.0416 | 2.69 | 24.02 |
| V3/structured-text-1048576B.bin | 256 KiB | fast | 1,048,576 | 24,690 | 2.35% | 0.3593 | 0.0413 | 2.78 | 24.21 |
| V3/structured-text-1048576B.bin | 1024 KiB | fast | 1,048,576 | 24,395 | 2.33% | 0.3676 | 0.0395 | 2.72 | 25.30 |
| V3/window-distance-16384B.bin | 16 KiB | fast | 16,384 | 16,494 | 100.67% | 0.0210 | 0.0115 | 0.74 | 1.36 |
| V3/window-distance-16384B.bin | 16 KiB | balanced | 16,384 | 8,558 | 52.23% | 0.0173 | 0.0113 | 0.90 | 1.38 |
| V3/window-distance-16384B.bin | 16 KiB | extreme | 16,384 | 8,558 | 52.23% | 0.0172 | 0.0118 | 0.91 | 1.33 |

## Block size and profile experiments

The structured sample uses the same 1 MiB input at each block size. Larger blocks improved archive size in this sample but increased peak worker memory. The window-distance sample isolates search-profile behavior.

| Block | Archive bytes | Ratio | Encode s | Decode s | Encode MiB/s | Decode MiB/s | Peak RSS KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 49,607 | 4.73% | 0.4010 | 0.0523 | 2.49 | 19.11 | 10,004 |
| 4 KiB | 49,607 | 4.73% | 0.4043 | 0.0510 | 2.47 | 19.60 | 9,812 |
| 16 KiB | 30,714 | 2.93% | 0.3839 | 0.0432 | 2.60 | 23.15 | 12,872 |
| 64 KiB | 25,894 | 2.47% | 0.3724 | 0.0416 | 2.69 | 24.02 | 13,572 |
| 256 KiB | 24,690 | 2.35% | 0.3593 | 0.0413 | 2.78 | 24.21 | 16,564 |
| 1024 KiB | 24,395 | 2.33% | 0.3676 | 0.0395 | 2.72 | 25.30 | 24,128 |

| Profile | Window / candidates | Archive bytes | Encode s | First decision reason |
|---|---|---:|---:|---|
| FAST | 4 KiB / 4 | 16,494 | 0.0210 | neither_codec_reduced_payload_size |
| BALANCED | 32 KiB / 16 | 8,558 | 0.0173 | lz_extended_is_smallest_compressed_result |
| EXTREME | 65,535 B / 64 | 8,558 | 0.0172 | lz_extended_is_smallest_compressed_result |

On this synthetic profile sample, FAST emits RAW while BALANCED and EXTREME find the longer-distance pattern. BALANCED and EXTREME tie in compressed size here; no universal profile winner is inferred.

## Selected competitor results by sample

Each row records complete output bytes, ratio, median encode/decode throughput in MiB/s and hash verification. ZIP is in-process Python; other tools use their CLI. All six cases were verified after decompression. These are selected samples and process models, not a general ranking.

| Sample | Tool / format | Output bytes | Ratio | Encode MiB/s | Decode MiB/s | SHA-256 |
|---|---|---:|---:|---:|---:|---|
| V2-baseline/source-s3-1024B.bin | ZIP/DEFLATE-6 | 230 | 22.46% | 0.41 | 0.16 | ok |
| V2-baseline/source-s3-1024B.bin | zstd | 102 | 9.96% | 0.09 | 0.07 | ok |
| V2-baseline/source-s3-1024B.bin | brotli | 87 | 8.50% | 0.09 | 0.07 | ok |
| V2-baseline/source-s3-1024B.bin | lz4 | 122 | 11.91% | 0.06 | 0.09 | ok |
| V2-baseline/source-s3-1024B.bin | 7z | 248 | 24.22% | 0.04 | 0.03 | ok |
| V2-baseline/high-entropy-random-16384B.bin | ZIP/DEFLATE-6 | 16,547 | 100.99% | 5.45 | 2.51 | ok |
| V2-baseline/high-entropy-random-16384B.bin | zstd | 16,398 | 100.09% | 1.41 | 1.15 | ok |
| V2-baseline/high-entropy-random-16384B.bin | brotli | 16,389 | 100.03% | 1.40 | 1.14 | ok |
| V2-baseline/high-entropy-random-16384B.bin | lz4 | 16,403 | 100.12% | 1.01 | 1.33 | ok |
| V2-baseline/high-entropy-random-16384B.bin | 7z | 16,558 | 101.06% | 0.55 | 0.55 | ok |
| V2-baseline/source-s3-65536B.bin | ZIP/DEFLATE-6 | 401 | 0.61% | 21.15 | 8.70 | ok |
| V2-baseline/source-s3-65536B.bin | zstd | 104 | 0.16% | 5.45 | 4.61 | ok |
| V2-baseline/source-s3-65536B.bin | brotli | 89 | 0.14% | 5.84 | 4.39 | ok |
| V2-baseline/source-s3-65536B.bin | lz4 | 375 | 0.57% | 3.86 | 5.22 | ok |
| V2-baseline/source-s3-65536B.bin | 7z | 315 | 0.48% | 2.17 | 2.17 | ok |
| V3/structured-text-262144B.bin | ZIP/DEFLATE-6 | 1,133 | 0.43% | 62.22 | 33.32 | ok |
| V3/structured-text-262144B.bin | zstd | 108 | 0.04% | 21.07 | 16.89 | ok |
| V3/structured-text-262144B.bin | brotli | 79 | 0.03% | 21.76 | 16.47 | ok |
| V3/structured-text-262144B.bin | lz4 | 1,135 | 0.43% | 15.56 | 20.16 | ok |
| V3/structured-text-262144B.bin | 7z | 349 | 0.13% | 7.16 | 8.39 | ok |
| V3/high-entropy-random-1048576B.bin | ZIP/DEFLATE-6 | 1,049,058 | 100.05% | 32.90 | 90.41 | ok |
| V3/high-entropy-random-1048576B.bin | zstd | 1,048,613 | 100.00% | 61.39 | 55.54 | ok |
| V3/high-entropy-random-1048576B.bin | brotli | 1,048,581 | 100.00% | 38.76 | 53.63 | ok |
| V3/high-entropy-random-1048576B.bin | lz4 | 1,048,595 | 100.00% | 52.32 | 65.27 | ok |
| V3/high-entropy-random-1048576B.bin | 7z | 1,048,813 | 100.02% | 9.96 | 28.50 | ok |
| V3/far-match-1048576B.bin | ZIP/DEFLATE-6 | 1,049,038 | 100.04% | 32.85 | 86.57 | ok |
| V3/far-match-1048576B.bin | zstd | 1,015,858 | 96.88% | 61.05 | 56.17 | ok |
| V3/far-match-1048576B.bin | brotli | 1,015,848 | 96.88% | 31.55 | 46.25 | ok |
| V3/far-match-1048576B.bin | lz4 | 1,019,945 | 97.27% | 52.15 | 52.52 | ok |
| V3/far-match-1048576B.bin | 7z | 1,016,765 | 96.97% | 10.74 | 26.54 | ok |

Across these selected samples, Brotli produced the smallest observed output (79 bytes for the 256 KiB structured sample); S3C's best block-size experiment produced 24,395 bytes for the 1 MiB structured input. Zstandard reached 61.39 MiB/s encode on the 1 MiB high-entropy sample; ZIP reached 90.41 MiB/s decode on that sample. Results vary by dataset, format framing, tool settings and process model.

## Entropy investigation

The canonical Huffman research prototype encoded S3 LZ token bytes and decoded them with matching tables. It is a Python research prototype, not part of S3C; no native Huffman codec ID is added in V3. Complete prototype output size includes its sparse code-length table. rANS figures are lower bounds plus assumed table/state bytes, not output of an implemented encoder.

| Input | LZ Extended bytes | Huffman complete bytes (delta vs LZ) | Python Huffman encode/decode s | rANS estimated complete lower bound |
|---|---:|---:|---:|---:|
| source-s3-1024B.bin | 121 | 180 (-59) | 0.000121 / 0.000136 | 184 |
| structured-text-262144B.bin | 6,133 | 1,682 (+4,451) | 0.001043 / 0.002312 | 1,428 |
| far-match-262144B.bin | 232,124 | 232,538 (-414) | 0.059768 / 0.299805 | 232,407 |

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
