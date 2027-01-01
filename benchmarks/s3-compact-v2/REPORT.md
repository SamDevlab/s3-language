# S3 Compact V2 campaign report

## Campaign summary

```text
CAMPAIGN=S3_COMPACT_V2
STATUS=IMPLEMENTED_AND_TARGETED_VALIDATION_PASSED
BRANCH=feat/s3-compact-v2
INITIAL_HEAD=9cf6a433b29b552c631949d7cade46fbd2fa5dac (V1 feature commit; branch later rebased onto V1 newline-fix commit 590427723ac18e63bca34f9149926e1f42d4c168)
PR=https://github.com/SamDevlab/s3-language/pull/339
RUNTIME_PROFILING=Windows Python 3.11.9: 3-run RLE V1 baseline and optimized RLE at 76 B/1 KiB; one bounded 16 KiB run; 64 KiB inconclusive
BOTTLENECK_IDENTIFIED=Python reference IR interpreter dispatch per S3 loop operation; codec algorithm itself is not dominant
RUNTIME_OPTIMIZATION=Removed the RLE per-byte can_extend_run helper and added early RAW termination; measured 1.86x (76 B) and 1.65x (1 KiB) faster encode than V1 baseline
S3_NATIVE_EXECUTION=Linux x86-64 WSL: native cc build and S3-level RLE/LZ77 round-trip smoke both passed; not a performance comparison
PYTHON_BRIDGE_OVERHEAD=At 1 KiB: DynamicBytes input conversion 3.9 us, output copy 1.2 us, cached codec init 8.1 us; IR/codec dominated
RLE_STATUS=Lossless S3 RLE retained; V2 RLE loop optimized and V1 RLE-only corpus baseline measured
LZ77_ENCODER=Implemented in s3_compact/lz77.s3; deterministic one-candidate hash table, configurable 1..255 byte window, RAW fallback
LZ77_DECODER=Implemented in S3; validates literal/match bounds, overlap, distance, and exact output size
CODEC_SELECTION=V2 compares RLE and LZ77 payload sizes within a configurable 4 KiB analysis cap; outside the cap it stores RAW
FORMAT_VERSION=V2 writer; V1/V2 readers; codec 2 is LZ77 and is forbidden by V1 headers
V1_BACKWARD_COMPATIBILITY=V1 RLE fixture reads and verifies; V1 rejects codec 2
CORPUS_STATUS=Deterministic synthetic license-free corpus, 1/16/64 KiB categories plus multifile projects; 1 KiB suite complete 12/12
BENCHMARK_RLE=V1 actual RLE and V2 RLE-only tables below; 3-run medians
BENCHMARK_LZ77=V2 S3 LZ77-only and adaptive tables below; 3-run medians
BENCHMARK_ZSTD=Unavailable (executable not installed)
BENCHMARK_BROTLI=Unavailable (executable not installed)
BENCHMARK_7ZIP=Unavailable (executable not installed)
BEST_COMPRESSION_RESULT=88.18% reduction, 121 B archive from 1 KiB repeated-byte input (V1 RLE and V2 adaptive/RLE tie)
FASTEST_COMPRESSION_RESULT=ZIP/DEFLATE-6 on repetitive CSV: 0.001421 s median (1 KiB corpus)
FASTEST_DECOMPRESSION_RESULT=ZIP/DEFLATE-6 on structured JSON: 0.001228 s median (1 KiB corpus)
MEMORY_RESULTS=Per-codec memory not measured; profile worker peak RSS was about 31 MiB including Python and loaded modules
ROUNDTRIP_TESTS=24 targeted tests passed, including S3 and archive round trips
REGRESSION_TESTS=24 passed: tests/test_s3_compact.py plus tests/test_s3_compact_v2.py
FUZZING=64 deterministic bounded malformed-token decoder cases; no open-ended fuzz claim
SECURITY_TESTS=Truncation, malformed tokens, output limits, path traversal/collisions, V1/V2 codec gating, CRC/SHA and staged extraction tests
COMPILER_CHANGES=NONE; S3 Compact still invokes the compiler's private _execute_function bridge
PROTECTED_PROJECTS_UNCHANGED=YES; V2 work isolated to feat/s3-compact-v2 worktree
PRODUCTION_CHANGES=NONE
NEXT_RESEARCH_PRIORITY=Reduce Python IR-emulator dispatch cost or add a stable public S3 function invocation boundary; then profile/accelerate LZ77 match search
FINAL_RESULT=V2 format, S3 LZ77, adaptive selection and reproducible measurements implemented; correctness validated, while hosted interpreter remains the dominant performance limit
```

The requested V1 reference commit was `9cf6a433`. The V2 branch was first cut there, then rebased onto `59042772`, which repairs the six V1 Python module endings already present in the upstream feature branch. The V1 worktree remained separate and clean during V2 implementation.

## Runtime profiling

Windows-host profiling ran untraced phase timings in fresh child processes; each size had its own timeout. RLE timings use 3-run medians except the explicit 16 KiB one-run diagnostic. The Python RLE implementation is diagnostic only; product encoding and decoding loops remain S3.

| Input | V1 RLE encode | V2 RLE encode | Encode speedup | V1 RLE decode | V2 RLE decode | Python diagnostic RLE encode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 76 B | 0.0427 | 0.0230 | 1.86x | 0.0074 | 0.0072 | 0.000038 |
| 1024 B | 0.4761 | 0.2888 | 1.65x | 0.1007 | 0.0889 | 0.000595 |
| 16384 B | inconclusive (>12 s for 3-run profile) | 5.4707 | n/a | inconclusive | 1.5633 | 0.010877 |
| 64 KiB | timeout (>12 s) | timeout (>12 s) | n/a | timeout | timeout | not run |

At 76 bytes, `_execute_function` accounted for 79 calls in the V1 profile versus 4 calls for the optimized 76-byte profile. At 1 KiB, the V1 profile recorded 1,027 calls. The optimized profiler deliberately caps cProfile's sample at 76 bytes to prevent the profiler itself from distorting or timing out the 1 KiB case.

At 1 KiB, cold compilation took 0.1218 s in the V1 baseline and 0.1057 s in the optimized run; cached initialization was 11.3 us and 8.1 us, respectively. For the optimized profile, conversion to `DynamicBytes` was 3.9 us, the prepared 76-byte IR+S3 loop was 21.5 ms, result copying 1.2 us, CRC-32 1.1 us, SHA-256 2.4 us, and host-only raw archive compression/decompression 5.4/9.0 ms. These separate phases show that emulator dispatch dominates; hashing, bridge copies and framing are not the bottleneck. The same 1 KiB RLE encode took 0.000595 s in the Python diagnostic reference, about 485 times faster than the S3 IR execution.

A separate single-cold-sample decomposition was captured under WSL2 Linux/Python 3.12.3 (not mixed with the Windows timings above):

| Compile phase | 76 B source | 1 KiB source |
| --- | ---: | ---: |
| Parsing and syntax specialization | 0.1125 | 0.0439 |
| Semantic analysis | 0.0094 | 0.0069 |
| IR lowering and optimization | 0.0499 | 0.0509 |
| Assembly generation | 0.0370 | 0.0375 |
| Other compile orchestration and validation | 0.0024 | 0.0023 |
| Total cold compile pipeline | 0.2112 | 0.1415 |

This compile-phase split is one cold sample per worker and exhibits host scheduling/cache variance; the 76 B and 1 KiB values are not treated as speed comparisons. `compile_source` is decomposed at its current pipeline boundaries: parsing/specialization, semantic analysis, lowering plus optimization, assembly generation, and orchestration/validation remainder.

The existing O1 IR optimizer was measured before the loop change and regressed RLE encode by 15.5% at 76 B and 31.6% at 1 KiB, so it was not enabled. At 16 KiB, one optimized S3 run encoded in 5.4707 s and decoded in 1.5633 s; the Python RLE diagnostic encoded in 0.010877 s. Repeated 16 KiB and 64 KiB profile runs exceeded the configured 12 s timeouts and are recorded as inconclusive.

## Corpus benchmark results

Measurements below are 3-run medians on WSL2 Linux x86-64, Python 3.12.3, zlib 1.3, 8 logical CPUs. Compression/decompression timings include archive I/O and codec execution but exclude CLI startup for single-file measurements. Archive bytes include each format's framing. The V1 row uses the actual V1 code and V1 frame at commit `59042772`; V2 RLE-only, LZ77-only and adaptive use V2 framing. Negative reduction means the archive is larger than the input. SHA-256 round-trip verification passed for every completed row.

| Corpus case (1 KiB target) | Codec | Archive B | Reduction | Encode s | Decode s | Encode MiB/s | Decode MiB/s | SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| text-bilingual | S3C V1 RLE | 1132 | -10.5% | 0.3811 | 0.0766 | 0.002563 | 0.012741 | yes |
| text-bilingual | S3C-RLE-only | 1132 | -10.5% | 0.2054 | 0.0665 | 0.004755 | 0.014685 | yes |
| text-bilingual | S3C-LZ77-only | 284 | 72.3% | 1.1899 | 0.1994 | 0.000821 | 0.004897 | yes |
| text-bilingual | S3C-V2-adaptive | 284 | 72.3% | 1.2985 | 0.1902 | 0.000752 | 0.005135 | yes |
| text-bilingual | ZIP/DEFLATE-6 | 279 | 72.8% | 0.0024 | 0.0020 | 0.411132 | 0.490834 | yes |
| source-s3 | S3C V1 RLE | 1127 | -10.1% | 0.2964 | 0.0723 | 0.003295 | 0.013508 | yes |
| source-s3 | S3C-RLE-only | 1127 | -10.1% | 0.2368 | 0.0795 | 0.004124 | 0.012280 | yes |
| source-s3 | S3C-LZ77-only | 213 | 79.2% | 1.4134 | 0.3689 | 0.000691 | 0.002647 | yes |
| source-s3 | S3C-V2-adaptive | 213 | 79.2% | 1.2914 | 0.2124 | 0.000756 | 0.004598 | yes |
| source-s3 | ZIP/DEFLATE-6 | 230 | 77.5% | 0.0020 | 0.0015 | 0.491155 | 0.662436 | yes |
| source-python | S3C V1 RLE | 1131 | -10.4% | 0.2784 | 0.0704 | 0.003508 | 0.013871 | yes |
| source-python | S3C-RLE-only | 1131 | -10.4% | 0.2816 | 0.0788 | 0.003468 | 0.012394 | yes |
| source-python | S3C-LZ77-only | 244 | 76.2% | 1.1697 | 0.2010 | 0.000835 | 0.004859 | yes |
| source-python | S3C-V2-adaptive | 244 | 76.2% | 1.5942 | 0.2222 | 0.000613 | 0.004394 | yes |
| source-python | ZIP/DEFLATE-6 | 261 | 74.5% | 0.0016 | 0.0017 | 0.600075 | 0.579459 | yes |
| json-structured | S3C V1 RLE | 1133 | -10.6% | 0.2904 | 0.0678 | 0.003363 | 0.014413 | yes |
| json-structured | S3C-RLE-only | 1133 | -10.6% | 0.2148 | 0.0760 | 0.004546 | 0.012844 | yes |
| json-structured | S3C-LZ77-only | 226 | 77.9% | 1.1550 | 0.1993 | 0.000845 | 0.004900 | yes |
| json-structured | S3C-V2-adaptive | 226 | 77.9% | 1.2176 | 0.1930 | 0.000802 | 0.005061 | yes |
| json-structured | ZIP/DEFLATE-6 | 250 | 75.6% | 0.0019 | 0.0012 | 0.522477 | 0.795570 | yes |
| csv-repetitive | S3C V1 RLE | 1132 | -10.5% | 0.3159 | 0.0750 | 0.003091 | 0.013026 | yes |
| csv-repetitive | S3C-RLE-only | 1132 | -10.5% | 0.2533 | 0.0751 | 0.003856 | 0.012999 | yes |
| csv-repetitive | S3C-LZ77-only | 389 | 62.0% | 1.3554 | 0.2799 | 0.000720 | 0.003490 | yes |
| csv-repetitive | S3C-V2-adaptive | 389 | 62.0% | 1.6590 | 0.2344 | 0.000589 | 0.004166 | yes |
| csv-repetitive | ZIP/DEFLATE-6 | 327 | 68.1% | 0.0014 | 0.0015 | 0.687139 | 0.665732 | yes |
| numeric-structured | S3C V1 RLE | 1136 | -10.9% | 0.2691 | 0.0655 | 0.003628 | 0.014901 | yes |
| numeric-structured | S3C-RLE-only | 1136 | -10.9% | 0.2292 | 0.0605 | 0.004261 | 0.016138 | yes |
| numeric-structured | S3C-LZ77-only | 1136 | -10.9% | 1.4598 | 0.0616 | 0.000669 | 0.015841 | yes |
| numeric-structured | S3C-V2-adaptive | 1136 | -10.9% | 2.0493 | 0.0932 | 0.000477 | 0.010483 | yes |
| numeric-structured | ZIP/DEFLATE-6 | 529 | 48.3% | 0.0015 | 0.0015 | 0.641336 | 0.630366 | yes |
| binary-varied | S3C V1 RLE | 1131 | -10.4% | 0.3405 | 0.0836 | 0.002868 | 0.011687 | yes |
| binary-varied | S3C-RLE-only | 1131 | -10.4% | 0.2097 | 0.0653 | 0.004657 | 0.014963 | yes |
| binary-varied | S3C-LZ77-only | 1051 | -2.6% | 1.5235 | 0.2070 | 0.000641 | 0.004718 | yes |
| binary-varied | S3C-V2-adaptive | 1051 | -2.6% | 1.8424 | 0.2000 | 0.000530 | 0.004883 | yes |
| binary-varied | ZIP/DEFLATE-6 | 661 | 35.4% | 0.0024 | 0.0013 | 0.405448 | 0.737307 | yes |
| highly-repetitive | S3C V1 RLE | 121 | 88.2% | 0.2368 | 0.1072 | 0.004124 | 0.009109 | yes |
| highly-repetitive | S3C-RLE-only | 121 | 88.2% | 0.1563 | 0.0710 | 0.006247 | 0.013758 | yes |
| highly-repetitive | S3C-LZ77-only | 129 | 87.4% | 0.9173 | 0.1809 | 0.001065 | 0.005399 | yes |
| highly-repetitive | S3C-V2-adaptive | 121 | 88.2% | 1.0724 | 0.0702 | 0.000911 | 0.013906 | yes |
| highly-repetitive | ZIP/DEFLATE-6 | 163 | 84.1% | 0.0015 | 0.0015 | 0.661404 | 0.665505 | yes |
| high-entropy-random | S3C V1 RLE | 1137 | -11.0% | 0.3250 | 0.0798 | 0.003005 | 0.012244 | yes |
| high-entropy-random | S3C-RLE-only | 1137 | -11.0% | 0.1909 | 0.0616 | 0.005115 | 0.015857 | yes |
| high-entropy-random | S3C-LZ77-only | 1137 | -11.0% | 1.7052 | 0.0659 | 0.000573 | 0.014814 | yes |
| high-entropy-random | S3C-V2-adaptive | 1137 | -11.0% | 1.7620 | 0.0615 | 0.000554 | 0.015872 | yes |
| high-entropy-random | ZIP/DEFLATE-6 | 1185 | -15.7% | 0.0023 | 0.0012 | 0.426298 | 0.789269 | yes |
| pseudo-random-fixed-seed | S3C V1 RLE | 1142 | -11.5% | 0.3357 | 0.0761 | 0.002909 | 0.012830 | yes |
| pseudo-random-fixed-seed | S3C-RLE-only | 1142 | -11.5% | 0.1997 | 0.0655 | 0.004889 | 0.014904 | yes |
| pseudo-random-fixed-seed | S3C-LZ77-only | 1142 | -11.5% | 1.5378 | 0.0699 | 0.000635 | 0.013974 | yes |
| pseudo-random-fixed-seed | S3C-V2-adaptive | 1142 | -11.5% | 2.1810 | 0.0652 | 0.000448 | 0.014987 | yes |
| pseudo-random-fixed-seed | ZIP/DEFLATE-6 | 1195 | -16.7% | 0.0028 | 0.0013 | 0.353404 | 0.753869 | yes |
| already-compressed-gzip | S3C V1 RLE | 1100 | -11.9% | 0.3102 | 0.0791 | 0.003022 | 0.011847 | yes |
| already-compressed-gzip | S3C-RLE-only | 1100 | -11.9% | 0.1970 | 0.0664 | 0.004758 | 0.014127 | yes |
| already-compressed-gzip | S3C-LZ77-only | 1100 | -11.9% | 1.6645 | 0.0690 | 0.000563 | 0.013583 | yes |
| already-compressed-gzip | S3C-V2-adaptive | 1100 | -11.9% | 2.1112 | 0.0664 | 0.000444 | 0.014119 | yes |
| already-compressed-gzip | ZIP/DEFLATE-6 | 1152 | -17.2% | 0.0027 | 0.0021 | 0.342114 | 0.447092 | yes |

Multifile project smoke: 2011 source bytes across four files, 1740 byte S3C V2 archive, tree SHA-256 verified. Median compress/decompress including CLI startup: 4.2428/1.3519 s. This includes process startup and is not directly comparable to the in-process single-file table.

Zstandard, Brotli, LZ4 and 7-Zip/LZMA2 executables were not installed, so no results are claimed for them. Comparative benchmark RSS was not measured. Separate Windows profile workers reported a process peak working set of about 31 MiB, including Python and loaded compiler modules; it is not a per-codec allocation measurement.

The highest compression was on the repeated-byte case: 121 B from 1,024 B (88.18% reduction), tied by V1 RLE and V2 RLE/adaptive. ZIP was fastest on the measured corpus: 0.0014 s encode on repetitive CSV and 0.0012 s decode on structured JSON. The S3 implementation remains much slower in hosted IR; the purpose of these results is to quantify that gap, not to claim competitive throughput.

## Format, correctness and security

The versioned header, block IDs, and exact LZ77 token encoding are documented in [s3-compact-v2-format.md](../../docs/s3-compact-v2-format.md). The V1 compatibility fixture is a constructed valid V1 RLE archive and its source file. Tests also reject codec ID 2 under a V1 header. Existing safe extraction staging, path containment, case-folded collision checks, total expansion limits and checksum validation remain active.

The focused suite covers deterministic RAW/RLE/LZ77 round trips, an independent Python LZ decoder, match overlap and maximum match length, malformed tokens, deterministic decoder fuzz cases, archive checksums, V1/V2 compatibility, truncation, hostile headers, traversal, duplicate names and expansion limits. No compiler backend or shared runtime source was modified.

## Reproduction commands and artifacts

Run from the repository root under the WSL Python environment:

```sh
python3 -m pytest tests/test_s3_compact.py tests/test_s3_compact_v2.py -q
python3 benchmarks/s3-compact-v2/generate_corpus.py
python3 benchmarks/s3-compact-v2/profile_runtime.py --sizes 76 1024 16384 65536 --runs 3 --timeout-seconds 12 --output benchmarks/s3-compact-v2/runtime-profile-reproduction.json
python3 benchmarks/s3-compact-v2/run_corpus_benchmarks.py --sizes 1024 --runs 3 --timeout-seconds 60 --include-project --output benchmarks/s3-compact-v2/corpus-results.json
python3 benchmarks/s3-compact-v2/benchmark_v1_rle.py --v1-root /path/to/V1/S3-language --sizes 1024 --runs 3 --timeout-seconds 60
python3 benchmarks/s3-compact-v2/native_probe.py
```

The committed benchmark inputs and results are `corpus/manifest.json`, `corpus-results.json`, `v1-rle-results.json`, `runtime-profile-baseline.json`, `runtime-profile-loop-optimized.json`, `runtime-profile-16k.json`, `runtime-profile-o1-before-loop-opt.json`, `runtime-profile-compiler-phases.json`, and `native-probe.json`. `render_report.py` regenerates this Markdown from those JSON outputs.
