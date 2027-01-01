# S3 Compact V4 real corpus benchmark

Corpus: 7,460 files, 31,647,583 bytes; 3 run(s) per operation.
Aggregate scope: 12 selected benchmark inputs; the CPython tree and many-small-files tar streams overlap files already represented by selected individual samples and are not a single full-corpus archive.
Environment: Linux-4.4.0-26100-Microsoft-x86_64-with-glibc2.39; Python 3.12.3; block size 65,536 bytes.
All rows were round-trip verified by SHA-256. Throughput totals use each codec's process wall time, including process start; native S3C runs use a warm persistent cache.

| Codec | Sample-set weighted ratio | Input bytes | Stored bytes | Encode MiB/s | Decode MiB/s | Peak RSS | Verified samples |
|---|---:|---:|---:|---:|---:|---:|---:|
| S3C-V3-native | 0.373 | 38,395,857 | 14,330,938 | 1.17 | 3.95 | 33.8 MiB | 12 |
| ZIP-DEFLATE-6 | 0.282 | 38,395,857 | 10,814,054 | 5.53 | 6.47 | 54.1 MiB | 12 |
| zstd-1.5.5-level3 | 0.280 | 38,395,857 | 10,753,851 | 27.12 | 31.03 | 26.5 MiB | 12 |
| brotli-quality5 | 0.260 | 38,395,857 | 9,972,355 | 12.47 | 29.36 | 55.8 MiB | 12 |
| lz4-default | 0.379 | 38,395,857 | 14,564,371 | 28.39 | 30.62 | 9.6 MiB | 12 |
| 7zip-lzma2-level5 | 0.238 | 38,395,857 | 9,124,287 | 3.41 | 19.88 | 191.1 MiB | 12 |

## Per-sample results

| Sample | Raw bytes | S3C bytes | ZIP bytes | zstd bytes | Brotli bytes | LZ4 bytes | 7-Zip bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpython-c-source | 1,463,449 | 147,255 | 80,457 | 84,018 | 63,121 | 145,620 | 61,407 |
| cpython-docs | 215,440 | 88,392 | 57,301 | 57,064 | 51,044 | 87,100 | 47,620 |
| uci-real-csv | 264,426 | 123,357 | 69,298 | 72,683 | 70,155 | 119,529 | 57,258 |
| uci-derived-jsonl | 1,224,264 | 176,190 | 103,176 | 108,331 | 90,419 | 227,303 | 79,585 |
| census-aggregated-csv | 39,917 | 21,759 | 14,047 | 13,584 | 13,382 | 22,506 | 11,167 |
| synthetic-log-fixture | 482,777 | 91,459 | 53,503 | 38,616 | 29,711 | 101,192 | 23,222 |
| zstd-binary | 1,022,760 | 668,472 | 449,876 | 459,851 | 412,566 | 623,588 | 354,615 |
| already-compressed-image | 3,257,453 | 3,247,034 | 3,242,508 | 3,243,298 | 3,257,465 | 3,257,067 | 3,243,620 |
| already-compressed-audio | 116,918 | 114,129 | 106,846 | 107,310 | 108,630 | 113,613 | 105,552 |
| already-compressed-video | 1,359,973 | 1,343,668 | 1,337,824 | 1,341,476 | 1,335,795 | 1,346,709 | 1,336,395 |
| many-small-files-tar | 6,656,000 | 468,681 | 246,051 | 218,789 | 177,665 | 416,081 | 161,688 |
| cpython-tree-tar | 22,292,480 | 7,840,542 | 5,053,167 | 5,008,831 | 4,362,402 | 8,104,063 | 3,642,158 |

## Many-small-files directory test

S3C directory round-trip: 6,497 files, 1,621,697 input bytes, 2,013,424 archive bytes (ratio 1.242), 11.63s encode, 21.33s decode; verified=true.

The comparison rows above use deterministic tar streams for directory-derived corpora so each compressor receives identical input bytes. S3C also has the direct-directory measurement above.

## LZ Extended profile sweep

Three warm-process runs compared the existing native search profiles on the same 1,571,270 bytes: the first 512 KiB of CPython parser source, derived UCI white-wine JSONL, the synthetic log fixture, and Census CSV, encoded as independent 64 KiB blocks. Encode and decode time exclude process startup and are reported separately; every block was round-trip checked. Exact per-sample input hashes and run measurements are in `results_lz_profiles.json`.

| Existing profile | Window / chain | Stored bytes | Ratio | Encode MiB/s | Decode MiB/s |
|---|---:|---:|---:|---:|---:|
| Fast | 4 KiB / 4 | 343,632 | 0.219 | 1.09 | 14.88 |
| Balanced | 32 KiB / 16 | 247,792 | 0.158 | 0.57 | 8.43 |
| Extreme | 65,535 / 64 | 232,067 | 0.148 | 0.45 | 11.65 |

On this selected sweep, Extreme stores 6.3% fewer bytes than Balanced at about 21% lower encode throughput; Fast is about 1.9x faster than Balanced but stores 38.7% more bytes. The profile trade-off is measurable, but every profile remains slow relative to the external compressors in the main comparison. These measurements leave codec ID 3 unchanged and are not evidence of an overall codec improvement.

## Cache startup probe

Cold: 1.986s process wall, 1.505s initialization, 1.334s build. Warm: 0.636s process wall, 0.155s initialization, cache hit=true.
S3C active codec operation rates with process startup and initialization excluded: 1.57 MiB/s encode and 23.56 MiB/s decode.

## Reproduction

```sh
python3 benchmarks/s3-compact-v4/fetch_corpus.py
python3 benchmarks/s3-compact-v4/bench_corpus.py --runs 3
```

Corpus files and downloads are excluded from Git; corpus_sources.json records source licenses, attributions, and pinned hashes.
