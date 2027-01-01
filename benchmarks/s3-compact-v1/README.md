# S3 Compact V1 benchmark

The benchmark command accepts one regular file and performs the configured
number of compression and decompression repetitions. Each measurement verifies
the restored file with SHA-256 and reports the median times, throughput, archive
size, and Python-traced peak memory where available.

Run from the repository root:

```console
python -m s3_compact.cli benchmark path/to/input.bin --runs 5 --json benchmarks/s3-compact-v1/results.json
```

The report includes S3C, ZIP/DEFLATE, and installed Zstandard, Brotli, LZ4, and
7-Zip tools. Tools that are not installed are recorded as unavailable. Keep
input data, tool versions, command parameters, OS, and hardware context with
any published comparison. Synthetic corpora should state their seed and
generator. Do not treat codec initialization, disk cache state, or archive
framing as equivalent unless the report records those choices.

## Initial smoke measurement (2026-11-07)

Reproduced with `python -m s3_compact.cli benchmark examples/first.s3 --runs 3
--json benchmarks/s3-compact-v1/initial-results.json`. This is a 76-byte S3
source sample, so the measurement checks the harness and round-trip path only;
it is too small to characterize useful throughput.

| Codec | Archive bytes | Median encode | Median decode | Peak Python-traced memory |
|---|---:|---:|---:|---:|
| S3C RLE | 168 | 3.2138 s | 0.8650 s | 94,696 B |
| ZIP/DEFLATE-6 | 170 | 0.0050 s | 0.0043 s | 319,796 B |

The S3C result expands this input to 2.21x its original size and is much slower
than ZIP on this sample. The current S3 codec runs through the S3 reference
interpreter, whose overhead dominates this measurement. This is a negative,
non-representative smoke result, not evidence of competitiveness. S3C
initialization was 0.1893 s. Environment: Windows 10 build 26200, AMD64 Family
23 Model 24, Python 3.11.9, zlib 1.3.1. Zstandard, Brotli, LZ4, and 7-Zip were
not installed, so those comparisons were not run. Full raw benchmark output is
in `initial-results.json`.
