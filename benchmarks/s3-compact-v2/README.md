# S3 Compact V2 research artifacts

This folder contains the deterministic, license-free corpus; bounded runtime profiling; a Linux native-backend probe; and measured benchmark outputs. `corpus/manifest.json` records a SHA-256 per file. All generated samples are synthetic and produced by `generate_corpus.py`; no third-party corpus content is included.

The corpus includes Portuguese/English text, S3 and Python source-shaped text, structured JSON, repetitive CSV, numeric and varied binary data, repeated runs, deterministic high-entropy and pseudo-random bytes, fixed-mtime gzip data, and small multifile projects. Single-file categories target 1 KiB, 16 KiB and 64 KiB. Larger sizes are prepared for future research but are not benchmarked by default.

## Reproduction on the Windows host

The active Python launcher on this machine points to an executable that cannot start, so the measurements below were run under the available WSL2 Linux x86-64 distribution with Python 3.12.3. From the repository root:

```sh
python3 benchmarks/s3-compact-v2/generate_corpus.py
python3 benchmarks/s3-compact-v2/profile_runtime.py --sizes 76 1024 16384 65536 --runs 3 --timeout-seconds 12 --output benchmarks/s3-compact-v2/runtime-profile-reproduction.json
python3 benchmarks/s3-compact-v2/profile_runtime.py --sizes 76 1024 --runs 1 --timeout-seconds 30 --output benchmarks/s3-compact-v2/runtime-profile-compiler-phases.json
python3 benchmarks/s3-compact-v2/run_corpus_benchmarks.py --sizes 1024 --runs 3 --timeout-seconds 60 --include-project --output benchmarks/s3-compact-v2/corpus-results.json
python3 benchmarks/s3-compact-v2/native_probe.py
```

To repeat the exact V1 RLE corpus baseline, pass a checkout at V1 commit `590427723ac18e63bca34f9149926e1f42d4c168`:

```sh
python3 benchmarks/s3-compact-v2/benchmark_v1_rle.py --v1-root /path/to/V1/S3-language --sizes 1024 --runs 3 --timeout-seconds 60
```

Each profile size and corpus file runs in a child with its own timeout. Timed operations do not run under `tracemalloc`. The native probe compiles and runs an S3 wrapper that calls the project's RLE or LZ77 functions, then validates exact output; it is a smoke test, not a native performance comparison. Per-codec RSS was not measured; the profile's process peak RSS includes the Python interpreter and all loaded modules.

See [REPORT.md](REPORT.md) for results and [the S3C V2 format specification](../../docs/s3-compact-v2-format.md) for the versioned archive and token layout.
