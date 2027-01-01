# S3 Compact V4 corpus and benchmark

This folder contains the reproducible acquisition and measurement tools for the V4 campaign. Corpus payloads are local-only and ignored by Git; the source/licensing record is committed as `corpus_sources.json`.

## Corpus

Run from the repository root on Linux x86-64 or WSL:

```sh
python3 benchmarks/s3-compact-v4/fetch_corpus.py
```

The acquisition script uses bounded HTTPS downloads, validates pinned SHA-256 hashes, extracts only selected regular CPython source/documentation files, and writes a detailed `corpus-data/manifest.json`. The corpus includes CPython 3.12.3 source and documentation, UCI Wine Quality CSVs, derived JSONL/SQL and a row-per-JSON layout of 6,497 files, aggregated Census population totals, a copied Debian Zstandard executable, a synthetic log fixture, and compressed image/audio/video examples.

Every derived file is labeled in the detailed manifest. The JSONL/SQL use the white-wine CSV only. The thousands-of-small-files layout is derived from both UCI CSVs; it is not presented as an original application repository. No native SQL dump or privacy-reviewed real application log was found for this campaign, so those inputs are explicitly identified as derived or synthetic.

See `corpus_sources.json` for source URLs, licenses/usage terms, attribution, source archive size, and pinned download SHA-256. NASA image rights are marked jurisdiction-specific. The media are not committed to the repository.

## Measurements

```sh
python3 benchmarks/s3-compact-v4/bench_corpus.py --runs 3
```

The runner starts a fresh process for each encode and decode operation, records process wall time and peak RSS, reports CPU time when available, and verifies each extracted result byte-for-byte with SHA-256. It compares S3C's native V3 codec with ZIP/DEFLATE-6, Zstandard-3, Brotli quality 5, LZ4 default, and 7-Zip/LZMA2 level 5. Reproducible temporary tar streams let every algorithm receive identical bytes for the CPython tree and the many-small-files data layout. A separate S3C directory round-trip measures per-file framing and extraction directly.

The report separates the cold compile/cache process from the warm cache process. Benchmark compression/decompression times include process startup; the S3 worker also reports its codec operation time and initialization timing. The S3C library currently detects and hashes the C compiler, assembler, and linker during initialization, so these tools remain required even on cache hits.

Outputs:

- `results.json`: full sample-level measurements, environment, cache probe, and weighted totals.
- `results.md`: compact aggregate and per-sample tables.
- `results_lz_profiles.json`: three-run Fast/Balanced/Extreme LZ Extended profile sweep with input hashes.
- `corpus-data/manifest.json`: full corpus file hashes and acquisition records; generated locally and not tracked.

To compare the existing native LZ Extended search profiles on the same selected data, run:

```sh
python3 benchmarks/s3-compact-v4/bench_lz_profiles.py --runs 3 --limit-bytes 524288
```

This measures the first 512 KiB of CPython parser source, derived UCI JSONL, the synthetic log, and Census CSV in independent 64 KiB blocks. It checks every LZ result by decoding it, verifies output determinism across runs, excludes process startup, and records cache initialization separately in `results_lz_profiles.json`.

The Huffman component under `docs/s3-compact-v4-huffman-experiment.md` is an isolated native S3 kernel. It is not included in V3 measurements, has no archive codec ID, and does not yet establish S3C V4 framing or adaptive LZ+Huffman selection.
