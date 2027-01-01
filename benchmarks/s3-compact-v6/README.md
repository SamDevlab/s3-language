# S3 Compact V6 experiments

V6 continues the V5 work from PR #342 without changing V1–V5 results or the
S3C formats. The V6 worktree started at V5 commit
`783f937e0a11c9b9d60773b44cb2655e87e13182` on `feat/s3-compact-v5`; this work
is isolated on `feat/s3-compact-v6`.

## Immutable V5 baseline

The complete V5 baseline was read before implementation. Its source-side file
hashes still match the starting revision:

| File | SHA-256 |
|---|---|
| `benchmarks/s3-compact-v5/README.md` | `9b0f34e72d4b70d654af78f16fa42ac12b5d5da8b130e923b59b0f9242c93a22` |
| `benchmarks/s3-compact-v5/results_small_files.json` | `203771432c3bd021b8dd8ca926f0cfaf501cd5bde39a375f4f7aba69edd4152a` |
| `benchmarks/s3-compact-v5/results_hybrid.json` | `08920867b143d41545e46ec33cf358e42a2b1475abbc208cb9333032f7f3214b` |
| `benchmarks/s3-compact-v5/results_cross_block.json` | `d80439a58401e1b4a823f355727f117faa6287d602e4986df8b48280c172408f` |
| `docs/s3-compact-v5-solid-format.md` | `d53c690d4a396fd4b700b37232e3832489b41b13b142b12b0fcc119e383c79a8` |
| `s3_compact/solid_archive.py` | `44581278c2423bce60d2cd3f6c22f722ecf744c34c7fe8beb00e2dded25ab4fe` |
| `s3_compact/hybrid_experiment.py` | `02c2041a77bf3d2be2f6cd6705fbf37b3c6f6dee3e136f20b26a4ee994993463` |

V5's small-file reference contains 6,497 files / 1,621,697 bytes. Its
S3SOLID V1 native LZ archive is 598,979 bytes (metadata 380,087, payload
218,892). Its experimental LZ+Huffman archive is 576,741 bytes (metadata
380,087, payload 196,654). V5 already found that Zstandard, Brotli, and 7-Zip
produced smaller archives than the S3 experiments. V5's cross-block dictionary
figures are Zstandard proxies, not an S3 shared-history implementation.

The hashes above refer to the files in the V5 worktree at the start of V6.
For the full V1 accounting and corpus-specific path analysis, see
[`results_index_audit.json`](results_index_audit.json). The complete V5
evidence and limitations remain in the immutable V5 report.

## Compact S3SOLID V2 index

V2 uses front-coded, independently bounded 64-file pages, a fixed full-width
SHA-256 table, and a compact group index. Raw group offsets, raw lengths, and
per-file group segments are derived from cumulative file sizes and the fixed
group capacity. The V1 reader and writer remain available; the API defaults to
V1, while the experimental CLI defaults to V2.

| S3SOLID 1 MiB native LZ archive | Archive | Metadata | Payload | Ratio to input |
|---|---:|---:|---:|---:|
| V5 S3SOLID V1 | 598,979 B | 380,087 B | 218,892 B | 0.3694 |
| V6 S3SOLID V2 | 462,528 B | 243,636 B | 218,892 B | 0.2851 |
| V5 experimental LZ+Huffman V1 | 576,741 B | 380,087 B | 196,654 B | 0.3556 |

V2 reduces metadata by 136,451 bytes (35.9%) versus V1 while preserving all
6,497 full SHA-256 values and producing the same LZ payload byte count. The
whole V2 archive is 22.8% smaller than the V5 V1 LZ archive and 19.8% smaller
than the V5 hybrid archive. It gets this result from the index layout; no
Huffman group payload was used in the V2 benchmark.

| V2 metadata component | Bytes |
|---|---:|
| Header | 100 |
| Front-coded page directory and restart keys | 3,359 |
| Complete per-file SHA-256 table | 207,904 |
| Compressed page records | 32,257 |
| Group index | 16 |
| **Total** | **243,636** |

V1's exact 380,087-byte metadata accounting is: 68-byte header, 107,251 path
bytes, 6,497 path-length varints, 12,994 file-size varints, 6,497
segment-count varints, 6,498 segment group-ID varints, 19,357 segment-offset
varints, 12,995 segment-length varints, 207,904 SHA-256 bytes, and 26 group
index bytes. This sums exactly to the measured metadata. Full SHA-256 values
account for 54.7% of V1 metadata and are retained unchanged in V2.

The V2 archive SHA-256 is
`d029bd613633ac633bd69ba16507281be8fb39865ca27c076f6c6ce3c1e9eca1`; its
metadata SHA-256 is
`e0d2fed5aa038ee33d5f86368c574b1238260ffeddb5e1dd511a36a01dd0f9d5`. Three
V2 encode runs produced the same archive and metadata digests. The input was
the V5 corpus with manifest SHA-256
`60189c82b795cef644f023fa3ba85b77e6264dab56bd135aafcdb5c180c474e7` and
ordered path/size/content digest
`c8408bd8e1358520516981318a2d1f396431e76a059ecc90c3c35b4257abe25e`.

Both layouts were packed three times with the same native LZ codec and group
capacity. V1 reproduced the immutable V5 archive hash in all runs. Median pack
times were 4.76 s (V1) and 4.42 s (V2); full archive test times were 11.95 s
and 12.25 s. Those single-process timings are close and do not establish a
decode-speed improvement. Seventeen identical, deterministically sampled
selective extractions measured 151.4 ms median / 182.1 ms p95 for V1 and
42.6 ms median / 49.8 ms p95 for V2. That is a 3.6x median reduction on this
warm local-WSL run; it is not a cross-platform runtime claim. The benchmark
JSON contains each target path, digest, and latency.

### Reproduce the V5 corpus run

The V5 runner copied the source to Linux-local `/tmp` and verified every file.
Reuse that staged directory if it still exists, or stage and verify the V5
corpus before timing. From the V6 repo root in WSL:

```sh
python3 benchmarks/s3-compact-v6/bench_solid_v2.py \
  --source /tmp/s3c-v5-small-files-bench-1gjejgsp/staged-corpus \
  --output-dir /tmp/s3c-v6-solid-v2 \
  --runs 3 --targets 17
```

The runner verifies the 6,497-file inventory, total size, and ordered
path/size/content digest against the immutable V5 reference; packs V1 and V2
three times with identical group and codec settings; verifies both complete
archives; checks selective extraction of the same 17 targets; and emits JSON.
It fails if repeated V1 archives do not match the original V5 archive SHA-256.
Results are in [`results_small_files_v2.json`](results_small_files_v2.json).

## Huffman initialization and workspace experiment

The experiment remains isolated behind S3SOLID codec `0x80`; the stable S3C
codec table is unchanged. The V6 build path uses the existing persistent
native build cache with a source, toolchain, ABI, optimization, and host
fingerprint. The C bridge owns bounded reusable input, result, and scratch
buffers per codec instance and serializes access to them.

The tracked comparison runs V5, V6 cold-cache, and V6 warm-cache as separate
Python processes on WSL Linux x86-64, with seven timed calls after one warmup.
For the 27,648-byte sample, initialization was 3.047 s (V5), 3.031 s (V6
cold), and 0.243 s (V6 warm cache hit). For the 64 KiB sample, V5 encode/decode
medians were 23.91/52.39 ms and V6 warm-cache medians were 25.16/53.86 ms.
For 27,648 bytes, V5 measured 21.65/26.70 ms and V6 warm measured 19.41/26.65
ms. Per-block results vary by sample and do not show a consistent kernel speed
gain. The warm process startup is 12.5x faster than the V5 process on this
host; the warm lookup was 11 ms and fingerprint inspection was 220 ms because
the checked-out source tree is on a Windows-mounted filesystem. The cache
fingerprint covers source, toolchain, ABI, optimization configuration, and
host.

The reusable workspace removes per-call C allocation churn, but measured
encode/decode remains governed mainly by the generated S3 Huffman kernel. An
O1 build was measured and reverted because it was slower; O2 was not supported
by the current S3 optimizer. `0x80` remains explicit and experimental.
Reproduce with `python3 benchmarks/s3-compact-v6/bench_huffman_compare.py
--v5-root /path/to/v5/S3-language --runs 7 --json
benchmarks/s3-compact-v6/results_huffman_cache_compare.json`.

Focused tests cover exact output compatibility, the fingerprinted cache hit,
same-instance concurrent round-trips, malformed streams, and the V4
independent Huffman decoder. `sanitize_huffman_bridge.py` passed under
ASan/UBSan with the Huffman kernel symbols stubbed, covering workspace
allocation/reuse, bounds, empty input, and cleanup. The generated S3 Huffman
kernel was not instrumented; no sanitizer coverage of that code is claimed.

## Experimental CLI

`pyproject.toml` already registers `s3c`. V6 adds the nested commands
`s3c solid pack`, `list`, `test`, `extract`, and `benchmark`. Packing defaults
to S3SOLID V2 and can select V1 explicitly. Listing checks metadata; `test`
verifies group CRCs and per-file SHA-256; extraction supports `--file` and
keeps the existing staging/rollback behavior. Overwrite requires `--force`.
Codec `0x80` requires the explicit `huffman-experimental` pack selection and
`--allow-experimental-huffman` on test/extract. Native LZ support currently
requires little-endian Linux x86-64. On unsupported hosts, automatic group
compression falls back to RAW; explicitly requesting LZ fails.

The `solid benchmark` subcommand compares V1 and V2 on the same input and
block codec, performs full verification, and labels its scope. It does not
claim external compressor comparisons or isolated peak memory. The standalone
V5-corpus runner is the source of the tracked V2 result JSON and random-access
timings.

## Cross-block history and external compressors

V6 did not implement a shared LZ history. V5's Zstandard dictionary proxy and
checkpoint sweep remain the evidence; it was not S3 code and did not change
the independent-group reset semantics. This stayed outside M1–M4 to avoid
adding unmeasured archive complexity.

No V6 full-corpus run of Zstandard, Brotli, ZIP, 7-Zip, or LZ4 was repeated.
The complete V5 comparisons remain the references. On the small-file corpus,
those V5 archive sizes were 219,035 B (Zstandard), 177,576 B (Brotli),
145,603 B (7-Zip), 1,750,687 B (ZIP), and 416,679 B (LZ4 tar stream). The V6
S3SOLID V2 result is smaller than ZIP but remains larger than all four of
Zstandard, Brotli, 7-Zip, and LZ4. Its size improvement over V5 is therefore a
format/index improvement, not evidence that it beats general-purpose tools.

### Mixed directory

The V5 fixed mixed fixture contains 38 files / 4,243,954 bytes, including small
JSON records, medium text and CSV files, CPython `parser.c` and a duplicate,
and deterministic high-entropy bytes. Fixture path/size/content sequence SHA-256
is `92b2a6459ecc05636c693d358516d353c297080c9e97b0235912d081ebb53689`.
Three runs used the same 1 MiB native LZ profile and full verification:

| Container | Archive | Metadata | Payload | Ratio | Pack median | Verify median |
|---|---:|---:|---:|---:|---:|---:|
| V5 S3SOLID V1 | 699,243 B | 2,614 B | 696,629 B | 0.1648 | 2.828 s | 0.211 s |
| V6 S3SOLID V2 | 698,411 B | 1,782 B | 696,629 B | 0.1646 | 2.496 s | 0.208 s |

V2 saves 832 bytes (31.8% of metadata) on this fixture, with unchanged
payload size. The archive reduction is 0.12%; most bytes here are large file
payloads, so the small-file index improvement has little effect on the total.
The V2 output remains larger than the V5 Brotli (416,202 B), Zstandard
(533,143 B), ZIP (544,986 B), and 7-Zip (394,878 B) mixed-directory results,
but smaller than its LZ4 tar stream (783,009 B). No external compressor was
rerun for V6.

Reproduce the V6 layout comparison from the V6 repo root in WSL after creating
the V5 fixed fixture under `/tmp/s3c-v6-mixed-fixture` with the existing V5
fixture builder (`benchmarks/s3-compact-v5/bench_mixed_directory.py`,
`_make_fixture`). Then run:

```sh
python3 -m s3_compact.cli solid benchmark /tmp/s3c-v6-mixed-fixture \
  --codec auto --index-codec auto --runs 3 \
  --json benchmarks/s3-compact-v6/results_mixed_directory_v2.json
```

The tracked JSON records the input manifest, exact three-run sizes, and timing
scope.

## Test and security scope

V1–V5 code and result files remain immutable. V6 tests cover V1/V2 archive
round-trips, full SHA preservation, LZ-compressed index pages, selective
extraction, malformed index fields, digest failures, deterministic
single-bit mutation rejection, cancellation, and CLI behavior. This mutation
smoke test is not coverage-guided fuzzing. The broader existing S3C V1/V2/V3
suite is run before the PR.

The metadata SHA-256 is unkeyed and detects accidental corruption, not
malicious rewriting. The parser enforces section limits, canonical varints,
page/group coverage, archive path rules, and payload bounds. No coverage of
generated S3 code is claimed from C-bridge sanitizers. No coverage-guided fuzz
campaign was run; deterministic mutation testing is not reported as fuzzing.
