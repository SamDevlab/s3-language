# S3 Compact V7 research results

V7 adds an opt-in S3SOLID V3 integrity format. V2 remains the writer default. Group SHA-256 materially reduces metadata on the 6,497-small-file corpus, but the benefit depends on the number of groups relative to the number of files. No S3C codec semantics changed. V7 is research code; see the no-go findings below before treating this as a complete campaign.

## Format and integrity contract

`docs/s3-compact-v7-solid-format.md` specifies the V3 header, sections, limits, codec IDs, index validation, staging, integrity modes, compatibility, and Merkle decision.

- `file-sha256` stores 32 bytes per file. V3 file mode keeps V2's per-file digest contract and adds a 2-byte header cost.
- `group-sha256` stores one SHA-256 for every complete uncompressed group and omits the per-file table. The metadata digest covers the header, index pages, group index, and group hashes. Extraction checks every intersecting group before copying any bytes from it to staging. It does not claim to store per-file digests.
- Both modes detect accidental corruption. These unkeyed hashes do not authenticate origin if an attacker can rewrite the archive and recompute hashes.
- Merkle was not implemented. A separate tree would duplicate integrity information already covered by the metadata digest and group hashes; no measured partial-metadata access benefit justified its node/proof overhead.
- V1/V2 readers and writers remain; the default writer stays V2. S3C V1/V2/V3 and the meaning of codec ID 3 are unchanged.

## Corpus A: 6,497 small files

Input: 6,497 files, 1,621,697 bytes; manifest/path sequence SHA-256 `c8408bd8e1358520516981318a2d1f396431e76a059ecc90c3c35b4257abe25e`. Three runs, 17 deterministic selective targets, balanced native S3 profile, 1 MiB groups, auto index codec. All variants produced identical payload bytes and passed full extraction and integrity checks. The V1 and V2 archive hashes exactly reproduce the V6 artifacts.

| Variant | Archive | Metadata | File digests | Group digests | Payload | Pack median | Full test median | Full extract* | Selective p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | 598,979 B | 380,087 B | 207,904 B | 0 B | 218,892 B | 5.542 s | 13.339 s | 24.734 s | 169 / 361 ms |
| V2 file SHA-256 | 462,528 B | 243,636 B | 207,904 B | 0 B | 218,892 B | 7.661 s | 14.128 s | 21.180 s | 59 / 94 ms |
| V3 file SHA-256 | 462,530 B | 243,638 B | 207,904 B | 0 B | 218,892 B | 5.835 s | 13.669 s | 29.208 s | 48 / 56 ms |
| V3 group SHA-256 | 254,682 B | 35,790 B | 0 B | 64 B | 218,892 B | 7.345 s | 13.162 s | 32.798 s | 72 / 114 ms |

`*` Full extraction was one measured run; pack and full-test values are medians of three. Group SHA-256 removed 207,846 metadata bytes (85.3%) and reduced total archive size by 44.9% versus V2. Archive/input ratio was 15.71%. It also made extraction slower in this run because each selected group must be hashed in full. V3 file mode is 2 bytes larger than V2 and preserves per-file digests.

The V5 external directory-archive results use the same 6,497-file input and include all required paths/metadata, but were not rerun in V7: 7-Zip/LZMA2 145,603 B; Brotli 177,576 B; Zstandard 219,035 B; LZ4 416,679 B; direct ZIP 1,750,687 B. V3 group mode is larger than 7-Zip, Brotli, and Zstandard, and smaller than LZ4 and ZIP. Treat these as prior-campaign references, not same-session V7 measurements.

## Corpus B: mixed directory

Input: 38 files, 4,243,954 bytes; manifest SHA-256 `92b2a6459ecc05636c693d358516d353c297080c9e97b0235912d081ebb53689`. Rebuilt from the pinned V4 corpus and the deterministic V5 SHA-256 counter file. Balanced-profile results below are single-run checks, with 17 selective targets. Payload bytes match V5 exactly at each corresponding group size.

| Group size | Variant | Archive | Metadata | Payload | Full test | Full extract | Selective p50 / p95 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 KiB | V1 | 751,224 B | 3,689 B | 747,535 B | 0.283 s | 0.362 s | 15 / 34 ms |
| 64 KiB | V2 file SHA-256 | 749,739 B | 2,204 B | 747,535 B | 0.336 s | 0.385 s | 16 / 43 ms |
| 64 KiB | V3 file SHA-256 | 749,741 B | 2,206 B | 747,535 B | 0.320 s | 0.396 s | 19 / 41 ms |
| 64 KiB | V3 group SHA-256 | 750,345 B | 2,810 B | 747,535 B | 0.301 s | 0.431 s | 15 / 60 ms |
| 1 MiB | V1 | 699,243 B | 2,614 B | 696,629 B | 0.285 s | 0.313 s | 20 / 80 ms |
| 1 MiB | V2 file SHA-256 | 698,411 B | 1,782 B | 696,629 B | 0.304 s | 0.348 s | 16 / 71 ms |
| 1 MiB | V3 file SHA-256 | 698,413 B | 1,784 B | 696,629 B | 0.327 s | 0.381 s | 16 / 65 ms |
| 1 MiB | V3 group SHA-256 | 697,337 B | 708 B | 696,629 B | 0.451 s | 0.813 s | 21 / 141 ms |

At 64 KiB, 65 groups require more digest bytes than 38 files, so group mode adds 606 B over V2. At 1 MiB, five group hashes replace 1,216 per-file digest bytes; metadata falls by 1,074 B and the archive is 1,074 B smaller than V2. Full extraction and selective p95 were slower for group mode at 1 MiB. The V1 archive and payload match V5 exactly; the V2 archive matches V6 exactly.

## Corpus C: CPython project

A 951-file, 21,557,119-byte PSF-2.0 CPython 3.12.3 source/documentation subset was used. No archive result was produced. Balanced/1 MiB exceeded the 50,000,000,000-instruction limit in native LZ `find_match`; FAST/64 KiB still exceeded it in native RLE. These are bounded-kernel runtime failures, not round-trip failures. Both attempts are preserved as `results_cpython_*_failure.json`.

## Huffman and dictionary experiments

The V7 8-bit lookup Huffman candidate passed three parity/malformed-stream tests, but timings were mixed and the source change was reverted. On 64 KiB samples, decode medians were 16.68 -> 28.98 ms for `b'AB' * 32768`, 50.00 -> 43.93 ms for `bytes(range(16)) * 4096`, and 105.62 -> 16.69 ms for `bytes(range(256)) * 256`. The first case regressed 74%; the change is NO-GO and Huffman remains experimental. The timing agent did not retain its exact script, so those directional measurements are not fully reproducible; details are in `results_huffman_no_go.json`.

The cross-block S3-native dictionary prototype used a private experimental ID but never produced a frame: six round-trip/checkpoint/corruption tests failed because the native encoder returned `-1` for valid non-empty input. The files and engine injection were removed rather than ship a broken prototype. No S3SOLID or S3C integration was attempted. See `results_dictionary_no_go.json`.

The existing V6 selector remains the only adaptive selection mechanism: bounded high-entropy sampling can skip native codecs, and FAST/BALANCED/EXTREME tune LZ window/chain limits. V7 did not implement a new estimator for entropy, LZ matches, Huffman cost, time budget, or memory budget, nor did it compare that estimator's overhead with running all codecs. This remains unimplemented.

## Runtime and extraction

The harness records pack/test/full-extract/selective-extract wall time and CPU, process peak RSS, group count/codecs, p50/p95, deterministic archive hashes, and source manifests. On Corpus A, high-water RSS was 69,206,016 B. It does not yet attribute full-extraction time separately to index search, group decode, digest, file creation, staging, or promotion; there was no cache or validation removed for speed.

On this WSL Linux x86-64 / Python 3.12.3 host, the final-code native engine initialized in 2.172 s from an empty cache and 0.158 s in a separate process with a warm cache. The cold build took 1.947 s; warm cache hit was true. See `results_native_initialization.json`. The final-code small-corpus revalidation repacked all four formats with archive hashes identical to the complete results artifact, then timed out during the one full extraction of V3 group mode; see `results_small_files_revalidation_timeout.json`.

## Validation and CI

- S3 Compact regression on the final code: 114 tests passed in 64.59 s. The 104 versioned S3 Compact cases also passed separately before that full focused run. Dictionary's six failed cases from its removed prototype are recorded separately.
- Python `compileall` and `py_compile` passed. Native Linux x86-64 build and C bridge exercised by the native tests passed. Ruff is unavailable in the environment (`No module named ruff`). ASan/UBSan was not run. The S3 decoder includes the existing bounded deterministic malformed-payload test; no standalone fuzzer was run.
- The full repository is **not** marked PASS. Pytest collected 5,006 non-renderer tests. An initial broad run stopped after 233 cases; its first failure was `test_git_metadata` because Linux Git could not resolve the Windows `.git` worktree pointer. Setting `GIT_DIR`, `GIT_COMMON_DIR`, and `GIT_WORK_TREE` made the isolated test pass. A corrected broad run had 216 passing cases and no failures at 4% progress, then was stopped after 4:47 because suite throughput was too low for a full result. The suspected tryte-vector case passed alone in 21.45 s. Details are in `results_validation.json`.
- Renderer diagnosis from the V6 baseline remains: with `core.autocrlf=true`, tracked renderer actual fixtures are CRLF while produced bytes are LF, so `test_render_supported_program_matches_first_fixture_outputs` compares different line endings. Temporarily normalizing the three fixtures made the first renderer case pass; after 118 tests, `test_adapter_paths_compare_check_passes` hit the 45 s per-test readiness timeout. The fixture changes were restored; no renderer/compiler source was changed.
- PR #344 has 14 checks in failure state shortly after start. Diagnostics on `package-gate` and a unit-test job confirm both were never started because recent account payments failed or the spending limit needs to be increased; jobs/logs were unavailable. Classify the remote status as `BLOCKED_BY_BILLING` / `JOB_NOT_STARTED`, not test failure. PR #343 had the same diagnosis. No rerun or billing bypass was attempted; details are in `results_validation.json`.

## Reproduction commands

Run from the repository root in WSL/Linux after obtaining the V4 pinned corpus:

```sh
python3 benchmarks/s3-compact-v7/bench_integrity_runtime.py \
  --source benchmarks/s3-compact-v4/corpus-data/files/datasets/wine-quality-records \
  --runs 3 --targets 17 --group-size 1048576 --profile balanced \
  --output /tmp/s3c-v7-small-files.json

python3 benchmarks/s3-compact-v7/bench_integrity_runtime.py \
  --source /tmp/s3c-v7-mixed/fixture \
  --runs 1 --targets 17 --group-size 1048576 --profile balanced \
  --output /tmp/s3c-v7-mixed.json
```

The mixed fixture is built by V5's `bench_mixed_directory.py` `_make_fixture` from the same pinned V4 corpus; assert the sequence hash above before use. The harness has no dependency on external archive tools. Full per-file manifests, group/digest sizes, wall and CPU times, RSS, selective latencies, archive hashes, and host details are in the adjacent JSON results. `results_mixed_integrity_fast_64k.json` preserves the additional FAST comparison.

## Preserved result artifacts

- `results_small_files_integrity_runtime.json` (Corpus A, complete file manifest)
- `results_mixed_integrity_balanced_64k.json`, `results_mixed_integrity_balanced_1m.json`, and `results_mixed_integrity_fast_64k.json`
- `results_native_initialization.json`
- `results_cpython_balanced_1m_failure.json` and `results_cpython_fast_64k_failure.json`
- `results_huffman_no_go.json` and `results_dictionary_no_go.json`
- `results_small_files_revalidation_timeout.json` and `results_validation.json`

No S3C V1/V2/V3 files, compiler components, protected projects, production deployments, or prior V4/V5/V6 result artifacts were changed. No merge was performed.
