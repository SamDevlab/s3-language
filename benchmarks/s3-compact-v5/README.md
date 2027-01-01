# S3 Compact V5 experiments

This folder records V5 measurements without changing the immutable V4 baseline or the V1/V2/V3 readers. The corpus is the same V4 corpus. In this worktree, `corpus-data/manifest.json` has SHA-256 `60189c82b795cef644f023fa3ba85b77e6264dab56bd135aafcdb5c180c474e7`; source, license, attribution, and download hashes remain in [`../s3-compact-v4/corpus_sources.json`](../s3-compact-v4/corpus_sources.json). Corpus payloads are ignored by Git.

## V4 reference

The immutable source baseline is V4 head `c2c40f2354084386a20d44e73fa6d5bfa9939e38` and PR [#341](https://github.com/SamDevlab/s3-language/pull/341). The V4 report records 7,460 files / 31,647,583 bytes, selected-input weighted S3C ratio 0.373 (overlapping samples), Zstandard 0.280, Brotli 0.260, 7-Zip 0.238, and direct 6,497-small-file S3C output of 2,013,424 bytes from 1,621,697 input bytes (ratio 1.242).

The V3 archive baseline was reproduced from this exact corpus at a 64 KiB block size:

| Component | Bytes |
|---|---:|
| Entire V3 archive | 2,013,424 |
| Container header | 16 |
| Per-file entry headers | 337,844 |
| UTF-8 paths | 107,251 |
| Per-block headers | 103,952 |
| Total structural metadata | 549,063 |
| Compressed block payloads | 1,464,361 |
| Original file content | 1,621,697 |
| Payload savings before metadata | 157,336 |
| Final net expansion | 391,727 |

Thus the codec saves 157,336 bytes on the file contents but the 549,063 bytes of headers and paths make the final archive 391,727 bytes larger than the source. V4's three-run full-corpus report and profile sweep remain unchanged; see [`../s3-compact-v4/results.md`](../s3-compact-v4/results.md) and [`../s3-compact-v4/results_lz_profiles.json`](../s3-compact-v4/results_lz_profiles.json).

## V5 experiments

Experiments are grouped by question:

- Small files: compare V3 framing, a compact-index/raw-group container, and joint compression for independent groups of bounded sizes. Record index, checksums, group headers, and codec payload bytes separately.
- Hybrid codec: compare complete RAW/RLE/LZ/LZ+Huffman block payloads on identical real samples. The local experimental codec ID is not an S3C codec ID.
- Cross-block history: compare bounded histories and checkpoint intervals while documenting which results are implemented versus simulated.
- Mixed directories: include archive metadata for every compressor; do not compare S3C with a content-only byte stream.

No external result, format version, or production codec is adopted until round-trip correctness, malformed-input rejection, bounded memory, and reproducible results pass.

## Small-file directory results

The V5 directory experiment uses the complete 6,497-file V4 small-file set (1,621,697 input bytes). It copies the corpus to WSL-local `/tmp`, checks all per-file SHA-256 values and the ordered path/size/content hash, then times the archives from that local staging tree. S3SOLID includes the complete file index, header digest, group CRCs, and per-file SHA-256 values.

| Container | Archive | Metadata | Payload | Groups | Ratio to input |
|---|---:|---:|---:|---:|---:|
| V4 S3C V3 reference | 2,013,424 B | 549,063 B | 1,464,361 B | per-file blocks | 1.2416 |
| S3SOLID RAW, 64 KiB | 2,000,658 B | 378,961 B | 1,621,697 B | 25 | 1.2337 |
| S3SOLID native LZ, 64 KiB | 613,040 B | 378,935 B | 234,105 B | 25 | 0.3780 |
| S3SOLID native LZ, 256 KiB | 601,975 B | 379,845 B | 222,130 B | 7 | 0.3712 |
| S3SOLID native LZ, 1 MiB | 598,979 B | 380,087 B | 218,892 B | 2 | 0.3694 |
| S3SOLID adaptive LZ+Huffman, 64 KiB | 597,803 B | 378,935 B | 218,868 B | 25 | 0.3686 |
| S3SOLID adaptive LZ+Huffman, 256 KiB | 581,231 B | 379,845 B | 201,386 B | 7 | 0.3584 |
| S3SOLID adaptive LZ+Huffman, 1 MiB | 576,741 B | 380,087 B | 196,654 B | 2 | 0.3556 |

RAW grouping isolates the container/index effect: metadata falls by 170,102 B (31.0%), but the uncompressed payload grows by 157,336 B, so total archive size improves by only 12,766 B (0.63%). With LZ, the 64 KiB result is 1,400,384 B (69.6%) smaller than the V3 archive and 1,008,657 B (62.2%) below the original file bytes. The 256 KiB and 1 MiB groups save another 11,065 B and 14,061 B versus 64 KiB, respectively; metadata changes by only about 1 KiB, so most of that incremental benefit comes from fewer/larger payload blocks.

Every completed archive was deterministic and all 6,497 extracted files passed SHA-256 checks. Three full decode passes for the 64 KiB and 256 KiB native LZ archives were recovered and verified after an interrupted benchmark; one fresh timed full extraction was measured for each recovered configuration. For 1 MiB native LZ, the preserved run 0 and one fresh full extraction were verified. The native LZ sizes have three matching encode observations; native LZ decode times below are single fresh observations rather than medians. Hybrid S3SOLID configurations completed three full decode/verification passes and 17 indexed file reads each.

| Metadata-bearing directory representation | Archive bytes | Ratio | Encode median | Decode median |
|---|---:|---:|---:|---:|
| Direct ZIP / DEFLATE 6 | 1,750,687 B | 1.0795 | 6.87 s | 15.06 s |
| PAX tar + Zstandard 3 | 219,035 B | 0.1351 | 0.05 s | 0.04 s |
| PAX tar + Brotli 5 | 177,576 B | 0.1095 | 0.14 s | 0.05 s |
| PAX tar + LZ4 default | 416,679 B | 0.2569 | 0.04 s | 0.05 s |
| Direct solid 7-Zip / LZMA2 5 | 145,603 B | 0.0898 | 4.68 s | 14.54 s |

These external archives include all file names and metadata: ZIP and 7-Zip store the tree directly; Zstandard, Brotli, and LZ4 encode the same deterministic 6,656,000-byte PAX tar and its 6,497 paths. The tar stream SHA-256 was checked after every decode. On archive size, 7-Zip, Brotli, and Zstandard outperform the S3 experiments. S3SOLID is a much smaller and faster archive than the S3C V3 per-file baseline, but it does not beat the best general-purpose directory compressors on this set.

Full per-run timings, CPU/RSS scopes, random-access target hashes, codec histograms, source manifests, and archive hashes are in [`results_small_files.json`](results_small_files.json); the reproducible runner is [`bench_solid_groups.py`](bench_solid_groups.py).

On this WSL host, the fresh full extraction times were 50.51 s (64 KiB), 102.45 s (256 KiB), and 26.26 s (1 MiB), each including staging and verification of 6,497 files. The 64 KiB encode median was 47.43 s, while the 256 KiB and 1 MiB medians were 6.57 s and 5.70 s. The unusually slow 64 KiB encode and variable decode times need more runs on an isolated host before tuning decisions; V5 currently demonstrates a large size reduction, not a proven runtime improvement over V4.

Adaptive Huffman reduced the LZ payload by 6.5% (64 KiB), 9.3% (256 KiB), and 10.2% (1 MiB), but raised encode wall time to 13.00 s, 14.15 s, and 15.76 s. At 1 MiB it reduced the final archive by 22,238 B while increasing encode time from 5.70 s to 15.76 s and the three-run full-extract median from 26.26 s (one fresh native observation) to 51.58 s. Keep codec ID `0x80` local to S3SOLID experiments and leave S3C ID 4 reserved.

## Mixed-directory category

The second directory fixture contains 38 files and 4,243,954 bytes: 32 small V4 JSON records, medium CSV/log/JSONL inputs, CPython `parser.c` and an exact duplicate, plus 256 KiB of deterministic high-entropy bytes generated from a fixed SHA-256 counter stream. The V4 manifest hash is unchanged; the ordered fixture path/size/content SHA-256 is `92b2a6459ecc05636c693d358516d353c297080c9e97b0235912d081ebb53689`, and the high-entropy file hash is `98fa1be6bce1d0cf7704ea8bf693be6b5bad3d5668bb395d06e53b9ce8657c73`.

| Metadata-bearing mixed-directory archive | Archive bytes | Metadata | Payload | Ratio | Encode median | Decode median |
|---|---:|---:|---:|---:|---:|---:|
| S3C V3 direct directory | 755,968 B | 4,429 B | 751,539 B | 0.1781 | 3.55 s | 0.46 s |
| S3SOLID LZ, 64 KiB groups | 751,224 B | 3,689 B | 747,535 B | 0.1770 | 3.81 s | 0.50 s |
| S3SOLID LZ, 256 KiB groups | 707,762 B | 2,835 B | 704,927 B | 0.1668 | 4.10 s | 0.45 s |
| S3SOLID LZ, 1 MiB groups | 699,243 B | 2,614 B | 696,629 B | 0.1648 | 4.77 s | 0.48 s |
| Direct ZIP / DEFLATE 6 | 544,986 B | not exposed | included | 0.1284 | 0.12 s | 0.11 s |
| PAX tar + Zstandard 3 | 533,143 B | included in tar | included | 0.1256 | 0.06 s | 0.04 s |
| PAX tar + Brotli 5 | 416,202 B | included in tar | included | 0.0981 | 0.14 s | 0.05 s |
| PAX tar + LZ4 default | 783,009 B | included in tar | included | 0.1845 | 0.05 s | 0.04 s |
| Direct solid 7-Zip / LZMA2 5 | 394,878 B | not exposed | included | 0.0930 | 0.78 s | 0.14 s |

All nine formats produced deterministic archives across three runs and restored every fixture file with matching SHA-256. The direct S3C V3 API has no selective path extraction; S3SOLID and ZIP checked 17 hash-verified targets, 7-Zip measured one selective extraction, and a compressed tar stream must be decoded and scanned before selecting a member. S3SOLID 1 MiB reduces this mixed archive by 56,725 B (7.5%) versus direct S3C V3, but Zstandard/Brotli and 7-Zip produce smaller outputs. See [`results_mixed_directory.json`](results_mixed_directory.json) and reproduce with [`bench_mixed_directory.py`](bench_mixed_directory.py).

## Hybrid LZ + native Huffman

`HybridS3ExperimentalCodec` compares complete RAW, RLE, LZ Extended, and LZ+Huffman payloads. Its private `0x80` identifier is not an S3C codec ID; S3C codec ID 4 remains unused. Three warm in-process runs on the four V4-derived samples selected LZ+Huffman for all 25 blocks:

| Candidate | Stored payload | Ratio | Encode median | Decode median | Encode MiB/s | Decode MiB/s |
|---|---:|---:|---:|---:|---:|---:|
| LZ Extended Balanced | 247,792 B | 0.15770 | 1.4832 s | 0.07982 s | 1.01 | 18.77 |
| Adaptive LZ+Huffman | 216,443 B | 0.13775 | 2.1954 s | 0.56582 s | 0.68 | 2.65 |

The hybrid saved 31,349 bytes (12.65%) in this sample while costing 48.0% more encode time and 7.09x decode time. Huffman initialization took 6.255 s compared with 0.367 s for the native LZ engine. Process-wide peak RSS was 62,951,424 B; each Huffman invocation also allocates bounded temporary C arrays of about 6.2 MB. These results support retaining the implementation as an experiment, not enabling it in the production S3C container.

Measured sample bytes and SHA-256:

| V4-derived sample | Bytes | SHA-256 |
|---|---:|---|
| CPython `Parser/parser.c` prefix | 524,288 | `5e2d05bab0725567474fb7dd073f0908f2b1e2cae6cd7cf143ea6d1e7fa47d89` |
| UCI-derived JSONL | 524,288 | `65667b4b9eb7d3bce9c6e8e111b0c796430ab336a1a58e5e8406f655236ef9e0` |
| Synthetic log fixture | 482,777 | `747578a6a9c84e77bfd21034206a89c263b2dd2c2dba2d53da8f18e5ab8d2498` |
| Census aggregated CSV | 39,917 | `d9be9c833ad936ee309a83fa6428a3ae2f82d5d8e5b2c69c4d6ff1e79ba57fcd` |

The Huffman decoder was checked against the independent canonical Python decoder and malformed streams were rejected in a bounded deterministic test set. [`sanitize_huffman_bridge.py`](sanitize_huffman_bridge.py) runs the C byte/tryte wrapper under ASan/UBSan with stub Huffman symbols; this covers wrapper bounds, conversions, empty buffers, and allocation/free paths, not the S3 Huffman kernel itself. See [`results_hybrid.json`](results_hybrid.json) and [`bench_hybrid.py`](bench_hybrid.py).

## Cross-block dictionary research

The cross-block numbers use libzstd 1.5.5 as a bounded dictionary proxy. They do not implement shared history in S3 or authorize changing codec ID 3. The two independent-frame baselines and the best checkpointed settings were:

| Content stream | V3 independent payload | Zstd independent frames | Best checkpointed Zstd proxy | Setting | Gain vs independent Zstd |
|---|---:|---:|---:|---|---:|
| CPython parser (1 file, 1,463,449 B) | 146,811 B | 107,842 B | 89,506 B | 64 KiB history / 32 blocks | 17.0% |
| 6,497 small-file contents (1,621,697 B) | 234,105 B | 152,001 B | 146,661 B | 32 KiB history / 32 blocks | 3.5% |

The small-file result is a content stream only; it has no path index, so it is not comparable to a reconstructible directory archive. A single uninterrupted solid Zstd frame was 84,014 B for the parser and 145,118 B for the small-file stream. Selected random file/block extractions round-tripped and were hash checked. Corruption propagation is a dependency-span model, not an S3 archive fault-injection result. The full parameter sweep, access costs, memory-buffer floors, and limits are in [`../../docs/s3-compact-v5-cross-block.md`](../../docs/s3-compact-v5-cross-block.md) and [`results_cross_block.json`](results_cross_block.json).

## Reproduction

Run from the repository root in Linux/WSL with the V4 corpus available at `benchmarks/s3-compact-v4/corpus-data/files`:

```sh
python3 benchmarks/s3-compact-v5/bench_hybrid.py --runs 3
python3 benchmarks/s3-compact-v5/bench_cross_block.py --runs 3
python3 benchmarks/s3-compact-v5/sanitize_huffman_bridge.py
```

The complete 6,497-file directory comparison and its three-run JSON report will be documented here once the V5 solid-group benchmark finishes. Do not sum the selected overlapping V4 samples and call that a single full corpus.
