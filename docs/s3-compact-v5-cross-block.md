# S3 Compact V5 cross-block dictionary research

## Scope and method

`benchmarks/s3-compact-v5/bench_cross_block.py` measures a bounded dictionary proxy; it does not implement an S3 codec, change codec ID 3, or write an S3C container. The proxy uses libzstd 1.5.5 level 3 raw-content dictionaries, one independent Zstandard frame per 64 KiB input block, with the preceding uncompressed suffix supplied as the next frame's dictionary. It resets the dictionary at each requested checkpoint. A second Zstandard baseline compresses each block independently; a single-frame solid Zstandard control has no checkpoints and no random access.

The V4 corpus inputs are:

| Input | Files | Bytes | Input SHA-256 |
|---|---:|---:|---|
| CPython 3.12.3 `Parser/parser.c` | 1 | 1,463,449 | `be422327571aa2804c39c6aedaf4c3c040caa4865147ab4b91bf9ed5ce65ecae` |
| UCI-derived row JSON files concatenated in sorted UTF-8 path order | 6,497 | 1,621,697 | `c99cca73a7f4135dae39854bbb0753f97edf7725cd53c6865c681973dcface24` |

The second stream has a deterministic path sequence hash of `f22a09f20c106765f9254956913370d1e010b54e735d283fb3c04326d3ec78b7`. Each file's offset, size, and SHA-256 are retained in the benchmark process; 17 deterministic file targets are extracted from the indexed byte stream per run and checked against their individual SHA-256 values. The parser experiment also replays eight representative random block targets. All values in the experiment are content-stream values. It does not include names, offsets, an index, CRC fields, or S3C container headers, so its compressed byte counts must not be presented as final archive sizes.

The benchmark runs three times and measures encode, sequential decode, and random extraction separately. It tests history limits of 4, 16, 32, and 64 KiB and checkpoints every 8, 16, 32, and 64 blocks. The JSON output records all 32 configurations, per-run times, output hashes, sample hashes, random-access targets, and the bounded history/replay model.

## Independent-block baselines

This table compares payloads only. V3 uses its native Balanced codec on the same concatenated stream split into independent 64 KiB blocks. It excludes S3C framing and per-file entries. Zstandard frame payloads include their per-frame Zstandard headers, but no solid-group file index.

| Content stream | S3C V3 independent payload | Zstd independent frames | One solid Zstd frame, no checkpoints |
|---|---:|---:|---:|
| CPython parser source | 146,811 bytes | 107,842 bytes | 84,014 bytes |
| 6,497 small-file contents | 234,105 bytes | 152,001 bytes | 145,118 bytes |

The V4 full S3C archive for the 6,497-file directory was 2,013,424 bytes for 1,621,697 input bytes (ratio 1.242). That full-archive result includes per-file metadata; the 234,105-byte V3 content-only number above does not. The distinction shows why codec payload and container overhead must be reported separately.

## Checkpointed history results

Each cell is the total Zstandard frame payload for that input. Lower is smaller; it is still not an S3 archive size. In this experiment, a checkpoint frame has no prior dictionary and each following frame depends on the decoded history in the same group.

### CPython parser source

| History limit | Every 8 blocks | Every 16 blocks | Every 32 blocks | Every 64 blocks |
|---:|---:|---:|---:|---:|
| 4 KiB | 96,398 | 95,789 | 95,184 | 95,184 |
| 16 KiB | 93,915 | 93,238 | 92,395 | 92,395 |
| 32 KiB | 92,230 | 91,578 | 90,771 | 90,771 |
| 64 KiB | 91,087 | 90,453 | **89,506** | **89,506** |

Best checkpointed proxy: 64 KiB history, 32-block interval, 89,506 bytes. This saves 17.0% against independent Zstandard frames (107,842 bytes), while the uninterrupted single frame is 84,014 bytes. The checkpointed result is 6.5% larger than that no-checkpoint solid stream. The 64 KiB dictionary saves 1.4% versus 32 KiB at a 32-block interval.

### 6,497 small-file content stream

| History limit | Every 8 blocks | Every 16 blocks | Every 32 blocks | Every 64 blocks |
|---:|---:|---:|---:|---:|
| 4 KiB | 147,938 | 147,545 | 147,328 | 147,328 |
| 16 KiB | 147,562 | 147,111 | 146,895 | 146,895 |
| 32 KiB | 147,331 | 146,893 | **146,661** | **146,661** |
| 64 KiB | 147,725 | 147,361 | 147,109 | 147,109 |

Best checkpointed proxy: 32 KiB history, 32-block interval, 146,661 bytes. This saves 3.5% against independent Zstandard frames (152,001 bytes), while the uninterrupted solid stream is 145,118 bytes. The checkpointed result is 1.1% larger than the no-checkpoint stream. Increasing the dictionary to 64 KiB made this sample slightly larger, so more history did not guarantee a size gain.

Measured operation rates for those best-size checkpointed configurations were:

| Input | History / checkpoint | Encode | Sequential decode | Median random target extraction |
|---|---:|---:|---:|---:|
| CPython parser | 64 KiB / 32 blocks | 227.85 MiB/s | 895.22 MiB/s | 0.00120 s per block target |
| Small-file stream | 32 KiB / 32 blocks | 124.88 MiB/s | 383.79 MiB/s | 0.00190 s per selected file |

These are three-run measurements from the same libzstd proxy process on this host, and exclude process startup and archive I/O. They do not predict S3 kernel throughput.

For the small-file stream, the best checkpointed payload remains content-only and omits the path index needed to recover 6,497 independent files. It therefore cannot be compared directly with the 2,013,424-byte S3C V3 archive or treated as a successful replacement. The separate V5 solid-archive prototype must account for the index and all integrity metadata before the small-files milestone can be judged.

## Access, memory, and corruption trade-offs

For a 32 KiB history, the selected extraction targets needed the following block replays from their nearest checkpoint. The measured time is the median per target for each run, then the median across three runs; extraction includes checksum verification against the source file.

| Checkpoint interval | Parser mean blocks replayed (8 targets) | Parser median per-target time | Small-file mean blocks replayed (17 files) | Small-file median per-file time | Max additional blocks unavailable after a corrupt block (parser / small stream) |
|---:|---:|---:|---:|---:|---:|
| 8 | 4.00 | 0.00030 s | 4.12 | 0.00042 s | 7 / 7 |
| 16 | 6.00 | 0.00031 s | 6.94 | 0.00086 s | 15 / 15 |
| 32 | 12.00 | 0.00089 s | 13.53 | 0.00190 s | 22 / 24 |
| 64 | 12.00 | 0.00125 s | 13.53 | 0.00190 s | 22 / 24 |

The corruption column is a conservative dependency calculation assuming the corrupt block fails its checksum: later frames cannot safely rebuild their dictionaries until the next reset. It is not a bit-flip test against an S3 archive. Independent frames contain an error to one frame; a checkpointed dictionary chain can make the remaining frames in its group unavailable. Each group remains independent from the next checkpoint group.

The user-managed byte-buffer floor is `history + input block + decoded block + ZSTD_compressBound(block)`. For a 64 KiB block this is 200,992 bytes with a 4 KiB history, 213,280 with 16 KiB, 229,664 with 32 KiB, and 262,432 with 64 KiB. This excludes libzstd context/workspace, the file index, Python objects, retained input/output in this research harness, and operating-system RSS. The JSON records this floor and its components; it is not a peak-memory measurement.

The V4 corpus files contain only 23 blocks for the parser and 25 for the small-file content stream. Therefore checkpoint intervals 32 and 64 create the same number of groups and identical encoded bytes in these runs. The experiment measures the work bound for those short streams but does not test a real 64-block reset on a longer corpus item.

For the S3 native LZ Extended implementation, the maximum configured window is 65,535 bytes. The 64 KiB proxy setting is exactly 65,536 bytes, so a future S3 kernel using this parameter would need to clamp it to 65,535 or define a different token format. This proxy result does not authorize extending codec ID 3.

## Reproduction and limits

From the repository root in Linux/WSL, first fetch or use the V4 corpus:

```sh
python3 benchmarks/s3-compact-v4/fetch_corpus.py
python3 benchmarks/s3-compact-v5/bench_cross_block.py --runs 3 --output /tmp/s3c-v5-cross-block.json
```

If the corpus is kept in another V4 worktree, pass its `corpus-data/files` path with `--corpus-root`. The experiment requires libzstd and the native V3 toolchain; the reported run used Zstandard 1.5.5. Every frame and selected file was round-trip verified. This is research for a possible V5 design only: it neither implements a shared dictionary for S3 nor measures a versioned S3C container, group CRC, full metadata overhead, production corruption recovery, or codec ID 3 behavior.
