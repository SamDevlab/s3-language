# S3 Compact V4 findings and V5 investigation

## Measured V3 baseline

The reproducible three-run comparison is in `benchmarks/s3-compact-v4/results.md`. On the selected 12-input sample set (38,395,857 weighted input bytes, with overlap between the CPython tree and derived small-file tar samples), S3C V3 produced a weighted size ratio of 0.373 and processed 1.17 MiB/s on encode and 3.95 MiB/s on decode when process startup is included. The compared ratios were 0.280 for Zstandard 1.5.5 level 3, 0.260 for Brotli quality 5, 0.379 for LZ4 default, 0.282 for ZIP/DEFLATE-6, and 0.238 for 7-Zip/LZMA2 level 5. S3C's measured codec-body rates were 1.57 MiB/s encode and 23.56 MiB/s decode.

The direct 6,497-file S3C directory round-trip stored 1,621,697 source bytes in 2,013,424 bytes, ratio 1.242. Per-file headers and independent blocks dominate this workload. The extraction path was changed to register archive paths incrementally and avoid rescanning all previous names for each entry; the measured extraction time fell from roughly 106.6 seconds before that change to 21.33 seconds afterward. This is still a poor small-file result and does not establish competitive compression.

These results show that cache and bridge work improve startup and extraction costs, but they do not make the current V3 codec competitive overall. The corpus is broad but not a full application workload: JSONL and SQL are derived from UCI wine CSV data, the application log is synthetic, and the database sample is not a native database export. The measured aggregates and overlaps are called out in the benchmark report.

## LZ Extended observations

The main comparison uses the existing balanced V3 profile and leaves codec ID 3 byte-for-byte unchanged. Results are unfavorable on most text, source, and CSV rows, and only approach LZ4 on the aggregate ratio while remaining much slower. Already-compressed media are near input size for all algorithms. A separate three-run sweep of the existing fast, balanced, and extreme profiles is reproducible with `benchmarks/s3-compact-v4/bench_lz_profiles.py`; its exact measurements and input hashes are in `results_lz_profiles.json`.

Across the same 1,571,270 sampled bytes, Fast stored 343,632 bytes (ratio 0.219) at 1.09 MiB/s encode and 14.88 MiB/s decode. Balanced stored 247,792 bytes (0.158) at 0.57 MiB/s encode and 8.43 MiB/s decode. Extreme stored 232,067 bytes (0.148) at 0.45 MiB/s encode and 11.65 MiB/s decode. Extreme saved 6.3% versus Balanced at about 21% lower encode throughput; Fast was about 1.9x faster than Balanced but stored 38.7% more. This is a profile trade-off on four selected sample prefixes, not an overall improvement claim. The external-compressor benchmark still shows the current codec is much slower.

Follow-up measurements should sweep additional window and chain limits on the same checked-in sample inputs, recording both payload size and CPU time. Candidates for a new codec ID are lazy matching, a cheaper match-chain representation, and an early incompressible-block exit. Each must beat the current profile on encode throughput without materially regressing the ratio, with deterministic differential round-trips before it is considered for the archive format.

## Huffman status and integration gate

`docs/s3-compact-v4-huffman-experiment.md` describes the isolated S3 canonical Huffman kernel and its bounded byte payload. Tests cover the 256-symbol alphabet, empty and single-symbol inputs, skewed distributions, deterministic random round-trips, crafted malformed tables and streams, and bounded random malformed inputs. The kernel rejects trees deeper than 15 bits with a fallback status.

The current experiment does not produce LZ tokens, apply Huffman to a V3 token stream, or measure complete `LZ + Huffman` payloads against RAW, RLE, and LZ Extended. Consequently it is not a proven hybrid codec: there is no codec ID 4 and no S3C V4 archive version. Before integration, the next experiment must encode the existing LZ token bytes, include the full Huffman table/header in size selection, compare all four candidates, and test malformed streams under archive CRC/SHA validation. If that path does not improve real samples or exceeds the processing budget, retain the LZ/RAW fallback and do not emit ID 4.

## Cross-block redundancy proposal for V5

S3C blocks currently decode independently. A future format may evaluate bounded history groups with explicit reset checkpoints:

- Start each group with a self-contained block and a group identifier. Dependent blocks may reference only a bounded suffix of prior uncompressed bytes in the same group.
- Store the history limit, group/block sequence, and uncompressed digest in validated metadata. Keep per-block CRC and file SHA-256 checks.
- Reset the dictionary at each checkpoint so random extraction starts at a known block and corruption cannot invalidate the rest of the archive.
- Treat the maximum distance from an extraction start to a checkpoint as the seek cost, and the maximum history size as a fixed memory bound. A 32 KiB history and a checkpoint every 64 blocks are starting experiment parameters, not format commitments.

The trade-off is explicit: independent blocks permit direct block decoding and contain damage to a single block; shared history can improve repeated content across boundaries but makes each block depend on prior data, delays random access until a checkpoint, and propagates corruption through the rest of its group. No dependency metadata or shared dictionary is implemented in V1/V2/V3. A V5 experiment must compare checkpoint intervals on repeated-block and mixed-real-file corpora, measure ratio, memory, seek work, and recovery after a damaged block, then specify those dependencies before implementation.
