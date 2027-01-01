# S3 Compact container, version 2

All integers are little-endian. The reader accepts S3C versions 1 and 2. Writers emit version 2. Version 1 keeps its original RAW and RLE codec IDs; codec ID 2 is rejected in a version 1 archive.

## Container records

| Record | Struct | Fields |
| --- | --- | --- |
| Archive header | `<8sHHI` | magic `S3CMPACT`, version `u16`, flags `u16` (must be zero), file count `u32` |
| File entry | `<HHQII32s` | UTF-8 path byte length `u16`, reserved `u16` (zero), original size `u64`, block size `u32`, block count `u32`, SHA-256 of the original file (32 bytes), then path bytes |
| Block header | `<BBHIII` | codec ID `u8`, flags `u8` (zero), reserved `u16` (zero), raw size `u32`, payload size `u32`, CRC-32 of raw block `u32`, then payload |

The archive reader checks declared file and block sizes, codec/version combinations, checksums, path canonicalization and collisions before promoting staged output. It rejects trailing bytes. The existing extraction staging and path containment checks are retained.

## Block codec IDs

| ID | Name | Version 1 | Version 2 |
| --- | --- | --- | --- |
| 0 | RAW | supported | supported |
| 1 | RLE | supported | supported |
| 2 | LZ77 | rejected | supported |

RAW payload length must equal raw size. RLE is pairs of `(count, byte)` with count in `1..255`; payload must be even and strictly shorter than the raw block. LZ77 blocks require at least four raw bytes and a token payload strictly shorter than the raw block. The current implementation caps a decoded block at 1 MiB and defaults to a 4 KiB block size.

## LZ77 token stream

Each token begins with one control byte:

* `0..127`: literal token. Literal length is `control + 1` (1–128), followed by that many literal bytes.
* `128..255`: match token. Match length is `control - 125` (3–130), followed by one unsigned distance byte (1–255).

The distance counts backward from the next output position. Overlapping copies are permitted, so a distance-1 match can repeat the preceding output byte. Decoder validation rejects truncated literal or match tokens, zero/too-large distances, references before output start, and expansion beyond the declared raw size. Final output must equal the declared size exactly.

The encoder uses a deterministic 256-bucket hash table retaining one most-recent candidate per bucket and a configurable sliding window of 1–255 bytes (default 255). Hash collisions can miss matches but cannot change correctness. It falls back to RAW unless the token stream is smaller. Adaptive selection compares complete block payload lengths across RAW, RLE and LZ77; input above the configured analysis limit (default 4 KiB) is stored RAW without LZ77 analysis.

## Compatibility fixture

`tests/fixtures/s3_compact/v1-sample.s3c` is a constructed version 1 RLE archive for `v1-sample.bin`. It exercises real version-1 framing and checksum validation. V2 tests also construct a version-1 header with codec ID 2 and assert rejection.
