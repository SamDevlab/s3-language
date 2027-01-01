# S3 Compact V3 container and LZ Extended

S3C V3 adds codec ID 3 and a compiled S3 codec path. The V2 header and codecs keep their original meanings. V1, V2, and V3 are selected from the 16-bit version field in the archive header.

## Container layout

All integer fields are unsigned little-endian unless stated otherwise.

| Structure | Layout | Meaning |
| --- | --- | --- |
| Header | `<8sHHI` | Magic `S3CMPACT`, version `3`, zero flags, file count |
| Entry | `<HHQII32s` | UTF-8 path length, zero reserved, raw size, block size, block count, SHA-256 |
| Block | `<BBHIII` | Codec ID, zero flags, zero reserved, raw size, payload size, CRC-32 of raw bytes |

The path bytes immediately follow each entry header. A block payload immediately follows its block header. Entries and blocks are sequential. Block count is the ceiling of the file size divided by block size. Empty files have zero blocks. The implementation keeps the V2 defaults: 4 KiB blocks, 1 MiB maximum blocks, 1 GiB default total input/output limit, staged extraction, CRC-32 per block, and SHA-256 per file.

V3 uses codec IDs as follows:

| ID | Codec | Versions |
| ---: | --- | --- |
| 0 | RAW bytes | V1, V2, V3 |
| 1 | S3 RLE pairs | V1, V2, V3 |
| 2 | Original S3 LZ77 with one-byte distances | V2 only; interpretation unchanged |
| 3 | S3 LZ Extended | V3 only |

The V2 writer remains the default for the interpreted codec. `NativeS3Codec` writes a V3 header. A V1 or V2 header containing codec 3 is invalid. The V3 reader continues to accept V1/V2 archives and dispatches codec 3 to the native S3 decoder. V3 decompression currently requires Linux x86-64 and a C compiler available to the native toolchain.

## Codec 3 token stream

The payload is a sequence of control bytes and data. Every control value is one byte:

* `0..127`: literal run of `control + 1` bytes, followed by that many literal bytes (1..128 bytes).
* `128..255`: match run of `control - 125` bytes (3..130 bytes), followed by a 16-bit unsigned little-endian distance (1..65535).

The match source begins `distance` bytes before the current output position. Bytewise copying permits overlapping matches. A decoder rejects a zero distance, a distance larger than already-produced output, a truncated token, a token that exceeds the declared raw size, invalid bytes, and a final output length different from the block header. The outer container additionally checks the block CRC and file SHA-256.

The encoder emits codec 3 only when its token payload is shorter than RAW. Its search uses a 65,536-bucket hash table and a bounded hash chain. Each chain candidate is tested against the input up to 130 bytes; the encoder never performs an unbounded or quadratic scan. The hash table and predecessor list are caller-owned scratch arrays. Per-block window and chain limits are explicit arguments and do not alter the decoding rules.

## Native profiles and limits

| Profile | Window | Hash-chain candidates per position |
| --- | ---: | ---: |
| FAST | 4 KiB | 4 |
| BALANCED | 32 KiB | 16 |
| EXTREME | 65,535 bytes | 64 |

Both values change actual LZ search. The encoder permits a configured chain limit through 128 and a window through 65,535 bytes. Each block is capped at 1 MiB. LZ output reserves `2*n + 3` bytes before selection, enough for fragmented literal/match tokens, the codec byte, and ABI slack, then falls back to RAW whenever the final token stream is not smaller. The exported FFI assembly has a 50-billion logical-instruction budget per loaded native artifact execution lifetime. Serial exported calls, including calls into different kernels in that artifact, share the same counter; it is not reset at each invocation or kernel boundary. Algorithm loops are also bounded by block size and chain depth. The native S3 kernels do not allocate: the C ABI shim validates arguments, expands byte inputs to the S3 compiler's 16-bit tryte representation, allocates bounded scratch/output arrays, invokes the exported S3 functions, narrows result bytes, then frees its allocations. The signatures and status values are declared in `native_bridge.h`. This bridge has two byte/tryte conversion copies; it does not interpret S3 loops in Python.

`NativeS3Codec.encode_block_with_reason()` exposes a deterministic choice record. It can choose RAW above the configured analysis cap or when bounded samples look high-entropy and non-repeating; power-of-two distance probes guard common far repeats. Otherwise it runs RLE and, for blocks of at least four bytes, LZ Extended, then chooses the smaller compressed payload. A missed prediction can reduce compression but cannot compromise decoding. RAW is the fallback for every block that is not made smaller. `compress_path(..., decision_callback=...)` can capture the chosen codec, payload size, and reason for every block without adding non-standard metadata to the container.

## Streaming and compatibility

File input is read one block at a time. Archive output is first written to a sibling temporary file, flushed and synced, then promoted with an atomic replace. An input size/mtime change or codec/I/O error removes the temporary output. Extraction validates into a private staging directory before moving files into the requested destination. Blocks are independent; no history or state is shared between blocks.

The existing V1 and V2 fixtures and tests remain authoritative. No new token interpretation is applied to codec ID 2. The V2 corpus manifest and its 45 file hashes are indexed in `benchmarks/s3-compact-v3/v2-baseline.json`; new V3 corpus files are synthetic, deterministic, and separately manifested.

## Research status

V3 does not add Huffman or rANS to the archive format. The current codec 3 stream has no entropy table overhead and carries only literal runs, match controls, and 16-bit distances. Entropy coding would require a new format version or codec ID, canonical table serialization, bounded table validation, and end-to-end cost measurement. V3 benchmarks first establish native and block-size costs. A separate analysis in the campaign report records why entropy coding remains a follow-up rather than changing this format.
