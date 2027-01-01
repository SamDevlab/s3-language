# S3 Compact V4 native Huffman experiment

This isolated component implements bounded native canonical Huffman coding for byte token streams. It is not wired into S3C, and no codec ID is assigned. V3 framing and codec behavior remain unchanged.

## Bounds and API

- Maximum input or output block: 1 MiB.
- Alphabet: 0–256 distinct byte values.
- Maximum code length: 15 bits.
- Encoder: `s3_native_huffman_encode(input, output, scratch)` returns payload bytes written, `-1` for invalid input or insufficient buffers, and `-2` when the generated tree exceeds the 15-bit code limit. `-2` is a caller fallback signal.
- Decoder: `s3_native_huffman_decode(payload, expected_length, output, scratch)` returns the decoded byte count or `-1` for malformed input, inconsistent sizes, or insufficient buffers.
- Scratch requirement: 3,643 `i64` cells. The encoder builds a deterministic minimum-weight binary tree by scanning at most 511 active nodes for up to 255 merges, bounded by O(256²) work. It emits canonical codes from the resulting lengths and refuses a tree whose depth exceeds 15 instead of emitting invalid lengths.

## Experimental payload

The sparse format begins with a 10-byte little-endian header:

| Offset | Size | Meaning |
| --- | ---: | --- |
| 0 | 4 | Uncompressed token byte count |
| 4 | 4 | Number of meaningful Huffman bits |
| 8 | 2 | Number of alphabet entries |

The header is followed by `symbol_count` pairs of `(symbol:u8, code_length:u8)`, sorted by strictly increasing symbol. Lengths are 1–15. The remaining bytes contain the canonical code stream, most-significant bit first. The final byte is padded with zero bits. Empty input uses a zeroed header and no table or bitstream. A one-symbol alphabet uses a one-bit code.

The encoder's output buffer must be large enough for the 10-byte header, up to 512 table bytes, and `ceil(15 * input_length / 8)` bitstream bytes. Any future adaptive chooser must compare this complete payload, including the sparse table, against LZ Extended and RAW.

## Decoder validation

The decoder checks block and scratch/output bounds, byte values, header lengths, symbol count, strictly ordered unique table entries, code lengths, canonical code-space oversubscription, and incomplete tables. An incomplete table is accepted only for the one-symbol/one-bit special case. It requires the declared bitstream byte count to match the payload exactly, consumes exactly the declared meaningful bits while producing exactly the requested tokens, and rejects nonzero padding.

The native probe compiles the S3 source with the x86-64 FFI toolchain and runs it through ctypes. It covers empty and single-symbol inputs, 2- and 3-symbol distributions, text/code-like bytes, all 256 byte values, duplicate/unordered/oversubscribed/incomplete tables, truncated tables and streams, trailing bytes, nonzero padding, and a Fibonacci distribution that triggers the explicit depth fallback.

## Reproduction and status

Run on Linux x86-64 with a C compiler and the repository Python environment:

~~~sh
python3 benchmarks/s3-compact-v4/huffman_native_probe.py
python3 -m pytest tests/test_s3_compact_v4_huffman.py -q
~~~

This proves the isolated S3 kernel and its probe cases only. It does not establish whole-archive V4 framing, compression-ratio gains, adaptive selection, fuzz coverage, or cross-version interoperability. Keep the component experimental until those are integrated and measured; do not use codec ID 4 yet.
