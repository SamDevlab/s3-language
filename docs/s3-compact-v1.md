# S3 Compact V1

S3 Compact is an experimental lossless archive and codec project. V1 supports
one file or a directory tree per `.s3c` archive. The current codec is an S3 RLE
encoder with RAW fallback. This is a correctness baseline, not a claim of
competitive compression.

## Compiler and execution boundary

The project uses the S3 0.6 source syntax and the Python reference compiler
from `s3-bootstrap` 1.0.0. The S3 byte codec is in
[`s3_compact/rle.s3`](../s3_compact/rle.s3). It is compiled to IR and executed
by the hosted IR emulator through the project-local bridge in
[`codec.py`](../s3_compact/codec.py).

The bridge handles binary file I/O, archive records, and CLI arguments in
Python because the S3 language does not expose a file API. The byte-by-byte
RLE decision, emission, and decode loops execute from the S3 source. No
external compressor is used to produce S3C payloads.

S3C-NG in this checkout is a research compiler source set. Its compiler
components are not the default compiler, do not have an independent published
version number, and are not used to compile this codec. The repository's
native S3 path supports Linux x86-64 only; this work ran on Windows AMD64, so
native execution is not claimed. The runtime wrapper also uses a private hosted
IR invocation interface, which is an experimental compatibility risk.

## `.s3c` V1 binary format

All integers are unsigned little-endian unless stated otherwise. There is no
padding between records. Readers reject unknown versions, flags, codecs,
non-zero reserved fields, truncation, inconsistent lengths, and trailing data.

### Archive header (16 bytes)

| Offset | Width | Field | V1 value or rule |
| ---: | ---: | --- | --- |
| 0 | 8 | Magic | ASCII `S3CMPACT` |
| 8 | 2 | Version | `1` |
| 10 | 2 | Flags | `0` |
| 12 | 4 | File count | At most 100,000 |

### File entry header (52 bytes), followed by its path

| Width | Field | Rule |
| ---: | --- | --- |
| 2 | Path byte length | 1–4,096 UTF-8 bytes |
| 2 | Reserved | Must be zero |
| 8 | Original file size | Unsigned byte count |
| 4 | Block size | 1–1,048,576 bytes; writer default is 65,536 |
| 4 | Block count | Must equal `ceil(file_size / block_size)` |
| 32 | SHA-256 | Digest of the complete original file |
| variable | Relative path | Canonical UTF-8, slash-separated, no NUL |

The writer emits paths relative to the input directory. A single-file archive
stores the input basename. Paths must be relative and canonical Unicode NFC.
Absolute paths, drive prefixes, backslashes, empty components, `.` / `..`,
Windows device names, non-portable characters, and case-folding collisions
are rejected.

### Block record (16-byte header), followed by payload

| Width | Field | Rule |
| ---: | --- | --- |
| 1 | Codec ID | `0` RAW, `1` RLE |
| 1 | Flags | Must be zero |
| 2 | Reserved | Must be zero |
| 4 | Raw size | Exact size expected for this block |
| 4 | Payload size | Encoded byte count |
| 4 | CRC-32 | IEEE CRC-32 over the uncompressed block |
| variable | Payload | Codec-specific bytes |

RAW payload length must equal raw size. RLE payload is pairs of `(count,
octet)` bytes; counts are 1–255 and payload length is even and smaller than
raw size. The encoder only selects RLE when its complete representation is
smaller than RAW. The final block may be shorter than the configured block
size. Empty files have zero blocks and the SHA-256 of the empty byte string.

The format caps each block at 1 MiB and file count at 100,000. The CLI defaults
to a 1 GiB total input/output limit. It checks these bounds before reading
payloads or asking S3 to allocate an output buffer. Extraction verifies each
block CRC and the file SHA-256 in a private staging directory, checks resolved
output paths remain inside the destination, and then moves verified files into
place. Existing files require `--force`.

## Commands

Run from the repository root:

```console
python -m s3_compact.cli compress file.bin
python -m s3_compact.cli compress project/ --block-size 65536
python -m s3_compact.cli decompress backup.s3c -o restored/
python -m s3_compact.cli list backup.s3c
python -m s3_compact.cli test backup.s3c
python -m s3_compact.cli benchmark file.bin --runs 5 --json benchmark.json
```

`list` validates archive structure and lengths without decompressing payloads.
`test` runs the S3 decoder and verifies block and file digests. Decompression
defaults to a new directory named after the archive beside the current working
directory. The `s3c` console command is installed by the project package.

## Tests and experiments

```console
python -m pytest tests/test_s3_compact.py -q
python -m compileall -q s3_compact tests/test_s3_compact.py
```

The benchmark uses repeated medians and verifies each decoded result by
SHA-256. It compares S3C with Python's ZIP/DEFLATE and with Zstandard, Brotli,
LZ4, or 7-Zip when the corresponding executable is installed. Missing tools
are reported as unavailable. Python `tracemalloc` is reported for the hosted
S3C and ZIP paths; external process peak memory is not measured. Tool timings
include each tool's framing, while S3C timings include its container.

## Current scope and next experiments

Implemented: `.s3c` V1, RAW blocks, S3 RLE blocks, multi-file archives,
per-block CRC-32, per-file SHA-256, structure listing, integrity testing,
verified extraction, and a repeatable benchmark command.

Not implemented: Huffman or ANS entropy coding, LZ77, adaptive codec search
beyond RLE-versus-RAW, deduplication, structural transforms, streaming API,
parallel compression, cancellation, FAST/BALANCED/EXTREME profiles, and
coverage-guided fuzzing. V2 work should first measure S3 hosted execution and
profile container overhead, then consider a bounded LZ codec and a public
compiler API for invoking non-`main` S3 functions with byte arguments.
