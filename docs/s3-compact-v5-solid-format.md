# S3 Solid Groups v1 experimental format

S3 Solid Groups is an experimental container with its own magic, `S3SOLID\0`, and version 1. It is not an S3C V4/V5 file and is not registered in `s3_compact.archive` or the CLI. The V1/V2/V3 S3C formats and codec IDs are unchanged.

## Header and metadata integrity

The fixed header is little-endian `<8sHHIIQQ32s>` (68 bytes):

| Field | Type | Meaning |
|---|---|---|
| magic | 8 bytes | `S3SOLID\0` |
| version | u16 | 1 |
| flags | u16 | Must be zero |
| file_count | u32 | Number of indexed files |
| group_count | u32 | Number of independently decoded groups |
| file_index_size | u64 | File-index bytes immediately after the header |
| group_index_size | u64 | Group-index bytes after the file index |
| metadata_sha256 | 32 bytes | SHA-256 over the 36-byte header prefix (all fixed fields except this digest), file index, and group index |

This digest detects accidental metadata changes; it is unkeyed and does not authenticate an archive against an attacker who can rewrite the file. File SHA-256 values and group CRC-32 values are also integrity checks, not authenticity guarantees.

Group payload bytes follow the indexes in group-index order. Each group offset is relative to the first payload byte, and group ranges must be contiguous with no gaps or trailing data.

## Canonical integer and file index

Index integers use canonical unsigned LEB128, limited to ten bytes and `u64`. Non-canonical encodings, overflow, and truncated varints are rejected. File records are in canonical UTF-8 path order and contain:

1. path byte length and UTF-8 path,
2. uncompressed file size,
3. segment count,
4. for each ordered segment: group ID, offset within the group's uncompressed bytes, segment length,
5. the file's 32-byte SHA-256 digest.

Empty files have no segments and use SHA-256 of the empty byte string. Non-empty segments must cover the file's declared size exactly. Group ranges must be covered exactly once by the file index: overlapping, missing, and unreferenced bytes are rejected. Existing S3 path rules reject traversal, invalid UTF-8, non-canonical paths, duplicate/case-fold collisions, and file/directory prefix conflicts.

## Group index and payload

Each group-index record contains:

1. uncompressed size and payload size as canonical varints,
2. one codec ID byte,
3. CRC-32 of the complete uncompressed group as little-endian `u32`,
4. payload offset as a canonical varint.

The current maximum uncompressed group is 1 MiB. Groups decode independently and serve as reset checkpoints. Files may span groups; one-file extraction decodes only the groups referenced by its segments, then verifies the reconstructed file SHA-256. A corrupt group therefore does not prevent extraction from an unrelated intact group. Full archive verification decodes all groups and checks all group CRCs and file SHA-256 values.

| ID | Meaning in S3 Solid v1 |
|---:|---|
| 0 | RAW |
| 1 | RLE |
| 3 | Existing V3 LZ Extended |
| 128 (`0x80`) | Private injected experimental codec only; currently the isolated LZ+Huffman experiment |

ID `0x80` is a local S3 Solid experiment value, not an S3C codec ID. Reading it requires injecting the matching decoder. S3C codec ID 4 is neither assigned nor accepted here.

The encoder concatenates file bytes in path order into bounded groups before compression. This lets the codec find redundancy across file boundaries within one group. No dictionary state crosses a group boundary; the next group resets the codec and can be independently verified/extracted.

## Limits and status

The implementation currently limits files to 100,000, groups to 100,000, total uncompressed content to 1 GiB, combined indexes to 64 MiB, and paths to 4,096 UTF-8 bytes. Unknown versions, flags, codec IDs, offsets, group references, invalid checksums, and trailing bytes are rejected. Packing writes to a temporary sibling, flushes it, and atomically replaces the destination after validation. Extraction verifies into staging and promotes only after successful checks.

This is a tested research prototype, not a production archive feature. It has no CLI integration, no streaming index reader, and no shared history between separately encoded group blocks. The experimental 0x80 codec has higher CPU and initialization costs than plain LZ and must not be treated as a general recommendation.
