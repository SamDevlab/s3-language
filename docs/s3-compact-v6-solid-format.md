# S3 Solid V2 experimental format

S3 Solid is a separate experimental container with magic `S3SOLID\0`. Its
version number is independent from S3C V1, V2, and V3. This document describes
the V2 wire format implemented by `s3_compact.solid_archive`; it does not
change any S3C format or codec ID.

## Fixed header

All integers are little-endian. The fixed header is 100 bytes, encoded by
`<8sHHIIIIQQQQQ32s>`:

| Field | Type | Meaning |
|---|---:|---|
| magic | 8 bytes | `S3SOLID\0` |
| version | u16 | `2` |
| flags | u16 | Bit 0 means at least one group uses experimental codec `0x80`; all other bits are invalid |
| file_count | u32 | Number of file records, at most 100,000 |
| group_count | u32 | Number of independently decoded payload groups, at most 100,000 |
| group_capacity | u32 | Fixed uncompressed capacity of all groups except the last; 1 through 1 MiB |
| page_count | u32 | `ceil(file_count / 64)` |
| total_raw_size | u64 | Sum of all file sizes, at most 1 GiB |
| page_directory_size | u64 | Bytes in the page directory |
| page_data_size | u64 | Bytes in compressed or raw file-index pages |
| sha_table_size | u64 | Exactly `file_count * 32` bytes |
| group_index_size | u64 | Bytes in the group index |
| metadata_sha256 | 32 bytes | Digest over the packed fixed fields before this digest, followed by the page directory, SHA table, group index, and page data in that order |

The metadata digest is an unkeyed corruption check. It does not authenticate
an archive against an attacker who can rewrite the archive and recompute the
digest. Group CRC-32 and per-file SHA-256 have the same integrity, not
authenticity, limitation.

## Section order

Immediately after the fixed header, sections appear in this order:

1. `page_directory` (`page_directory_size` bytes)
2. `sha_table` (`sha_table_size` bytes)
3. `group_index` (`group_index_size` bytes)
4. `page_data` (`page_data_size` bytes)
5. independently encoded group payloads, in group-index order

Every section is bounded by the 64 MiB combined index limit. Group payload
offsets are implicit: the first payload starts after the complete metadata and
each next payload follows the previous payload. No gaps or trailing bytes are
accepted.

## Integer encoding and file pages

Index integers use canonical unsigned LEB128, at most ten bytes and within
u64. Non-canonical, truncated, or overflowing values are rejected.

The directory contains one restart entry per page. Each entry is:

1. first file ordinal (varint)
2. file count (varint; 64 except for the final page)
3. uncompressed content start offset (varint)
4. sum of file sizes in the page (varint)
5. offset into `page_data` (varint)
6. decoded page byte count (varint)
7. stored page byte count (varint)
8. page codec ID (u8)
9. first path byte count (varint) and first path (UTF-8 bytes)

Entries cover all file ordinals, raw content bytes, and page-data bytes
contiguously. First paths are strictly increasing and every page's raw content
start is the preceding page's raw end. The first path is repeated here as a
restart key so binary search can select a bounded page interval.

Each decoded page contains exactly its declared number of file records. A
record is:

1. common-prefix length in bytes with the preceding UTF-8 path (varint; zero
   for the first path in each page)
2. suffix length (varint) and suffix bytes
3. file size (varint)

Paths are canonical, valid UTF-8, sorted by encoded path order, and checked
against the archive's traversal, collision, and file/directory conflict
rules. A page has at most 64 records and at most 64 times the maximum path
length plus record overhead in decoded bytes. Page codec IDs are `0` (RAW) or
`3` (existing LZ Extended); the writer uses LZ only when it makes the complete
page smaller.

The SHA table is a dense array of 32-byte SHA-256 digests in file ordinal
order. No digest is truncated or inferred. A selected file's record ordinal
selects its complete digest.

## Group index and payload layout

Each group-index record contains a canonical varint stored payload size, one
codec ID byte, and a little-endian CRC-32 of the complete uncompressed group.
Uncompressed sizes and payload offsets are derived:

```text
group_count = ceil(total_raw_size / group_capacity)
raw_size[i] = min(group_capacity, total_raw_size - i * group_capacity)
payload_offset[i] = sum(payload_size[0:i])
```

Files are concatenated in canonical path order. Their extents are derived from
the cumulative file sizes; files may cross group boundaries, and empty files
have no group segment. This makes the group packing rule part of the V2
format. Group codecs are scoped to S3 Solid: `0` RAW, `1` RLE, `3` LZ Extended,
and `0x80` for an explicitly injected experimental decoder. Flag bit 0 must
agree with the presence of codec `0x80`. The experimental ID is not an S3C
codec ID, and archives using it cannot be decoded unless the matching codec is
explicitly supplied.

Groups decode independently. A selected-file extraction binary-searches the
page restart paths, validates the selected page and its neighboring path
boundaries, then decodes only groups intersecting the selected file's extent.
Full listing decodes all index pages; full verification also checks every
group CRC and every file SHA-256.

## Compatibility and platform limits

The reader dispatches on the S3 Solid version and retains the V1 reader and
writer. The default API writer remains V1 for compatibility; V2 is selected
explicitly with `format_version=2`. V1 S3C readers and writers are unchanged.
`0x80` remains isolated to explicitly experimental Solid archives.

Native LZ encoding and decoding currently requires little-endian Linux on
x86-64. V2 RAW index pages remain portable. Compressed index pages require the
same native LZ runtime to list or extract. Automatic index compression falls
back to RAW at write time when the runtime is unavailable; forcing `lz` fails
instead. Limits are 100,000 files, 100,000 groups, 1 GiB total raw bytes, 64
MiB combined index bytes, 4,096 UTF-8 path bytes, 1 MiB group capacity, and 64
files per index page.

This is a research format. It is not enabled in the S3C reader or production
path.
