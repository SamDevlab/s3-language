# S3 Solid V3 experimental format

S3 Solid is an experimental container independent of the S3C V1, V2, and V3
formats. This document describes the V3 wire format implemented by
`s3_compact.solid_archive`. V3 adds an explicit integrity contract; it does
not change existing S3C codec meanings or S3SOLID V1/V2 semantics.

V3 is opt-in. The `pack_solid_directory` API selects it with
`format_version=3` and an explicit `integrity_mode` of `file-sha256` or
`group-sha256`. The default writer format remains V2. V1 and V2 readers and
writers remain available.

## Fixed header

All integers are little-endian. The fixed header is 102 bytes, encoded by
`<8sHHHIIIIQQQQQ32s>`:

| Field | Type | Meaning |
|---|---:|---|
| magic | 8 bytes | `S3SOLID\0` |
| version | u16 | `3` |
| flags | u16 | Bit 0 means at least one group uses experimental codec `0x80`; other bits are invalid |
| integrity_id | u16 | `1` = `file-sha256`; `2` = `group-sha256`; other values are rejected |
| file_count | u32 | Number of file records, at most 100,000 |
| group_count | u32 | Number of independent groups, at most 100,000 |
| group_capacity | u32 | Maximum uncompressed bytes per group; from 1 through 1 MiB |
| page_count | u32 | `ceil(file_count / 64)` |
| total_raw_size | u64 | Sum of file sizes, at most 1 GiB and the caller's configured output limit |
| page_directory_size | u64 | Bytes in the page directory |
| page_data_size | u64 | Bytes in the compressed or raw file-index pages |
| sha_table_size | u64 | `file_count * 32` for `file-sha256`; zero for `group-sha256` |
| group_index_size | u64 | Bytes in the group index |
| metadata_sha256 | 32 bytes | SHA-256 over the packed header fields before this digest, then the page directory, SHA table, group index, and page data in that order |

The metadata digest is an unkeyed corruption check. It detects accidental
changes to the covered header fields and metadata, but does not authenticate an
archive against an adversary able to change the data and recompute hashes. No
V3 integrity mode provides origin authentication.

## Section order and bounds

Immediately after the fixed header, sections appear in this order:

1. `page_directory` (`page_directory_size` bytes)
2. `sha_table` (`sha_table_size` bytes; empty in group mode)
3. `group_index` (`group_index_size` bytes)
4. `page_data` (`page_data_size` bytes)
5. independently encoded group payloads, in group-index order

The combined index sections are limited to 64 MiB. Integer fields in the
indexes use canonical unsigned LEB128, at most ten bytes and within u64.
Non-canonical, truncated, or overflowing varints are rejected. Section sizes
and payload extents must fit within the archive. Group payload offsets are
implicit: the first starts after all sections and each following payload
starts immediately after the prior one. The group index must cover the payload
area exactly; trailing or missing data is rejected.

V3 uses 64-file front-coded index pages and the same bounded page directory
and page validation as V2. The page directory gives restart paths for indexed
lookup. Each decoded page contains exactly its declared number of records.
Paths must be canonical valid UTF-8, sorted by encoded path order, and comply
with archive traversal, collision, and file/directory conflict checks. Paths
are limited to 4,096 UTF-8 bytes. Empty files have no group segment. Files may
span group boundaries. The file extents are derived from the page records'
file sizes and the fixed group capacity.

The reader enforces at most 100,000 files, 100,000 groups, 1 GiB of raw data,
1 MiB per group, and 64 MiB of combined index sections. V3 has no shared
cross-group dictionary, group dependencies, or checkpoints: dependencies and
checkpoint count are implicitly zero. Every group decodes independently.

## Integrity modes

### `file-sha256` (`integrity_id=1`)

The SHA table is a dense array of exactly 32 bytes per file, in file ordinal
order. Each digest is the SHA-256 of that file's original bytes. Each group
index record contains a canonical varint stored payload size, one codec ID
byte, and a little-endian CRC-32 of the complete uncompressed group.

Listing validates the complete metadata digest and index structure. Full
verification checks every group's decoded size and CRC-32, then checks every
file's size and SHA-256. Selective extraction checks the metadata, each group
needed by the selected file, and the selected file's complete SHA-256.

### `group-sha256` (`integrity_id=2`)

The SHA table is empty. Each group-index record contains a canonical varint
stored payload size, one codec ID byte, and the 32-byte SHA-256 of the complete
uncompressed group. The group hash is calculated over decoded raw bytes. The
metadata digest covers the group index, so it also covers the stored group
hashes and the offsets and sizes used to locate those groups.

Listing validates the metadata digest and index structure but does not decode
payloads. Full verification decodes every group and checks its exact declared
size and group SHA-256. Selective extraction decodes every group intersecting
the selected file and checks its exact size and SHA-256 before copying any of
that group's bytes into extraction staging. The selected file's final size is
also checked. Extraction promotes staged files only after all selected groups
have passed validation.

This mode verifies the recovered bytes at group granularity. It does **not**
store or verify an individual expected digest for each file, and it must not be
described as providing per-file SHA-256. If a file spans groups, every
intersecting group must pass. A selective extraction does not inspect unrelated
groups; full verification checks all groups.

## Codec IDs and group layout

Group raw sizes and data offsets are derived:

```text
group_count = ceil(total_raw_size / group_capacity)
raw_size[i] = min(group_capacity, total_raw_size - i * group_capacity)
payload_offset[i] = sum(payload_size[0:i])
```

Group codec IDs are scoped to S3 Solid: `0` RAW, `1` RLE, `3` existing LZ
Extended, and `0x80` for an explicitly injected experimental decoder. The codec
ID is one byte in each group-index record. Header flag bit 0 must agree with
whether any group uses codec `0x80`. That codec remains opt-in and is not an
S3C codec ID; such archives require the matching decoder.

The group-index integrity field depends on the declared mode: four-byte CRC-32
in `file-sha256` mode, or a full 32-byte group SHA-256 in `group-sha256` mode.
No other record shape is valid for a given mode. Unknown integrity IDs, flags,
codec IDs, malformed records, invalid group coverage, and truncated payloads
are rejected.

## Merkle research and security limits

V3 does not implement a Merkle tree. The complete metadata is already covered
by one metadata digest, and the group index carries the hashes needed to check
groups. A separate tree would add nodes and proof-handling complexity without
a demonstrated benefit for this format's current lookup behavior. Reconsider it
only if a future design can verify selected pages or groups without reading and
validating the complete metadata envelope, and measured proof storage or access
costs justify that change.

All SHA-256 values and CRC-32 values here are integrity checks, not signatures
or keyed authentication. An attacker able to rewrite an archive can replace
payloads, indexes, and their unkeyed hashes together. Use a separately trusted
signature or keyed mechanism if archive origin or tamper resistance against an
active attacker is required.

## Compatibility and validation status

S3SOLID V1 and V2 wire formats and their verification contracts are unchanged.
V3 is a separately versioned S3SOLID container, not S3C V3. V2 remains the
default indexed format; V3 must be explicitly selected
with an integrity mode. Existing S3C V1, V2, and V3 readers and codec
semantics are independent of this container.

This document describes the experimental V3 implementation and its intended
integrity contracts; it does not assert that the full compatibility, security,
or performance validation campaign has passed. See the V7 benchmark and test
artifacts for measured results and current validation status.
