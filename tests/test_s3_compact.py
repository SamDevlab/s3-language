from __future__ import annotations

import hashlib
import os
from pathlib import Path
import random
import struct

import pytest

from s3_compact.archive import (
    BLOCK_HEADER,
    ENTRY_HEADER,
    HEADER,
    MAGIC,
    VERSION,
    VERSION_V3,
    compress_path,
    extract_archive,
    list_archive,
    test_archive as verify_archive,
)
from s3_compact.codec import CodecError, RAW_CODEC, RLE_CODEC, S3Codec


def test_s3_codec_roundtrips_empty_edges_all_octets_and_runs() -> None:
    codec = S3Codec(max_block_bytes=4096)
    samples = (
        b"",
        b"\x00",
        bytes(range(256)),
        b"A" * 300,
        bytes([0, 255]) * 64,
        b"Z" * 255 + b"Z" * 255 + b"!",
    )
    for sample in samples:
        codec_id, payload = codec.encode_block(sample)
        assert codec.decode_block(codec_id, payload, len(sample)) == sample
    assert codec.encode_block(b"")[0] == RAW_CODEC
    assert codec.encode_block(b"A" * 300)[0] == RLE_CODEC
    assert codec.encode_block(bytes(range(256)))[0] == RAW_CODEC


def test_s3_codec_rejects_malformed_rle_and_size_claims() -> None:
    codec = S3Codec(max_block_bytes=256)
    with pytest.raises(CodecError, match="unknown codec"):
        codec.decode_block(9, b"", 0)
    with pytest.raises(CodecError, match="RAW payload"):
        codec.decode_block(RAW_CODEC, b"x", 2)
    with pytest.raises(CodecError, match="RLE payload"):
        codec.decode_block(RLE_CODEC, b"\x01", 10)
    with pytest.raises(CodecError, match="rejected"):
        codec.decode_block(RLE_CODEC, bytes((255, 65)), 10)
    with pytest.raises(CodecError, match="rejected"):
        codec.decode_block(RLE_CODEC, bytes((4, 65)), 10)
    with pytest.raises(CodecError, match="configured codec limit"):
        codec.decode_block(RAW_CODEC, b"", 257)


def test_seeded_property_roundtrips_cover_raw_and_rle_blocks() -> None:
    codec = S3Codec(max_block_bytes=4096)
    randomizer = random.Random(0x533343)
    samples = [
        bytes(randomizer.randrange(256) for _ in range(size))
        for size in (1, 2, 15, 63, 255, 1024)
    ]
    samples.extend(bytes((index * 17) & 255 for index in range(size)) for size in (0, 255, 1024))
    for sample in samples:
        mode, payload = codec.encode_block(sample)
        assert codec.decode_block(mode, payload, len(sample)) == sample


def test_single_file_archive_roundtrip_empty_and_nonempty(tmp_path: Path) -> None:
    source = tmp_path / "mixed.bin"
    source.write_bytes(bytes(range(256)) + b"R" * 700 + b"\x00\xff")
    archive, entries = compress_path(source, block_size=128)
    assert archive == tmp_path / "mixed.bin.s3c"
    assert len(entries) == 1
    assert entries[0].sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert list_archive(archive)[0].path == source.name
    assert verify_archive(archive)[0].size == source.stat().st_size

    destination = tmp_path / "restored"
    extract_archive(archive, destination)
    assert (destination / source.name).read_bytes() == source.read_bytes()


def test_directory_archive_roundtrip_supports_empty_files_and_nested_paths(tmp_path: Path) -> None:
    source = tmp_path / "project"
    (source / "src" / "nested").mkdir(parents=True)
    (source / "empty.txt").write_bytes(b"")
    (source / "src" / "main.s3").write_bytes(b"fn main() -> i64:\n    return 42\n")
    (source / "src" / "nested" / "repeat.bin").write_bytes(b"abc" * 300)

    archive, entries = compress_path(source, block_size=64)
    assert [entry.path for entry in entries] == [
        "empty.txt",
        "src/main.s3",
        "src/nested/repeat.bin",
    ]
    destination = tmp_path / "out"
    extract_archive(archive, destination)
    for relative in ("empty.txt", "src/main.s3", "src/nested/repeat.bin"):
        assert (destination / relative).read_bytes() == (source / relative).read_bytes()


def test_archive_rejects_overwrite_and_input_output_identity(tmp_path: Path) -> None:
    source = tmp_path / "input.bin"
    source.write_bytes(b"data")
    output, _ = compress_path(source)
    with pytest.raises(FileExistsError):
        compress_path(source, output)
    with pytest.raises(ValueError, match="cannot replace the input"):
        compress_path(source, source, force=True)
    with pytest.raises(FileExistsError):
        extract_archive(output, tmp_path)


def test_archive_rejects_truncation_bad_magic_and_corrupt_payload(tmp_path: Path) -> None:
    source = tmp_path / "repeat.bin"
    source.write_bytes(b"Q" * 200)
    archive, _ = compress_path(source, block_size=200)
    original = archive.read_bytes()

    truncated = tmp_path / "truncated.s3c"
    truncated.write_bytes(original[:-1])
    with pytest.raises(ValueError, match="truncated"):
        verify_archive(truncated)

    bad_magic = tmp_path / "magic.s3c"
    bad_magic.write_bytes(b"BADMAGIC" + original[len(MAGIC):])
    with pytest.raises(ValueError, match="magic"):
        list_archive(bad_magic)

    bad_version = tmp_path / "version.s3c"
    bad_version.write_bytes(HEADER.pack(MAGIC, VERSION_V3 + 1, 0, 0))
    with pytest.raises(ValueError, match="unsupported S3C version"):
        list_archive(bad_version)

    corrupt = tmp_path / "corrupt.s3c"
    changed = bytearray(original)
    path_length = ENTRY_HEADER.unpack_from(changed, HEADER.size)[0]
    block_start = HEADER.size + ENTRY_HEADER.size + path_length
    codec_id, _, _, raw_size, payload_size, _ = BLOCK_HEADER.unpack_from(changed, block_start)
    assert codec_id == RLE_CODEC
    changed[block_start + BLOCK_HEADER.size + payload_size - 1] ^= 1
    corrupt.write_bytes(changed)
    with pytest.raises(ValueError, match="CRC-32|SHA-256"):
        verify_archive(corrupt)


def test_archive_rejects_traversal_duplicate_paths_and_expansion_bomb(tmp_path: Path) -> None:
    def single_entry(path: bytes, original: bytes, codec_id: int, payload: bytes) -> bytes:
        block_count = 0 if not original else 1
        blob = bytearray(HEADER.pack(MAGIC, VERSION, 0, 1))
        blob.extend(ENTRY_HEADER.pack(
            len(path), 0, len(original), max(len(original), 1), block_count, hashlib.sha256(original).digest()
        ))
        blob.extend(path)
        if block_count:
            import zlib

            blob.extend(BLOCK_HEADER.pack(codec_id, 0, 0, len(original), len(payload), zlib.crc32(original)))
            blob.extend(payload)
        return bytes(blob)

    traversal = tmp_path / "traversal.s3c"
    traversal.write_bytes(single_entry(b"../x", b"A", RAW_CODEC, b"A"))
    with pytest.raises(ValueError, match="unsafe component"):
        list_archive(traversal)

    bomb = tmp_path / "bomb.s3c"
    bomb.write_bytes(single_entry(b"x", b"AAAA", RLE_CODEC, bytes((255, 65))))
    with pytest.raises(CodecError, match="rejected"):
        verify_archive(bomb)

    first = single_entry(b"same", b"A", RAW_CODEC, b"A")
    second = single_entry(b"SAME", b"B", RAW_CODEC, b"B")
    duplicates = tmp_path / "duplicate.s3c"
    duplicates.write_bytes(
        HEADER.pack(MAGIC, VERSION, 0, 2) + first[HEADER.size:] + second[HEADER.size:]
    )
    with pytest.raises(ValueError, match="colliding paths"):
        list_archive(duplicates)

    file_then_child = tmp_path / "file-then-child.s3c"
    file_then_child.write_bytes(
        HEADER.pack(MAGIC, VERSION, 0, 2)
        + single_entry(b"tree", b"A", RAW_CODEC, b"A")[HEADER.size:]
        + single_entry(b"tree/child", b"B", RAW_CODEC, b"B")[HEADER.size:]
    )
    with pytest.raises(ValueError, match="colliding paths"):
        list_archive(file_then_child)

    child_then_file = tmp_path / "child-then-file.s3c"
    child_then_file.write_bytes(
        HEADER.pack(MAGIC, VERSION, 0, 2)
        + single_entry(b"tree/child", b"B", RAW_CODEC, b"B")[HEADER.size:]
        + single_entry(b"tree", b"A", RAW_CODEC, b"A")[HEADER.size:]
    )
    with pytest.raises(ValueError, match="colliding paths"):
        list_archive(child_then_file)


def test_archive_version_and_trailing_bytes_are_rejected(tmp_path: Path) -> None:
    empty_archive = tmp_path / "empty.s3c"
    empty_archive.write_bytes(HEADER.pack(MAGIC, VERSION_V3 + 1, 0, 0))
    with pytest.raises(ValueError, match="unsupported S3C version"):
        list_archive(empty_archive)
    empty_archive.write_bytes(HEADER.pack(MAGIC, VERSION, 0, 0) + b"tail")
    with pytest.raises(ValueError, match="trailing data"):
        list_archive(empty_archive)


def test_malicious_declared_sizes_and_counts_fail_before_payload_reads(tmp_path: Path) -> None:
    path = b"x"
    huge_size = tmp_path / "huge.s3c"
    huge_size.write_bytes(
        HEADER.pack(MAGIC, VERSION, 0, 1)
        + ENTRY_HEADER.pack(len(path), 0, 0xFFFFFFFFFFFFFFFF, 1, 0, bytes(32))
        + path
    )
    with pytest.raises(ValueError, match="block count"):
        list_archive(huge_size)

    too_many = tmp_path / "many.s3c"
    too_many.write_bytes(HEADER.pack(MAGIC, VERSION, 0, 100_001))
    with pytest.raises(ValueError, match="file count"):
        list_archive(too_many)
