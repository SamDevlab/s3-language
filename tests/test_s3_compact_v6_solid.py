from __future__ import annotations

import hashlib
import platform
from pathlib import Path
import random
import struct
import sys

import pytest

from s3_compact.archive import ArchiveCancelledError
from s3_compact.codec import MAX_BLOCK_BYTES
from s3_compact.native_engine import NativeS3Codec
from s3_compact.solid_archive import (
    MAGIC,
    VERSION_V2,
    V2_HEADER,
    _V2_HEADER_PREFIX,
    _decode_varint,
    extract_solid_archive,
    list_solid_archive,
    pack_solid_directory,
    test_solid_archive as verify_solid_archive,
)


def _make_files(root: Path, count: int = 130) -> dict[str, bytes]:
    expected: dict[str, bytes] = {}
    for index in range(count):
        path = f"shared/directory/file-{index:04d}.txt"
        content = (f"record={index:04d};" * (index % 5 + 1)).encode("ascii")
        target = root.joinpath(*path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        expected[path] = content
    return expected


def _repair_v2_digest(data: bytearray) -> None:
    (
        magic, version, flags, file_count, group_count, group_capacity, page_count,
        total_size, directory_size, page_data_size, sha_size, group_size, _digest,
    ) = V2_HEADER.unpack_from(data)
    prefix = _V2_HEADER_PREFIX.pack(
        magic, version, flags, file_count, group_count, group_capacity, page_count,
        total_size, directory_size, page_data_size, sha_size, group_size,
    )
    position = V2_HEADER.size
    directory = data[position:position + directory_size]
    position += directory_size
    sha_table = data[position:position + sha_size]
    position += sha_size
    group_index = data[position:position + group_size]
    position += group_size
    page_data = data[position:position + page_data_size]
    data[_V2_HEADER_PREFIX.size:V2_HEADER.size] = hashlib.sha256(
        prefix + directory + sha_table + group_index + page_data
    ).digest()


def test_v2_compact_index_roundtrip_preserves_full_per_file_sha(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    expected = _make_files(source)
    v1_archive = tmp_path / "reference-v1.s3solid"
    v2_archive = tmp_path / "compact-v2.s3solid"

    _, v1_info = pack_solid_directory(
        source, v1_archive, max_group_bytes=128, compress=False, format_version=1
    )
    _, packed = pack_solid_directory(
        source, v2_archive, max_group_bytes=128, compress=False,
        format_version=VERSION_V2, index_codec="raw",
    )
    listed = list_solid_archive(v2_archive)

    assert listed.version == VERSION_V2
    assert listed.group_capacity == 128
    assert len(listed.files) == len(expected)
    assert len(listed.groups) == len(packed.groups)
    assert listed.metadata_bytes == V2_HEADER.size + listed.file_index_bytes + listed.group_index_bytes
    assert listed.metadata_bytes < v1_info.metadata_bytes
    assert dict(listed.index_components)["sha256_table"] == 32 * len(expected)
    assert all(entry.sha256 == hashlib.sha256(expected[entry.path]).hexdigest() for entry in listed.files)
    assert verify_solid_archive(v2_archive).files == listed.files

    output = tmp_path / "restored"
    extract_solid_archive(v2_archive, output)
    for name, content in expected.items():
        assert output.joinpath(*name.split("/")).read_bytes() == content


def test_v2_empty_files_and_files_spanning_groups_roundtrip(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "empty").write_bytes(b"")
    (source / "nested" / "large.bin").parent.mkdir(parents=True)
    content = bytes(range(251)) * 3
    (source / "nested" / "large.bin").write_bytes(content)
    archive = tmp_path / "spanning.s3solid"

    _, info = pack_solid_directory(
        source, archive, max_group_bytes=64, compress=False,
        format_version=VERSION_V2, index_codec="raw",
    )
    assert info.version == VERSION_V2
    assert len(next(entry for entry in info.files if entry.path == "empty").segments) == 0
    assert len(next(entry for entry in info.files if entry.path == "nested/large.bin").segments) > 1
    output = tmp_path / "restored"
    extract_solid_archive(archive, output)
    assert (output / "empty").read_bytes() == b""
    assert (output / "nested" / "large.bin").read_bytes() == content


def test_v2_selective_lookup_decodes_only_the_target_groups(tmp_path: Path) -> None:
    if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        pytest.skip("native S3 LZ codec requires Linux x86-64")

    class SpyCodec:
        max_block_bytes = MAX_BLOCK_BYTES

        def __init__(self) -> None:
            self.delegate = NativeS3Codec(profile="fast")
            self.decoded: list[int] = []

        def encode_block(self, raw: bytes) -> tuple[int, bytes]:
            return self.delegate.encode_block(raw)

        def decode_block(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
            self.decoded.append(expected_length)
            return self.delegate.decode_block(codec_id, payload, expected_length)

    source = tmp_path / "source"
    source.mkdir()
    (source / "a").write_bytes(b"A" * 8)
    (source / "b").write_bytes(b"B" * 8)
    (source / "c").write_bytes(b"C" * 8)
    codec = SpyCodec()
    archive = tmp_path / "selective.s3solid"
    pack_solid_directory(
        source, archive, max_group_bytes=16, codec=codec,
        format_version=VERSION_V2, index_codec="raw",
    )
    codec.decoded.clear()

    output = tmp_path / "single"
    _, extracted = extract_solid_archive(archive, output, path="b", codec=codec)
    assert [entry.path for entry in extracted] == ["b"]
    assert codec.decoded == [16]
    assert (output / "b").read_bytes() == b"B" * 8
    assert not (output / "a").exists()


def test_v2_lz_index_pages_roundtrip_and_never_grow_the_index(tmp_path: Path) -> None:
    if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        pytest.skip("native S3 LZ codec requires Linux x86-64")
    source = tmp_path / "source"
    source.mkdir()
    expected = _make_files(source, 256)
    raw_archive = tmp_path / "raw-index.s3solid"
    lz_archive = tmp_path / "lz-index.s3solid"
    _, raw_info = pack_solid_directory(
        source, raw_archive, compress=False, format_version=VERSION_V2, index_codec="raw"
    )
    _, lz_info = pack_solid_directory(
        source, lz_archive, compress=False, format_version=VERSION_V2, index_codec="lz"
    )
    assert lz_info.file_index_bytes <= raw_info.file_index_bytes
    assert list_solid_archive(lz_archive).files == raw_info.files
    target = "shared/directory/file-0188.txt"
    output = tmp_path / "one-file"
    extract_solid_archive(lz_archive, output, path=target)
    assert output.joinpath(*target.split("/")).read_bytes() == expected[target]


def test_v2_metadata_digest_and_front_coded_prefix_validation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "example.txt").write_bytes(b"payload")
    archive = tmp_path / "valid.s3solid"
    pack_solid_directory(
        source, archive, compress=False, format_version=VERSION_V2, index_codec="raw"
    )

    damaged = bytearray(archive.read_bytes())
    fields = V2_HEADER.unpack_from(damaged)
    directory_size, page_data_size, sha_size, group_size = fields[8:12]
    page_data_start = V2_HEADER.size + directory_size + sha_size + group_size
    damaged[page_data_start] ^= 1
    corrupted_digest = tmp_path / "corrupt-digest.s3solid"
    corrupted_digest.write_bytes(damaged)
    with pytest.raises(ValueError, match="metadata SHA-256 mismatch"):
        list_solid_archive(corrupted_digest)

    damaged = bytearray(archive.read_bytes())
    damaged[page_data_start] = 0x80  # overlong prefix varint when paired with suffix length
    _repair_v2_digest(damaged)
    malformed = tmp_path / "malformed-prefix.s3solid"
    malformed.write_bytes(damaged)
    with pytest.raises(ValueError, match="prefix"):
        list_solid_archive(malformed)


def test_v2_selective_missing_path_and_corrupt_sha_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "present").write_bytes(b"content")
    archive = tmp_path / "valid.s3solid"
    pack_solid_directory(
        source, archive, compress=False, format_version=VERSION_V2, index_codec="raw"
    )
    with pytest.raises(FileNotFoundError, match="not present"):
        extract_solid_archive(archive, tmp_path / "missing", path="absent")

    damaged = bytearray(archive.read_bytes())
    fields = V2_HEADER.unpack_from(damaged)
    directory_size, page_data_size, sha_size = fields[8:11]
    sha_start = V2_HEADER.size + directory_size
    damaged[sha_start] ^= 0x40
    _repair_v2_digest(damaged)
    corrupted_sha = tmp_path / "corrupt-sha.s3solid"
    corrupted_sha.write_bytes(damaged)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_solid_archive(corrupted_sha)


def test_v2_noncontiguous_page_content_offset_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_bytes(b"content")
    archive = tmp_path / "valid.s3solid"
    pack_solid_directory(
        source, archive, compress=False, format_version=VERSION_V2, index_codec="raw"
    )

    damaged = bytearray(archive.read_bytes())
    fields = V2_HEADER.unpack_from(damaged)
    directory_size = fields[8]
    directory_start = V2_HEADER.size
    directory_end = directory_start + directory_size
    _, cursor = _decode_varint(damaged, directory_start, directory_end)  # first file
    _, cursor = _decode_varint(damaged, cursor, directory_end)  # file count
    assert damaged[cursor] == 0  # first page must start at raw content offset zero
    damaged[cursor] = 1
    _repair_v2_digest(damaged)
    malformed = tmp_path / "noncontiguous-page.s3solid"
    malformed.write_bytes(damaged)
    with pytest.raises(ValueError, match="raw extent"):
        list_solid_archive(malformed)


def test_v2_single_bit_mutations_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _make_files(source, 12)
    archive = tmp_path / "valid.s3solid"
    pack_solid_directory(
        source, archive, compress=False, format_version=VERSION_V2, index_codec="raw"
    )
    original = archive.read_bytes()
    randomizer = random.Random(0x563653)
    positions = set(range(min(32, len(original))))
    positions.update(randomizer.sample(range(len(original)), min(128, len(original))))
    damaged = tmp_path / "mutated.s3solid"
    for index, position in enumerate(sorted(positions)):
        candidate = bytearray(original)
        candidate[position] ^= 1 << (index % 8)
        damaged.write_bytes(candidate)
        with pytest.raises((ValueError, struct.error, OSError)):
            verify_solid_archive(damaged)


def test_v2_pack_and_extract_cancellation_preserve_existing_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_bytes(b"new contents")
    archive = tmp_path / "existing.s3solid"
    archive.write_bytes(b"previous archive")

    def cancel(_event) -> None:
        raise ArchiveCancelledError("cancelled by test")

    with pytest.raises(ArchiveCancelledError):
        pack_solid_directory(
            source, archive, force=True, compress=False, format_version=VERSION_V2,
            index_codec="raw", progress_callback=cancel,
        )
    assert archive.read_bytes() == b"previous archive"

    valid = tmp_path / "valid.s3solid"
    pack_solid_directory(
        source, valid, compress=False, format_version=VERSION_V2, index_codec="raw"
    )
    destination = tmp_path / "out"
    destination.mkdir()
    with pytest.raises(ArchiveCancelledError):
        extract_solid_archive(valid, destination, progress_callback=cancel)
    assert not (destination / "file").exists()
    assert not list(destination.glob(".s3solid-stage-*"))
