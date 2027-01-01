from __future__ import annotations

import hashlib
import platform
from pathlib import Path
import struct
import sys
import zlib

import pytest

from s3_compact.codec import MAX_BLOCK_BYTES, RAW_CODEC
from s3_compact.native_engine import NativeS3Codec
from s3_compact.solid_archive import (
    EXPERIMENTAL_HYBRID_CODEC,
    HEADER,
    MAGIC,
    VERSION,
    VERSION_V2,
    VERSION_V3,
    _HEADER_PREFIX,
    extract_solid_archive,
    list_solid_archive,
    pack_solid_directory,
    test_solid_archive as verify_solid_archive,
)


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="S3 native codec requires Linux x86-64",
)


def _varint(value: int) -> bytes:
    result = bytearray()
    while value >= 0x80:
        result.append((value & 0x7F) | 0x80)
        value >>= 7
    result.append(value)
    return bytes(result)


def _empty_file_record(path: str, digest: bytes | None = None) -> bytes:
    encoded = path.encode("utf-8")
    return _varint(len(encoded)) + encoded + b"\x00\x00" + (digest or hashlib.sha256(b"").digest())


def _make_archive(file_index: bytes, *, file_count: int, group_index: bytes = b"", payload: bytes = b"", group_count: int = 0) -> bytes:
    prefix = _HEADER_PREFIX.pack(
        MAGIC, VERSION, 0, file_count, group_count, len(file_index), len(group_index)
    )
    metadata_digest = hashlib.sha256(prefix + file_index + group_index).digest()
    return (
        HEADER.pack(
            MAGIC, VERSION, 0, file_count, group_count,
            len(file_index), len(group_index), metadata_digest,
        )
        + file_index + group_index + payload
    )


def _repair_metadata_digest(data: bytearray) -> None:
    magic, version, flags, file_count, group_count, file_size, group_size, _digest = HEADER.unpack_from(data)
    prefix = _HEADER_PREFIX.pack(magic, version, flags, file_count, group_count, file_size, group_size)
    index_start = HEADER.size
    file_index = data[index_start:index_start + file_size]
    group_index = data[index_start + file_size:index_start + file_size + group_size]
    data[_HEADER_PREFIX.size:HEADER.size] = hashlib.sha256(prefix + file_index + group_index).digest()


class _SpyCodec:
    max_block_bytes = MAX_BLOCK_BYTES

    def __init__(self) -> None:
        self.delegate = NativeS3Codec(max_block_bytes=MAX_BLOCK_BYTES, profile="fast")
        self.decoded: list[tuple[int, int]] = []

    def encode_block(self, raw: bytes) -> tuple[int, bytes]:
        return self.delegate.encode_block(raw)

    def decode_block(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        self.decoded.append((codec_id, expected_length))
        return self.delegate.decode_block(codec_id, payload, expected_length)


class _ToyHybridCodec(_SpyCodec):
    """Test-only injected codec for the S3SOLID experimental 0x80 namespace."""

    def encode_block(self, raw: bytes) -> tuple[int, bytes]:
        if raw and len(set(raw)) == 1 and len(raw) >= 4:
            return EXPERIMENTAL_HYBRID_CODEC, struct.pack("<I", len(raw)) + raw[:1]
        return self.delegate.encode_block(raw)

    def decode_block(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        if codec_id != EXPERIMENTAL_HYBRID_CODEC:
            return self.delegate.decode_block(codec_id, payload, expected_length)
        self.decoded.append((codec_id, expected_length))
        if len(payload) != 5 or struct.unpack_from("<I", payload)[0] != expected_length:
            raise ValueError("invalid toy hybrid payload")
        return payload[4:] * expected_length


class _InvalidCodec:
    max_block_bytes = MAX_BLOCK_BYTES

    def encode_block(self, raw: bytes) -> tuple[int, bytes]:
        return 4, raw

    def decode_block(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        raise AssertionError("invalid codec must never be used")


def test_solid_groups_roundtrip_with_compact_index_and_utf8_paths(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "nested").mkdir(parents=True)
    expected = {
        "a.txt": b"A" * 8,
        "nested/café.txt": b"B" * 8,
        "z.txt": b"C" * 8,
    }
    for name, content in expected.items():
        path = source / Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    archive = tmp_path / "source.s3solid"
    _, packed = pack_solid_directory(source, archive, max_group_bytes=16, profile="fast", format_version=VERSION)
    listed = list_solid_archive(archive)

    assert len(listed.files) == 3
    assert len(listed.groups) == 2
    assert listed.original_bytes == 24
    assert listed.metadata_bytes == HEADER.size + listed.file_index_bytes + listed.group_index_bytes
    expected_metadata_hash = hashlib.sha256(
        _HEADER_PREFIX.pack(
            MAGIC, VERSION, 0, len(listed.files), len(listed.groups),
            listed.file_index_bytes, listed.group_index_bytes,
        )
        + archive.read_bytes()[HEADER.size:listed.metadata_bytes]
    ).hexdigest()
    assert listed.metadata_sha256 == expected_metadata_hash
    assert all(entry.sha256 == hashlib.sha256(expected[entry.path]).hexdigest() for entry in listed.files)
    assert packed.container_bytes == archive.stat().st_size
    assert verify_solid_archive(archive).groups == listed.groups

    destination = tmp_path / "out"
    extract_solid_archive(archive, destination)
    for name, content in expected.items():
        assert (destination / Path(name)).read_bytes() == content


def test_individual_file_extract_decodes_only_its_group(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.bin").write_bytes(b"A" * 8)
    (source / "b.bin").write_bytes(b"B" * 8)
    (source / "c.bin").write_bytes(b"C" * 8)
    codec = _SpyCodec()
    archive = tmp_path / "solid.s3solid"
    _, info = pack_solid_directory(source, archive, max_group_bytes=16, codec=codec, format_version=VERSION)
    assert len(info.groups) == 2

    codec.decoded.clear()
    destination = tmp_path / "single"
    _, extracted = extract_solid_archive(
        archive, destination, path="b.bin", codec=codec, max_output_size=8
    )

    assert [entry.path for entry in extracted] == ["b.bin"]
    assert len(codec.decoded) == 1
    assert (destination / "b.bin").read_bytes() == b"B" * 8
    assert not (destination / "a.bin").exists()
    assert not (destination / "c.bin").exists()


def test_files_span_bounded_groups_and_empty_files_have_no_payload(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "empty").write_bytes(b"")
    (source / "large").write_bytes(bytes(range(70)))
    archive = tmp_path / "split.s3solid"
    _, info = pack_solid_directory(source, archive, max_group_bytes=16, compress=False, format_version=VERSION)

    assert len(info.groups) == 5
    assert all(group.raw_size <= 16 for group in info.groups)
    large = next(entry for entry in info.files if entry.path == "large")
    assert len(large.segments) == 5
    empty = next(entry for entry in info.files if entry.path == "empty")
    assert empty.size == 0 and not empty.segments
    assert all(group.codec_id == RAW_CODEC for group in info.groups)
    assert verify_solid_archive(archive).original_bytes == 70

    destination = tmp_path / "out"
    extract_solid_archive(archive, destination)
    assert (destination / "large").read_bytes() == bytes(range(70))
    assert (destination / "empty").read_bytes() == b""


def test_raw_grouping_mode_measures_container_without_codec(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "one").write_bytes(b"small-data")
    archive = tmp_path / "raw.s3solid"
    _, info = pack_solid_directory(source, archive, max_group_bytes=64, compress=False, format_version=VERSION)
    assert info.payload_bytes == info.original_bytes
    assert info.groups[0].codec_id == RAW_CODEC
    assert info.metadata_bytes > 0
    assert verify_solid_archive(archive).original_bytes == len(b"small-data")


def test_isolated_hybrid_id_0x80_requires_an_injected_codec(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "same").write_bytes(b"A" * 64)
    hybrid = _ToyHybridCodec()
    archive = tmp_path / "hybrid.s3solid"
    _, info = pack_solid_directory(source, archive, max_group_bytes=128, codec=hybrid, format_version=VERSION)

    assert info.groups[0].codec_id == EXPERIMENTAL_HYBRID_CODEC
    assert list_solid_archive(archive).groups == info.groups
    with pytest.raises(ValueError, match="requires an explicit codec"):
        verify_solid_archive(archive)
    assert verify_solid_archive(archive, codec=hybrid).files == info.files
    destination = tmp_path / "out"
    extract_solid_archive(archive, destination, codec=hybrid)
    assert (destination / "same").read_bytes() == b"A" * 64


def test_group_corruption_and_file_digest_corruption_are_detected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_bytes(b"repeated bytes " * 8)
    archive = tmp_path / "good.s3solid"
    _, info = pack_solid_directory(source, archive, max_group_bytes=128, compress=False, format_version=VERSION)

    corrupted_group = tmp_path / "corrupt-group.s3solid"
    damaged = bytearray(archive.read_bytes())
    group_start = info.metadata_bytes + info.groups[0].data_offset
    damaged[group_start] ^= 0x01
    corrupted_group.write_bytes(damaged)
    with pytest.raises(ValueError, match="CRC-32 mismatch"):
        verify_solid_archive(corrupted_group)

    corrupted_sha = tmp_path / "corrupt-sha.s3solid"
    damaged = bytearray(archive.read_bytes())
    path_length = damaged[HEADER.size]
    digest_offset = HEADER.size + 1 + path_length + 1 + 1 + 1 + 1 + 1
    damaged[digest_offset:digest_offset + 32] = bytes(32)
    _repair_metadata_digest(damaged)
    corrupted_sha.write_bytes(damaged)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_solid_archive(corrupted_sha)


def test_corrupt_group_does_not_block_independent_group_extraction(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "a").write_bytes(b"A" * 4)
    (source / "b").write_bytes(b"B" * 4)
    archive = tmp_path / "valid.s3solid"
    _, info = pack_solid_directory(source, archive, max_group_bytes=4, compress=False, format_version=VERSION)
    assert len(info.groups) == 2

    corrupted = tmp_path / "corrupt.s3solid"
    data = bytearray(archive.read_bytes())
    data[info.metadata_bytes + info.groups[0].data_offset] ^= 1
    corrupted.write_bytes(data)

    output = tmp_path / "recovered"
    extract_solid_archive(corrupted, output, path="b")
    assert (output / "b").read_bytes() == b"B" * 4
    assert not (output / "a").exists()


def test_symlinked_extraction_parent_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "payload").write_bytes(b"safe")
    archive = tmp_path / "solid.s3solid"
    pack_solid_directory(source, archive, compress=False, format_version=VERSION)
    destination = tmp_path / "destination"
    destination.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (destination / "nested").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="symbolic-link directory"):
        extract_solid_archive(archive, destination)
    assert not (outside / "payload").exists()


@pytest.mark.parametrize("path", ["../escape", "/absolute", "a/../../escape", "AUX.txt"])
def test_malicious_solid_paths_are_rejected(tmp_path: Path, path: str) -> None:
    bad = tmp_path / "bad.s3solid"
    record = _empty_file_record(path)
    bad.write_bytes(_make_archive(record, file_count=1))
    with pytest.raises(ValueError):
        list_solid_archive(bad)


@pytest.mark.parametrize("paths", [("same", "same"), ("Name", "name"), ("node", "node/child")])
def test_duplicate_casefold_and_prefix_paths_are_rejected(tmp_path: Path, paths: tuple[str, str]) -> None:
    bad = tmp_path / "collisions.s3solid"
    records = b"".join(_empty_file_record(path) for path in paths)
    bad.write_bytes(_make_archive(records, file_count=2))
    with pytest.raises(ValueError, match="colliding paths"):
        list_solid_archive(bad)


def test_file_index_paths_must_use_canonical_order(tmp_path: Path) -> None:
    bad = tmp_path / "unsorted.s3solid"
    records = _empty_file_record("z") + _empty_file_record("a")
    bad.write_bytes(_make_archive(records, file_count=2))
    with pytest.raises(ValueError, match="canonical order"):
        list_solid_archive(bad)


def test_index_varints_truncation_and_group_offsets_are_rejected(tmp_path: Path) -> None:
    overlong = tmp_path / "overlong.s3solid"
    # 1 encoded non-canonically as 0x81 0x00.
    overlong.write_bytes(_make_archive(b"\x81\x00x" + b"\x00\x00" + hashlib.sha256(b"").digest(), file_count=1))
    with pytest.raises(ValueError, match="non-canonical"):
        list_solid_archive(overlong)

    truncated = tmp_path / "truncated.s3solid"
    truncated.write_bytes(_make_archive(_empty_file_record("empty"), file_count=1)[:-1])
    with pytest.raises(ValueError, match="truncated|indexes"):
        list_solid_archive(truncated)

    source = tmp_path / "source"
    source.mkdir()
    (source / "data").write_bytes(b"x" * 10)
    valid = tmp_path / "valid.s3solid"
    _, info = pack_solid_directory(source, valid, max_group_bytes=16, compress=False, format_version=VERSION)
    corrupted_offset = tmp_path / "offset.s3solid"
    damaged = bytearray(valid.read_bytes())
    group_index_start = HEADER.size + info.file_index_bytes
    # raw-size and payload-size varints, codec byte, CRC32, then data offset.
    data_offset_position = group_index_start + 1 + 1 + 1 + 4
    damaged[data_offset_position] = 1
    _repair_metadata_digest(damaged)
    corrupted_offset.write_bytes(damaged)
    with pytest.raises(ValueError, match="offset"):
        list_solid_archive(corrupted_offset)


def test_metadata_index_corruption_is_rejected_by_header_digest(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_bytes(b"contents")
    archive = tmp_path / "valid.s3solid"
    pack_solid_directory(source, archive, compress=False, format_version=VERSION)
    damaged = bytearray(archive.read_bytes())
    damaged[HEADER.size + 1] ^= 1  # change a path byte without changing its length
    corrupted = tmp_path / "metadata-corrupt.s3solid"
    corrupted.write_bytes(damaged)
    with pytest.raises(ValueError, match="metadata SHA-256 mismatch"):
        list_solid_archive(corrupted)


def test_group_size_and_output_limits_are_enforced(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "data").write_bytes(b"x" * 10)
    with pytest.raises(ValueError, match="max_group_bytes"):
        pack_solid_directory(source, tmp_path / "bad.s3solid", max_group_bytes=MAX_BLOCK_BYTES + 1, format_version=VERSION)
    with pytest.raises(ValueError, match="configured limit"):
        pack_solid_directory(source, tmp_path / "small-limit.s3solid", max_total_bytes=9, compress=False, format_version=VERSION)


def test_failed_pack_preserves_existing_destination(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "data").write_bytes(b"input")
    destination = tmp_path / "existing.s3solid"
    destination.write_bytes(b"previous good archive")
    with pytest.raises(ValueError, match="unsupported solid codec"):
        pack_solid_directory(source, destination, force=True, codec=_InvalidCodec(), format_version=VERSION)
    assert destination.read_bytes() == b"previous good archive"


def test_unknown_version_and_trailing_bytes_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_bytes(b"x")
    archive = tmp_path / "valid.s3solid"
    pack_solid_directory(source, archive, compress=False, format_version=VERSION)
    original = bytearray(archive.read_bytes())

    unknown = tmp_path / "unknown.s3solid"
    original[8:10] = struct.pack("<H", VERSION_V3 + 1)
    unknown.write_bytes(original)
    with pytest.raises(ValueError, match="unsupported S3 Solid version"):
        list_solid_archive(unknown)

    trailing = tmp_path / "trailing.s3solid"
    trailing.write_bytes(archive.read_bytes() + b"x")
    with pytest.raises(ValueError, match="does not cover"):
        list_solid_archive(trailing)
