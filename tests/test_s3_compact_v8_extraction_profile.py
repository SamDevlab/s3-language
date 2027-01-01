from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from s3_compact.solid_archive import (
    VERSION_V2,
    VERSION_V3,
    SolidExtractionProfile,
    V3_HEADER,
    extract_solid_archive,
    list_solid_archive,
    pack_solid_directory,
)


def _pack(
    source: Path,
    archive: Path,
    integrity_mode: str | None,
    *,
    format_version: int = VERSION_V3,
) -> None:
    arguments = {
        "max_group_bytes": 8,
        "compress": False,
        "format_version": format_version,
        "index_codec": "raw",
    }
    if integrity_mode is not None:
        arguments["integrity_mode"] = integrity_mode
    pack_solid_directory(source, archive, **arguments)


def test_v8_profile_reports_parse_group_integrity_and_promotion_stages(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "nested").mkdir()
    (source / "nested" / "first.bin").write_bytes(b"first-data")
    (source / "empty.bin").write_bytes(b"")
    archive = tmp_path / "group-sha.s3solid"
    _pack(source, archive, "group-sha256")

    profile = SolidExtractionProfile()
    inspected = list_solid_archive(archive, profile=profile)
    assert inspected.integrity_mode == "group-sha256"
    assert {"archive_inspection", "metadata_read", "metadata_integrity", "index_decode"} <= profile.stages.keys()

    output = tmp_path / "out"
    extract_solid_archive(archive, output, profile=profile)
    assert (output / "nested" / "first.bin").read_bytes() == b"first-data"
    assert (output / "empty.bin").read_bytes() == b""

    metrics = profile.to_dict()
    assert {
        "operation_total",
        "group_identification",
        "payload_read",
        "group_sha256",
        "stage_directory_creation",
        "staged_file_write",
        "destination_preflight",
        "destination_promotion",
        "cleanup_and_finalization",
    } <= metrics.keys()
    assert metrics["group_sha256"]["items"] == len(inspected.groups)
    assert metrics["staged_file_write"]["bytes"] == len(b"first-data")
    assert metrics["cleanup_and_finalization"]["calls"] == 2
    json.dumps(metrics)


def test_v8_selective_profile_counts_only_decoded_index_pages(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for index in range(256):
        (source / f"file-{index:04d}.bin").write_bytes(bytes([index % 251]) * 8)
    archive = tmp_path / "many-pages.s3solid"
    _pack(source, archive, "group-sha256")

    full_index_profile = SolidExtractionProfile()
    info = list_solid_archive(archive, profile=full_index_profile)
    selected_profile = SolidExtractionProfile()
    extract_solid_archive(
        archive, tmp_path / "selected", path="file-0128.bin", profile=selected_profile
    )

    assert dict(info.index_components)["compressed_file_pages"] > 0
    assert selected_profile.stages["index_decode"].bytes < full_index_profile.stages["index_decode"].bytes
    assert selected_profile.stages["index_decode"].items < full_index_profile.stages["index_decode"].items


def test_v8_incremental_file_sha256_preserves_file_integrity(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "cross-group.bin").write_bytes(bytes(range(37)))
    (source / "empty.bin").write_bytes(b"")
    archive = tmp_path / "file-sha.s3solid"
    _pack(source, archive, "file-sha256")

    profile = SolidExtractionProfile()
    output, files = extract_solid_archive(archive, tmp_path / "out", profile=profile)
    assert (output / "cross-group.bin").read_bytes() == bytes(range(37))
    assert (output / "empty.bin").read_bytes() == b""
    assert profile.stages["file_sha256_update"].bytes == 37
    assert profile.stages["file_sha256_finalize"].items == len(files)
    assert profile.stages["file_sha256_finalize"].calls == len(files)


def test_v8_profile_keeps_v2_file_sha256_and_group_crc_checks(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "cross-group.bin").write_bytes(bytes(range(43)))
    archive = tmp_path / "v2.s3solid"
    _pack(source, archive, None, format_version=VERSION_V2)

    profile = SolidExtractionProfile()
    output, files = extract_solid_archive(archive, tmp_path / "out", profile=profile)
    assert (output / "cross-group.bin").read_bytes() == bytes(range(43))
    assert files[0].sha256 is not None
    assert profile.stages["group_crc32"].items == 6
    assert profile.stages["file_sha256_update"].bytes == 43
    assert profile.stages["file_sha256_finalize"].calls == 1


def test_v8_streamed_file_sha256_failure_never_promotes_staged_bytes(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "cross-group.bin").write_bytes(bytes(range(43)))
    archive = tmp_path / "valid.s3solid"
    _pack(source, archive, "file-sha256")

    damaged_bytes = bytearray(archive.read_bytes())
    header = V3_HEADER.unpack(damaged_bytes[:V3_HEADER.size])
    page_directory_size = header[9]
    page_data_size = header[10]
    sha_table_size = header[11]
    group_index_size = header[12]
    assert sha_table_size == 32
    sha_table_start = V3_HEADER.size + page_directory_size
    damaged_bytes[sha_table_start] ^= 1
    index_end = V3_HEADER.size + page_directory_size + sha_table_size + group_index_size + page_data_size
    metadata_prefix_size = V3_HEADER.size - 32
    metadata_digest = hashlib.sha256(
        damaged_bytes[:metadata_prefix_size] + damaged_bytes[V3_HEADER.size:index_end]
    ).digest()
    damaged_bytes[metadata_prefix_size:V3_HEADER.size] = metadata_digest
    damaged = tmp_path / "bad-file-digest.s3solid"
    damaged.write_bytes(damaged_bytes)

    output = tmp_path / "out"
    with pytest.raises(ValueError, match="file SHA-256 mismatch"):
        extract_solid_archive(damaged, output)
    assert not (output / "cross-group.bin").exists()
    assert not list(output.glob(".s3solid-stage-*"))
