from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from s3_compact.cli import main
from s3_compact.solid_archive import (
    VERSION_V2,
    VERSION_V3,
    V3_HEADER,
    extract_solid_archive,
    list_solid_archive,
    pack_solid_directory,
    test_solid_archive as verify_solid_archive,
)


def _make_source(root: Path) -> None:
    root.mkdir()
    (root / "a.bin").write_bytes(b"alpha---")
    (root / "b.bin").write_bytes(b"bravo---")
    (root / "c.bin").write_bytes(b"charlie-")
    (root / "empty.bin").write_bytes(b"")
    (root / "z-cross.bin").write_bytes(bytes(range(20)))


def _pack_v3(source: Path, archive: Path, mode: str):
    return pack_solid_directory(
        source,
        archive,
        max_group_bytes=16,
        compress=False,
        format_version=VERSION_V3,
        integrity_mode=mode,
        index_codec="raw",
    )


def test_v3_group_sha256_roundtrip_omits_per_file_digest_table(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_source(source)
    archive = tmp_path / "group-sha.s3solid"
    _, packed = _pack_v3(source, archive, "group-sha256")

    info = list_solid_archive(archive)
    assert info.version == VERSION_V3
    assert info.integrity_mode == "group-sha256"
    assert all(entry.sha256 is None for entry in info.files)
    assert all(len(group.sha256 or b"") == 32 for group in info.groups)
    assert dict(info.index_components)["sha256_table"] == 0
    assert info.metadata_bytes == V3_HEADER.size + info.file_index_bytes + info.group_index_bytes
    assert len(info.groups) == 3
    assert next(entry for entry in info.files if entry.path == "empty.bin").segments == ()
    assert len(next(entry for entry in info.files if entry.path == "z-cross.bin").segments) == 2
    file_archive = tmp_path / "file-sha.s3solid"
    _, file_info = _pack_v3(source, file_archive, "file-sha256")
    assert file_info.payload_bytes == info.payload_bytes
    assert file_info.metadata_bytes - info.metadata_bytes == len(info.files) * 32 - len(info.groups) * 28
    assert verify_solid_archive(archive).files == info.files

    output = tmp_path / "out"
    extract_solid_archive(archive, output)
    for name in ("a.bin", "b.bin", "c.bin", "empty.bin", "z-cross.bin"):
        assert (output / name).read_bytes() == (source / name).read_bytes()


def test_v3_file_sha256_mode_retains_per_file_contract(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_source(source)
    archive = tmp_path / "file-sha.s3solid"
    _pack_v3(source, archive, "file-sha256")

    info = list_solid_archive(archive)
    assert info.integrity_mode == "file-sha256"
    assert all(entry.sha256 == hashlib.sha256((source / entry.path).read_bytes()).hexdigest() for entry in info.files)
    assert all(group.sha256 is None for group in info.groups)
    assert dict(info.index_components)["sha256_table"] == len(info.files) * 32
    assert verify_solid_archive(archive).files == info.files


def test_v3_requires_explicit_mode_and_keeps_v2_default_available(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_source(source)
    with pytest.raises(ValueError, match="requires integrity_mode"):
        pack_solid_directory(source, tmp_path / "missing-mode.s3solid", format_version=VERSION_V3)

    _, v2 = pack_solid_directory(
        source, tmp_path / "v2.s3solid", max_group_bytes=8, compress=False,
        index_codec="raw",
    )
    assert v2.version == VERSION_V2
    assert list_solid_archive(tmp_path / "v2.s3solid").version == VERSION_V2


def test_v3_selected_group_corruption_is_rejected_before_promotion(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_source(source)
    archive = tmp_path / "valid.s3solid"
    _pack_v3(source, archive, "group-sha256")
    info = list_solid_archive(archive)
    raw = bytearray(archive.read_bytes())
    group = info.groups[0]
    raw[info.metadata_bytes + group.data_offset] ^= 1
    damaged = tmp_path / "damaged.s3solid"
    damaged.write_bytes(raw)

    output = tmp_path / "out"
    output.mkdir()
    (output / "a.bin").write_bytes(b"preexisting")
    with pytest.raises(ValueError, match="group SHA-256 mismatch"):
        extract_solid_archive(damaged, output, path="a.bin", force=True)
    assert (output / "a.bin").read_bytes() == b"preexisting"
    assert not list(output.glob(".s3solid-stage-*"))
    with pytest.raises(ValueError, match="group SHA-256 mismatch"):
        verify_solid_archive(damaged)


def test_v3_corruption_outside_selected_group_is_lazy_but_full_test_fails(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_source(source)
    archive = tmp_path / "valid.s3solid"
    _pack_v3(source, archive, "group-sha256")
    info = list_solid_archive(archive)
    raw = bytearray(archive.read_bytes())
    unrelated = info.groups[-1]
    raw[info.metadata_bytes + unrelated.data_offset] ^= 1
    damaged = tmp_path / "unrelated-damage.s3solid"
    damaged.write_bytes(raw)

    output = tmp_path / "selected"
    extract_solid_archive(damaged, output, path="a.bin")
    assert (output / "a.bin").read_bytes() == (source / "a.bin").read_bytes()
    with pytest.raises(ValueError, match="group SHA-256 mismatch"):
        verify_solid_archive(damaged)


def test_v3_rejects_invalid_mode_and_metadata_mutation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_source(source)
    archive = tmp_path / "valid.s3solid"
    _pack_v3(source, archive, "group-sha256")

    invalid_mode = bytearray(archive.read_bytes())
    invalid_mode[12:14] = (99).to_bytes(2, "little")
    bad_mode = tmp_path / "bad-mode.s3solid"
    bad_mode.write_bytes(invalid_mode)
    with pytest.raises(ValueError, match="integrity mode"):
        list_solid_archive(bad_mode)

    modified_metadata = bytearray(archive.read_bytes())
    component_sizes = dict(list_solid_archive(archive).index_components)
    group_index_start = V3_HEADER.size + component_sizes["front_coded_page_directory"]
    modified_metadata[group_index_start + 2] ^= 1  # first group SHA, after its size varint and codec ID
    bad_metadata = tmp_path / "bad-metadata.s3solid"
    bad_metadata.write_bytes(modified_metadata)
    with pytest.raises(ValueError, match="metadata SHA-256 mismatch"):
        list_solid_archive(bad_metadata)


def test_cli_exposes_v3_integrity_mode_explicitly(tmp_path: Path, capsys) -> None:
    source = tmp_path / "source"
    _make_source(source)
    archive = tmp_path / "cli-v3.s3solid"
    assert main([
        "solid", "pack", str(source), "-o", str(archive), "--codec", "raw",
        "--group-size", "16", "--index-codec", "raw", "--format-version", "3",
        "--integrity-mode", "group-sha256",
    ]) == 0
    assert "integrity: group-sha256" in capsys.readouterr().out
    assert main(["solid", "test", str(archive)]) == 0
    assert "group SHA-256 verified; file SHA-256 is not stored" in capsys.readouterr().out
