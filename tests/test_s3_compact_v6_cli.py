from __future__ import annotations

import platform
from pathlib import Path
import sys

import pytest

from s3_compact.cli import main


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "one.txt").write_bytes(b"one" * 50)
    (source / "two.txt").write_bytes(b"two" * 40)
    (source / "empty.bin").write_bytes(b"")
    return source


def test_solid_cli_v2_pack_list_test_and_selective_extract(tmp_path: Path, capsys) -> None:
    source = _source(tmp_path)
    archive = tmp_path / "out.s3solid"
    destination = tmp_path / "extracted"

    assert main([
        "solid", "pack", str(source), "-o", str(archive),
        "--codec", "raw", "--index-codec", "raw", "--group-size", "128",
    ]) == 0
    assert "S3SOLID v2" in capsys.readouterr().out

    assert main(["solid", "list", str(archive)]) == 0
    listed = capsys.readouterr().out
    assert "metadata valid" in listed
    assert "nested/one.txt" in listed

    assert main(["solid", "test", str(archive)]) == 0
    assert "per-file SHA-256 verified" in capsys.readouterr().out

    assert main([
        "solid", "extract", str(archive), str(destination), "--file", "nested/one.txt"
    ]) == 0
    assert (destination / "nested" / "one.txt").read_bytes() == (source / "nested" / "one.txt").read_bytes()
    assert not (destination / "two.txt").exists()


def test_solid_cli_preserves_v1_writer_and_requires_v2_for_experimental_codec(tmp_path: Path, capsys) -> None:
    source = _source(tmp_path)
    archive = tmp_path / "v1.s3solid"
    assert main([
        "solid", "pack", str(source), "-o", str(archive),
        "--format-version", "1", "--codec", "raw",
    ]) == 0
    output = capsys.readouterr().out
    assert "S3SOLID v1" in output

    bad = main([
        "solid", "pack", str(source), "-o", str(tmp_path / "bad.s3solid"),
        "--format-version", "1", "--codec", "huffman-experimental",
    ])
    assert bad == 1
    assert "requires --format-version 2" in capsys.readouterr().err


def test_solid_cli_benchmark_compares_layouts_and_writes_json(tmp_path: Path, capsys) -> None:
    source = _source(tmp_path)
    report = tmp_path / "reports" / "solid.json"
    assert main([
        "solid", "benchmark", str(source), "--codec", "raw", "--index-codec", "raw",
        "--runs", "1", "--json", str(report),
    ]) == 0
    text = capsys.readouterr().out
    assert "S3SOLID layout benchmark" in text
    assert "v1" in text and "v2" in text
    assert report.exists()
    assert '"external_archiver_comparison": false' in report.read_text(encoding="utf-8")


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="native S3 CLI integration requires Linux x86-64",
)
def test_solid_cli_native_lz_pack_test_and_selective_extract(tmp_path: Path, capsys) -> None:
    source = _source(tmp_path)
    archive = tmp_path / "native.s3solid"
    destination = tmp_path / "restored"

    assert main([
        "solid", "pack", str(source), "-o", str(archive),
        "--codec", "lz", "--index-codec", "auto", "--group-size", "128",
    ]) == 0
    packed = capsys.readouterr().out
    assert "S3SOLID v2" in packed
    assert "group codecs: 0x03" in packed

    assert main(["solid", "test", str(archive)]) == 0
    assert "per-file SHA-256 verified" in capsys.readouterr().out

    assert main([
        "solid", "extract", str(archive), str(destination), "--file", "nested/one.txt"
    ]) == 0
    capsys.readouterr()
    assert (destination / "nested" / "one.txt").read_bytes() == (source / "nested" / "one.txt").read_bytes()
    assert not (destination / "two.txt").exists()
