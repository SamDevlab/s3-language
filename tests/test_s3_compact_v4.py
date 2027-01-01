from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

import s3_compact.archive as archive_module
from s3_compact.archive import (
    ArchiveCancelledError,
    ArchiveProgress,
    compress_path,
    extract_archive,
)
from s3_compact.codec import S3Codec


def test_compress_progress_is_per_file_and_monotonic(tmp_path: Path) -> None:
    source = tmp_path / "input.bin"
    source.write_bytes(b"abcdefghijkl")
    progress: list[ArchiveProgress] = []

    compress_path(
        source,
        tmp_path / "archive.s3c",
        block_size=4,
        codec=S3Codec(max_block_bytes=16),
        progress_callback=progress.append,
    )

    assert [item.bytes_processed for item in progress] == [4, 8, 12]
    assert all(item.operation == "compress" for item in progress)
    assert all(item.file_size == 12 and item.file_count == 1 for item in progress)


def test_cancelled_compression_removes_partial_archive(tmp_path: Path) -> None:
    source = tmp_path / "input.bin"
    source.write_bytes(b"abcdefghijkl")
    output = tmp_path / "archive.s3c"

    def cancel(event: ArchiveProgress) -> None:
        if event.bytes_processed >= 4:
            raise ArchiveCancelledError("test cancellation")

    with pytest.raises(ArchiveCancelledError):
        compress_path(
            source,
            output,
            block_size=4,
            codec=S3Codec(max_block_bytes=16),
            progress_callback=cancel,
        )

    assert source.read_bytes() == b"abcdefghijkl"
    assert not output.exists()
    assert not list(tmp_path.glob(".archive.s3c.*.tmp"))


def test_cancelled_extraction_keeps_destination_unchanged(tmp_path: Path) -> None:
    source = tmp_path / "input.bin"
    source.write_bytes(b"abcdefghijkl")
    archive = tmp_path / "archive.s3c"
    compress_path(source, archive, block_size=4, codec=S3Codec(max_block_bytes=16))
    destination = tmp_path / "out"
    destination.mkdir()
    existing = destination / "keep.txt"
    existing.write_bytes(b"keep")

    def cancel(event: ArchiveProgress) -> None:
        if event.bytes_processed >= 4:
            raise ArchiveCancelledError("test cancellation")

    with pytest.raises(ArchiveCancelledError):
        extract_archive(
            archive,
            destination,
            codec=S3Codec(max_block_bytes=16),
            progress_callback=cancel,
        )

    assert existing.read_bytes() == b"keep"
    assert not (destination / "input.bin").exists()
    assert not list(destination.glob(".s3c-stage-*"))
    assert not list(destination.glob(".s3c-rollback-*"))


def test_interrupted_forced_promotion_restores_existing_files(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "input"
    source.mkdir()
    (source / "a.txt").write_bytes(b"new-a")
    (source / "b.txt").write_bytes(b"new-b")
    archive = tmp_path / "archive.s3c"
    compress_path(source, archive, block_size=16, codec=S3Codec(max_block_bytes=32))
    destination = tmp_path / "out"
    destination.mkdir()
    (destination / "a.txt").write_bytes(b"old-a")
    (destination / "b.txt").write_bytes(b"old-b")

    real_replace = archive_module.os.replace
    promoted = 0

    def interrupt_after_second_promotion(src, dst):
        nonlocal promoted
        result = real_replace(src, dst)
        if ".s3c-stage-" in str(src):
            promoted += 1
            if promoted == 2:
                raise KeyboardInterrupt()
        return result

    monkeypatch.setattr(archive_module.os, "replace", interrupt_after_second_promotion)
    with pytest.raises(KeyboardInterrupt):
        extract_archive(archive, destination, force=True, codec=S3Codec(max_block_bytes=32))

    assert (destination / "a.txt").read_bytes() == b"old-a"
    assert (destination / "b.txt").read_bytes() == b"old-b"
    assert not list(destination.glob(".s3c-stage-*"))
    assert not list(destination.glob(".s3c-rollback-*"))


@pytest.mark.skipif(sys.platform != "linux", reason="symlink extraction safety test requires Linux")
def test_extraction_rejects_symlinked_parent_directory(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    (source / "nested").mkdir()
    (source / "nested" / "payload.bin").write_bytes(b"safe payload")
    archive = tmp_path / "archive.s3c"
    compress_path(source, archive, block_size=16, codec=S3Codec(max_block_bytes=32))

    destination = tmp_path / "out"
    destination.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (destination / "nested").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="symbolic-link directory"):
        extract_archive(archive, destination, codec=S3Codec(max_block_bytes=32))

    assert not (outside / "payload.bin").exists()
    assert not list(destination.glob(".s3c-stage-*"))
    assert not list(destination.glob(".s3c-rollback-*"))


@pytest.mark.skipif(sys.platform != "linux", reason="native S3 cache test requires Linux")
def test_second_process_loads_cached_native_library(tmp_path: Path) -> None:
    cache_dir = tmp_path / "native-cache"
    project_root = Path(__file__).resolve().parents[1]
    child = textwrap.dedent(
        """
        from s3_compact.native_engine import NativeS3Engine
        engine = NativeS3Engine()
        codec_id, payload = engine.encode_rle(b"native-cache-roundtrip" * 16)
        decoded = engine.decode_rle(codec_id, payload, len(b"native-cache-roundtrip" * 16))
        if decoded != b"native-cache-roundtrip" * 16:
            raise SystemExit("native cache round-trip failed")
        print("cache_hit=" + str(engine.cache_hit))
        """
    )
    environment = os.environ.copy()
    environment["S3_COMPACT_NATIVE_CACHE_DIR"] = str(cache_dir)
    environment["S3_COMPACT_NATIVE_CACHE"] = "1"

    first = subprocess.run(
        [sys.executable, "-c", child],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    second = subprocess.run(
        [sys.executable, "-c", child],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )

    assert first.returncode == 0, first.stderr
    assert "cache_hit=False" in first.stdout
    assert second.returncode == 0, second.stderr
    assert "cache_hit=True" in second.stdout
