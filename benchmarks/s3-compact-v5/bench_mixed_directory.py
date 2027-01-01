#!/usr/bin/env python3
"""Benchmark complete V4-derived mixed directories across S3 and common tools.

The fixture is built in a private /tmp directory, source files are hash checked,
and a deterministic SHA-256 counter stream supplies high-entropy bytes. The
script does not mutate the V4 corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import random
import resource
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s3_compact.archive import (  # noqa: E402
    BLOCK_HEADER,
    ENTRY_HEADER,
    HEADER,
    extract_archive,
    list_archive,
    compress_path,
)
from s3_compact.native_engine import NativeS3Codec  # noqa: E402
from s3_compact.solid_archive import (  # noqa: E402
    MAX_BLOCK_BYTES,
    extract_solid_archive,
    list_solid_archive,
    pack_solid_directory,
)

CORPUS = ROOT / "benchmarks" / "s3-compact-v4" / "corpus-data" / "files"
CORPUS_SOURCES = ROOT / "benchmarks" / "s3-compact-v4" / "corpus_sources.json"
MONITOR = ROOT / "benchmarks" / "s3-compact-v4" / "bench_monitor.py"
BLOCK_SIZE = 64 * 1024
GROUP_SIZES = (64 * 1024, 256 * 1024, 1024 * 1024)
SMALL_FILES_PER_COLOR = 16
ENTROPY_BYTES = 256 * 1024
ENTROPY_SEED = b"S3-Compact-V5-mixed-directory-high-entropy-v1"
RANDOM_SEED = 0x56354D49584544
EXPECTED_V4_MANIFEST_SHA256 = "60189c82b795cef644f023fa3ba85b77e6264dab56bd135aafcdb5c180c474e7"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_files(root: Path) -> list[tuple[str, Path, int, str]]:
    result = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"mixed fixture contains a symlink: {path}")
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            result.append((relative, path, path.stat().st_size, _sha256_file(path)))
    result.sort(key=lambda row: row[0].encode("utf-8"))
    return result


def _sequence_hash(files: list[tuple[str, Path, int, str]]) -> str:
    digest = hashlib.sha256()
    for relative, _path, size, content_hash in files:
        encoded = relative.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
        digest.update(size.to_bytes(8, "little"))
        digest.update(bytes.fromhex(content_hash))
    return digest.hexdigest()


def _verify_tree(root: Path, expected: list[tuple[str, Path, int, str]]) -> None:
    actual = {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file()
    }
    expected_names = {row[0] for row in expected}
    if actual.keys() != expected_names:
        raise AssertionError(
            f"extracted tree differs: missing={len(expected_names - actual.keys())}, "
            f"extra={len(actual.keys() - expected_names)}"
        )
    for relative, _source, size, content_hash in expected:
        output = actual[relative]
        if output.stat().st_size != size or _sha256_file(output) != content_hash:
            raise AssertionError(f"mixed-directory SHA-256 mismatch for {relative}")


def _targets(files: list[tuple[str, Path, int, str]]) -> list[tuple[str, Path, int, str]]:
    count = min(17, len(files))
    randomizer = random.Random(RANDOM_SEED)
    indexes = sorted(randomizer.sample(range(len(files)), count))
    return [files[index] for index in indexes]


def _counter_bytes(size: int) -> bytes:
    output = bytearray()
    counter = 0
    while len(output) < size:
        output.extend(hashlib.sha256(ENTROPY_SEED + counter.to_bytes(8, "little")).digest())
        counter += 1
    return bytes(output[:size])


def _copy_source(
    relative_source: str,
    destination_root: Path,
    destination_relative: str,
    *,
    limit: int | None = None,
) -> dict[str, object]:
    source = CORPUS / Path(*PurePosixPath(relative_source).parts)
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(f"required V4 source file is missing or unsafe: {source}")
    raw = source.read_bytes()
    if limit is not None:
        raw = raw[:limit]
    destination = destination_root.joinpath(*PurePosixPath(destination_relative).parts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(raw)
    return {
        "fixture_path": destination_relative,
        "v4_source_path": relative_source,
        "bytes": len(raw),
        "sha256": _sha256(raw),
        "source_bytes": source.stat().st_size,
        "source_sha256": _sha256_file(source),
        "copied_prefix": limit is not None and len(raw) < source.stat().st_size,
    }


def _make_fixture(fixture: Path) -> tuple[list[tuple[str, Path, int, str]], dict[str, object]]:
    if not CORPUS.is_dir():
        raise FileNotFoundError(f"V4 corpus is missing: {CORPUS}; run fetch_corpus.py first")
    manifest_path = ROOT / "benchmarks" / "s3-compact-v4" / "corpus-data" / "manifest.json"
    manifest_sha = _sha256_file(manifest_path)
    if manifest_sha != EXPECTED_V4_MANIFEST_SHA256:
        raise ValueError(f"V4 corpus manifest mismatch: {manifest_sha}")
    entries: list[dict[str, object]] = []

    # Use 16 small single-record files from each source category.
    for color in ("red", "white"):
        small_root = CORPUS / "datasets" / "wine-quality-records" / color
        small_sources = sorted(small_root.glob("*.json"), key=lambda path: path.name.encode("utf-8"))
        if len(small_sources) < SMALL_FILES_PER_COLOR:
            raise ValueError(f"V4 {color} small-file source has too few records")
        for source in small_sources[:SMALL_FILES_PER_COLOR]:
            source_relative = source.relative_to(CORPUS).as_posix()
            dest_relative = f"small/{color}/{source.name}"
            entries.append(_copy_source(source_relative, fixture, dest_relative))

    entries.append(_copy_source(
        "data/census-apportionment-history.csv", fixture, "medium/census-history.csv"
    ))
    entries.append(_copy_source(
        "synthetic/benchmark-events.log", fixture, "medium/benchmark-events.log"
    ))
    entries.append(_copy_source(
        "data/winequality-white.jsonl", fixture, "medium/winequality-white.jsonl", limit=512 * 1024
    ))

    parser_source = "projects/cpython-3.12.3/Parser/parser.c"
    parser_entry = _copy_source(parser_source, fixture, "large/parser.c")
    entries.append(parser_entry)
    duplicate = _copy_source(parser_source, fixture, "repeated/parser-copy.c")
    entries.append(duplicate)
    if parser_entry["sha256"] != duplicate["sha256"] or parser_entry["bytes"] != duplicate["bytes"]:
        raise AssertionError("exact duplicate fixture files do not match")

    entropy = _counter_bytes(ENTROPY_BYTES)
    entropy_path = fixture / "high-entropy" / "sha256-counter.bin"
    entropy_path.parent.mkdir(parents=True, exist_ok=True)
    entropy_path.write_bytes(entropy)
    entries.append({
        "fixture_path": "high-entropy/sha256-counter.bin",
        "generator": "SHA-256 counter stream",
        "seed_hex": ENTROPY_SEED.hex(),
        "counter_start": 0,
        "bytes": len(entropy),
        "sha256": _sha256(entropy),
        "purpose": "deterministic high-entropy stress input; not external corpus data",
    })

    files = _tree_files(fixture)
    if len(files) != 38:
        raise AssertionError(f"unexpected mixed fixture count: {len(files)}")
    input_bytes = sum(row[2] for row in files)
    if not any(row[2] < 4096 for row in files):
        raise AssertionError("mixed fixture lacks small files")
    if not any(64 * 1024 <= row[2] < 1024 * 1024 for row in files):
        raise AssertionError("mixed fixture lacks medium files")
    if not any(row[2] >= 1024 * 1024 for row in files):
        raise AssertionError("mixed fixture lacks a large file")
    return files, {
        "description": "V4-derived mixed directory: 32 small JSON records, medium CSV/log/JSONL, full parser.c and an exact duplicate, plus deterministic high-entropy bytes",
        "file_count": len(files),
        "input_bytes": input_bytes,
        "path_size_content_sequence_sha256": _sequence_hash(files),
        "v4_corpus_manifest_sha256": manifest_sha,
        "v4_corpus_sources_sha256": _sha256_file(CORPUS_SOURCES),
        "sources_and_generated_files": entries,
        "fixture_path_is_temporary": True,
    }


def _tool_version(executable: str, args: tuple[str, ...]) -> str:
    completed = subprocess.run(
        [executable, *args], capture_output=True, text=True,
        check=False, shell=False, timeout=10,
    )
    return (completed.stdout + completed.stderr).strip()[:4096]


def _monitor(command: list[str], *, cwd: Path | None = None, timeout: int = 600) -> dict[str, float | int]:
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, str(MONITOR), *(["--cwd", str(cwd)] if cwd else []), "--", *command],
        cwd=ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    outer_wall = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(
            f"monitored command failed {command!r} (exit {completed.returncode}): "
            f"stdout={completed.stdout!r}; stderr={completed.stderr!r}"
        )
    metrics = json.loads(completed.stdout)
    return {
        "wall_seconds": float(metrics["child_wall_seconds"]),
        "outer_wall_seconds": outer_wall,
        "cpu_seconds": float(metrics["cpu_user_seconds"]) + float(metrics["cpu_system_seconds"]),
        "peak_rss_bytes": int(metrics["peak_rss_bytes"]),
    }


def _summary(observations: list[dict[str, object]], input_bytes: int) -> dict[str, object]:
    hashes = {str(row["archive_sha256"]) for row in observations}
    sizes = {int(row["archive_bytes"]) for row in observations}
    if len(hashes) != 1 or len(sizes) != 1:
        raise AssertionError("archive is not deterministic across encode runs")
    encodes = [float(row["encode_wall_seconds"]) for row in observations]
    decodes = [float(row["decode_wall_seconds"]) for row in observations]
    encode_median = float(statistics.median(encodes))
    decode_median = float(statistics.median(decodes))
    return {
        "archive_bytes": next(iter(sizes)),
        "archive_sha256": next(iter(hashes)),
        "ratio": next(iter(sizes)) / input_bytes if input_bytes else 1.0,
        "encode_median_seconds": encode_median,
        "decode_median_seconds": decode_median,
        "encode_median_mib_per_second": input_bytes / (1024 * 1024) / encode_median if encode_median else 0.0,
        "decode_median_mib_per_second": input_bytes / (1024 * 1024) / decode_median if decode_median else 0.0,
        "encode_median_cpu_seconds": float(statistics.median(float(row["encode_cpu_seconds"]) for row in observations)),
        "decode_median_cpu_seconds": float(statistics.median(float(row["decode_cpu_seconds"]) for row in observations)),
        "runs": observations,
    }


def _archive_hash(path: Path) -> str:
    return _sha256_file(path)


def _s3c_metadata(path: Path, entries) -> tuple[int, int]:
    metadata = HEADER.size
    for entry in entries:
        metadata += ENTRY_HEADER.size + len(entry.path.encode("utf-8"))
        metadata += entry.block_count * BLOCK_HEADER.size
    payload = path.stat().st_size - metadata
    if payload < 0:
        raise AssertionError("S3C metadata exceeds archive size")
    return metadata, payload


def _benchmark_s3c(
    fixture: Path,
    files: list[tuple[str, Path, int, str]],
    scratch: Path,
    runs: int,
    codec: NativeS3Codec,
) -> dict[str, object]:
    input_bytes = sum(row[2] for row in files)
    observations = []
    last_archive = None
    for index in range(runs):
        archive = scratch / f"s3c-v3-{index}.s3c"
        started_wall, started_cpu = time.perf_counter(), time.process_time()
        compress_path(fixture, archive, block_size=BLOCK_SIZE, codec=codec)
        encode_wall, encode_cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
        listed = list_archive(archive)
        metadata, payload = _s3c_metadata(archive, listed)
        destination = scratch / f"s3c-v3-decoded-{index}"
        destination.mkdir()
        started_wall, started_cpu = time.perf_counter(), time.process_time()
        extract_archive(archive, destination, codec=codec)
        decode_wall, decode_cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
        _verify_tree(destination, files)
        observations.append({
            "run": index + 1,
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": _archive_hash(archive),
            "metadata_bytes": metadata,
            "payload_bytes": payload,
            "file_count": len(listed),
            "encode_wall_seconds": encode_wall,
            "encode_cpu_seconds": encode_cpu,
            "decode_wall_seconds": decode_wall,
            "decode_cpu_seconds": decode_cpu,
            "roundtrip_sha256_verified": True,
        })
        last_archive = archive
    assert last_archive is not None
    result = _summary(observations, input_bytes)
    result.update({
        "format": "S3C V3, direct per-file framing, 64 KiB blocks, Balanced profile",
        "metadata_bytes": observations[0]["metadata_bytes"],
        "payload_bytes": observations[0]["payload_bytes"],
        "individual_random_extraction": {
            "supported": False,
            "reason": "the current S3C API exposes full archive extraction but no path-selective extraction",
        },
    })
    return result


def _benchmark_solid(
    fixture: Path,
    files: list[tuple[str, Path, int, str]],
    scratch: Path,
    runs: int,
    codec: NativeS3Codec,
    group_size: int,
) -> dict[str, object]:
    input_bytes = sum(row[2] for row in files)
    observations = []
    last_archive = None
    for index in range(runs):
        archive = scratch / f"solid-{group_size}-{index}.s3solid"
        started_wall, started_cpu = time.perf_counter(), time.process_time()
        pack_solid_directory(fixture, archive, max_group_bytes=group_size, codec=codec)
        encode_wall, encode_cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
        info = list_solid_archive(archive)
        destination = scratch / f"solid-{group_size}-decoded-{index}"
        destination.mkdir()
        started_wall, started_cpu = time.perf_counter(), time.process_time()
        extract_solid_archive(archive, destination, codec=codec)
        decode_wall, decode_cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
        _verify_tree(destination, files)
        if info.metadata_bytes + info.payload_bytes != archive.stat().st_size:
            raise AssertionError("S3SOLID component sizes do not equal archive length")
        observations.append({
            "run": index + 1,
            "archive_bytes": info.container_bytes,
            "archive_sha256": _archive_hash(archive),
            "metadata_bytes": info.metadata_bytes,
            "file_index_bytes": info.file_index_bytes,
            "group_index_bytes": info.group_index_bytes,
            "payload_bytes": info.payload_bytes,
            "group_count": len(info.groups),
            "group_codec_histogram": {
                str(codec_id): sum(group.codec_id == codec_id for group in info.groups)
                for codec_id in sorted({group.codec_id for group in info.groups})
            },
            "encode_wall_seconds": encode_wall,
            "encode_cpu_seconds": encode_cpu,
            "decode_wall_seconds": decode_wall,
            "decode_cpu_seconds": decode_cpu,
            "roundtrip_sha256_verified": True,
        })
        last_archive = archive
    assert last_archive is not None
    result = _summary(observations, input_bytes)
    final_info = list_solid_archive(last_archive)
    targets = _targets(files)
    random_latencies = []
    for index, (relative, _source, size, digest) in enumerate(targets):
        destination = scratch / f"solid-{group_size}-random-{index}"
        destination.mkdir()
        start = time.perf_counter()
        extract_solid_archive(last_archive, destination, path=relative, codec=codec, max_output_size=size)
        latency = time.perf_counter() - start
        extracted = destination.joinpath(*PurePosixPath(relative).parts)
        if extracted.stat().st_size != size or _sha256_file(extracted) != digest:
            raise AssertionError(f"S3SOLID random extraction SHA-256 failed: {relative}")
        random_latencies.append(latency)
    result.update({
        "format": "S3SOLID v1, native S3 LZ Extended, independent groups",
        "max_group_bytes": group_size,
        "metadata_bytes": final_info.metadata_bytes,
        "file_index_bytes": final_info.file_index_bytes,
        "group_index_bytes": final_info.group_index_bytes,
        "payload_bytes": final_info.payload_bytes,
        "group_count": len(final_info.groups),
        "metadata_sha256": final_info.metadata_sha256,
        "individual_random_extraction": {
            "supported": True,
            "target_count": len(targets),
            "median_seconds": float(statistics.median(random_latencies)),
            "target_latencies_seconds": random_latencies,
            "all_target_sha256_verified": True,
            "note": "extraction decodes only groups referenced by each file; targets include files of different sizes",
        },
    })
    return result


def _make_tar(files: list[tuple[str, Path, int, str]], destination: Path) -> tuple[int, str]:
    with tarfile.open(destination, "w", format=tarfile.PAX_FORMAT) as archive:
        for relative, source, _size, _digest in files:
            member = archive.gettarinfo(str(source), arcname=relative)
            member.mtime = 0
            member.uid = 0
            member.gid = 0
            member.uname = ""
            member.gname = ""
            member.mode = 0o644
            with source.open("rb") as content:
                archive.addfile(member, content)
    return destination.stat().st_size, _sha256_file(destination)


def _verify_tar(tar_path: Path, files: list[tuple[str, Path, int, str]]) -> None:
    with tarfile.open(tar_path, "r:") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        if [member.name for member in members] != [row[0] for row in files]:
            raise AssertionError("PAX tar member names differ from the source path index")
        for member, (relative, _source, size, digest) in zip(members, files, strict=True):
            extracted = archive.extractfile(member)
            if extracted is None:
                raise AssertionError(f"PAX tar member has no data: {relative}")
            data = extracted.read()
            if len(data) != size or _sha256(data) != digest:
                raise AssertionError(f"PAX tar content SHA-256 mismatch for {relative}")


def _benchmark_tar_compressor(
    label: str,
    encoder,
    decoder,
    version: str,
    files: list[tuple[str, Path, int, str]],
    tar_path: Path,
    tar_bytes: int,
    tar_sha: str,
    scratch: Path,
    runs: int,
) -> dict[str, object]:
    input_bytes = sum(row[2] for row in files)
    observations = []
    for index in range(runs):
        archive = scratch / f"{label}-{index}.compressed"
        decoded = scratch / f"{label}-{index}.tar"
        enc = _monitor(encoder(tar_path, archive))
        dec = _monitor(decoder(archive, decoded))
        if decoded.stat().st_size != tar_bytes or _sha256_file(decoded) != tar_sha:
            raise AssertionError(f"{label} failed to restore the metadata-bearing tar bytes")
        _verify_tar(decoded, files)
        observations.append({
            "run": index + 1,
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": _archive_hash(archive),
            "tar_bytes_before_codec": tar_bytes,
            "encode_wall_seconds": enc["wall_seconds"],
            "encode_cpu_seconds": enc["cpu_seconds"],
            "encode_peak_rss_bytes": enc["peak_rss_bytes"],
            "encode_outer_wall_seconds": enc["outer_wall_seconds"],
            "decode_wall_seconds": dec["wall_seconds"],
            "decode_cpu_seconds": dec["cpu_seconds"],
            "decode_peak_rss_bytes": dec["peak_rss_bytes"],
            "decode_outer_wall_seconds": dec["outer_wall_seconds"],
            "roundtrip_tar_sha256_verified": True,
        })
    result = _summary(observations, input_bytes)
    result.update({
        "format": "metadata-bearing deterministic PAX tar compressed as one stream",
        "tar_bytes_before_codec": tar_bytes,
        "tar_sha256": tar_sha,
        "tool_version": version,
        "archive_metadata_bytes_included": True,
        "individual_random_extraction": {
            "supported_without_full_stream_decode": False,
            "reason": "the compressed PAX tar stream is decoded and scanned before selecting a member",
        },
    })
    return result


def _benchmark_zip(
    files: list[tuple[str, Path, int, str]], scratch: Path, runs: int
) -> dict[str, object]:
    input_bytes = sum(row[2] for row in files)
    observations = []
    last_archive = None
    for index in range(runs):
        archive = scratch / f"zip-deflate6-{index}.zip"
        started_wall, started_cpu = time.perf_counter(), time.process_time()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as output:
            for relative, source, _size, _digest in files:
                member = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                member.compress_type = zipfile.ZIP_DEFLATED
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                output.writestr(member, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        encode_wall, encode_cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
        destination = scratch / f"zip-deflate6-decoded-{index}"
        destination.mkdir()
        started_wall, started_cpu = time.perf_counter(), time.process_time()
        with zipfile.ZipFile(archive, "r") as source_archive:
            if source_archive.namelist() != [row[0] for row in files]:
                raise AssertionError("ZIP path order differs from the canonical fixture index")
            source_archive.extractall(destination)
        decode_wall, decode_cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
        _verify_tree(destination, files)
        observations.append({
            "run": index + 1,
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": _archive_hash(archive),
            "metadata_bytes_not_exposed_by_library": None,
            "encode_wall_seconds": encode_wall,
            "encode_cpu_seconds": encode_cpu,
            "decode_wall_seconds": decode_wall,
            "decode_cpu_seconds": decode_cpu,
            "roundtrip_sha256_verified": True,
        })
        last_archive = archive
    assert last_archive is not None
    result = _summary(observations, input_bytes)
    targets = _targets(files)
    random_latencies = []
    with zipfile.ZipFile(last_archive, "r") as archive:
        for relative, _source, size, digest in targets:
            start = time.perf_counter()
            data = archive.read(relative)
            random_latencies.append(time.perf_counter() - start)
            if len(data) != size or _sha256(data) != digest:
                raise AssertionError(f"ZIP random-read SHA-256 failed: {relative}")
    result.update({
        "format": "direct ZIP tree archive, DEFLATE level 6, fixed timestamps and Unix modes",
        "individual_random_extraction": {
            "supported": True,
            "target_count": len(targets),
            "median_seconds": float(statistics.median(random_latencies)),
            "target_latencies_seconds": random_latencies,
            "all_target_sha256_verified": True,
        },
    })
    return result


def _benchmark_7z(
    fixture_root: Path,
    files: list[tuple[str, Path, int, str]],
    scratch: Path,
    runs: int,
    executable: str,
) -> dict[str, object]:
    input_bytes = sum(row[2] for row in files)
    observations = []
    last_archive = None
    for index in range(runs):
        archive = scratch / f"7zip-lzma2-{index}.7z"
        encode = _monitor(
            [executable, "a", "-t7z", "-m0=LZMA2", "-mx=5", "-ms=on", "-bd", "-y", str(archive), "."],
            cwd=fixture_root,
        )
        destination = scratch / f"7zip-decoded-{index}"
        destination.mkdir()
        decode = _monitor([executable, "x", "-y", f"-o{destination}", str(archive)], cwd=fixture_root)
        _verify_tree(destination, files)
        observations.append({
            "run": index + 1,
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": _archive_hash(archive),
            "encode_wall_seconds": encode["wall_seconds"],
            "encode_cpu_seconds": encode["cpu_seconds"],
            "encode_peak_rss_bytes": encode["peak_rss_bytes"],
            "encode_outer_wall_seconds": encode["outer_wall_seconds"],
            "decode_wall_seconds": decode["wall_seconds"],
            "decode_cpu_seconds": decode["cpu_seconds"],
            "decode_peak_rss_bytes": decode["peak_rss_bytes"],
            "decode_outer_wall_seconds": decode["outer_wall_seconds"],
            "roundtrip_sha256_verified": True,
        })
        last_archive = archive
    assert last_archive is not None
    result = _summary(observations, input_bytes)
    targets = _targets(files)
    relative, _source, size, digest = targets[0]
    destination = scratch / "7zip-random-selective"
    destination.mkdir()
    metrics = _monitor(
        [executable, "x", "-y", f"-o{destination}", str(last_archive), relative],
        cwd=fixture_root,
    )
    extracted = destination.joinpath(*PurePosixPath(relative).parts)
    if not extracted.is_file() or extracted.stat().st_size != size or _sha256_file(extracted) != digest:
        raise AssertionError(f"7-Zip random extraction SHA-256 failed: {relative}")
    result.update({
        "format": "direct solid 7z tree archive, LZMA2 level 5",
        "tool_version": _tool_version(executable, ()),
        "individual_random_extraction": {
            "supported": True,
            "targets_measured": 1,
            "path": relative,
            "path_sha256": digest,
            "wall_seconds": metrics["wall_seconds"],
            "cpu_seconds": metrics["cpu_seconds"],
            "peak_rss_bytes": metrics["peak_rss_bytes"],
            "sha256_verified": True,
            "note": "solid 7z may replay data preceding a selected member",
        },
    })
    return result


def run_benchmark(runs: int) -> dict[str, object]:
    if runs < 3:
        raise ValueError("mixed-directory scientific comparison requires at least three runs")
    tool_paths = {
        name: shutil.which(name)
        for name in ("zstd", "brotli", "lz4", "7z")
    }
    missing_required = [name for name in ("zstd", "brotli", "lz4") if not tool_paths[name]]
    if missing_required:
        raise RuntimeError(f"required external comparators are missing from PATH: {missing_required}")
    versions = {
        name: _tool_version(path, ("--version",) if name != "7z" else ())
        for name, path in tool_paths.items()
        if path
    }
    native_started = time.perf_counter()
    codec = NativeS3Codec(profile="balanced")
    native_init = time.perf_counter() - native_started
    staging_seconds = 0.0
    with tempfile.TemporaryDirectory(prefix="s3c-v5-mixed-", dir="/tmp") as temp_name:
        scratch = Path(temp_name)
        fixture = scratch / "fixture"
        fixture_started = time.perf_counter()
        files, fixture_info = _make_fixture(fixture)
        staging_seconds = time.perf_counter() - fixture_started
        input_bytes = sum(row[2] for row in files)
        targets = _targets(files)
        tar_path = scratch / "mixed-directory.tar"
        tar_bytes, tar_sha = _make_tar(files, tar_path)

        results = {
            "s3c_v3_direct_directory": _benchmark_s3c(fixture, files, scratch, runs, codec),
        }
        for group_size in GROUP_SIZES:
            results[f"s3solid_native_{group_size}"] = _benchmark_solid(
                fixture, files, scratch, runs, codec, group_size
            )
        results["zip_deflate6_direct"] = _benchmark_zip(files, scratch, runs)

        zstd = tool_paths["zstd"]
        brotli = tool_paths["brotli"]
        lz4 = tool_paths["lz4"]
        assert zstd and brotli and lz4
        results["tar_zstd_level3"] = _benchmark_tar_compressor(
            "tar-zstd", lambda src, out: [zstd, "-q", "-3", "-f", str(src), "-o", str(out)],
            lambda src, out: [zstd, "-q", "-d", "-f", str(src), "-o", str(out)],
            versions["zstd"], files, tar_path, tar_bytes, tar_sha, scratch, runs,
        )
        results["tar_brotli_quality5"] = _benchmark_tar_compressor(
            "tar-brotli", lambda src, out: [brotli, "-q", "5", "-f", str(src), "-o", str(out)],
            lambda src, out: [brotli, "-d", "-f", str(src), "-o", str(out)],
            versions["brotli"], files, tar_path, tar_bytes, tar_sha, scratch, runs,
        )
        results["tar_lz4_default"] = _benchmark_tar_compressor(
            "tar-lz4", lambda src, out: [lz4, "-f", str(src), str(out)],
            lambda src, out: [lz4, "-d", "-f", str(src), str(out)],
            versions["lz4"], files, tar_path, tar_bytes, tar_sha, scratch, runs,
        )
        if tool_paths["7z"]:
            results["7zip_lzma2_level5_solid"] = _benchmark_7z(
                fixture, files, scratch, runs, tool_paths["7z"]
            )

    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    return {
        "schema_version": "1.0.0",
        "campaign": "S3_COMPACT_V5_MIXED_DIRECTORY",
        "runs": runs,
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "native_s3_balanced_initialization_seconds": native_init,
            "fixture_creation_and_v4_source_hash_validation_seconds": staging_seconds,
            "external_tool_versions": versions,
            "peak_rss_bytes_process_global": peak_rss,
            "peak_rss_scope": "benchmark parent process high-water mark; external tools use isolated child-process metrics",
            "scratch_scope": "temporary local WSL /tmp; fixture and outputs are removed after the report is written",
        },
        "fixture": fixture_info,
        "path_sequence_sha256": _sequence_hash(files),
        "file_count": len(files),
        "input_bytes": input_bytes,
        "block_size_bytes": BLOCK_SIZE,
        "native_profile": "Balanced",
        "metadata_equivalence": {
            "s3c_v3": "direct per-file paths, sizes, block framing, CRC-32 and SHA-256",
            "s3solid": "complete file index, metadata SHA-256, per-file SHA-256 and per-group CRC-32",
            "zip": "direct paths, per-file headers and ZIP CRC-32",
            "tar_streams": "deterministic PAX tar with one pathname/metadata record per source file, verified byte-for-byte after decode",
            "7zip": "direct complete tree paths and solid LZMA2 blocks",
        },
        "metadata_bearing_tar": {"size_bytes": tar_bytes, "sha256": tar_sha},
        "results": results,
        "limitations": [
            "This is a V4-derived mixed fixture, not a complete unique V4 corpus; selected V4 data may overlap other reports.",
            "The deterministic high-entropy fixture is generated from a fixed SHA-256 counter stream and is not an external licensed corpus file.",
            "The direct S3C V3 API has no path-selective extraction; the experiment marks it unsupported rather than timing a synthetic path lookup.",
            "Tar+codec comparisons include complete tar paths and metadata but must decode the stream before selecting one member.",
            "Internal peak RSS is process-global; per-variant internal RSS is not isolated.",
        ],
    }


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 3:
        raise argparse.ArgumentTypeError("value must be at least 3")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=_positive_int, default=3)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results_mixed_directory.json"))
    args = parser.parse_args()
    report = run_benchmark(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, result in report["results"].items():
        print(
            f"{name}: {result['archive_bytes']} B, ratio={result['ratio']:.4f}, "
            f"encode={result['encode_median_seconds']:.3f}s, decode={result['decode_median_seconds']:.3f}s"
        )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
