#!/usr/bin/env python3
"""Compare complete directory archives for the V5 small-file category."""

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

from s3_compact.hybrid_experiment import HybridS3ExperimentalCodec  # noqa: E402
from s3_compact.native_engine import NativeS3Codec  # noqa: E402
from s3_compact.solid_archive import (  # noqa: E402
    MAX_BLOCK_BYTES,
    SolidBlockCodec,
    extract_solid_archive,
    list_solid_archive,
    pack_solid_directory,
    test_solid_archive as verify_solid_archive,
)


BENCH = Path(__file__).resolve().parents[1] / "s3-compact-v4"
CORPUS = BENCH / "corpus-data"
SOURCE = CORPUS / "files" / "datasets" / "wine-quality-records"
MONITOR = BENCH / "bench_monitor.py"
RUNS_DEFAULT = 3
GROUP_SIZES = (64 * 1024, 256 * 1024, 1024 * 1024)
TARGET_COUNT = 17
V4_REFERENCE = {
    "commit": "c2c40f2354084386a20d44e73fa6d5bfa9939e38",
    "file_count": 6497,
    "input_bytes": 1621697,
    "archive_bytes": 2013424,
    "metadata_bytes": 549063,
    "metadata_components": {
        "container_header": 16,
        "entry_headers": 337844,
        "utf8_paths": 107251,
        "block_headers": 103952,
    },
    "payload_bytes": 1464361,
    "encode_seconds_median": 11.63346,
    "decode_seconds_median": 21.33388,
    "scope": "V4 direct S3C V3 archive benchmark; preserve as immutable reference",
}


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _files() -> list[tuple[str, Path, int, str]]:
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"V4 corpus is missing: {SOURCE}; run the V4 fetch_corpus.py first")
    result = []
    for path in SOURCE.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"small-files corpus unexpectedly contains a symlink: {path}")
        if path.is_file():
            relative = path.relative_to(SOURCE).as_posix()
            result.append((relative, path, path.stat().st_size, _sha256_file(path)))
    result.sort(key=lambda row: row[0].encode("utf-8"))
    return result


def _path_sequence_sha256(files: list[tuple[str, Path, int, str]]) -> str:
    digest = hashlib.sha256()
    for relative, _path, size, sha in files:
        encoded = relative.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
        digest.update(size.to_bytes(8, "little"))
        digest.update(bytes.fromhex(sha))
    return digest.hexdigest()


def _verify_tree(root: Path, files: list[tuple[str, Path, int, str]]) -> None:
    actual = {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file()
    }
    expected_names = {row[0] for row in files}
    if set(actual) != expected_names:
        raise AssertionError(
            f"tree file list differs: missing={len(expected_names - actual.keys())}, "
            f"extra={len(actual.keys() - expected_names)}"
        )
    for relative, _source_path, size, digest in files:
        candidate = actual[relative]
        if candidate.stat().st_size != size or _sha256_file(candidate) != digest:
            raise AssertionError(f"SHA-256 verification failed for {relative}")


def _stage_source_tree(
    files: list[tuple[str, Path, int, str]],
    staging_root: Path,
) -> tuple[list[tuple[str, Path, int, str]], dict[str, object]]:
    """Copy the fixed corpus to WSL-native scratch and verify every file."""

    started = time.perf_counter()
    staged_files: list[tuple[str, Path, int, str]] = []
    copied_bytes = 0
    for relative, source, expected_size, expected_sha in files:
        destination = staging_root.joinpath(*PurePosixPath(relative).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        actual_size = destination.stat().st_size
        actual_sha = _sha256_file(destination)
        if actual_size != expected_size or actual_sha != expected_sha:
            raise AssertionError(f"source staging SHA-256 verification failed for {relative}")
        staged_files.append((relative, destination, actual_size, actual_sha))
        copied_bytes += actual_size

    source_hash = _path_sequence_sha256(files)
    staged_hash = _path_sequence_sha256(staged_files)
    if source_hash != staged_hash:
        raise AssertionError("staged corpus path/size/content digest sequence differs from source")
    return staged_files, {
        "source_path": str(SOURCE),
        "staged_path": str(staging_root),
        "staging_filesystem": "/tmp (WSL-native temporary storage)",
        "copied_file_count": len(staged_files),
        "copied_bytes": copied_bytes,
        "copy_and_verify_wall_seconds": time.perf_counter() - started,
        "source_path_sequence_sha256": source_hash,
        "staged_path_sequence_sha256": staged_hash,
        "all_staged_files_sha256_verified": True,
        "timed_archive_runs_use_staged_tree": True,
    }


def _targets(files: list[tuple[str, Path, int, str]]) -> list[tuple[str, Path, int, str]]:
    if len(files) <= TARGET_COUNT:
        return files
    randomizer = random.Random(0x56355)
    indexes = sorted(randomizer.sample(range(len(files)), TARGET_COUNT))
    return [files[index] for index in indexes]


def _monitor(command: list[str], *, cwd: Path | None = None, timeout: int = 600) -> dict[str, float | int]:
    wrapper = [sys.executable, str(MONITOR)]
    if cwd is not None:
        wrapper.extend(["--cwd", str(cwd)])
    wrapper.extend(["--", *command])
    started = time.perf_counter()
    completed = subprocess.run(
        wrapper,
        cwd=ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    outer_wall = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(f"command failed {command!r}: {completed.stderr}")
    try:
        metrics = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"monitor returned invalid JSON for {command!r}: {completed.stdout!r}") from error
    return {
        "outer_wall_seconds": outer_wall,
        "child_wall_seconds": float(metrics["child_wall_seconds"]),
        "cpu_user_seconds": float(metrics["cpu_user_seconds"]),
        "cpu_system_seconds": float(metrics["cpu_system_seconds"]),
        "peak_rss_bytes": int(metrics["peak_rss_bytes"]),
    }


def _tool_version(executable: str, args: tuple[str, ...]) -> str:
    completed = subprocess.run(
        [executable, *args], capture_output=True, text=True, check=False,
        shell=False, timeout=10,
    )
    return (completed.stdout + completed.stderr).strip()[:4096]


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def _summarize_runs(runs: list[dict[str, object]], input_bytes: int) -> dict[str, object]:
    output_sizes = {int(run["archive_bytes"]) for run in runs}
    archive_hashes = {str(run["archive_sha256"]) for run in runs}
    if len(output_sizes) != 1 or len(archive_hashes) != 1:
        raise AssertionError("archive output is not deterministic across runs")
    median_encode = _median([float(run["encode_wall_seconds"]) for run in runs])
    median_decode = _median([float(run["decode_wall_seconds"]) for run in runs])
    encode_cpu_values = [
        float(run.get("encode_cpu_seconds", run.get("encode_process_cpu_seconds", 0.0)))
        for run in runs
    ]
    decode_cpu_values = [
        float(run.get("decode_cpu_seconds", run.get("decode_process_cpu_seconds", 0.0)))
        for run in runs
    ]
    return {
        "archive_bytes": next(iter(output_sizes)),
        "archive_sha256": next(iter(archive_hashes)),
        "ratio": next(iter(output_sizes)) / input_bytes if input_bytes else 1.0,
        "encode_median_seconds": median_encode,
        "encode_median_cpu_seconds": _median(encode_cpu_values),
        "encode_median_mib_per_second": input_bytes / (1024 * 1024) / median_encode if median_encode else 0.0,
        "decode_median_seconds": median_decode,
        "decode_median_cpu_seconds": _median(decode_cpu_values),
        "decode_median_mib_per_second": input_bytes / (1024 * 1024) / median_decode if median_decode else 0.0,
        "runs": runs,
    }


def _benchmark_solid_variant(
    files: list[tuple[str, Path, int, str]],
    targets: list[tuple[str, Path, int, str]],
    *,
    source_root: Path,
    name: str,
    group_size: int | None,
    codec: SolidBlockCodec | None,
    compress: bool,
    runs: int,
    scratch: Path,
) -> dict[str, object]:
    input_bytes = sum(row[2] for row in files)
    observations = []
    last_archive: Path | None = None
    last_info = None
    for run_index in range(runs):
        archive_path = scratch / f"{name}-{run_index}.s3solid"
        encode_started_wall = time.perf_counter()
        encode_started_cpu = time.process_time()
        _, info = pack_solid_directory(
            source_root,
            archive_path,
            max_group_bytes=group_size or MAX_BLOCK_BYTES,
            compress=compress,
            codec=codec,
        )
        encode_wall = time.perf_counter() - encode_started_wall
        encode_cpu = time.process_time() - encode_started_cpu
        listed = list_solid_archive(archive_path)
        if listed.files and listed.original_bytes != input_bytes:
            raise AssertionError("S3SOLID index reports inconsistent original byte count")
        if info.metadata_bytes + info.payload_bytes != archive_path.stat().st_size:
            raise AssertionError("S3SOLID metadata and payload do not equal container length")
        if info.file_index_bytes != listed.file_index_bytes or info.group_index_bytes != listed.group_index_bytes:
            raise AssertionError("S3SOLID list result disagrees with pack result")

        destination = scratch / f"{name}-decoded-{run_index}"
        destination.mkdir()
        decode_started_wall = time.perf_counter()
        decode_started_cpu = time.process_time()
        extract_solid_archive(archive_path, destination, codec=codec)
        decode_wall = time.perf_counter() - decode_started_wall
        decode_cpu = time.process_time() - decode_started_cpu
        _verify_tree(destination, files)
        observations.append({
            "run": run_index + 1,
            "archive_bytes": info.container_bytes,
            "metadata_bytes": info.metadata_bytes,
            "file_index_bytes": info.file_index_bytes,
            "group_index_bytes": info.group_index_bytes,
            "payload_bytes": info.payload_bytes,
            "group_count": len(info.groups),
            "group_codec_histogram": {
                str(codec_id): sum(group.codec_id == codec_id for group in info.groups)
                for codec_id in sorted({group.codec_id for group in info.groups})
            },
            "metadata_sha256": info.metadata_sha256,
            "archive_sha256": _sha256_file(archive_path),
            "encode_wall_seconds": encode_wall,
            "encode_cpu_seconds": encode_cpu,
            "decode_wall_seconds": decode_wall,
            "decode_cpu_seconds": decode_cpu,
            "roundtrip_sha256_verified": True,
        })
        last_archive, last_info = archive_path, info

    if last_archive is None or last_info is None:
        raise AssertionError("solid benchmark produced no run")
    random_latencies = []
    for target_index, (relative, _source, expected_size, expected_hash) in enumerate(targets):
        destination = scratch / f"{name}-random-{target_index}"
        destination.mkdir()
        started = time.perf_counter()
        extract_solid_archive(
            last_archive,
            destination,
            path=relative,
            codec=codec,
            max_output_size=expected_size,
        )
        latency = time.perf_counter() - started
        extracted = destination / Path(*PurePosixPath(relative).parts)
        if extracted.stat().st_size != expected_size or _sha256_file(extracted) != expected_hash:
            raise AssertionError(f"indexed extraction failed SHA-256 for {relative}")
        random_latencies.append(latency)
    summary = _summarize_runs(observations, input_bytes)
    summary.update({
        "format": "S3SOLID v1, independent bounded groups; not registered in S3C",
        "codec": "RAW grouped index only" if not compress else ("injected native S3 LZ+Huffman experiment" if name.startswith("hybrid") else "native S3 V3 codec"),
        "max_group_bytes": group_size,
        "group_checkpoint_semantics": "each group is independently decodable and resets history",
        "metadata_bytes": last_info.metadata_bytes,
        "file_index_bytes": last_info.file_index_bytes,
        "group_index_bytes": last_info.group_index_bytes,
        "payload_bytes": last_info.payload_bytes,
        "group_count": len(last_info.groups),
        "metadata_sha256": last_info.metadata_sha256,
        "peak_rss_bytes": None,
        "peak_rss_status": "per-variant in-process RSS is not isolated; process-global peak is recorded in environment",
        "individual_random_extraction": {
            "supported": True,
            "target_count": len(targets),
            "target_path_sha256": _path_sequence_sha256([
                (row[0], row[1], row[2], row[3]) for row in targets
            ]),
            "median_seconds": _median(random_latencies),
            "p95_seconds": sorted(random_latencies)[max(0, int(0.95 * (len(random_latencies) - 1)))],
            "target_latencies_seconds": random_latencies,
            "decoded_groups_per_target_not_recorded": True,
        },
        "random_access_targets": [
            {"path": row[0], "size": row[2], "sha256": row[3]} for row in targets
        ],
    })
    return summary


def _benchmark_zip(
    files: list[tuple[str, Path, int, str]],
    targets: list[tuple[str, Path, int, str]],
    *,
    runs: int,
    scratch: Path,
) -> dict[str, object]:
    input_bytes = sum(row[2] for row in files)
    observations = []
    last_archive: Path | None = None
    for run_index in range(runs):
        archive_path = scratch / f"zip-{run_index}.zip"
        started_wall, started_cpu = time.perf_counter(), time.process_time()
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for relative, source, _size, _digest in files:
                info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        encode_wall, encode_cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu

        destination = scratch / f"zip-decoded-{run_index}"
        destination.mkdir()
        started_wall, started_cpu = time.perf_counter(), time.process_time()
        with zipfile.ZipFile(archive_path, "r") as archive:
            if archive.namelist() != [row[0] for row in files]:
                raise AssertionError("ZIP member order or names differ from the source index")
            archive.extractall(destination)
        decode_wall, decode_cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
        _verify_tree(destination, files)
        observations.append({
            "run": run_index + 1,
            "archive_bytes": archive_path.stat().st_size,
            "archive_sha256": _sha256_file(archive_path),
            "encode_wall_seconds": encode_wall,
            "encode_cpu_seconds": encode_cpu,
            "decode_wall_seconds": decode_wall,
            "decode_cpu_seconds": decode_cpu,
            "roundtrip_sha256_verified": True,
        })
        last_archive = archive_path
    summary = _summarize_runs(observations, input_bytes)
    if last_archive is None:
        raise AssertionError("ZIP benchmark produced no output")
    random_latencies = []
    with zipfile.ZipFile(last_archive, "r") as archive:
        for relative, _source, expected_size, expected_sha in targets:
            started = time.perf_counter()
            content = archive.read(relative)
            latency = time.perf_counter() - started
            if len(content) != expected_size or _sha256(content) != expected_sha:
                raise AssertionError(f"ZIP selective read failed for {relative}")
            random_latencies.append(latency)
    summary.update({
        "format": "ZIP archive with per-file entries, paths and checksums",
        "compression": "DEFLATE level 6, deterministic timestamps and modes",
        "metadata_bytes_not_exposed_by_library": None,
        "peak_rss_bytes": None,
        "peak_rss_status": "ZIP uses the benchmark process; per-variant RSS is not isolated; process-global peak is recorded in environment",
        "individual_random_extraction": {
            "supported": True,
            "target_count": len(targets),
            "median_seconds": _median(random_latencies),
            "p95_seconds": sorted(random_latencies)[max(0, int(0.95 * (len(random_latencies) - 1)))],
            "target_latencies_seconds": random_latencies,
            "all_targets_sha256_verified": True,
        },
    })
    return summary


def _make_tar(files: list[tuple[str, Path, int, str]], path: Path) -> None:
    with tarfile.open(path, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for relative, source, _size, _digest in files:
            info = archive.gettarinfo(str(source), arcname=relative)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o644
            with source.open("rb") as content:
                archive.addfile(info, content)


def _verify_tar(path: Path, files: list[tuple[str, Path, int, str]]) -> None:
    with tarfile.open(path, mode="r:") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        if [member.name for member in members] != [row[0] for row in files]:
            raise AssertionError("tar paths differ from the source index")
        for member, (relative, _source, size, expected_sha) in zip(members, files, strict=True):
            stream = archive.extractfile(member)
            if stream is None:
                raise AssertionError(f"tar member has no data: {relative}")
            data = stream.read()
            if len(data) != size or _sha256(data) != expected_sha:
                raise AssertionError(f"tar member SHA-256 mismatch: {relative}")


def _benchmark_tar_compressor(
    label: str,
    encode_command: callable,
    decode_command: callable,
    files: list[tuple[str, Path, int, str]],
    targets: list[tuple[str, Path, int, str]],
    tar_path: Path,
    *,
    runs: int,
    scratch: Path,
    version: str,
) -> dict[str, object]:
    input_bytes = sum(row[2] for row in files)
    tar_sha = _sha256_file(tar_path)
    tar_size = tar_path.stat().st_size
    observations = []
    last_archive: Path | None = None
    for run_index in range(runs):
        archive_path = scratch / f"{label}-{run_index}.compressed"
        decoded_tar = scratch / f"{label}-{run_index}.tar"
        encode = _monitor(encode_command(tar_path, archive_path))
        decode = _monitor(decode_command(archive_path, decoded_tar))
        if _sha256_file(decoded_tar) != tar_sha or decoded_tar.stat().st_size != tar_size:
            raise AssertionError(f"{label} did not reproduce the complete metadata-bearing tar stream")
        _verify_tar(decoded_tar, files)
        observations.append({
            "run": run_index + 1,
            "archive_bytes": archive_path.stat().st_size,
            "archive_sha256": _sha256_file(archive_path),
            "tar_metadata_input_bytes": tar_size,
            "encode_wall_seconds": encode["child_wall_seconds"],
            "encode_process_cpu_seconds": float(encode["cpu_user_seconds"]) + float(encode["cpu_system_seconds"]),
            "encode_peak_rss_bytes": encode["peak_rss_bytes"],
            "encode_outer_wall_seconds": encode["outer_wall_seconds"],
            "decode_wall_seconds": decode["child_wall_seconds"],
            "decode_process_cpu_seconds": float(decode["cpu_user_seconds"]) + float(decode["cpu_system_seconds"]),
            "decode_peak_rss_bytes": decode["peak_rss_bytes"],
            "decode_outer_wall_seconds": decode["outer_wall_seconds"],
            "roundtrip_tar_sha256_verified": True,
        })
        last_archive = archive_path
    summary = _summarize_runs(observations, input_bytes)
    if last_archive is None:
        raise AssertionError(f"{label} benchmark produced no output")
    summary.update({
        "format": "compressed deterministic PAX tar, including one file header and path per source file",
        "tar_bytes_before_codec": tar_size,
        "tar_sha256": tar_sha,
        "tool_version": version,
        "individual_random_extraction": {
            "supported_without_full_stream_decode": False,
            "target_count": len(targets),
            "latency_seconds": None,
            "reason": "compressed tar stream must be fully decoded and scanned before selecting a member",
        },
    })
    return summary


def _benchmark_7z(
    files: list[tuple[str, Path, int, str]],
    targets: list[tuple[str, Path, int, str]],
    *,
    source_root: Path,
    runs: int,
    scratch: Path,
    executable: str,
) -> dict[str, object]:
    input_bytes = sum(row[2] for row in files)
    observations = []
    last_archive: Path | None = None
    for run_index in range(runs):
        archive_path = scratch / f"7zip-{run_index}.7z"
        encode = _monitor(
            [executable, "a", "-t7z", "-m0=LZMA2", "-mx=5", "-ms=on", "-bd", "-y", str(archive_path), "."],
            cwd=source_root,
        )
        destination = scratch / f"7zip-decoded-{run_index}"
        destination.mkdir()
        decode = _monitor([executable, "x", "-y", f"-o{destination}", str(archive_path)], cwd=source_root)
        _verify_tree(destination, files)
        observations.append({
            "run": run_index + 1,
            "archive_bytes": archive_path.stat().st_size,
            "archive_sha256": _sha256_file(archive_path),
            "encode_wall_seconds": encode["child_wall_seconds"],
            "encode_process_cpu_seconds": float(encode["cpu_user_seconds"]) + float(encode["cpu_system_seconds"]),
            "encode_peak_rss_bytes": encode["peak_rss_bytes"],
            "encode_outer_wall_seconds": encode["outer_wall_seconds"],
            "decode_wall_seconds": decode["child_wall_seconds"],
            "decode_process_cpu_seconds": float(decode["cpu_user_seconds"]) + float(decode["cpu_system_seconds"]),
            "decode_peak_rss_bytes": decode["peak_rss_bytes"],
            "decode_outer_wall_seconds": decode["outer_wall_seconds"],
            "roundtrip_sha256_verified": True,
        })
        last_archive = archive_path
    summary = _summarize_runs(observations, input_bytes)
    if last_archive is None:
        raise AssertionError("7-Zip benchmark produced no archive")

    relative, _source, expected_size, expected_sha = targets[0]
    random_dir = scratch / "7zip-random-extract"
    random_dir.mkdir()
    random_metrics = _monitor(
        [executable, "x", "-y", f"-o{random_dir}", str(last_archive), relative],
        cwd=source_root,
    )
    target_path = random_dir / Path(*PurePosixPath(relative).parts)
    if not target_path.is_file() or target_path.stat().st_size != expected_size or _sha256_file(target_path) != expected_sha:
        raise AssertionError(f"7-Zip selected-file extraction SHA-256 failed: {relative}")
    summary.update({
        "format": "direct 7z archive, LZMA2 level 5, solid mode, complete file paths and metadata",
        "tool_version": _tool_version(executable, ()),
        "individual_random_extraction": {
            "supported": True,
            "targets_measured": 1,
            "path": relative,
            "path_sha256": expected_sha,
            "child_wall_seconds": random_metrics["child_wall_seconds"],
            "peak_rss_bytes": random_metrics["peak_rss_bytes"],
            "sha256_verified": True,
            "note": "solid archive may replay data preceding the selected member",
        },
    })
    return summary


def run_benchmark(runs: int) -> dict[str, object]:
    files = _files()
    file_count = len(files)
    input_bytes = sum(row[2] for row in files)
    if (file_count, input_bytes) != (6497, 1621697):
        raise ValueError(f"unexpected V4 small-file corpus: files={file_count}, bytes={input_bytes}")
    targets = _targets(files)
    path_hash = _path_sequence_sha256(files)
    corpus_manifest = CORPUS / "manifest.json"
    sources_manifest = BENCH / "corpus_sources.json"
    manifest_sha = _sha256_file(corpus_manifest)
    source_manifest_sha = _sha256_file(sources_manifest)
    if manifest_sha != "60189c82b795cef644f023fa3ba85b77e6264dab56bd135aafcdb5c180c474e7":
        raise ValueError(f"V4 corpus manifest changed: {manifest_sha}")

    python_versions = {"platform": platform.platform(), "python": sys.version}
    zstd = shutil.which("zstd")
    brotli = shutil.which("brotli")
    lz4 = shutil.which("lz4")
    seven = shutil.which("7z")
    if not all((zstd, brotli, lz4, seven)):
        raise RuntimeError("small-file comparison requires zstd, brotli, lz4, and 7z on PATH")
    tool_versions = {
        "zstd": _tool_version(zstd, ("--version",)),
        "brotli": _tool_version(brotli, ("--version",)),
        "lz4": _tool_version(lz4, ("--version",)),
        "7zip": _tool_version(seven, ()),
    }

    engine_init_started = time.perf_counter()
    native_codec = NativeS3Codec(profile="balanced")
    native_init = time.perf_counter() - engine_init_started
    hybrid_init_started = time.perf_counter()
    hybrid_codec = HybridS3ExperimentalCodec(profile="balanced")
    hybrid_init = time.perf_counter() - hybrid_init_started

    source_staging = None
    scratch_path = None
    with tempfile.TemporaryDirectory(prefix="s3c-v5-small-files-bench-", dir="/tmp") as temp_name:
        scratch = Path(temp_name)
        scratch_path = str(scratch)
        staged_source_root = scratch / "staged-corpus"
        files, source_staging = _stage_source_tree(files, staged_source_root)
        source_staging["corpus_manifest_sha256"] = manifest_sha
        source_staging["per_file_sha256_checks_passed"] = f"{file_count}/{file_count}"
        if _path_sequence_sha256(files) != path_hash:
            raise AssertionError("staged path sequence changed relative to the V4 corpus")
        targets = _targets(files)
        print(
            f"staged {len(files)} files ({sum(row[2] for row in files)} bytes) to {staged_source_root}; "
            f"copy+SHA verification {source_staging['copy_and_verify_wall_seconds']:.3f}s",
            flush=True,
        )
        _make_tar(files, scratch / "small-files.tar")
        tar_path = scratch / "small-files.tar"
        tar_metadata = {
            "size_bytes": tar_path.stat().st_size,
            "sha256": _sha256_file(tar_path),
            "format": "deterministic PAX tar, sorted paths, mtime=0, uid/gid=0, mode=0644",
        }
        s3_solid_results = {}
        print("starting raw grouped index-only 64 KiB", flush=True)
        s3_solid_results["raw_grouped_index_only_64k"] = _benchmark_solid_variant(
            files, targets, source_root=staged_source_root, name="raw64k", group_size=GROUP_SIZES[0], codec=None,
            compress=False, runs=runs, scratch=scratch,
        )
        print("completed raw grouped index-only 64 KiB", flush=True)
        for group_size in GROUP_SIZES:
            key = f"native_v3_solid_group_{group_size}"
            print(f"starting {key}", flush=True)
            s3_solid_results[key] = _benchmark_solid_variant(
                files, targets, source_root=staged_source_root, name=f"native-{group_size}", group_size=group_size,
                codec=native_codec, compress=True, runs=runs, scratch=scratch,
            )
            print(f"completed {key}", flush=True)
        for group_size in GROUP_SIZES:
            key = f"hybrid_experimental_solid_group_{group_size}"
            print(f"starting {key}", flush=True)
            s3_solid_results[key] = _benchmark_solid_variant(
                files, targets, source_root=staged_source_root, name=f"hybrid-{group_size}", group_size=group_size,
                codec=hybrid_codec, compress=True, runs=runs, scratch=scratch,
            )
            print(f"completed {key}", flush=True)

        external_results = {}
        print("starting zip_deflate6_direct", flush=True)
        external_results["zip_deflate6_direct"] = _benchmark_zip(
            files, targets, runs=runs, scratch=scratch,
        )
        print("completed zip_deflate6_direct", flush=True)
        print("starting tar_plus_zstd_level3", flush=True)
        external_results["tar_plus_zstd_level3"] = _benchmark_tar_compressor(
            "zstd", lambda src, out: [zstd, "-q", "-3", "-f", str(src), "-o", str(out)],
            lambda src, out: [zstd, "-q", "-d", "-f", str(src), "-o", str(out)],
            files, targets, tar_path, runs=runs, scratch=scratch, version=tool_versions["zstd"],
        )
        print("completed tar_plus_zstd_level3", flush=True)
        print("starting tar_plus_brotli_quality5", flush=True)
        external_results["tar_plus_brotli_quality5"] = _benchmark_tar_compressor(
            "brotli", lambda src, out: [brotli, "-q", "5", "-f", str(src), "-o", str(out)],
            lambda src, out: [brotli, "-d", "-f", str(src), "-o", str(out)],
            files, targets, tar_path, runs=runs, scratch=scratch, version=tool_versions["brotli"],
        )
        print("completed tar_plus_brotli_quality5", flush=True)
        print("starting tar_plus_lz4_default", flush=True)
        external_results["tar_plus_lz4_default"] = _benchmark_tar_compressor(
            "lz4", lambda src, out: [lz4, "-f", str(src), str(out)],
            lambda src, out: [lz4, "-d", "-f", str(src), str(out)],
            files, targets, tar_path, runs=runs, scratch=scratch, version=tool_versions["lz4"],
        )
        print("completed tar_plus_lz4_default", flush=True)
        print("starting 7zip_lzma2_level5_solid", flush=True)
        external_results["7zip_lzma2_level5_solid"] = _benchmark_7z(
            files, targets, source_root=staged_source_root, runs=runs, scratch=scratch, executable=seven,
        )
        print("completed 7zip_lzma2_level5_solid", flush=True)

    peak_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    return {
        "schema_version": "1.0.0",
        "campaign": "S3_COMPACT_V5_SMALL_FILES_DIRECTORY",
        "runs": runs,
        "source": {
            "corpus_manifest_sha256": manifest_sha,
            "corpus_sources_sha256": source_manifest_sha,
            "path_sequence_sha256": path_hash,
            "file_count": file_count,
            "input_bytes": input_bytes,
            "sample_path_hashes": [
                {"path": relative, "size_bytes": size, "sha256": digest}
                for relative, _path, size, digest in targets
            ],
        },
        "environment": {
            **python_versions,
            "native_s3_engine_initialization_seconds": native_init,
            "hybrid_huffman_build_initialization_seconds": hybrid_init,
            "external_tool_versions": tool_versions,
            "peak_rss_bytes_process_global": peak_rss_bytes,
            "peak_rss_scope": "maximum resident set across this benchmark parent process; external-tool RSS is recorded per child; internal per-variant RSS is not isolated",
        },
        "immutable_v4_reference": V4_REFERENCE,
        "comparison_method": {
            "native_solid": "S3SOLID v1, groups independently compressed and reset; complete file index, metadata SHA-256, per-group CRC-32, and per-file SHA-256 included",
            "hybrid_solid": "same S3SOLID index and checks, but injected codec 0x80 is local to this experiment and not an S3C codec ID",
            "external_tar": "all paths and file metadata are encoded in a deterministic PAX tar before Zstandard/Brotli/LZ4, and the exact tar SHA-256 is checked after decode",
            "zip": "direct ZIP tree archive, fixed timestamps and file modes, DEFLATE level 6",
            "7zip": "direct solid 7z tree archive, LZMA2 level 5",
            "v3": "immutable V4 direct-directory S3C V3 archive reference; the main V4 weighted sample set is overlapping and not summed as a unique corpus",
        },
        "metadata_bearing_tar": tar_metadata,
        "source_staging": source_staging,
        "scratch_storage": {
            "temporary_directory": scratch_path,
            "filesystem": "/tmp (WSL-native temporary storage)",
            "staged_source_and_outputs_share_scratch_filesystem": True,
            "scratch_removed_after_run": True,
        },
        "s3_solid_variants": s3_solid_results,
        "external_tree_archives": external_results,
        "reproduction": {
            "fresh_full_matrix_command": "python3 benchmarks/s3-compact-v5/bench_solid_groups.py --runs 3",
            "integrity_check": "every full extracted tree was checked for exact path set, byte size, and SHA-256 per file; sampled indexed reads were also SHA-256 checked",
            "determinism_check": "three encodings per regular variant produced identical archive sizes and SHA-256 hashes",
        },
    }


def _clear_scratch_patterns(scratch: Path, *patterns: str) -> None:
    for pattern in patterns:
        for target in scratch.glob(pattern):
            if target.parent.resolve() != scratch.resolve():
                raise RuntimeError(f"refusing to clear scratch entry outside root: {target}")
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()


def _archive_record(path: Path) -> dict[str, object]:
    info = list_solid_archive(path)
    size = path.stat().st_size
    if info.metadata_bytes + info.payload_bytes != size:
        raise AssertionError(f"archive accounting mismatch for {path.name}")
    return {
        "path": str(path),
        "archive_bytes": size,
        "archive_sha256": _sha256_file(path),
        "metadata_bytes": info.metadata_bytes,
        "file_index_bytes": info.file_index_bytes,
        "group_index_bytes": info.group_index_bytes,
        "payload_bytes": info.payload_bytes,
        "group_count": len(info.groups),
        "group_codec_histogram": {
            str(codec_id): sum(group.codec_id == codec_id for group in info.groups)
            for codec_id in sorted({group.codec_id for group in info.groups})
        },
        "metadata_sha256": info.metadata_sha256,
    }


def _measure_encode_only(
    *,
    source_root: Path,
    scratch: Path,
    name: str,
    expected_archive_sha256: str,
    expected_archive_bytes: int,
    group_size: int,
    codec: SolidBlockCodec | None,
    compress: bool,
    count: int = 3,
) -> list[dict[str, object]]:
    observations: list[dict[str, object]] = []
    for index in range(count):
        archive_path = scratch / f"{name}-timed-encode-{index}.s3solid"
        started_wall = time.perf_counter()
        started_cpu = time.process_time()
        _, info = pack_solid_directory(
            source_root,
            archive_path,
            max_group_bytes=group_size,
            compress=compress,
            codec=codec,
        )
        wall = time.perf_counter() - started_wall
        cpu = time.process_time() - started_cpu
        archive_sha = _sha256_file(archive_path)
        if info.container_bytes != expected_archive_bytes or archive_sha != expected_archive_sha256:
            raise AssertionError(f"timed encode {index + 1} for {name} differs from recovered deterministic archive")
        observations.append({
            "observation": index + 1,
            "archive_bytes": info.container_bytes,
            "archive_sha256": archive_sha,
            "encode_wall_seconds": wall,
            "encode_cpu_seconds": cpu,
            "metadata_bytes": info.metadata_bytes,
            "payload_bytes": info.payload_bytes,
            "group_count": len(info.groups),
            "deterministic_match_to_recovered_archive": True,
            "roundtrip_performed": False,
        })
    return observations


def _verify_random_targets(
    scratch: Path,
    name: str,
    targets: list[tuple[str, Path, int, str]],
) -> int:
    verified = 0
    for index, (relative, _source, size, expected_sha) in enumerate(targets):
        destination = scratch / f"{name}-random-{index}"
        extracted = destination.joinpath(*PurePosixPath(relative).parts)
        if not extracted.is_file() or extracted.stat().st_size != size or _sha256_file(extracted) != expected_sha:
            raise AssertionError(f"recovered random extraction failed SHA-256 for {relative}")
        verified += 1
    return verified


def _recovered_solid_variant(
    *,
    name: str,
    archive_stem: str,
    source_root: Path,
    files: list[tuple[str, Path, int, str]],
    targets: list[tuple[str, Path, int, str]],
    scratch: Path,
    group_size: int,
    codec: SolidBlockCodec | None,
    compress: bool,
) -> dict[str, object]:
    input_bytes = sum(row[2] for row in files)
    _clear_scratch_patterns(
        scratch,
        f"{archive_stem}-timed-encode-*.s3solid",
        f"{archive_stem}-random-timed",
    )
    archives = [_archive_record(scratch / f"{archive_stem}-{index}.s3solid") for index in range(3)]
    hashes = {str(record["archive_sha256"]) for record in archives}
    sizes = {int(record["archive_bytes"]) for record in archives}
    if len(hashes) != 1 or len(sizes) != 1:
        raise AssertionError(f"recovered archives for {name} are not deterministic")

    for index in range(3):
        _verify_tree(scratch / f"{archive_stem}-decoded-{index}", files)
    random_verified = _verify_random_targets(scratch, archive_stem, targets)
    expected_sha = str(archives[0]["archive_sha256"])
    expected_size = int(archives[0]["archive_bytes"])
    timed_decode_dir = scratch / f"{archive_stem}-decode-timed"
    _clear_scratch_patterns(scratch, f"{archive_stem}-decode-timed")
    timed_decode_dir.mkdir()
    decode_started_wall = time.perf_counter()
    decode_started_cpu = time.process_time()
    extract_solid_archive(scratch / f"{archive_stem}-2.s3solid", timed_decode_dir, codec=codec)
    timed_decode_wall = time.perf_counter() - decode_started_wall
    timed_decode_cpu = time.process_time() - decode_started_cpu
    _verify_tree(timed_decode_dir, files)
    # The three completed full round-trips above prove the archive contents; these
    # extra encode-only observations replace timing data lost before checkpointing.
    timing_encodes = _measure_encode_only(
        source_root=source_root,
        scratch=scratch,
        name=archive_stem,
        expected_archive_sha256=expected_sha,
        expected_archive_bytes=expected_size,
        group_size=group_size,
        codec=codec,
        compress=compress,
    )
    timed_target = targets[0]
    timed_path, _source, timed_size, timed_sha = timed_target
    timed_destination = scratch / f"{archive_stem}-random-timed"
    timed_destination.mkdir(exist_ok=True)
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    extract_solid_archive(
        scratch / f"{archive_stem}-2.s3solid",
        timed_destination,
        path=timed_path,
        codec=codec,
        max_output_size=timed_size,
    )
    random_wall = time.perf_counter() - started_wall
    random_cpu = time.process_time() - started_cpu
    extracted = timed_destination.joinpath(*PurePosixPath(timed_path).parts)
    if extracted.stat().st_size != timed_size or _sha256_file(extracted) != timed_sha:
        raise AssertionError(f"timed random extraction failed SHA-256 for {timed_path}")

    median_encode = _median([float(row["encode_wall_seconds"]) for row in timing_encodes])
    median_encode_cpu = _median([float(row["encode_cpu_seconds"]) for row in timing_encodes])
    return {
        "format": "S3SOLID v1, independent bounded groups; not registered in S3C",
        "codec": "RAW grouped index only" if not compress else "native S3 V3 codec",
        "max_group_bytes": group_size,
        "group_checkpoint_semantics": "each group is independently decodable and resets history",
        "archive_bytes": expected_size,
        "archive_sha256": expected_sha,
        "ratio": expected_size / input_bytes if input_bytes else 1.0,
        "metadata_bytes": archives[0]["metadata_bytes"],
        "file_index_bytes": archives[0]["file_index_bytes"],
        "group_index_bytes": archives[0]["group_index_bytes"],
        "payload_bytes": archives[0]["payload_bytes"],
        "group_count": archives[0]["group_count"],
        "group_codec_histogram": archives[0]["group_codec_histogram"],
        "metadata_sha256": archives[0]["metadata_sha256"],
        "deterministic_across_recovered_runs": True,
        "encode_median_seconds": median_encode,
        "encode_median_cpu_seconds": median_encode_cpu,
        "encode_median_mib_per_second": input_bytes / (1024 * 1024) / median_encode if median_encode else 0.0,
        "encode_timing_scope": "three encode-only remeasurements; each matched the recovered archive hash/size",
        "encode_timing_observations": timing_encodes,
        "decode_median_seconds": timed_decode_wall,
        "decode_median_cpu_seconds": timed_decode_cpu,
        "decode_median_mib_per_second": input_bytes / (1024 * 1024) / timed_decode_wall if timed_decode_wall else 0.0,
        "decode_timing_status": "one fresh timed full extract; three recovered full extracts were SHA-verified with timing lost",
        "decode_verified_run_count": 4,
        "decode_timed_run_count": 1,
        "decode_timing_observations": [{
            "decode_wall_seconds": timed_decode_wall,
            "decode_cpu_seconds": timed_decode_cpu,
            "roundtrip_sha256_verified": True,
            "fresh_full_extract": True,
        }],
        "full_roundtrip_sha256_verified": True,
        "peak_rss_bytes": None,
        "peak_rss_status": "unavailable for recovered runs; no per-variant RSS checkpoint",
        "individual_random_extraction": {
            "supported": True,
            "target_count": len(targets),
            "verified_target_count": random_verified,
            "timed_target_count": 1,
            "timed_path": timed_path,
            "timed_path_sha256": timed_sha,
            "latency_seconds": random_wall,
            "cpu_seconds": random_cpu,
            "latencies_for_other_recovered_targets": None,
        },
        "random_access_targets": [
            {"path": row[0], "size": row[2], "sha256": row[3]} for row in targets
        ],
        "runs": [
            {
                "run": index + 1,
                **record,
                "encode_wall_seconds": None,
                "encode_cpu_seconds": None,
                "decode_wall_seconds": None,
                "decode_cpu_seconds": None,
                "roundtrip_sha256_verified": True,
                "timing_status": "not checkpointed before interrupted process termination",
            }
            for index, record in enumerate(archives)
        ],
    }


def _resume_native_1m(
    *,
    source_root: Path,
    files: list[tuple[str, Path, int, str]],
    targets: list[tuple[str, Path, int, str]],
    scratch: Path,
    codec: NativeS3Codec,
) -> dict[str, object]:
    name = "native-1048576"
    input_bytes = sum(row[2] for row in files)
    original_archive = scratch / f"{name}-0.s3solid"
    original_decode = scratch / f"{name}-decoded-0"
    original = _archive_record(original_archive)
    _verify_tree(original_decode, files)

    # The old second archive was complete, but its decode transaction was cut off.
    # Preserve neither its failed timing nor its incomplete destination as a run.
    reset_artifacts = (
        f"{name}-1.s3solid",
        f"{name}-decoded-1",
        f"{name}-2.s3solid",
        f"{name}-decoded-2",
        f"{name}-run0-remeasurement-timed-encode-*.s3solid",
        f"{name}-random-timed",
    )
    for pattern in reset_artifacts:
        for target in scratch.glob(pattern):
            resolved = target.resolve()
            if resolved.parent != scratch.resolve():
                raise RuntimeError(f"refusing to discard unexpected interruption artifact: {resolved}")
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()

    later_runs: list[dict[str, object]] = []
    for run_index in (1, 2):
        archive_path = scratch / f"{name}-{run_index}.s3solid"
        started_wall = time.perf_counter()
        started_cpu = time.process_time()
        _, info = pack_solid_directory(
            source_root,
            archive_path,
            max_group_bytes=GROUP_SIZES[2],
            compress=True,
            codec=codec,
        )
        wall = time.perf_counter() - started_wall
        cpu = time.process_time() - started_cpu
        facts = _archive_record(archive_path)
        if facts["archive_sha256"] != original["archive_sha256"] or facts["archive_bytes"] != original["archive_bytes"]:
            raise AssertionError("1 MiB native archive run is not byte-identical to the preserved run 0")
        later_runs.append({
            "run": run_index + 1,
            **facts,
            "encode_wall_seconds": wall,
            "encode_cpu_seconds": cpu,
            "decode_wall_seconds": None,
            "decode_cpu_seconds": None,
            "roundtrip_sha256_verified": None,
            "full_extract_performed": False,
            "deterministic_match_to_run_0": True,
        })

    # The historical run 0 archive has no saved timing. This encode-only check
    # supplies a third measured encode observation without repeating its decode.
    timing_reencode = _measure_encode_only(
        source_root=source_root,
        scratch=scratch,
        name=f"{name}-run0-remeasurement",
        expected_archive_sha256=str(original["archive_sha256"]),
        expected_archive_bytes=int(original["archive_bytes"]),
        group_size=GROUP_SIZES[2],
        codec=codec,
        compress=True,
        count=1,
    )[0]
    encode_observations = [
        timing_reencode,
        *[
            {key: row[key] for key in ("archive_bytes", "archive_sha256", "encode_wall_seconds", "encode_cpu_seconds")}
            for row in later_runs
        ],
    ]

    timed_decode_dir = scratch / f"{name}-decoded-2"
    timed_decode_dir.mkdir()
    decode_started_wall = time.perf_counter()
    decode_started_cpu = time.process_time()
    extract_solid_archive(scratch / f"{name}-2.s3solid", timed_decode_dir, codec=codec)
    decode_wall = time.perf_counter() - decode_started_wall
    decode_cpu = time.process_time() - decode_started_cpu
    _verify_tree(timed_decode_dir, files)

    target_path, _source, target_size, target_sha = targets[0]
    random_dir = scratch / f"{name}-random-timed"
    random_dir.mkdir(exist_ok=True)
    random_started = time.perf_counter()
    extract_solid_archive(
        scratch / f"{name}-2.s3solid",
        random_dir,
        path=target_path,
        codec=codec,
        max_output_size=target_size,
    )
    random_latency = time.perf_counter() - random_started
    random_output = random_dir.joinpath(*PurePosixPath(target_path).parts)
    if random_output.stat().st_size != target_size or _sha256_file(random_output) != target_sha:
        raise AssertionError(f"1 MiB random extraction failed SHA-256 for {target_path}")

    all_archive_records = [original, *[_archive_record(scratch / f"{name}-{i}.s3solid") for i in (1, 2)]]
    if len({row["archive_sha256"] for row in all_archive_records}) != 1:
        raise AssertionError("1 MiB native archives are not deterministic across three runs")
    median_encode = _median([float(row["encode_wall_seconds"]) for row in encode_observations])
    median_encode_cpu = _median([float(row["encode_cpu_seconds"]) for row in encode_observations])
    return {
        "format": "S3SOLID v1, independent bounded groups; not registered in S3C",
        "codec": "native S3 V3 codec",
        "max_group_bytes": GROUP_SIZES[2],
        "group_checkpoint_semantics": "each group is independently decodable and resets history",
        "archive_bytes": original["archive_bytes"],
        "archive_sha256": original["archive_sha256"],
        "ratio": int(original["archive_bytes"]) / input_bytes,
        "metadata_bytes": original["metadata_bytes"],
        "file_index_bytes": original["file_index_bytes"],
        "group_index_bytes": original["group_index_bytes"],
        "payload_bytes": original["payload_bytes"],
        "group_count": original["group_count"],
        "group_codec_histogram": original["group_codec_histogram"],
        "metadata_sha256": original["metadata_sha256"],
        "deterministic_across_recovered_and_new_runs": True,
        "encode_median_seconds": median_encode,
        "encode_median_cpu_seconds": median_encode_cpu,
        "encode_median_mib_per_second": input_bytes / (1024 * 1024) / median_encode if median_encode else 0.0,
        "encode_timing_scope": "three timed encodes: one remeasurement matching preserved run 0 plus new runs 1 and 2",
        "encode_timing_observations": encode_observations,
        "decode_median_seconds": decode_wall,
        "decode_median_cpu_seconds": decode_cpu,
        "decode_median_mib_per_second": input_bytes / (1024 * 1024) / decode_wall if decode_wall else 0.0,
        "decode_timing_status": "one timed full extract (run 2); run 0 full tree recovered and verified without timing",
        "decode_verified_run_count": 2,
        "decode_timed_run_count": 1,
        "full_roundtrip_sha256_verified": True,
        "peak_rss_bytes": None,
        "peak_rss_status": "internal per-variant RSS is not isolated",
        "individual_random_extraction": {
            "supported": True,
            "target_count": 1,
            "timed_path": target_path,
            "timed_path_sha256": target_sha,
            "latency_seconds": random_latency,
            "sha256_verified": True,
        },
        "random_access_targets": [
            {"path": row[0], "size": row[2], "sha256": row[3]} for row in targets
        ],
        "runs": [
            {
                "run": 1,
                **original,
                "encode_wall_seconds": None,
                "encode_cpu_seconds": None,
                "decode_wall_seconds": None,
                "decode_cpu_seconds": None,
                "roundtrip_sha256_verified": True,
                "timing_status": "preserved archive and decoded tree; timing lost before checkpoint",
            },
            *later_runs,
        ],
    }


def run_resumed_benchmark(scratch: Path, output_path: Path, runs: int) -> dict[str, object]:
    if runs != 3:
        raise ValueError("resumed scientific comparison requires exactly three encode runs")
    scratch = scratch.resolve()
    if not scratch.is_dir() or scratch.parent != Path("/tmp").resolve():
        raise ValueError(f"resume scratch must be a direct child of /tmp: {scratch}")
    files = _files()
    file_count = len(files)
    input_bytes = sum(row[2] for row in files)
    if (file_count, input_bytes) != (6497, 1621697):
        raise ValueError(f"unexpected V4 small-file corpus: files={file_count}, bytes={input_bytes}")
    manifest_sha = _sha256_file(CORPUS / "manifest.json")
    if manifest_sha != "60189c82b795cef644f023fa3ba85b77e6264dab56bd135aafcdb5c180c474e7":
        raise ValueError(f"V4 corpus manifest changed: {manifest_sha}")
    path_hash = _path_sequence_sha256(files)
    staged_root = scratch / "staged-corpus"
    if not staged_root.is_dir():
        raise FileNotFoundError(f"preserved staged source is missing: {staged_root}")
    _verify_tree(staged_root, files)
    staged_files = [
        (relative, staged_root.joinpath(*PurePosixPath(relative).parts), size, digest)
        for relative, _source, size, digest in files
    ]
    staged_path_hash = _path_sequence_sha256(staged_files)
    if staged_path_hash != path_hash:
        raise AssertionError("preserved staged corpus path/size/content hash differs from source")
    targets = _targets(staged_files)

    zstd, brotli, lz4, seven = (shutil.which(name) for name in ("zstd", "brotli", "lz4", "7z"))
    if not all((zstd, brotli, lz4, seven)):
        raise RuntimeError("small-file comparison requires zstd, brotli, lz4, and 7z on PATH")
    tool_versions = {
        "zstd": _tool_version(zstd, ("--version",)),
        "brotli": _tool_version(brotli, ("--version",)),
        "lz4": _tool_version(lz4, ("--version",)),
        "7zip": _tool_version(seven, ()),
    }
    native_codec = NativeS3Codec(profile="balanced")
    hybrid_codec = HybridS3ExperimentalCodec(profile="balanced")
    tar_path = scratch / "small-files.tar"
    if not tar_path.is_file():
        _make_tar(staged_files, tar_path)
    _verify_tar(tar_path, staged_files)

    s3_results: dict[str, dict[str, object]] = {}
    external_results: dict[str, dict[str, object]] = {}
    completed_cells: list[str] = []
    if output_path.is_file():
        previous = json.loads(output_path.read_text(encoding="utf-8"))
        if previous.get("campaign") == "S3_COMPACT_V5_SMALL_FILES_DIRECTORY":
            if previous.get("source", {}).get("corpus_manifest_sha256") != manifest_sha:
                raise ValueError("existing checkpoint uses a different corpus manifest")
            s3_results.update(previous.get("s3_solid_variants", {}))
            external_results.update(previous.get("external_tree_archives", {}))
            completed_cells.extend(previous.get("checkpoint_completed_cells", []))
            print(f"loaded checkpoint with {len(completed_cells)} completed cells", flush=True)
    source_staging = {
        "source_path": str(SOURCE),
        "staged_path": str(staged_root),
        "staging_filesystem": "/tmp (WSL-native temporary storage)",
        "copied_file_count": file_count,
        "copied_bytes": input_bytes,
        "corpus_manifest_sha256": manifest_sha,
        "source_path_sequence_sha256": path_hash,
        "staged_path_sequence_sha256": staged_path_hash,
        "per_file_sha256_checks_passed": f"{file_count}/{file_count}",
        "all_staged_files_sha256_verified": True,
        "timed_archive_runs_use_staged_tree": True,
        "staged_source_preserved_for_resume": True,
    }

    def snapshot(status: str = "checkpoint") -> dict[str, object]:
        return {
            "schema_version": "1.0.0",
            "campaign": "S3_COMPACT_V5_SMALL_FILES_DIRECTORY",
            "runs": runs,
            "run_status": status,
            "checkpoint_completed_cells": list(completed_cells),
            "source": {
                "corpus_manifest_sha256": manifest_sha,
                "corpus_sources_sha256": _sha256_file(BENCH / "corpus_sources.json"),
                "path_sequence_sha256": path_hash,
                "file_count": file_count,
                "input_bytes": input_bytes,
                "sample_path_hashes": [
                    {"path": relative, "size_bytes": size, "sha256": digest}
                    for relative, _source, size, digest in targets
                ],
            },
            "environment": {
                "platform": platform.platform(),
                "python": sys.version,
                "external_tool_versions": tool_versions,
                "peak_rss_bytes_process_global": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
                "peak_rss_scope": "maximum resident set across collector process; external tool RSS is recorded per child; internal per-variant RSS is not isolated",
            },
            "immutable_v4_reference": V4_REFERENCE,
            "comparison_method": {
                "native_solid": "S3SOLID v1, independent groups and full file index; native S3 V3 LZ Extended codec ID 3 injected into solid groups; S3C codec ID 4 remains reserved",
                "hybrid_solid": "same S3SOLID index and checks, with experiment-local codec ID 0x80",
                "external_tar": "deterministic PAX tar carries paths and file metadata before Zstandard/Brotli/LZ4 compression",
                "zip": "direct ZIP tree archive, fixed timestamps and file modes, DEFLATE level 6",
                "7zip": "direct solid 7z tree archive, LZMA2 level 5",
            },
            "metadata_bearing_tar": {
                "size_bytes": tar_path.stat().st_size,
                "sha256": _sha256_file(tar_path),
                "format": "deterministic PAX tar, sorted paths, mtime=0, uid/gid=0, mode=0644",
            },
            "source_staging": source_staging,
            "scratch_storage": {
                "temporary_directory": str(scratch),
                "filesystem": "/tmp (WSL-native temporary storage)",
                "staged_source_and_outputs_share_scratch_filesystem": True,
                "scratch_preserved_for_resume": True,
            },
            "s3_solid_variants": s3_results,
            "external_tree_archives": external_results,
            "reproduction": {
                "fresh_full_matrix_command": "python3 benchmarks/s3-compact-v5/bench_solid_groups.py --runs 3",
                "resume_command": f"python3 benchmarks/s3-compact-v5/bench_solid_groups.py --runs 3 --resume-scratch {scratch}",
                "integrity_check": "every full extracted tree was checked for exact path set, byte size, and SHA-256 per file; sampled indexed reads were also SHA-256 checked",
                "determinism_check": "three encodings per regular variant produced identical archive sizes and SHA-256 hashes; recovered cells were re-encoded three times and matched their preserved archive hashes",
                "timing_recovery_note": "recovered raw/native 64 KiB/native 256 KiB cells have three encode-only timing remeasurements and one fresh timed full extract; their original three decode trees were recovered and SHA-verified, but original per-run timings were lost before checkpointing",
            },
        }

    def checkpoint(cell: str) -> None:
        completed_cells.append(cell)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary_output.write_text(json.dumps(snapshot(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary_output, output_path)
        print(f"checkpointed {cell} -> {output_path}", flush=True)

    # Recover completed full-roundtrip archives without repeating their decodes.
    recovered_configs = (
        ("raw_grouped_index_only_64k", "raw64k", 64 * 1024, None, False),
        ("native_v3_solid_group_65536", "native-65536", 64 * 1024, native_codec, True),
        ("native_v3_solid_group_262144", "native-262144", 256 * 1024, native_codec, True),
    )
    for key, stem, group_size, codec, compress in recovered_configs:
        if key in s3_results:
            continue
        print(f"verifying preserved {key}", flush=True)
        s3_results[key] = _recovered_solid_variant(
            name=key,
            archive_stem=stem,
            source_root=staged_root,
            files=staged_files,
            targets=targets,
            scratch=scratch,
            group_size=group_size,
            codec=codec,
            compress=compress,
        )
        checkpoint(key)

    if "native_v3_solid_group_1048576" not in s3_results:
        print("resuming native 1 MiB group: two encodes and one full extract", flush=True)
        s3_results["native_v3_solid_group_1048576"] = _resume_native_1m(
            source_root=staged_root,
            files=staged_files,
            targets=targets,
            scratch=scratch,
            codec=native_codec,
        )
        checkpoint("native_v3_solid_group_1048576")

    for group_size in GROUP_SIZES:
        key = f"hybrid_experimental_solid_group_{group_size}"
        if key in s3_results:
            continue
        print(f"starting {key}", flush=True)
        _clear_scratch_patterns(scratch, f"hybrid-{group_size}-*")
        s3_results[key] = _benchmark_solid_variant(
            staged_files,
            targets,
            source_root=staged_root,
            name=f"hybrid-{group_size}",
            group_size=group_size,
            codec=hybrid_codec,
            compress=True,
            runs=runs,
            scratch=scratch,
        )
        checkpoint(key)

    external_jobs = (
        ("zip_deflate6_direct", lambda: _benchmark_zip(staged_files, targets, runs=runs, scratch=scratch)),
        ("tar_plus_zstd_level3", lambda: _benchmark_tar_compressor(
            "zstd", lambda src, out: [zstd, "-q", "-3", "-f", str(src), "-o", str(out)],
            lambda src, out: [zstd, "-q", "-d", "-f", str(src), "-o", str(out)],
            staged_files, targets, tar_path, runs=runs, scratch=scratch, version=tool_versions["zstd"],
        )),
        ("tar_plus_brotli_quality5", lambda: _benchmark_tar_compressor(
            "brotli", lambda src, out: [brotli, "-q", "5", "-f", str(src), "-o", str(out)],
            lambda src, out: [brotli, "-d", "-f", str(src), "-o", str(out)],
            staged_files, targets, tar_path, runs=runs, scratch=scratch, version=tool_versions["brotli"],
        )),
        ("tar_plus_lz4_default", lambda: _benchmark_tar_compressor(
            "lz4", lambda src, out: [lz4, "-f", str(src), str(out)],
            lambda src, out: [lz4, "-d", "-f", str(src), str(out)],
            staged_files, targets, tar_path, runs=runs, scratch=scratch, version=tool_versions["lz4"],
        )),
        ("7zip_lzma2_level5_solid", lambda: _benchmark_7z(
            staged_files, targets, source_root=staged_root, runs=runs, scratch=scratch, executable=seven,
        )),
    )
    for key, job in external_jobs:
        if key in external_results:
            continue
        print(f"starting {key}", flush=True)
        cleanup_patterns = {
            "zip_deflate6_direct": ("zip-*.zip", "zip-decoded-*"),
            "tar_plus_zstd_level3": ("zstd-*.compressed", "zstd-*.tar"),
            "tar_plus_brotli_quality5": ("brotli-*.compressed", "brotli-*.tar"),
            "tar_plus_lz4_default": ("lz4-*.compressed", "lz4-*.tar"),
            "7zip_lzma2_level5_solid": ("7zip-*.7z", "7zip-decoded-*", "7zip-random-extract"),
        }[key]
        _clear_scratch_patterns(scratch, *cleanup_patterns)
        external_results[key] = job()
        checkpoint(key)

    final = snapshot("completed")
    output_path.write_text(json.dumps(final, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote completed results {output_path}", flush=True)
    return final


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=_positive_int, default=RUNS_DEFAULT)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results_small_files.json"))
    parser.add_argument("--resume-scratch", type=Path, help="resume the validated partial run from a /tmp scratch directory")
    args = parser.parse_args()
    if args.resume_scratch is not None:
        run_resumed_benchmark(args.resume_scratch, args.output, args.runs)
        return 0
    result = run_benchmark(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
