#!/usr/bin/env python3
"""Bounded S3SOLID integrity/runtime comparison for the V7 corpus.

This harness compares S3SOLID V1, V2, V3/file-sha256, and V3/group-sha256
using one fixed native-codec profile, group capacity, and index-codec policy.
Archives and extraction trees live in a temporary directory outside the input.
The input is fingerprinted before and after each pack and again at completion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import stat
import statistics
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s3_compact.archive import MAX_ARCHIVE_FILES  # noqa: E402
from s3_compact.native_engine import NativeS3Codec, PROFILES  # noqa: E402
from s3_compact.solid_archive import (  # noqa: E402
    MAX_BLOCK_BYTES,
    MAX_TOTAL_BYTES,
    extract_solid_archive,
    pack_solid_directory,
    test_solid_archive,
)


MAX_RUNS = 10
MAX_TARGETS = 512
READ_CHUNK_BYTES = 1024 * 1024
FORMAT_CASES = (
    ("s3solid-v1", 1, None),
    ("s3solid-v2-file-sha256", 2, None),
    ("s3solid-v3-file-sha256", 3, "file-sha256"),
    ("s3solid-v3-group-sha256", 3, "group-sha256"),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(READ_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _inventory(root: Path) -> dict[str, Any]:
    """Return a canonical path/size/SHA-256 manifest and reject unsafe inputs."""

    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"source must be a regular directory, not a symlink: {root}")
    rows: list[dict[str, Any]] = []
    total_bytes = 0
    for path in root.rglob("*"):
        try:
            before = path.lstat()
        except OSError as error:
            raise ValueError(f"cannot stat input path {path}: {error}") from error
        if stat.S_ISLNK(before.st_mode):
            raise ValueError(f"source contains a symlink: {path}")
        if stat.S_ISDIR(before.st_mode):
            continue
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"source contains a non-regular entry: {path}")

        relative = path.relative_to(root).as_posix()
        encoded = relative.encode("utf-8")
        if len(encoded) > 4096:
            raise ValueError(f"source path exceeds the archive path limit: {relative!r}")
        if before.st_size < 0:
            raise ValueError(f"source file has a negative size: {path}")
        total_bytes += before.st_size
        if total_bytes > MAX_TOTAL_BYTES:
            raise ValueError(f"source exceeds the archive limit of {MAX_TOTAL_BYTES} bytes")

        open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, open_flags)
        digest = hashlib.sha256()
        read_bytes = 0
        with os.fdopen(descriptor, "rb") as stream:
            opened = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(opened.st_mode)
                or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
                or opened.st_size != before.st_size
            ):
                raise ValueError(f"source changed while opening: {path}")
            while chunk := stream.read(READ_CHUNK_BYTES):
                read_bytes += len(chunk)
                digest.update(chunk)
            after_open = os.fstat(stream.fileno())
        after_path = path.lstat()
        if not (
            read_bytes == before.st_size == after_open.st_size == after_path.st_size
            and before.st_mtime_ns == after_open.st_mtime_ns == after_path.st_mtime_ns
            and (before.st_dev, before.st_ino)
            == (after_open.st_dev, after_open.st_ino)
            == (after_path.st_dev, after_path.st_ino)
        ):
            raise ValueError(f"source changed while hashing: {path}")
        rows.append({"path": relative, "size_bytes": read_bytes, "sha256": digest.hexdigest()})

    rows.sort(key=lambda row: str(row["path"]).encode("utf-8"))
    if len(rows) > MAX_ARCHIVE_FILES:
        raise ValueError(f"source has more than the archive limit of {MAX_ARCHIVE_FILES} files")

    manifest_hash = hashlib.sha256()
    for row in rows:
        encoded = str(row["path"]).encode("utf-8")
        manifest_hash.update(len(encoded).to_bytes(4, "little"))
        manifest_hash.update(encoded)
        manifest_hash.update(int(row["size_bytes"]).to_bytes(8, "little"))
        manifest_hash.update(bytes.fromhex(str(row["sha256"])))

    return {
        "file_count": len(rows),
        "input_bytes": total_bytes,
        "manifest_sha256": manifest_hash.hexdigest(),
        "path_size_sha256_sequence_sha256": manifest_hash.hexdigest(),
        "files": rows,
    }


def _file_manifest_map(manifest: dict[str, Any]) -> dict[str, tuple[int, str]]:
    return {
        str(row["path"]): (int(row["size_bytes"]), str(row["sha256"]))
        for row in manifest["files"]
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux and the BSDs report KiB; macOS reports bytes.
    return int(value if sys.platform == "darwin" else value * 1024)


def _archive_metrics(archive: Path, info: Any, integrity_mode: str) -> dict[str, Any]:
    components = dict(info.index_components)
    if info.version == 1:
        per_file_digest_bytes = len(info.files) * 32
    else:
        per_file_digest_bytes = int(components.get("sha256_table", 0))
    group_digest_bytes = len(info.groups) * 32 if integrity_mode == "group-sha256" else 0
    if integrity_mode in {"file-sha256", "group-sha256"} and info.version == 3:
        if integrity_mode == "file-sha256" and per_file_digest_bytes != len(info.files) * 32:
            raise AssertionError("V3 file-sha256 byte count does not match the file count")
        if integrity_mode == "group-sha256" and group_digest_bytes != len(info.groups) * 32:
            raise AssertionError("V3 group-sha256 byte count does not match the group count")
    if info.metadata_bytes + info.payload_bytes != archive.stat().st_size:
        raise AssertionError("archive byte accounting does not equal metadata plus payload")

    codecs: dict[str, int] = {}
    groups: list[dict[str, Any]] = []
    for group in info.groups:
        codec_id = str(group.codec_id)
        codecs[codec_id] = codecs.get(codec_id, 0) + 1
        group_sha = getattr(group, "sha256", None)
        if group_sha is not None and len(group_sha) != 32:
            raise AssertionError(f"group {group.group_id} has an invalid SHA-256 field")
        groups.append({
            "group_id": group.group_id,
            "raw_bytes": group.raw_size,
            "payload_bytes": group.payload_size,
            "codec_id": group.codec_id,
            "crc32": group.crc32,
            "group_sha256": group_sha.hex() if group_sha is not None else None,
        })

    return {
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": _sha256_file(archive),
        "metadata_bytes": info.metadata_bytes,
        "metadata_sha256": info.metadata_sha256,
        "file_index_bytes": info.file_index_bytes,
        "group_index_bytes": info.group_index_bytes,
        "metadata_components_bytes": components,
        "per_file_digest_count": len(info.files) if per_file_digest_bytes else 0,
        "per_file_digest_bytes": per_file_digest_bytes,
        "group_digest_count": len(info.groups) if group_digest_bytes else 0,
        "group_digest_bytes": group_digest_bytes,
        "payload_bytes": info.payload_bytes,
        "group_count": len(info.groups),
        "group_codec_histogram": codecs,
        "groups": groups,
    }


def _assert_archive_files(info: Any, expected: dict[str, tuple[int, str]], integrity_mode: str) -> None:
    actual = {entry.path: entry for entry in info.files}
    if set(actual) != set(expected):
        raise AssertionError("archive file paths differ from the input manifest")
    for name, (size, digest) in expected.items():
        entry = actual[name]
        if entry.size != size:
            raise AssertionError(f"archive file size mismatch for {name}")
        if integrity_mode == "group-sha256":
            if entry.sha256 is not None:
                raise AssertionError("group-sha256 must not claim per-file SHA-256 entries")
        elif entry.sha256 != digest:
            raise AssertionError(f"archive per-file SHA-256 mismatch for {name}")


def _verify_extracted_tree(destination: Path, expected_manifest: dict[str, Any]) -> None:
    actual = _inventory(destination)
    if actual != expected_manifest:
        raise AssertionError("extracted files differ from the verified input path/size/SHA manifest")


def _check_input_unchanged(source: Path, reference: dict[str, Any], where: str) -> None:
    current = _inventory(source)
    if current != reference:
        raise AssertionError(f"input path/size/SHA manifest changed {where}")


def _run_variant(
    source: Path,
    temporary_root: Path,
    codec: NativeS3Codec,
    label: str,
    version: int,
    integrity_mode: str | None,
    group_size: int,
    profile: str,
    runs: int,
    targets: list[dict[str, Any]],
    source_manifest: dict[str, Any],
) -> dict[str, Any]:
    archive = temporary_root / f"{label}.s3solid"
    expected = _file_manifest_map(source_manifest)
    run_records: list[dict[str, Any]] = []

    for run_number in range(1, runs + 1):
        _check_input_unchanged(source, source_manifest, f"before {label} pack run {run_number}")
        started = time.perf_counter()
        cpu_started = time.process_time()
        _, packed_info = pack_solid_directory(
            source,
            archive,
            max_group_bytes=group_size,
            max_total_bytes=MAX_TOTAL_BYTES,
            force=True,
            codec=codec,
            compress=True,
            profile=profile,
            format_version=version,
            integrity_mode=integrity_mode,
            index_codec="auto",
        )
        pack_seconds = time.perf_counter() - started
        pack_cpu_seconds = time.process_time() - cpu_started
        _check_input_unchanged(source, source_manifest, f"after {label} pack run {run_number}")
        _assert_archive_files(packed_info, expected, integrity_mode or "file-sha256")
        metrics = _archive_metrics(archive, packed_info, integrity_mode or "file-sha256")

        started = time.perf_counter()
        cpu_started = time.process_time()
        tested_info = test_solid_archive(archive)
        full_test_seconds = time.perf_counter() - started
        full_test_cpu_seconds = time.process_time() - cpu_started
        _assert_archive_files(tested_info, expected, integrity_mode or "file-sha256")
        if len(tested_info.groups) != len(packed_info.groups):
            raise AssertionError("full test returned a different group count")
        if integrity_mode == "group-sha256":
            if any(getattr(group, "sha256", None) is None for group in tested_info.groups):
                raise AssertionError("group-sha256 archive is missing a group digest")
        run_records.append({
            "run": run_number,
            **metrics,
            "pack_seconds": pack_seconds,
            "pack_cpu_seconds": pack_cpu_seconds,
            "full_test_seconds": full_test_seconds,
            "full_test_cpu_seconds": full_test_cpu_seconds,
            "verified_file_count": len(tested_info.files),
            "verified_group_count": len(tested_info.groups),
        })

    hashes = {record["archive_sha256"] for record in run_records}
    if len(hashes) != 1:
        raise AssertionError(f"{label} archive bytes are not deterministic across repeated runs")

    full_extract_root = temporary_root / f"{label}-full-extract"
    started = time.perf_counter()
    cpu_started = time.process_time()
    extract_solid_archive(archive, full_extract_root)
    full_extract_seconds = time.perf_counter() - started
    full_extract_cpu_seconds = time.process_time() - cpu_started
    _verify_extracted_tree(full_extract_root, source_manifest)
    shutil.rmtree(full_extract_root)

    selective_records: list[dict[str, Any]] = []
    latencies: list[float] = []
    for target_index, target in enumerate(targets):
        relative = str(target["path"])
        target_root = temporary_root / f"{label}-selective-{target_index}"
        started = time.perf_counter()
        cpu_started = time.process_time()
        extract_solid_archive(archive, target_root, path=relative)
        elapsed = time.perf_counter() - started
        cpu_elapsed = time.process_time() - cpu_started
        extracted = target_root.joinpath(*relative.split("/"))
        if not extracted.is_file() or extracted.is_symlink():
            raise AssertionError(f"selective extraction did not produce a regular file: {relative}")
        if extracted.stat().st_size != int(target["size_bytes"]) or _sha256_file(extracted) != target["sha256"]:
            raise AssertionError(f"selective extraction differs from the input manifest: {relative}")
        extracted_manifest = _inventory(target_root)
        if extracted_manifest["files"] != [target]:
            raise AssertionError(f"selective extraction produced unexpected files for {relative}")
        selective_records.append({
            "path": relative,
            "size_bytes": target["size_bytes"],
            "sha256": target["sha256"],
            "seconds": elapsed,
            "cpu_seconds": cpu_elapsed,
        })
        latencies.append(elapsed)
        shutil.rmtree(target_root)

    median_pack = statistics.median(float(record["pack_seconds"]) for record in run_records)
    median_test = statistics.median(float(record["full_test_seconds"]) for record in run_records)
    representative = run_records[-1]
    return {
        "label": label,
        "format_version": version,
        "integrity_mode": integrity_mode or "file-sha256",
        "runs": run_records,
        "deterministic_archive_hash": True,
        "archive_bytes": representative["archive_bytes"],
        "archive_sha256": representative["archive_sha256"],
        "metadata_bytes": representative["metadata_bytes"],
        "metadata_sha256": representative["metadata_sha256"],
        "file_index_bytes": representative["file_index_bytes"],
        "group_index_bytes": representative["group_index_bytes"],
        "metadata_components_bytes": representative["metadata_components_bytes"],
        "per_file_digest_count": representative["per_file_digest_count"],
        "per_file_digest_bytes": representative["per_file_digest_bytes"],
        "group_digest_count": representative["group_digest_count"],
        "group_digest_bytes": representative["group_digest_bytes"],
        "payload_bytes": representative["payload_bytes"],
        "group_count": representative["group_count"],
        "group_codec_histogram": representative["group_codec_histogram"],
        "groups": representative["groups"],
        "pack_seconds_median": median_pack,
        "full_test_seconds_median": median_test,
        "full_extract_seconds": full_extract_seconds,
        "full_extract_cpu_seconds": full_extract_cpu_seconds,
        "full_extract_runs": 1,
        "selective_targets": selective_records,
        "selective_p50_seconds": statistics.median(latencies) if latencies else None,
        "selective_p95_seconds": _percentile(latencies, 0.95),
        "input_bytes_per_pack_second_median": (
            source_manifest["input_bytes"] / median_pack if median_pack > 0 else None
        ),
        "input_bytes_per_full_test_second_median": (
            source_manifest["input_bytes"] / median_test if median_test > 0 else None
        ),
        "input_mib_per_pack_second_median": (
            source_manifest["input_bytes"] / median_pack / (1024 * 1024) if median_pack > 0 else None
        ),
        "input_mib_per_full_test_second_median": (
            source_manifest["input_bytes"] / median_test / (1024 * 1024) if median_test > 0 else None
        ),
        "input_mib_per_full_extract_second": (
            source_manifest["input_bytes"] / full_extract_seconds / (1024 * 1024)
            if full_extract_seconds > 0 else None
        ),
    }


def _prepare_output(output: Path, source: Path) -> Path:
    output = output.expanduser()
    if output.is_symlink():
        raise ValueError("--output may not be a symlink")
    output = output.resolve(strict=False)
    source = source.resolve(strict=True)
    if output == source or source in output.parents:
        raise ValueError("--output must be outside the source directory")
    if output.exists() and output.is_dir():
        raise IsADirectoryError(f"--output must be a file path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def run_benchmark(
    source_arg: Path,
    *,
    runs: int,
    target_count: int,
    group_size: int,
    profile: str,
    output_arg: Path,
) -> dict[str, Any]:
    source = source_arg.expanduser().resolve(strict=True)
    if source.is_symlink() or not source.is_dir():
        raise ValueError("--source must be a regular directory")
    output = _prepare_output(output_arg, source)
    if runs < 1 or runs > MAX_RUNS:
        raise ValueError(f"--runs must be in [1, {MAX_RUNS}]")
    if target_count < 1 or target_count > MAX_TARGETS:
        raise ValueError(f"--targets must be in [1, {MAX_TARGETS}]")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or not 1 <= group_size <= MAX_BLOCK_BYTES:
        raise ValueError(f"--group-size must be in [1, {MAX_BLOCK_BYTES}]")
    if profile not in PROFILES:
        raise ValueError(f"--profile must be one of {', '.join(sorted(PROFILES))}")

    source_manifest = _inventory(source)
    target_rows = random.Random(0x56375).sample(
        source_manifest["files"], min(target_count, len(source_manifest["files"]))
    )

    results: list[dict[str, Any]] = []
    cold_started = time.perf_counter()
    codec = NativeS3Codec(max_block_bytes=MAX_BLOCK_BYTES, profile=profile)
    cold_initialization = {
        "elapsed_seconds": time.perf_counter() - cold_started,
        **codec.engine.initialization_timings,
    }
    warm_started = time.perf_counter()
    warm_codec = NativeS3Codec(max_block_bytes=MAX_BLOCK_BYTES, profile=profile)
    warm_initialization = {
        "elapsed_seconds": time.perf_counter() - warm_started,
        **warm_codec.engine.initialization_timings,
    }
    with tempfile.TemporaryDirectory(prefix="s3c-v7-integrity-runtime-", dir=output.parent) as temp_name:
        temporary_root = Path(temp_name)
        for label, version, integrity_mode in FORMAT_CASES:
            results.append(_run_variant(
                source,
                temporary_root,
                codec,
                label,
                version,
                integrity_mode,
                group_size,
                profile,
                runs,
                target_rows,
                source_manifest,
            ))

    _check_input_unchanged(source, source_manifest, "during the V7 benchmark")
    versions_by_name = {result["label"]: result for result in results}
    v1_payload = versions_by_name["s3solid-v1"]["payload_bytes"]
    if any(result["payload_bytes"] != v1_payload for result in results):
        raise AssertionError("format variants produced different payload sizes under identical codec settings")

    result: dict[str, Any] = {
        "campaign": "S3_COMPACT_V7",
        "benchmark": "integrity_and_archive_runtime",
        "schema_version": "1.0.0",
        "source": {
            "path": str(source),
            "file_count": source_manifest["file_count"],
            "input_bytes": source_manifest["input_bytes"],
            "manifest_sha256": source_manifest["manifest_sha256"],
            "path_size_sha256_sequence_sha256": source_manifest["path_size_sha256_sequence_sha256"],
            "manifest_verified_before_and_after_each_pack": True,
            "all_files": source_manifest["files"],
        },
        "method": {
            "runs": runs,
            "selective_target_count": len(target_rows),
            "selective_policy": "deterministic random sample (seed 0x56375), one extraction per target and format",
            "max_group_bytes": group_size,
            "max_total_bytes": MAX_TOTAL_BYTES,
            "group_codec_settings": {
                "codec": "S3 native codec auto/default",
                "compress": True,
                "profile": profile,
                "group_bytes": group_size,
                "index_codec": "auto",
            },
            "native_initialization": {
                "first_engine_in_benchmark_process": cold_initialization,
                "warm_same_process_second_engine": warm_initialization,
                "warm_reuses_cached_library": warm_codec.engine._native is codec.engine._native,
            },
            "temporary_storage": "one archive plus one extraction tree at a time; removed after completion",
            "full_extract_policy": "one timed full extraction of the final deterministic archive per format",
            "host": {
                "system": platform.platform(),
                "machine": platform.machine(),
                "python": sys.version,
                "peak_process_rss_bytes": _peak_rss_bytes(),
                "peak_process_rss_scope": "whole benchmark process high-water mark; null if unavailable",
            },
        },
        "format_variants": results,
        "identical_payload_bytes_across_variants": True,
        "external_compressors_measured": False,
        "results_are_measurements_not_general_performance_claims": True,
    }
    temporary_output = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        temporary_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary_output, output)
    finally:
        temporary_output.unlink(missing_ok=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="read-only directory corpus to benchmark")
    parser.add_argument("--runs", type=int, default=3, help=f"pack/test repetitions (1..{MAX_RUNS})")
    parser.add_argument("--targets", type=int, default=17, help=f"selective targets sampled per format (1..{MAX_TARGETS})")
    parser.add_argument("--group-size", type=int, default=MAX_BLOCK_BYTES, help=f"uncompressed bytes per group (1..{MAX_BLOCK_BYTES})")
    parser.add_argument("--profile", choices=tuple(sorted(PROFILES)), default="balanced")
    parser.add_argument("--output", type=Path, required=True, help="JSON result path outside --source")
    args = parser.parse_args()

    try:
        result = run_benchmark(
            args.source,
            runs=args.runs,
            target_count=args.targets,
            group_size=args.group_size,
            profile=args.profile,
            output_arg=args.output,
        )
    except (OSError, ValueError, AssertionError) as error:
        parser.exit(1, f"benchmark failed: {error}\n")
    print(
        f"S3SOLID V7 integrity/runtime benchmark: {result['source']['file_count']} files, "
        f"{result['source']['input_bytes']} bytes, manifest {result['source']['manifest_sha256']}"
    )
    for variant in result["format_variants"]:
        print(
            f"{variant['label']}: archive={variant['archive_bytes']} B, "
            f"metadata={variant['metadata_bytes']} B, payload={variant['payload_bytes']} B, "
            f"pack={variant['pack_seconds_median']:.3f}s, "
            f"test={variant['full_test_seconds_median']:.3f}s, "
            f"extract={variant['full_extract_seconds']:.3f}s, "
            f"selective p50={variant['selective_p50_seconds']}, "
            f"p95={variant['selective_p95_seconds']}"
        )
    print(f"JSON: {Path(args.output).expanduser().resolve(strict=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
