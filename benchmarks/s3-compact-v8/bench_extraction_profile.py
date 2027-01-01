#!/usr/bin/env python3
"""Compare S3SOLID V2/V3 extraction with per-stage profiling.

Run under Linux or WSL. ``--compress`` opts into the native codec; by default
groups and index pages are RAW so the run isolates archive, filesystem, and
integrity costs from native codec runtime costs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from s3_compact.solid_archive import (
    VERSION_V2,
    VERSION_V3,
    SolidExtractionProfile,
    extract_solid_archive,
    pack_solid_directory,
    test_solid_archive,
)


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        file_digest = hashlib.sha256()
        with path.open("rb") as content:
            for chunk in iter(lambda: content.read(1024 * 1024), b""):
                file_digest.update(chunk)
        digest.update(len(relative).to_bytes(4, "little"))
        digest.update(relative)
        digest.update(path.stat().st_size.to_bytes(8, "little"))
        digest.update(file_digest.digest())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as content:
        for chunk in iter(lambda: content.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _median_number(values: list[int | float]) -> int | float:
    result = statistics.median(values)
    return int(result) if float(result).is_integer() else result


def _mount_info(path: Path) -> dict[str, str] | None:
    mounts = Path("/proc/mounts")
    if not mounts.exists():
        return None
    target = str(path.resolve())
    candidates: list[tuple[int, str, str, str]] = []
    for line in mounts.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        mountpoint = fields[1].replace("\\040", " ")
        if target == mountpoint or target.startswith(mountpoint.rstrip("/") + "/"):
            candidates.append((len(mountpoint), fields[0], mountpoint, fields[2]))
    if not candidates:
        return None
    _, device, mountpoint, filesystem = max(candidates)
    return {"device": device, "mountpoint": mountpoint, "filesystem": filesystem}


def _profile_runs(
    archive: Path,
    source: Path,
    root: Path,
    *,
    target: str,
    runs: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for kind in ("selective", "full"):
        run_data: list[dict[str, Any]] = []
        for run in range(runs):
            with tempfile.TemporaryDirectory(prefix=f"s3-v8-{kind}-", dir=root) as destination:
                output = Path(destination)
                profile = SolidExtractionProfile()
                started = time.perf_counter()
                if kind == "selective":
                    extract_solid_archive(archive, output, path=target, profile=profile)
                    expected_digest = _file_sha256(source / target)
                    actual_digest = _file_sha256(output / target)
                else:
                    extract_solid_archive(archive, output, profile=profile)
                    expected_digest = _tree_sha256(source)
                    actual_digest = _tree_sha256(output)
                wall_seconds = time.perf_counter() - started
                if actual_digest != expected_digest:
                    raise RuntimeError(f"{kind} extraction digest mismatch on run {run + 1}")
                run_data.append({
                    "wall_seconds_including_manifest_hash": wall_seconds,
                    "profile": profile.to_dict(),
                    "sha256": actual_digest,
                })
        stage_names = sorted({
            stage for run in run_data for stage in run["profile"]
        })
        result[kind] = {
            "runs": run_data,
            "stage_medians": {
                stage: {
                    "seconds": statistics.median(
                        run["profile"].get(stage, {}).get("seconds", 0.0) for run in run_data
                    ),
                    "calls": _median_number([
                        run["profile"].get(stage, {}).get("calls", 0) for run in run_data
                    ]),
                    "items": _median_number([
                        run["profile"].get(stage, {}).get("items", 0) for run in run_data
                    ]),
                    "bytes": _median_number([
                        run["profile"].get(stage, {}).get("bytes", 0) for run in run_data
                    ]),
                }
                for stage in stage_names
            },
        }
    return result


def _run_variant(
    source: Path,
    output_root: Path,
    *,
    name: str,
    version: int,
    integrity_mode: str | None,
    group_size: int,
    compress: bool,
    runs: int,
) -> dict[str, Any]:
    variant_root = output_root / name
    variant_root.mkdir(parents=True, exist_ok=True)
    archive = variant_root / "archive.s3solid"
    kwargs: dict[str, Any] = {
        "max_group_bytes": group_size,
        "compress": compress,
        "format_version": version,
        "index_codec": "raw",
    }
    if integrity_mode is not None:
        kwargs["integrity_mode"] = integrity_mode
    pack_started = time.perf_counter()
    _, packed_info = pack_solid_directory(source, archive, **kwargs)
    pack_seconds = time.perf_counter() - pack_started

    verification_profile = SolidExtractionProfile()
    verify_started = time.perf_counter()
    verified_info = test_solid_archive(archive, profile=verification_profile)
    verify_seconds = time.perf_counter() - verify_started
    if verified_info.metadata_sha256 != packed_info.metadata_sha256:
        raise RuntimeError(f"{name} metadata changed between pack and test")

    files = sorted(packed_info.files, key=lambda entry: (-entry.size, entry.path))
    target = files[0].path if files else ""
    extraction = _profile_runs(
        archive, source, variant_root, target=target, runs=runs
    )
    return {
        "format_version": version,
        "integrity_mode": packed_info.integrity_mode,
        "group_size": group_size,
        "compress": compress,
        "file_count": len(packed_info.files),
        "group_count": len(packed_info.groups),
        "raw_bytes": packed_info.original_bytes,
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": _file_sha256(archive),
        "ratio": archive.stat().st_size / max(packed_info.original_bytes, 1),
        "codec_counts": {
            str(codec_id): sum(group.codec_id == codec_id for group in packed_info.groups)
            for codec_id in sorted({group.codec_id for group in packed_info.groups})
        },
        "pack_seconds": pack_seconds,
        "test_seconds": verify_seconds,
        "test_profile": verification_profile.to_dict(),
        "selective_target": target,
        "extraction": extraction,
        "recovered_tree_sha256": extraction["full"]["runs"][0]["sha256"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=1024 * 1024)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--compress", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    output_root = args.output.resolve()
    if not source.is_dir():
        parser.error(f"source is not a directory: {source}")
    if not 1 <= args.runs <= 10:
        parser.error("--runs must be in [1, 10]")
    if args.group_size < 1:
        parser.error("--group-size must be positive")
    output_root.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    variants = (
        ("v2-file-sha256", VERSION_V2, None),
        ("v3-file-sha256", VERSION_V3, "file-sha256"),
        ("v3-group-sha256", VERSION_V3, "group-sha256"),
    )
    results = {
        name: _run_variant(
            source,
            output_root,
            name=name,
            version=version,
            integrity_mode=mode,
            group_size=args.group_size,
            compress=args.compress,
            runs=args.runs,
        )
        for name, version, mode in variants
    }
    report = {
        "campaign": "S3_COMPACT_V8",
        "input": {
            "path": str(source),
            "file_count": sum(path.is_file() for path in source.rglob("*")),
            "tree_sha256": _tree_sha256(source),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cwd": os.getcwd(),
            "filesystem": _mount_info(output_root),
            "group_size": args.group_size,
            "runs": args.runs,
            "compress": args.compress,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "variants": results,
    }
    result_path = output_root / "extraction-profile.json"
    result_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Wrote {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
