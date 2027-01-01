#!/usr/bin/env python3
"""Reproduce S3SOLID V1/V2 size and runtime measurements on the V5 corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import resource
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s3_compact.solid_archive import (  # noqa: E402
    MAX_BLOCK_BYTES,
    extract_solid_archive,
    pack_solid_directory,
    test_solid_archive,
)


V5_REFERENCE = {
    "files": 6497,
    "input_bytes": 1621697,
    "archive_bytes": 598979,
    "metadata_bytes": 380087,
    "payload_bytes": 218892,
    "metadata_sha256": "0a718adfc69f6aa8ec927449ed2644a7942e052a929cba0934c88fbe05badc3d",
    "archive_sha256": "548f52a57afebd2143a048ba54d4bf5b9436b592113e2768abdd4b8c31bf9bdb",
    "path_sequence_sha256": "c8408bd8e1358520516981318a2d1f396431e76a059ecc90c3c35b4257abe25e",
    "corpus_manifest_sha256": "60189c82b795cef644f023fa3ba85b77e6264dab56bd135aafcdb5c180c474e7",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inventory(source: Path) -> tuple[list[tuple[str, Path, int, str]], dict[str, object]]:
    rows: list[tuple[str, Path, int, str]] = []
    for path in source.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"corpus contains symlink: {path}")
        if path.is_file():
            name = path.relative_to(source).as_posix()
            rows.append((name, path, path.stat().st_size, _sha256_file(path)))
    rows.sort(key=lambda row: row[0].encode("utf-8"))
    sequence = hashlib.sha256()
    input_bytes = 0
    for name, _path, size, digest in rows:
        encoded = name.encode("utf-8")
        sequence.update(len(encoded).to_bytes(4, "little"))
        sequence.update(encoded)
        sequence.update(size.to_bytes(8, "little"))
        sequence.update(bytes.fromhex(digest))
        input_bytes += size
    manifest = {
        "file_count": len(rows),
        "input_bytes": input_bytes,
        "path_sequence_sha256": sequence.hexdigest(),
        "all_file_sha256_values_recorded": True,
    }
    for key in ("files", "input_bytes", "path_sequence_sha256"):
        expected_key = "file_count" if key == "files" else key
        expected = V5_REFERENCE[key]
        if manifest[expected_key] != expected:
            raise AssertionError(f"source corpus {expected_key} differs from V5: {manifest[expected_key]}")
    return rows, manifest


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="WSL-local copy of the V5 small-file corpus")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/s3c-v6-solid-v2"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--targets", type=int, default=17)
    parser.add_argument("--results", type=Path, help="JSON output path (default: output-dir/results-v2.json)")
    args = parser.parse_args()
    if args.runs < 1 or args.targets < 1:
        parser.error("--runs and --targets must be positive")
    source = args.source.resolve(strict=True)
    if not source.is_dir():
        parser.error("--source must be a directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, corpus = _inventory(source)
    if len(rows) != V5_REFERENCE["files"]:
        raise AssertionError("expected the complete V5 6,497-file small-file corpus")

    runs: list[dict[str, object]] = []
    v1_runs: list[dict[str, object]] = []
    for run_id in range(args.runs):
        archive = args.output_dir / f"solid-v1-{run_id}.s3solid"
        started = time.perf_counter()
        _, info = pack_solid_directory(
            source,
            archive,
            max_group_bytes=MAX_BLOCK_BYTES,
            force=True,
            profile="balanced",
            format_version=1,
        )
        v1_runs.append({
            "run": run_id + 1,
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": _sha256_file(archive),
            "metadata_bytes": info.metadata_bytes,
            "file_index_bytes": info.file_index_bytes,
            "group_index_bytes": info.group_index_bytes,
            "payload_bytes": info.payload_bytes,
            "metadata_sha256": info.metadata_sha256,
            "encode_wall_seconds": time.perf_counter() - started,
            "components": dict(info.index_components),
            "group_count": len(info.groups),
            "group_codec_histogram": {
                str(codec_id): sum(group.codec_id == codec_id for group in info.groups)
                for codec_id in sorted({group.codec_id for group in info.groups})
            },
        })
    if len({str(run["archive_sha256"]) for run in v1_runs}) != 1:
        raise AssertionError("S3SOLID V1 archive output changed between repeated runs")
    if v1_runs[0]["archive_sha256"] != V5_REFERENCE["archive_sha256"]:
        raise AssertionError("S3SOLID V1 output no longer matches the immutable V5 archive")

    for run_id in range(args.runs):
        archive = args.output_dir / f"solid-v2-{run_id}.s3solid"
        started = time.perf_counter()
        _, info = pack_solid_directory(
            source,
            archive,
            max_group_bytes=MAX_BLOCK_BYTES,
            force=True,
            profile="balanced",
            format_version=2,
            index_codec="auto",
        )
        encode_seconds = time.perf_counter() - started
        components = dict(info.index_components)
        runs.append({
            "run": run_id + 1,
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": _sha256_file(archive),
            "metadata_bytes": info.metadata_bytes,
            "file_index_bytes": info.file_index_bytes,
            "group_index_bytes": info.group_index_bytes,
            "payload_bytes": info.payload_bytes,
            "metadata_sha256": info.metadata_sha256,
            "encode_wall_seconds": encode_seconds,
            "components": components,
            "group_count": len(info.groups),
            "group_codec_histogram": {
                str(codec_id): sum(group.codec_id == codec_id for group in info.groups)
                for codec_id in sorted({group.codec_id for group in info.groups})
            },
        })

    deterministic = len({str(run["archive_sha256"]) for run in runs}) == 1
    if not deterministic:
        raise AssertionError("S3SOLID V2 archive output changed between repeated runs")

    archive = args.output_dir / f"solid-v2-{args.runs - 1}.s3solid"
    started = time.perf_counter()
    verified = test_solid_archive(archive)
    full_verify_seconds = time.perf_counter() - started
    if len(verified.files) != len(rows):
        raise AssertionError("full V2 verification returned a different number of files")
    expected_hashes = {name: digest for name, _path, _size, digest in rows}
    if any(expected_hashes[entry.path] != entry.sha256 for entry in verified.files):
        raise AssertionError("V2 per-file SHA-256 table differs from the corpus")
    v1_archive = args.output_dir / f"solid-v1-{args.runs - 1}.s3solid"
    v1_test_started = time.perf_counter()
    verified_v1 = test_solid_archive(v1_archive)
    v1_full_verify_seconds = time.perf_counter() - v1_test_started
    if len(verified_v1.files) != len(rows):
        raise AssertionError("full V1 verification returned a different number of files")

    randomizer = random.Random(0x56365)
    target_rows = randomizer.sample(rows, min(args.targets, len(rows)))
    latencies: list[float] = []
    v1_latencies: list[float] = []
    target_records: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="s3c-v6-selective-", dir=args.output_dir) as selective_root:
        for target_id, (name, _path, size, digest) in enumerate(target_rows):
            record: dict[str, object] = {"path": name, "size_bytes": size, "sha256": digest}
            for version, measured_archive, version_latencies in (
                (1, v1_archive, v1_latencies),
                (2, archive, latencies),
            ):
                destination = Path(selective_root) / f"{target_id}-v{version}"
                destination.mkdir()
                started = time.perf_counter()
                extract_solid_archive(measured_archive, destination, path=name)
                latency = time.perf_counter() - started
                extracted = destination.joinpath(*name.split("/"))
                if extracted.stat().st_size != size or _sha256_file(extracted) != digest:
                    raise AssertionError(f"selective extraction mismatch for v{version} {name}")
                version_latencies.append(latency)
                record[f"v{version}_seconds"] = latency
            target_records.append(record)

    output = {
        "campaign": "S3_COMPACT_V6",
        "schema_version": 1,
        "source": {"path": str(source), **corpus},
        "method": {
            "format_version": 2,
            "index_codec": "auto",
            "group_capacity": MAX_BLOCK_BYTES,
            "profile": "balanced",
            "runs": args.runs,
            "full_verify_runs": 1,
            "selective_targets": len(target_records),
            "selective_policy": "deterministic random sample, one measured extraction per target",
            "host": {
                "system": platform.platform(),
                "machine": platform.machine(),
                "python": sys.version,
                "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            },
        },
        "v5_v1_reference": V5_REFERENCE,
        "v1_same_session_remeasurement": {
            "runs": v1_runs,
            "deterministic_archive_hash": True,
            "matches_immutable_v5_archive_hash": True,
            "full_test_seconds": v1_full_verify_seconds,
        },
        "runs": runs,
        "deterministic_archive_hash": deterministic,
        "full_test_seconds": full_verify_seconds,
        "all_per_file_sha256_preserved": True,
        "random_access": {
            "v1_median_seconds": statistics.median(v1_latencies),
            "v1_p95_seconds": _percentile(v1_latencies, 0.95),
            "median_seconds": statistics.median(latencies),
            "p95_seconds": _percentile(latencies, 0.95),
            "min_seconds": min(latencies),
            "max_seconds": max(latencies),
            "targets": target_records,
        },
    }
    results_path = args.results or args.output_dir / "results-v2.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "results": str(results_path),
        "archive_bytes": runs[-1]["archive_bytes"],
        "metadata_bytes": runs[-1]["metadata_bytes"],
        "payload_bytes": runs[-1]["payload_bytes"],
        "encode_median_seconds": statistics.median(float(run["encode_wall_seconds"]) for run in runs),
        "full_test_seconds": full_verify_seconds,
        "random_access_median_seconds": statistics.median(latencies),
        "random_access_p95_seconds": _percentile(latencies, 0.95),
        "v1_random_access_median_seconds": statistics.median(v1_latencies),
        "v1_random_access_p95_seconds": _percentile(v1_latencies, 0.95),
        "peak_rss_bytes": output["method"]["host"]["peak_process_rss_bytes"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
