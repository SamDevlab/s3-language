"""Repeatable S3SOLID v1/v2 directory benchmark.

This benchmark compares the two container layouts on the same input and block
codec. It verifies every produced archive, but intentionally does not claim
comparisons with external archivers or peak-memory measurements.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import statistics
import tempfile
import time

from .codec import MAX_BLOCK_BYTES, RAW_CODEC
from .native_engine import LZ_EXT_CODEC, NativeEngineError, NativeS3Codec, NativeS3Engine, PROFILES
from .archive import MAX_ARCHIVE_FILES, MAX_ARCHIVE_PATH_BYTES
from .solid_archive import MAX_TOTAL_BYTES, VERSION, VERSION_V2, pack_solid_directory, test_solid_archive


class _LZCodec:
    def __init__(self, profile: str) -> None:
        self.max_block_bytes = MAX_BLOCK_BYTES
        self.window_size, self.chain_limit = PROFILES[profile]
        self.engine = NativeS3Engine(max_block_bytes=MAX_BLOCK_BYTES)

    def encode_block(self, raw: bytes) -> tuple[int, bytes]:
        return self.engine.encode_lz_extended(
            raw, window_size=self.window_size, chain_limit=self.chain_limit
        )

    def decode_block(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        if codec_id == LZ_EXT_CODEC:
            return self.engine.decode_lz_extended(codec_id, payload, expected_length)
        if codec_id == RAW_CODEC:
            return payload
        raise ValueError(f"LZ benchmark codec cannot decode codec id {codec_id}")


def _input_manifest(source: Path) -> tuple[int, int, str]:
    if source.is_symlink() or not source.is_dir():
        raise ValueError("S3SOLID benchmark input must be a regular directory")
    digest = hashlib.sha256()
    total = 0
    count = 0
    files: list[tuple[str, Path]] = []
    for path in source.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"benchmark input contains a symlink: {path}")
        if not path.is_file():
            continue
        relative_text = path.relative_to(source).as_posix()
        relative = relative_text.encode("utf-8")
        if len(relative) > MAX_ARCHIVE_PATH_BYTES:
            raise ValueError(f"benchmark input path exceeds {MAX_ARCHIVE_PATH_BYTES} UTF-8 bytes")
        files.append((relative_text, path))
        if len(files) > MAX_ARCHIVE_FILES:
            raise ValueError(f"benchmark input exceeds {MAX_ARCHIVE_FILES} files")
    for relative_text, path in sorted(files):
        relative = relative_text.encode("utf-8")
        file_hash = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                if total + size > MAX_TOTAL_BYTES:
                    raise ValueError(f"benchmark input exceeds {MAX_TOTAL_BYTES} bytes")
                file_hash.update(chunk)
        digest.update(len(relative).to_bytes(4, "little"))
        digest.update(relative)
        digest.update(size.to_bytes(8, "little"))
        digest.update(file_hash.digest())
        total += size
        count += 1
    return count, total, digest.hexdigest()


def _make_codec(name: str, profile: str):
    if name == "raw":
        return None, False, "raw"
    if name == "auto":
        try:
            return NativeS3Codec(max_block_bytes=MAX_BLOCK_BYTES, profile=profile), True, "auto"
        except NativeEngineError:
            return None, False, "raw_fallback_native_unavailable"
    if name == "lz":
        return _LZCodec(profile), True, "lz_extended"
    raise ValueError("benchmark codec must be one of: auto, raw, lz")


def run_solid_benchmark(
    source: Path | str,
    *,
    max_group_bytes: int = MAX_BLOCK_BYTES,
    codec_name: str = "auto",
    index_codec: str = "auto",
    profile: str = "balanced",
    runs: int = 3,
) -> dict[str, object]:
    """Benchmark S3SOLID v1 and v2 with repeated pack and full verification."""

    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("runs must be a positive integer")
    if max_group_bytes > MAX_BLOCK_BYTES:
        raise ValueError(f"max_group_bytes cannot exceed {MAX_BLOCK_BYTES}")
    if profile not in PROFILES:
        raise ValueError("profile must be fast, balanced, or extreme")
    input_path = Path(source)
    file_count, total_bytes, input_sha256 = _input_manifest(input_path)
    codec, compress, effective_codec = _make_codec(codec_name, profile)
    results: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="s3solid-benchmark-") as temporary:
        temp_root = Path(temporary)
        for version in (VERSION, VERSION_V2):
            pack_times: list[float] = []
            verify_times: list[float] = []
            sizes: list[int] = []
            metadata_sizes: list[int] = []
            payload_sizes: list[int] = []
            for run_number in range(runs):
                archive = temp_root / f"v{version}-run{run_number}.s3solid"
                started = time.perf_counter()
                _, info = pack_solid_directory(
                    input_path,
                    archive,
                    max_group_bytes=max_group_bytes,
                    force=True,
                    codec=codec,
                    compress=compress,
                    profile=profile,
                    format_version=version,
                    index_codec=index_codec,
                )
                pack_times.append(time.perf_counter() - started)
                started = time.perf_counter()
                verified = test_solid_archive(archive, codec=codec)
                verify_times.append(time.perf_counter() - started)
                if verified.original_bytes != total_bytes or len(verified.files) != file_count:
                    raise ValueError("S3SOLID benchmark verification returned inconsistent input metadata")
                sizes.append(archive.stat().st_size)
                metadata_sizes.append(info.metadata_bytes)
                payload_sizes.append(info.payload_bytes)
            median_size = int(statistics.median(sizes))
            median_metadata = int(statistics.median(metadata_sizes))
            median_payload = int(statistics.median(payload_sizes))
            pack_median = statistics.median(pack_times)
            verify_median = statistics.median(verify_times)
            results.append({
                "format_version": version,
                "runs": runs,
                "archive_bytes_median": median_size,
                "metadata_bytes_median": median_metadata,
                "payload_bytes_median": median_payload,
                "metadata_percent": (100 * median_metadata / median_size) if median_size else 0.0,
                "pack_seconds_median": pack_median,
                "verify_seconds_median": verify_median,
                "pack_mib_per_second": (total_bytes / max(pack_median, 1e-9) / (1024 * 1024)) if total_bytes else 0.0,
                "verify_mib_per_second": (total_bytes / max(verify_median, 1e-9) / (1024 * 1024)) if total_bytes else 0.0,
                "archive_bytes_each_run": sizes,
            })

    result: dict[str, object] = {
        "schema_version": "1.0.0",
        "benchmark_scope": "S3SOLID v1 versus v2; same input and block codec; full CRC/SHA verification",
        "external_archiver_comparison": False,
        "peak_memory_measured": False,
        "input_path": str(input_path.resolve()),
        "input_files": file_count,
        "input_bytes": total_bytes,
        "input_manifest_sha256": input_sha256,
        "requested_codec": codec_name,
        "effective_codec": effective_codec,
        "profile": profile,
        "group_bytes": max_group_bytes,
        "index_codec": index_codec,
        "results": results,
    }
    result["rendered"] = _render(result)
    return result


def _render(result: dict[str, object]) -> str:
    rows = result["results"]
    assert isinstance(rows, list)
    lines = [
        "S3SOLID layout benchmark",
        f"input: {result['input_files']} files, {result['input_bytes']} bytes, manifest sha256={result['input_manifest_sha256']}",
        f"codec: {result['effective_codec']} (requested {result['requested_codec']}); runs: {rows[0]['runs'] if rows else 0}; group: {result['group_bytes']} bytes",
        "format  archive(B)  metadata(B)  metadata(%)  pack(s)  verify(s)  pack(MiB/s)  verify(MiB/s)",
    ]
    for row in rows:
        lines.append(
            f"v{row['format_version']:<5} {row['archive_bytes_median']:>11} "
            f"{row['metadata_bytes_median']:>12} {row['metadata_percent']:>11.2f} "
            f"{row['pack_seconds_median']:>8.3f} {row['verify_seconds_median']:>10.3f} "
            f"{row['pack_mib_per_second']:>12.2f} {row['verify_mib_per_second']:>14.2f}"
        )
    lines.append("scope: both archives were fully verified; external archivers and peak memory were not measured")
    return "\n".join(lines)
