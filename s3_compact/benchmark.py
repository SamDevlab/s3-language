"""Repeatable single-file benchmark against ZIP/DEFLATE and installed tools."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
import zipfile

from .archive import compress_path, extract_archive
from .codec import (
    DEFAULT_ANALYSIS_LIMIT,
    DEFAULT_LZ77_WINDOW,
    AdaptiveS3Codec,
    LZ77S3Codec,
    S3Codec,
)


@dataclass(frozen=True, slots=True)
class Measurement:
    name: str
    available: bool
    verified: bool
    compressed_bytes: int | None
    reduction_percent: float | None
    compress_seconds_median: float | None
    decompress_seconds_median: float | None
    compress_mib_per_second: float | None
    decompress_mib_per_second: float | None
    peak_memory_bytes: int | None
    detail: str


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    input_path: str
    input_bytes: int
    input_sha256: str
    repetitions: int
    block_size: int
    lz_window_size: int
    analysis_limit: int
    codec_init_seconds: float
    environment: dict[str, str]
    tool_versions: dict[str, str]
    measurements: tuple[Measurement, ...]

    def to_json(self) -> dict[str, object]:
        return {
            "schema_version": "2.0.0",
            "memory_method": "not measured; Python allocation tracing is excluded from timing and external RSS is unavailable",
            "input_path": self.input_path,
            "input_bytes": self.input_bytes,
            "input_sha256": self.input_sha256,
            "repetitions": self.repetitions,
            "block_size": self.block_size,
            "lz_window_size": self.lz_window_size,
            "analysis_limit": self.analysis_limit,
            "codec_init_seconds": self.codec_init_seconds,
            "environment": self.environment,
            "tool_versions": self.tool_versions,
            "measurements": [asdict(item) for item in self.measurements],
        }

    def render_text(self) -> str:
        lines = [
            f"S3 Compact benchmark: {self.input_path}",
            f"input: {self.input_bytes} bytes  sha256={self.input_sha256}",
            f"runs: {self.repetitions}  block: {self.block_size}  window: {self.lz_window_size}  analysis cap: {self.analysis_limit}  init: {self.codec_init_seconds:.4f}s",
            f"OS: {self.environment['os']}  CPU: {self.environment['processor']} ({self.environment['machine']})",
            f"Python: {self.environment['python']}  zlib: {self.environment['zlib']}",
            "tools: " + ", ".join(f"{name}={version}" for name, version in self.tool_versions.items()),
            "",
            "codec                 size(bytes)   reduce(%)   compress(s)   decompress(s)   enc(MiB/s)   dec(MiB/s)   memory",
        ]
        for item in self.measurements:
            if not item.available:
                lines.append(f"{item.name:<21} unavailable: {item.detail}")
                continue
            compressed = "n/a" if item.compressed_bytes is None else str(item.compressed_bytes)
            reduction = _format_number(item.reduction_percent)
            compress_time = _format_number(item.compress_seconds_median)
            decompress_time = _format_number(item.decompress_seconds_median)
            compress_rate = _format_number(item.compress_mib_per_second)
            decompress_rate = _format_number(item.decompress_mib_per_second)
            memory = "not measured" if item.peak_memory_bytes is None else str(item.peak_memory_bytes)
            lines.append(
                f"{item.name:<21} {compressed:>11}"
                f"   {reduction:>9}"
                f"   {compress_time:>10}"
                f"   {decompress_time:>12}"
                f"   {compress_rate:>10}"
                f"   {decompress_rate:>10}"
                f"   {memory:>12}"
            )
            if not item.verified:
                lines.append(f"  integrity check failed: {item.detail}")
        lines.append("Times exclude memory tracing; memory was not measured. S3C and ZIP include container framing.")
        return "\n".join(lines)


def run_benchmark(
    input_path: Path | str,
    *,
    block_size: int,
    runs: int,
    lz_window_size: int = DEFAULT_LZ77_WINDOW,
    analysis_limit: int = DEFAULT_ANALYSIS_LIMIT,
) -> BenchmarkResult:
    path = Path(input_path)
    if not path.is_file() or path.is_symlink():
        raise ValueError("benchmark input must be one regular, non-symlink file")
    if runs <= 0:
        raise ValueError("runs must be positive")
    if not 1 <= block_size <= 1_048_576:
        raise ValueError("block size is outside [1, 1048576]")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    init_start = time.perf_counter()
    codec = AdaptiveS3Codec(window_size=lz_window_size, analysis_limit=analysis_limit)
    codec_init_seconds = time.perf_counter() - init_start
    measurements = [
        _benchmark_s3c(path, digest, block_size, runs, S3Codec(), "S3C-RLE-only"),
        _benchmark_s3c(
            path,
            digest,
            block_size,
            runs,
            LZ77S3Codec(window_size=lz_window_size, analysis_limit=analysis_limit),
            "S3C-LZ77-only",
        ),
        _benchmark_s3c(path, digest, block_size, runs, codec, "S3C-V2-adaptive"),
        _benchmark_zip(path, digest, runs),
    ]
    tool_versions: dict[str, str] = {
        "ZIP/DEFLATE": f"zlib {zlib.ZLIB_VERSION}",
        "S3C": "S3 Compact V2 RLE/LZ77",
    }
    for name, candidates in (
        ("Zstandard", ("zstd",)),
        ("Brotli", ("brotli",)),
        ("LZ4", ("lz4",)),
        ("7-Zip/LZMA2", ("7z", "7zz", "7za")),
    ):
        executable = next((shutil.which(candidate) for candidate in candidates if shutil.which(candidate)), None)
        if executable is None:
            measurements.append(_unavailable(name, "executable not installed"))
            tool_versions[name] = "unavailable"
            continue
        tool_versions[name] = _tool_version(executable)
        try:
            measurements.append(_benchmark_external(name, executable, path, digest, len(payload), runs))
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            measurements.append(_unavailable(name, f"benchmark command failed: {error}"))
    return BenchmarkResult(
        str(path),
        len(payload),
        digest,
        runs,
        block_size,
        lz_window_size,
        analysis_limit,
        codec_init_seconds,
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "not reported by OS",
            "python": sys.version.split()[0],
            "zlib": zlib.ZLIB_VERSION,
            "logical_cpu_count": str(os_cpu_count()),
        },
        tool_versions,
        tuple(measurements),
    )


def _benchmark_s3c(
    path: Path,
    digest: str,
    block_size: int,
    runs: int,
    codec: S3Codec,
    name: str,
) -> Measurement:
    compression_times: list[float] = []
    decompression_times: list[float] = []
    compressed_size = 0
    with tempfile.TemporaryDirectory(prefix="s3c-bench-") as temporary:
        root = Path(temporary)
        for index in range(runs):
            archive = root / f"run-{index}.s3c"
            start = time.perf_counter()
            compress_path(path, archive, block_size=block_size, codec=codec)
            compression_times.append(time.perf_counter() - start)
            compressed_size = archive.stat().st_size

            destination = root / f"out-{index}"
            start = time.perf_counter()
            extract_archive(archive, destination, codec=codec)
            decompression_times.append(time.perf_counter() - start)
            extracted = next(destination.rglob("*"))
            if not extracted.is_file() or _sha256_file(extracted) != digest:
                return _failed(name, "round-trip SHA-256 mismatch", compressed_size)
    return _measurement(
        name, path.stat().st_size, compressed_size, compression_times,
        decompression_times, None, verified=True
    )


def _benchmark_zip(path: Path, digest: str, runs: int) -> Measurement:
    compression_times: list[float] = []
    decompression_times: list[float] = []
    compressed_size = 0
    with tempfile.TemporaryDirectory(prefix="s3c-zip-bench-") as temporary:
        root = Path(temporary)
        for index in range(runs):
            archive = root / f"run-{index}.zip"
            start = time.perf_counter()
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
                info = zipfile.ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                zipped.writestr(
                    info,
                    path.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=6,
                )
            compression_times.append(time.perf_counter() - start)
            compressed_size = archive.stat().st_size

            destination = root / f"out-{index}"
            destination.mkdir()
            start = time.perf_counter()
            with zipfile.ZipFile(archive, "r") as zipped:
                zipped.extractall(destination)
            decompression_times.append(time.perf_counter() - start)
            extracted = destination / path.name
            if _sha256_file(extracted) != digest:
                return _failed("ZIP/DEFLATE-6", "round-trip SHA-256 mismatch", compressed_size)
    return _measurement(
        "ZIP/DEFLATE-6", path.stat().st_size, compressed_size, compression_times,
        decompression_times, None, verified=True
    )


def _benchmark_external(
    name: str, executable: str, path: Path, digest: str, input_size: int, runs: int
) -> Measurement:
    compression_times: list[float] = []
    decompression_times: list[float] = []
    compressed_size = 0
    peak = 0
    with tempfile.TemporaryDirectory(prefix="s3c-ext-bench-") as temporary:
        root = Path(temporary)
        for index in range(runs):
            archive = root / f"run-{index}.bin"
            decoded = root / f"decoded-{index}"
            decoded.mkdir()
            if name == "Zstandard":
                compress_command = [executable, "-q", "-f", "-3", str(path), "-o", str(archive)]
                decompress_command = [executable, "-q", "-d", "-f", str(archive), "-o", str(decoded / path.name)]
            elif name == "Brotli":
                compress_command = [executable, "-q", "-f", "-5", "-o", str(archive), str(path)]
                decompress_command = [executable, "-d", "-f", "-o", str(decoded / path.name), str(archive)]
            elif name == "LZ4":
                compress_command = [executable, "-q", "-f", str(path), str(archive)]
                decompress_command = [executable, "-q", "-d", "-f", str(archive), str(decoded / path.name)]
            else:
                archive = root / f"run-{index}.7z"
                compress_command = [executable, "a", "-t7z", "-mx=5", "-bd", "-y", str(archive), path.name]
                decompress_command = [executable, "x", "-bd", "-y", f"-o{decoded}", str(archive)]
            start = time.perf_counter()
            subprocess.run(
                compress_command,
                cwd=path.parent if name == "7-Zip/LZMA2" else None,
                check=True,
                capture_output=True,
                timeout=30,
            )
            compression_times.append(time.perf_counter() - start)
            compressed_size = archive.stat().st_size
            start = time.perf_counter()
            subprocess.run(decompress_command, check=True, capture_output=True, timeout=30)
            decompression_times.append(time.perf_counter() - start)
            restored = decoded / path.name
            if not restored.is_file() or _sha256_file(restored) != digest:
                return _failed(name, "round-trip SHA-256 mismatch", compressed_size)
    return _measurement(
        name, input_size, compressed_size, compression_times, decompression_times, None, verified=True
    )


def _measurement(
    name: str,
    input_size: int,
    compressed_size: int,
    compression_times: list[float],
    decompression_times: list[float],
    peak: int | None,
    *,
    verified: bool,
) -> Measurement:
    compression_median = statistics.median(compression_times)
    decompression_median = statistics.median(decompression_times)
    mib = input_size / (1024 * 1024)
    reduction = None if input_size == 0 else (1 - compressed_size / input_size) * 100
    return Measurement(
        name,
        True,
        verified,
        compressed_size,
        reduction,
        compression_median,
        decompression_median,
        mib / compression_median if compression_median else 0.0,
        mib / decompression_median if decompression_median else 0.0,
        peak,
        "",
    )


def _failed(name: str, detail: str, compressed_size: int) -> Measurement:
    return Measurement(name, True, False, compressed_size, None, None, None, None, None, None, detail)


def _unavailable(name: str, detail: str) -> Measurement:
    return Measurement(name, False, False, None, None, None, None, None, None, None, detail)


def _format_number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _tool_version(executable: str) -> str:
    try:
        completed = subprocess.run(
            [executable, "--version"], capture_output=True, text=True, check=False, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return "version query unavailable"
    output = (completed.stdout or completed.stderr).strip().splitlines()
    return output[0][:240] if output else "version query unavailable"


def os_cpu_count() -> int:
    return os.cpu_count() or 0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
