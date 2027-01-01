"""Reproducible, process-level V4 benchmarks over the licensed corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
DATA = BENCH / "corpus-data"
FILES = DATA / "files"
WORKER = BENCH / "bench_worker.py"
MONITOR = BENCH / "bench_monitor.py"
BLOCK_SIZE = 64 * 1024
EXTERNAL = {
    "zstd-1.5.5-level3": ("zstd", "zstd"),
    "brotli-quality5": ("brotli", "brotli"),
    "lz4-default": ("lz4", "lz4"),
    "7zip-lzma2-level5": ("7z", "7z"),
}
SAMPLE_FILES = {
    "cpython-c-source": "projects/cpython-3.12.3/Parser/parser.c",
    "cpython-docs": "projects/cpython-3.12.3/Doc/library/stdtypes.rst",
    "uci-real-csv": "data/winequality-white.csv",
    "uci-derived-jsonl": "data/winequality-white.jsonl",
    "census-aggregated-csv": "data/census-apportionment-history.csv",
    "synthetic-log-fixture": "synthetic/benchmark-events.log",
    "zstd-binary": "executables/zstd",
    "already-compressed-image": "media/Big_Blue_Marble.jpg",
    "already-compressed-audio": "media/Synthetic_bell_sound.ogg",
    "already-compressed-video": "media/Bennu_Journey_Teaser.mp4",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def subprocess_environment() -> dict[str, str]:
    env = os.environ.copy()
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), previous]))
    return env


def run_worker(
    action: str,
    input_path: Path | None = None,
    output_path: Path | None = None,
    destination: Path | None = None,
) -> tuple[dict[str, Any], float]:
    command = [sys.executable, str(WORKER), action]
    if input_path is not None:
        command.append(str(input_path))
    if output_path is not None:
        command.append(str(output_path))
    if destination is not None:
        command.append(str(destination))
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=subprocess_environment(),
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    outer_seconds = time.perf_counter() - started
    try:
        return json.loads(completed.stdout), outer_seconds
    except json.JSONDecodeError as error:
        raise RuntimeError(f"benchmark worker returned invalid JSON: {completed.stdout!r}") from error


def run_timed_external(command: list[str], *, cwd: Path | None = None) -> dict[str, float | int]:
    wrapped = [sys.executable, str(MONITOR)]
    if cwd is not None:
        wrapped.extend(["--cwd", str(cwd)])
    wrapped.extend(["--", *command])
    started = time.perf_counter()
    process = subprocess.run(
        wrapped,
        cwd=ROOT,
        env=subprocess_environment(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    outer_seconds = time.perf_counter() - started
    try:
        result = json.loads(process.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"external benchmark monitor returned invalid JSON: {process.stdout!r}") from error
    if process.returncode != 0:
        raise RuntimeError(
            f"benchmark command failed ({process.returncode}): {command!r}: {result.get('stderr', '')}"
        )
    return {
        "wall_seconds": outer_seconds,
        "child_wall_seconds": float(result["child_wall_seconds"]),
        "cpu_user_seconds": float(result["cpu_user_seconds"]),
        "cpu_system_seconds": float(result["cpu_system_seconds"]),
        "peak_rss_bytes": int(result["peak_rss_bytes"]),
    }


def make_tar(source_directory: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output_path, "w", format=tarfile.PAX_FORMAT) as archive:
        for path in sorted(item for item in source_directory.rglob("*") if item.is_file() and not item.is_symlink()):
            relative = path.relative_to(source_directory).as_posix()
            info = archive.gettarinfo(str(path), arcname=relative)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with path.open("rb") as source:
                archive.addfile(info, source)


def probe_cache() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="s3c-v4-cache-probe-") as directory:
        cache_path = Path(directory) / "native-cache"
        env = subprocess_environment()
        env["S3_COMPACT_NATIVE_CACHE_DIR"] = str(cache_path)
        env["S3_COMPACT_NATIVE_CACHE"] = "1"
        observations = []
        for expected_hit in (False, True):
            started = time.perf_counter()
            completed = subprocess.run(
                [sys.executable, str(WORKER), "probe"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=300,
            )
            wall_seconds = time.perf_counter() - started
            result = json.loads(completed.stdout)
            cache_hit = bool(result["cache_timings"]["cache_hit"])
            if cache_hit != expected_hit:
                raise RuntimeError(f"cache probe expected hit={expected_hit}, got {cache_hit}")
            observations.append({"process_wall_seconds": wall_seconds, **result})
        return {"first_process": observations[0], "second_process": observations[1]}


def _verify_single_file(directory: Path, expected_sha256: str) -> None:
    candidates = [path for path in directory.rglob("*") if path.is_file()]
    if len(candidates) != 1 or sha256_file(candidates[0]) != expected_sha256:
        raise RuntimeError("benchmark decompressor failed byte-for-byte SHA-256 verification")


def benchmark_s3(path: Path, runs: int, *, cache_observations: list[dict[str, Any]]) -> dict[str, Any]:
    digest = sha256_file(path)
    compress_wall: list[float] = []
    decompress_wall: list[float] = []
    compress_body: list[float] = []
    decompress_body: list[float] = []
    peak_rss: list[int] = []
    compress_cpu_seconds: list[float] = []
    decompress_cpu_seconds: list[float] = []
    output_bytes = 0
    with tempfile.TemporaryDirectory(prefix="s3c-v4-native-bench-") as temporary:
        root = Path(temporary)
        for index in range(runs):
            archive = root / f"run-{index}.s3c"
            result, wall = run_worker("s3-compress", path, archive)
            compress_wall.append(wall)
            compress_body.append(float(result["operation_seconds"]))
            peak_rss.append(int(result["peak_rss_bytes"]))
            compress_cpu_seconds.append(float(result["cpu_user_seconds"]) + float(result["cpu_system_seconds"]))
            cache_observations.append(result["cache_timings"])
            output_bytes = archive.stat().st_size

            destination = root / f"decoded-{index}"
            destination.mkdir()
            result, wall = run_worker("s3-decompress", archive, root / "unused", destination)
            decompress_wall.append(wall)
            decompress_body.append(float(result["operation_seconds"]))
            peak_rss.append(int(result["peak_rss_bytes"]))
            decompress_cpu_seconds.append(float(result["cpu_user_seconds"]) + float(result["cpu_system_seconds"]))
            _verify_single_file(destination, digest)
    return {
        "compressed_bytes": output_bytes,
        "compression_ratio": output_bytes / path.stat().st_size if path.stat().st_size else 0.0,
        "compression_process_wall_median_seconds": median(compress_wall),
        "decompression_process_wall_median_seconds": median(decompress_wall),
        "compression_body_median_seconds": median(compress_body),
        "decompression_body_median_seconds": median(decompress_body),
        "peak_rss_bytes": max(peak_rss),
        "compression_cpu_seconds_median": median(compress_cpu_seconds),
        "decompression_cpu_seconds_median": median(decompress_cpu_seconds),
        "verified": True,
        "cache_observations": cache_observations,
    }


def benchmark_zip(path: Path, runs: int) -> dict[str, Any]:
    digest = sha256_file(path)
    compress_wall: list[float] = []
    decompress_wall: list[float] = []
    operation: list[float] = []
    peak_rss: list[int] = []
    cpu_user: list[float] = []
    cpu_system: list[float] = []
    output_bytes = 0
    with tempfile.TemporaryDirectory(prefix="s3c-v4-zip-bench-") as temporary:
        root = Path(temporary)
        for index in range(runs):
            archive = root / f"run-{index}.zip"
            result, wall = run_worker("zip-compress", path, archive)
            compress_wall.append(wall)
            operation.append(float(result["operation_seconds"]))
            peak_rss.append(int(result["peak_rss_bytes"]))
            cpu_user.append(float(result["cpu_user_seconds"]))
            cpu_system.append(float(result["cpu_system_seconds"]))
            output_bytes = archive.stat().st_size
            destination = root / f"decoded-{index}"
            destination.mkdir()
            result, wall = run_worker("zip-decompress", archive, root / "unused", destination)
            decompress_wall.append(wall)
            operation.append(float(result["operation_seconds"]))
            peak_rss.append(int(result["peak_rss_bytes"]))
            cpu_user.append(float(result["cpu_user_seconds"]))
            cpu_system.append(float(result["cpu_system_seconds"]))
            _verify_single_file(destination, digest)
    return {
        "compressed_bytes": output_bytes,
        "compression_ratio": output_bytes / path.stat().st_size if path.stat().st_size else 0.0,
        "compression_process_wall_median_seconds": median(compress_wall),
        "decompression_process_wall_median_seconds": median(decompress_wall),
        "compression_body_median_seconds": median(operation[0::2]),
        "decompression_body_median_seconds": median(operation[1::2]),
        "peak_rss_bytes": max(peak_rss),
        "compression_cpu_seconds_median": median(cpu_user[0::2]) + median(cpu_system[0::2]),
        "decompression_cpu_seconds_median": median(cpu_user[1::2]) + median(cpu_system[1::2]),
        "verified": True,
    }


def _external_commands(name: str, executable: str, path: Path, archive: Path, decoded: Path) -> tuple[list[str], list[str], Path | None]:
    decoded.mkdir(parents=True, exist_ok=True)
    if name.startswith("zstd"):
        return (
            [executable, "-q", "-f", "-3", str(path), "-o", str(archive)],
            [executable, "-q", "-d", "-f", str(archive), "-o", str(decoded / path.name)],
            None,
        )
    if name.startswith("brotli"):
        return (
            [executable, "-q", "5", "-f", "-o", str(archive), str(path)],
            [executable, "-d", "-f", "-o", str(decoded / path.name), str(archive)],
            None,
        )
    if name.startswith("lz4"):
        return (
            [executable, "-q", "-f", str(path), str(archive)],
            [executable, "-q", "-d", "-f", str(archive), str(decoded / path.name)],
            None,
        )
    return (
        [executable, "a", "-t7z", "-mx=5", "-bd", "-y", str(archive), path.name],
        [executable, "x", "-bd", "-y", f"-o{decoded}", str(archive)],
        path.parent,
    )


def benchmark_external(path: Path, runs: int) -> dict[str, Any]:
    output: dict[str, Any] = {}
    digest = sha256_file(path)
    with tempfile.TemporaryDirectory(prefix="s3c-v4-external-bench-") as temporary:
        root = Path(temporary)
        for name, (executable_name, command_name) in EXTERNAL.items():
            executable = shutil.which(executable_name)
            if executable is None:
                output[name] = {"available": False, "reason": f"{command_name} not installed"}
                continue
            compress_runs: list[dict[str, float | int]] = []
            decompress_runs: list[dict[str, float | int]] = []
            output_bytes = 0
            for index in range(runs):
                archive = root / f"{name}-{index}.archive"
                destination = root / f"{name}-{index}-decoded"
                compress_command, decompress_command, cwd = _external_commands(name, executable, path, archive, destination)
                compress_runs.append(run_timed_external(compress_command, cwd=cwd))
                output_bytes = archive.stat().st_size
                decompress_runs.append(run_timed_external(decompress_command, cwd=cwd))
                _verify_single_file(destination, digest)
            output[name] = {
                "available": True,
                "version": _tool_version(executable),
                "compressed_bytes": output_bytes,
                "compression_ratio": output_bytes / path.stat().st_size if path.stat().st_size else 0.0,
                "compression_process_wall_median_seconds": median([float(item["wall_seconds"]) for item in compress_runs]),
                "decompression_process_wall_median_seconds": median([float(item["wall_seconds"]) for item in decompress_runs]),
                "compression_child_wall_median_seconds": median([float(item["child_wall_seconds"]) for item in compress_runs]),
                "decompression_child_wall_median_seconds": median([float(item["child_wall_seconds"]) for item in decompress_runs]),
                "compression_cpu_user_median_seconds": median([float(item["cpu_user_seconds"]) for item in compress_runs]),
                "decompression_cpu_user_median_seconds": median([float(item["cpu_user_seconds"]) for item in decompress_runs]),
                "compression_cpu_system_median_seconds": median([float(item["cpu_system_seconds"]) for item in compress_runs]),
                "decompression_cpu_system_median_seconds": median([float(item["cpu_system_seconds"]) for item in decompress_runs]),
                "peak_rss_bytes": max(int(item["peak_rss_bytes"]) for item in compress_runs + decompress_runs),
                "verified": True,
            }
    return output


def _tool_version(executable: str) -> str:
    try:
        result = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return "version query unavailable"
    lines = (result.stdout or result.stderr).strip().splitlines()
    return lines[0][:200] if lines else f"exit={result.returncode}; no version output"


def aggregate_measurements(samples: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    names = [
        "S3C-V3-native",
        "ZIP-DEFLATE-6",
        *EXTERNAL.keys(),
    ]
    aggregate: dict[str, dict[str, Any]] = {}
    for name in names:
        paired = [
            (sample, sample["measurements"].get(name, {}))
            for sample in samples
        ]
        available = [
            (sample, item)
            for sample, item in paired
            if item.get("available", True) and item.get("verified")
        ]
        if not available:
            aggregate[name] = {"available": False, "verified_samples": 0}
            continue
        packed = sum(int(item["compressed_bytes"]) for _, item in available)
        measured_input = sum(int(sample["size_bytes"]) for sample, _ in available)
        compression_wall = sum(float(item["compression_process_wall_median_seconds"]) for _, item in available)
        decompression_wall = sum(float(item["decompression_process_wall_median_seconds"]) for _, item in available)
        measurement = {
            "available": True,
            "verified_samples": len(available),
            "input_bytes": measured_input,
            "compressed_bytes": packed,
            "weighted_compression_ratio": packed / measured_input if measured_input else 0.0,
            "compression_process_wall_seconds_sum": compression_wall,
            "decompression_process_wall_seconds_sum": decompression_wall,
            "compression_mib_per_second": measured_input / max(compression_wall, 1e-9) / (1024 * 1024),
            "decompression_mib_per_second": measured_input / max(decompression_wall, 1e-9) / (1024 * 1024),
            "peak_rss_bytes": max(int(item["peak_rss_bytes"]) for _, item in available),
        }
        if all("compression_body_median_seconds" in item for _, item in available):
            compression_body = sum(float(item["compression_body_median_seconds"]) for _, item in available)
            decompression_body = sum(float(item["decompression_body_median_seconds"]) for _, item in available)
            measurement["operation_encode_mib_per_second"] = measured_input / max(compression_body, 1e-9) / (1024 * 1024)
            measurement["operation_decode_mib_per_second"] = measured_input / max(decompression_body, 1e-9) / (1024 * 1024)
        aggregate[name] = measurement
    return aggregate


def render_markdown(report: dict[str, Any]) -> str:
    aggregate = report["aggregate_measurements"]
    lines = [
        "# S3 Compact V4 real corpus benchmark",
        "",
        f"Corpus: {report['corpus_file_count']:,} files, {report['corpus_total_file_bytes']:,} bytes; {report['benchmark_runs']} run(s) per operation.",
        f"Aggregate scope: {report['aggregate_scope']}.",
        f"Environment: {report['environment']['platform']}; Python {report['environment']['python']}; block size {report['block_size_bytes']:,} bytes.",
        "All rows were round-trip verified by SHA-256. Throughput totals use each codec's process wall time, including process start; native S3C runs use a warm persistent cache.",
        "",
        "| Codec | Sample-set weighted ratio | Input bytes | Stored bytes | Encode MiB/s | Decode MiB/s | Peak RSS | Verified samples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in aggregate.items():
        if not item.get("available"):
            lines.append(f"| {name} | unavailable | — | — | — | — | — | 0 |")
            continue
        lines.append(
            f"| {name} | {item['weighted_compression_ratio']:.3f} | {item['input_bytes']:,} | "
            f"{item['compressed_bytes']:,} | {item['compression_mib_per_second']:.2f} | "
            f"{item['decompression_mib_per_second']:.2f} | {item['peak_rss_bytes'] / (1024 * 1024):.1f} MiB | "
            f"{item['verified_samples']} |"
        )
    lines.extend([
        "",
        "## Per-sample results",
        "",
        "| Sample | Raw bytes | S3C bytes | ZIP bytes | zstd bytes | Brotli bytes | LZ4 bytes | 7-Zip bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    display_names = [
        "S3C-V3-native", "ZIP-DEFLATE-6", "zstd-1.5.5-level3", "brotli-quality5", "lz4-default", "7zip-lzma2-level5"
    ]
    for sample in report["samples"]:
        sizes = []
        for name in display_names:
            result = sample["measurements"].get(name, {})
            sizes.append("n/a" if result.get("compressed_bytes") is None else f"{result['compressed_bytes']:,}")
        lines.append(f"| {sample['name']} | {sample['size_bytes']:,} | " + " | ".join(sizes) + " |")
    direct = report["many_small_files_direct_directory"]
    lines.extend([
        "",
        "## Many-small-files directory test",
        "",
        f"S3C directory round-trip: {direct['file_count']:,} files, {direct['source_bytes']:,} input bytes, "
        f"{direct['archive_bytes']:,} archive bytes (ratio {direct['size_ratio']:.3f}), {direct['compression_process_wall_seconds']:.2f}s encode, "
        f"{direct['decompression_process_wall_seconds']:.2f}s decode; verified={str(direct['verified']).lower()}.",
        "",
        "The comparison rows above use deterministic tar streams for directory-derived corpora so each compressor receives identical input bytes. S3C also has the direct-directory measurement above.",
        "",
        "## Cache startup probe",
        "",
    ])
    probe = report.get("cache_cold_warm_probe")
    if probe:
        cold, warm = probe["first_process"], probe["second_process"]
        lines.append(
            f"Cold: {cold['process_wall_seconds']:.3f}s process wall, {cold['initialization_seconds']:.3f}s initialization, "
            f"{cold['cache_timings']['native_build_seconds']:.3f}s build. Warm: {warm['process_wall_seconds']:.3f}s process wall, "
            f"{warm['initialization_seconds']:.3f}s initialization, cache hit={str(warm['cache_timings']['cache_hit']).lower()}."
        )
    native = aggregate["S3C-V3-native"]
    if "operation_encode_mib_per_second" in native:
        lines.append(
            f"S3C active codec operation rates with process startup and initialization excluded: "
            f"{native['operation_encode_mib_per_second']:.2f} MiB/s encode and "
            f"{native['operation_decode_mib_per_second']:.2f} MiB/s decode."
        )
    lines.extend([
        "",
        "## Reproduction",
        "",
        "```sh",
        "python3 benchmarks/s3-compact-v4/fetch_corpus.py",
        "python3 benchmarks/s3-compact-v4/bench_corpus.py --runs 3",
        "```",
        "",
        "Corpus files and downloads are excluded from Git; corpus_sources.json records source licenses, attributions, and pinned hashes.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=BENCH / "results.json")
    parser.add_argument("--markdown-output", type=Path, default=BENCH / "results.md")
    parser.add_argument("--skip-cold-cache-probe", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or args.runs > 10:
        parser.error("--runs must be within [1, 10]")
    manifest_path = DATA / "manifest.json"
    if not manifest_path.is_file():
        parser.error("run fetch_corpus.py first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples: list[tuple[str, Path, str]] = []
    for label, relative in SAMPLE_FILES.items():
        path = FILES / relative
        if not path.is_file():
            raise FileNotFoundError(f"required sample missing from the corpus: {relative}")
        samples.append((label, path, relative))

    with tempfile.TemporaryDirectory(prefix="s3c-v4-derived-bench-") as temporary:
        derived = Path(temporary)
        small_tar = derived / "wine-quality-records.tar"
        cpython_tar = derived / "cpython-source-docs.tar"
        make_tar(FILES / "datasets" / "wine-quality-records", small_tar)
        make_tar(FILES / "projects" / "cpython-3.12.3", cpython_tar)
        samples.extend([
            ("many-small-files-tar", small_tar, "derived temporary tar: datasets/wine-quality-records/"),
            ("cpython-tree-tar", cpython_tar, "derived temporary tar: projects/cpython-3.12.3/"),
        ])
        cache_probe = None if args.skip_cold_cache_probe else probe_cache()
        # Prime the user's real cache so per-sample timings represent warm process starts.
        run_worker("probe")
        rows = []
        for label, path, source_path in samples:
            native_cache: list[dict[str, Any]] = []
            sample = {
                "name": label,
                "source_path": source_path,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "runs": args.runs,
                "measurements": {
                    "S3C-V3-native": benchmark_s3(path, args.runs, cache_observations=native_cache),
                    "ZIP-DEFLATE-6": benchmark_zip(path, args.runs),
                    **benchmark_external(path, args.runs),
                },
            }
            sample["measurements"]["S3C-V3-native"]["cache_observations"] = native_cache
            rows.append(sample)
            print(f"{label}: {path.stat().st_size} bytes", flush=True)

    small_directory = FILES / "datasets" / "wine-quality-records"
    direct_directory: dict[str, Any] = {"file_count": sum(1 for p in small_directory.rglob("*") if p.is_file())}
    with tempfile.TemporaryDirectory(prefix="s3c-v4-directory-bench-") as temporary:
        root = Path(temporary)
        archive = root / "wine-records.s3c"
        result, wall = run_worker("s3-compress", small_directory, archive)
        destination = root / "decoded"
        destination.mkdir()
        extract_result, extract_wall = run_worker("s3-decompress", archive, root / "unused", destination)
        original = sorted(p for p in small_directory.rglob("*") if p.is_file())
        extracted = sorted(p for p in destination.rglob("*") if p.is_file())
        if len(original) != len(extracted):
            raise RuntimeError("many-small-files archive did not preserve file count")
        for source, restored in zip(original, extracted, strict=True):
            if source.relative_to(small_directory).as_posix() != restored.relative_to(destination).as_posix():
                raise RuntimeError("many-small-files archive changed a relative path")
            if sha256_file(source) != sha256_file(restored):
                raise RuntimeError("many-small-files archive changed file bytes")
        direct_directory.update({
            "source_bytes": sum(path.stat().st_size for path in original),
            "archive_bytes": archive.stat().st_size,
            "size_ratio": archive.stat().st_size / max(1, sum(path.stat().st_size for path in original)),
            "compression_process_wall_seconds": wall,
            "compression_body_seconds": result["operation_seconds"],
            "decompression_process_wall_seconds": extract_wall,
            "decompression_body_seconds": extract_result["operation_seconds"],
            "peak_rss_bytes": max(int(result["peak_rss_bytes"]), int(extract_result["peak_rss_bytes"])),
            "verified": True,
        })

    report = {
        "schema_version": "1.0.0",
        "campaign": "S3_COMPACT_V4",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus_manifest_sha256": sha256_file(manifest_path),
        "corpus_sources_sha256": sha256_file(BENCH / "corpus_sources.json"),
        "corpus_total_file_bytes": manifest["total_file_bytes"],
        "corpus_file_count": manifest["file_count"],
        "aggregate_scope": "12 selected benchmark inputs; the CPython tree and many-small-files tar streams overlap files already represented by selected individual samples and are not a single full-corpus archive",
        "benchmark_runs": args.runs,
        "block_size_bytes": BLOCK_SIZE,
        "process_model": "fresh process for every encode/decode operation; external-tool CPU/RSS from isolated RUSAGE_CHILDREN and S3C/ZIP worker RSS from getrusage",
        "levels": {"zstd": 3, "brotli_quality": 5, "lz4": "default", "7zip_lzma2": 5, "zip_deflate": 6, "s3c": "native V3 balanced"},
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "not reported",
            "python": sys.version.split()[0],
            "logical_cpu_count": os.cpu_count(),
        },
        "cache_cold_warm_probe": cache_probe,
        "native_runtime_tools_required": "C compiler, assembler, and linker are currently detected and hashed for cache fingerprinting; a valid warm artifact avoids recompilation but these tools remain required by initialization.",
        "many_small_files_direct_directory": direct_directory,
        "archive_format_status": "S3C V1/V2/V3 only; native Huffman remains an isolated kernel, so no V4 archive version or codec ID was introduced.",
        "samples": rows,
    }
    report["aggregate_measurements"] = aggregate_measurements(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    print(f"benchmark report: {args.output}")
    print(f"benchmark table: {args.markdown_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
