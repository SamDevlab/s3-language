"""Bounded native S3, container, and external compressor comparison."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import multiprocessing
import zipfile


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
V2_CORPUS = ROOT / "benchmarks" / "s3-compact-v2" / "corpus"
V3_CORPUS = Path(__file__).resolve().parent / "corpus"
SIZES = (1024, 16 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024)
BLOCK_SIZES = (4 * 1024, 16 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024)
RLE_KERNEL_COMPARE_NAMES = (
    "source-s3-1024B.bin",
    "csv-repetitive-1024B.bin",
    "high-entropy-random-1024B.bin",
)
I16_PTR = ctypes.POINTER(ctypes.c_int16)
I64_PTR = ctypes.POINTER(ctypes.c_int64)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _median(records: list[dict[str, float]]) -> dict[str, float]:
    return {
        "wall_seconds_median": statistics.median(row["wall_seconds"] for row in records),
        "cpu_seconds_median": statistics.median(row["cpu_seconds"] for row in records),
    }


class MeasurementTimeout(TimeoutError):
    pass


def _worker_measure(connection, fn) -> None:
    try:
        os.setsid()
    except OSError:
        pass
    cpu_before = time.process_time()
    child_peak_before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    started = time.perf_counter()
    try:
        fn()
        own_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        child_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        connection.send((time.perf_counter() - started, time.process_time() - cpu_before,
                         max(own_peak, child_peak, child_peak_before), None))
    except BaseException as error:
        connection.send((None, None, None, f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def _isolated_call(fn, timeout: float) -> dict[str, float]:
    context = multiprocessing.get_context("fork")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker_measure, args=(child, fn))
    process.start()
    child.close()
    if not parent.poll(timeout):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()
        process.join()
        parent.close()
        raise MeasurementTimeout(f"operation exceeded {timeout:.1f} seconds")
    try:
        wall, cpu, peak_rss, error = parent.recv()
    except EOFError as error:
        process.join()
        raise RuntimeError(f"benchmark worker exited without a result (exit code {process.exitcode})") from error
    parent.close()
    process.join()
    if error is not None:
        raise RuntimeError(error)
    return {"wall_seconds": wall, "cpu_seconds": cpu, "peak_rss_kib": peak_rss}


def _measure(fn, runs: int, *, timeout: float = 60.0) -> tuple[dict[str, float], list[dict[str, float]]]:
    _isolated_call(fn, timeout)  # one untimed warm-up; cold library/tool startup is separate
    records = []
    for _ in range(runs):
        records.append(_isolated_call(fn, timeout))
    summary = _median(records)
    summary["peak_rss_kib_max"] = max(row["peak_rss_kib"] for row in records)
    return summary, records


def _version(command: str) -> str | None:
    executable = shutil.which(command)
    if executable is None:
        return None
    try:
        arguments = [executable, "i"] if command == "7z" else [executable, "--version"]
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return "installed; version query unavailable"
    lines = [line.strip() for line in (result.stdout or result.stderr).splitlines() if line.strip()]
    if command == "7z":
        version_line = next((line for line in lines if "7-Zip" in line), None)
        if version_line:
            return version_line
    return lines[0] if lines else "installed; no version text"


def _stage_input(source: Path, directory: Path) -> Path:
    target = directory / source.name
    shutil.copyfile(source, target)
    if _sha(target) != _sha(source):
        raise RuntimeError(f"staging checksum mismatch: {source}")
    return target


def _s3_archive_case(
    source: Path, *, block_size: int, profile: str, runs: int, timeout: float
) -> dict[str, object]:
    from s3_compact.archive import compress_path, extract_archive
    from s3_compact.native_engine import NativeS3Codec

    digest = _sha(source)
    codec = NativeS3Codec(profile=profile)
    with tempfile.TemporaryDirectory(prefix="s3c-v3-measure-") as name:
        root = Path(name)
        archive_path = root / "result.s3c"
        decisions_path = root / "block-decisions.json"

        def compress() -> None:
            capture_decisions = not decisions_path.exists()
            decisions: list[dict[str, object]] = []

            def record_decision(decision) -> None:
                decisions.append({
                    "path": decision.path,
                    "block_index": decision.block_index,
                    "codec_id": decision.codec_id,
                    "raw_size": decision.raw_size,
                    "payload_size": decision.payload_size,
                    "reason": decision.reason,
                })

            compress_path(
                source,
                archive_path,
                block_size=block_size,
                force=True,
                codec=codec,
                decision_callback=record_decision if capture_decisions else None,
            )
            if capture_decisions:
                decisions_path.write_text(json.dumps(decisions, indent=2) + "\n", encoding="utf-8")

        try:
            compression, compression_runs = _measure(compress, runs, timeout=timeout)
        except (MeasurementTimeout, RuntimeError) as error:
            return {
                "container": "S3C-V3",
                "status": "timed_out" if isinstance(error, MeasurementTimeout) else "failed",
                "stage": "compression",
                "timeout_seconds": timeout,
                "block_size": block_size,
                "profile": profile,
                "error": str(error),
            }
        archive_bytes = archive_path.stat().st_size
        block_decisions = json.loads(decisions_path.read_text(encoding="utf-8")) if decisions_path.exists() else []

        def decompress() -> None:
            destination = root / "decoded"
            if destination.exists():
                shutil.rmtree(destination)
            output, _ = extract_archive(archive_path, destination)
            if _sha(output / source.name) != digest:
                raise RuntimeError(f"S3C round-trip checksum mismatch: {source}")

        try:
            decompression, decompression_runs = _measure(decompress, runs, timeout=timeout)
        except (MeasurementTimeout, RuntimeError) as error:
            return {
                "container": "S3C-V3",
                "status": "timed_out" if isinstance(error, MeasurementTimeout) else "failed",
                "stage": "decompression",
                "timeout_seconds": timeout,
                "block_size": block_size,
                "profile": profile,
                "stored_bytes_complete": archive_bytes,
                "compression": compression,
                "error": str(error),
            }
    size = source.stat().st_size
    return {
        "container": "S3C-V3",
        "status": "complete",
        "block_size": block_size,
        "profile": profile,
        "original_bytes": size,
        "stored_bytes_complete": archive_bytes,
        "ratio": archive_bytes / max(1, size),
        "compression": compression,
        "compression_runs": compression_runs,
        "decompression": decompression,
        "decompression_runs": decompression_runs,
        "encode_mib_per_second": size / 1048576 / compression["wall_seconds_median"],
        "decode_mib_per_second": size / 1048576 / decompression["wall_seconds_median"],
        "sha256_verified": True,
        "block_decisions": block_decisions,
        "warmup_runs": 1,
        "process_model": "warm library in a fork-isolated worker; timing excludes worker startup; temporary files on WSL /tmp",
    }


def _zip_case(source: Path, *, runs: int, timeout: float) -> dict[str, object]:
    digest = _sha(source)
    with tempfile.TemporaryDirectory(prefix="s3c-v3-zip-") as name:
        root = Path(name)
        archive_path = root / "result.zip"

        def compress() -> None:
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                archive.write(source, arcname=source.name)

        compression, compression_runs = _measure(compress, runs, timeout=timeout)
        archive_bytes = archive_path.stat().st_size

        def decompress() -> None:
            destination = root / "decoded"
            destination.mkdir(exist_ok=True)
            with zipfile.ZipFile(archive_path) as archive:
                archive.extractall(destination)
            if _sha(destination / source.name) != digest:
                raise RuntimeError("ZIP round-trip checksum mismatch")

        decompression, decompression_runs = _measure(decompress, runs, timeout=timeout)
    size = source.stat().st_size
    return {
        "container": "ZIP/DEFLATE-6",
        "original_bytes": size,
        "stored_bytes_complete": archive_bytes,
        "ratio": archive_bytes / max(1, size),
        "compression": compression,
        "compression_runs": compression_runs,
        "decompression": decompression,
        "decompression_runs": decompression_runs,
        "encode_mib_per_second": size / 1048576 / compression["wall_seconds_median"],
        "decode_mib_per_second": size / 1048576 / decompression["wall_seconds_median"],
        "sha256_verified": True,
        "parameters": {"method": "DEFLATE", "level": 6, "container": "ZIP"},
        "process_model": "in-process Python zipfile; temporary files on WSL /tmp",
        "timeout_seconds": timeout,
    }


def _external_case(name: str, source: Path, *, runs: int, timeout: float) -> dict[str, object]:
    executable = shutil.which(name)
    if executable is None:
        return {"container": name, "status": "unavailable"}
    digest = _sha(source)
    with tempfile.TemporaryDirectory(prefix=f"s3c-v3-{name}-") as folder:
        root = Path(folder)
        archive = root / ("result.7z" if name == "7z" else f"result.{name}")
        decoded = root / "decoded"
        decoded_file = root / f"decoded-{source.name}"

        def command_for(encode: bool) -> list[str]:
            if name == "zstd":
                return [executable, "-q", "-f", "-3", str(source), "-o", str(archive)] if encode else [
                    executable, "-q", "-d", "-f", str(archive), "-o", str(decoded_file)
                ]
            if name == "brotli":
                return [executable, "-q", "6", "-f", "-o", str(archive), str(source)] if encode else [
                    executable, "-d", "-f", "-o", str(decoded_file), str(archive)
                ]
            if name == "lz4":
                return [executable, "-q", "-f", "-1", str(source), str(archive)] if encode else [
                    executable, "-q", "-d", "-f", str(archive), str(decoded_file)
                ]
            if name == "7z":
                return [executable, "a", "-bd", "-y", "-t7z", "-m0=lzma2", "-mx=5", str(archive), str(source)] if encode else [
                    executable, "x", "-bd", "-y", f"-o{decoded}", str(archive)
                ]
            raise ValueError(name)

        def run(encode: bool) -> None:
            if not encode:
                if decoded.exists():
                    shutil.rmtree(decoded)
                if decoded_file.exists():
                    decoded_file.unlink()
                if name == "7z":
                    decoded.mkdir()
            completed = subprocess.run(
                command_for(encode), capture_output=True, text=True, timeout=timeout, check=False
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"{name} {'compress' if encode else 'decompress'} failed ({completed.returncode}): "
                    f"{completed.stderr[-500:]}"
                )
            if not encode:
                candidates = list(decoded.rglob(source.name)) if name == "7z" else [decoded_file]
                if len(candidates) != 1 or _sha(candidates[0]) != digest:
                    raise RuntimeError(f"{name} round-trip checksum mismatch")

        try:
            compression, compression_runs = _measure(lambda: run(True), runs, timeout=timeout)
            stored_bytes = archive.stat().st_size
            decompression, decompression_runs = _measure(lambda: run(False), runs, timeout=timeout)
        except (OSError, RuntimeError, MeasurementTimeout, subprocess.TimeoutExpired) as error:
            return {
                "container": name,
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "version": _version(name),
            }
    size = source.stat().st_size
    return {
        "container": name,
        "status": "complete",
        "version": _version(name),
        "original_bytes": size,
        "stored_bytes_complete": stored_bytes,
        "ratio": stored_bytes / max(1, size),
        "compression": compression,
        "compression_runs": compression_runs,
        "decompression": decompression,
        "decompression_runs": decompression_runs,
        "encode_mib_per_second": size / 1048576 / compression["wall_seconds_median"],
        "decode_mib_per_second": size / 1048576 / decompression["wall_seconds_median"],
        "sha256_verified": True,
        "parameters": {
            "zstd": "-3",
            "brotli": "-q 6",
            "lz4": "-1 framed LZ4",
            "7z": "7z -t7z -m0=lzma2 -mx=5",
        }[name],
        "process_model": "CLI subprocess per timed run; temporary files on WSL /tmp",
        "timeout_seconds": timeout,
    }


def _native_cli_case(source: Path, *, runs: int, timeout: float) -> dict[str, object]:
    digest = _sha(source)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    compression_runs: list[float] = []
    decompression_runs: list[float] = []
    archive_bytes = 0
    with tempfile.TemporaryDirectory(prefix="s3c-v3-cli-") as folder:
        root = Path(folder)
        archive = root / "cli-result.s3c"
        for _ in range(runs):
            if archive.exists():
                archive.unlink()
            started = time.perf_counter()
            completed = subprocess.run(
                [sys.executable, "-m", "s3_compact.cli", "compress", str(source), "-o", str(archive),
                 "--engine", "native", "--profile", "fast"],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=environment,
                cwd=ROOT,
                check=False,
            )
            compression_runs.append(time.perf_counter() - started)
            if completed.returncode != 0:
                return {"status": "failed", "stage": "compress", "stderr": completed.stderr[-1000:]}
            archive_bytes = archive.stat().st_size

            destination = root / "decoded"
            if destination.exists():
                shutil.rmtree(destination)
            started = time.perf_counter()
            completed = subprocess.run(
                [sys.executable, "-m", "s3_compact.cli", "decompress", str(archive), "-o", str(destination)],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=environment,
                cwd=ROOT,
                check=False,
            )
            decompression_runs.append(time.perf_counter() - started)
            if completed.returncode != 0:
                return {"status": "failed", "stage": "decompress", "stderr": completed.stderr[-1000:]}
            if _sha(destination / source.name) != digest:
                return {"status": "failed", "stage": "integrity", "error": "SHA-256 mismatch"}
    size = source.stat().st_size
    compress_median = statistics.median(compression_runs)
    decompress_median = statistics.median(decompression_runs)
    return {
        "status": "complete",
        "container": "S3C-V3 CLI cold process",
        "original_bytes": size,
        "stored_bytes_complete": archive_bytes,
        "ratio": archive_bytes / max(1, size),
        "compression_wall_seconds_runs": compression_runs,
        "compression_wall_seconds_median": compress_median,
        "decompression_wall_seconds_runs": decompression_runs,
        "decompression_wall_seconds_median": decompress_median,
        "encode_mib_per_second_including_startup": size / 1048576 / compress_median,
        "decode_mib_per_second_including_startup": size / 1048576 / decompress_median,
        "sha256_verified": True,
        "process_model": "fresh Python CLI and native-library build per compression/decompression run; WSL /tmp data",
        "timeout_seconds_per_process": timeout,
    }


def _rle_kernel_comparison(source: Path, *, runs: int) -> dict[str, object]:
    from bootstrap.s3.host_services import HostExecutionContext
    from bootstrap.s3.ir_emulator import SliceValue, _Cell, _execute_function
    from s3_compact.native_engine import NativeS3Engine, _native_library

    raw = source.read_bytes()
    engine = NativeS3Engine()
    library = _native_library()
    kernel = library._symbol("s3_native_rle_encode")
    kernel.argtypes = [I16_PTR, ctypes.c_int64, I16_PTR, ctypes.c_int64]
    kernel.restype = ctypes.c_int64
    input_native = (ctypes.c_int16 * max(1, len(raw)))(*raw)
    output_native = (ctypes.c_int16 * (len(raw) + 1))()

    def native_kernel() -> int:
        length = int(kernel(input_native, len(raw), output_native, len(output_native)))
        if not 1 <= length <= len(output_native):
            raise RuntimeError(f"native S3 RLE kernel status {length}")
        return length

    module, functions = _interpreted_ir()
    input_cells = tuple(_Cell(value, initialized=True, mutable=False) for value in raw)
    output_cells = tuple(_Cell(0, initialized=True, mutable=True) for _ in range(len(raw) + 1))
    input_slice = SliceValue(input_cells, 0, len(raw), mutable=False)
    output_slice = SliceValue(output_cells, 0, len(output_cells), mutable=True)
    arguments = (input_slice, len(raw), output_slice, len(output_cells))
    context = HostExecutionContext()
    function = functions["__s3mod_native_api__s3_native_rle_encode"]
    static_strings = {item.id: item.value for item in module.static_strings}

    def interpreted_kernel() -> int:
        length = _execute_function(
            functions, function, arguments, None, static_strings, context
        )
        if not 1 <= length <= len(output_cells):
            raise RuntimeError(f"interpreted S3 RLE kernel status {length}")
        return length

    native_length = native_kernel()
    native_output = bytes(int(output_native[index]) for index in range(native_length))
    interpreted_length = interpreted_kernel()
    interpreted_output = bytes(int(output_cells[index].value) for index in range(interpreted_length))
    if interpreted_length != native_length or interpreted_output != native_output:
        raise RuntimeError("interpreted and native S3 RLE kernel outputs differ")
    api_result = engine.encode_rle(raw)
    if native_output[0] != api_result[0] or native_output[1:] != api_result[1]:
        raise RuntimeError("native ABI bridge changed the S3 RLE result")
    ffi_stats, ffi_runs = _measure(native_kernel, runs)
    api_stats, api_runs = _measure(lambda: engine.encode_rle(raw), runs)
    interpreted_stats, interpreted_runs = _measure(interpreted_kernel, runs)
    return {
        "input_path": source.name,
        "input_bytes": len(raw),
        "codec": "s3_native_rle_encode S3 source compiled via FFI",
        "output_identical": True,
        "native_kernel_preexpanded": {**ffi_stats, "runs": ffi_runs},
        "native_byte_api_with_conversion": {**api_stats, "runs": api_runs},
        "interpreted_same_s3_kernel": {**interpreted_stats, "runs": interpreted_runs},
        "speedup_kernel_over_interpreted": interpreted_stats["wall_seconds_median"] / ffi_stats["wall_seconds_median"],
        "estimated_api_minus_kernel_seconds": api_stats["wall_seconds_median"] - ffi_stats["wall_seconds_median"],
        "notes": "Native output arrays and interpreted SliceValue cells are preallocated; timed kernel calls return only output length. API timing includes byte/tryte conversion, bounded C allocation, and bytes result construction.",
    }


def _interpreted_ir():
    from bootstrap.s3.pipeline import compile_sources

    package = ROOT / "s3_compact"
    sources = {
        name: (package / name).read_text(encoding="utf-8")
        for name in ("native_api.s3", "native_rle.s3", "native_lz_extended.s3")
    }
    compilation = compile_sources(sources, "O0", entry_module="native_api")
    functions = {function.name: function for function in compilation.ir.functions}
    return compilation.ir, functions


def _selected_sources() -> list[tuple[Path, str]]:
    result: list[tuple[Path, str]] = []
    v2_names = [
        "source-s3-1024B.bin",
        "csv-repetitive-1024B.bin",
        "high-entropy-random-1024B.bin",
        "json-structured-1024B.bin",
        "source-s3-16384B.bin",
        "high-entropy-random-16384B.bin",
        "source-s3-65536B.bin",
        "high-entropy-random-65536B.bin",
    ]
    result.extend((V2_CORPUS / name, f"V2-baseline/{name}") for name in v2_names)
    for path in sorted(V3_CORPUS.glob("*-*.bin")):
        result.append((path, f"V3/{path.name}"))
    return result


def _toolchain() -> dict[str, str | None]:
    import subprocess

    try:
        cc = subprocess.run(["cc", "--version"], capture_output=True, text=True, timeout=5)
        compiler = (cc.stdout or cc.stderr).splitlines()[0]
    except (OSError, subprocess.TimeoutExpired):
        compiler = None
    try:
        cpu = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.lower().startswith("model name")
        )
    except (OSError, StopIteration):
        cpu = None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_model": cpu,
        "cc": compiler,
        "zstd": _version("zstd"),
        "brotli": _version("brotli"),
        "lz4": _version("lz4"),
        "7z": _version("7z"),
        "zipfile_zlib": __import__("zlib").ZLIB_VERSION,
    }


def run(*, runs: int, timeout: float, skip_competitors: bool) -> dict[str, object]:
    from s3_compact.native_engine import NativeS3Codec

    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("benchmark must run under Linux x86-64")
    sources = _selected_sources()
    records: list[dict[str, object]] = []
    kernel_comparisons: list[dict[str, object]] = []
    competitor_comparisons: list[dict[str, object]] = []
    cli_comparison: dict[str, object] | None = None
    with tempfile.TemporaryDirectory(prefix="s3c-v3-corpus-stage-") as stage_name:
        stage = Path(stage_name)
        staged: dict[str, Path] = {}
        for source, label in sources:
            if not source.is_file():
                raise FileNotFoundError(f"benchmark corpus is missing: {source}")
            local = _stage_input(source, stage)
            # Source basenames are unique across the immutable V2 and V3 corpus tiers.
            staged[label] = local
            for block_size in (4 * 1024,):
                metrics = _s3_archive_case(local, block_size=block_size, profile="balanced", runs=runs, timeout=timeout)
                records.append({"case": label, "sha256": _sha(source), "metrics": metrics})
                print(f"S3 {label} at 4 KiB: {metrics.get('status')}", flush=True)
            if local.name in RLE_KERNEL_COMPARE_NAMES:
                kernel_comparisons.append(_rle_kernel_comparison(local, runs=runs))

        # Block-size matrix: representative 1 MiB files, one archived file per run.
        for label, local in staged.items():
            if local.stat().st_size != 1024 * 1024 or not label.endswith("structured-text-1048576B.bin"):
                continue
            for block_size in BLOCK_SIZES:
                metrics = _s3_archive_case(local, block_size=block_size, profile="fast", runs=runs, timeout=timeout)
                records.append({"case": label, "sha256": _sha(local), "metrics": metrics, "experiment": "block-size-matrix"})
                print(f"S3 {label} at {block_size} bytes: {metrics.get('status')}", flush=True)

        profile_case = "V3/window-distance-16384B.bin"
        profile_input = staged[profile_case]
        for profile in ("fast", "balanced", "extreme"):
            metrics = _s3_archive_case(
                profile_input, block_size=16 * 1024, profile=profile, runs=runs, timeout=timeout
            )
            records.append({
                "case": profile_case,
                "sha256": _sha(profile_input),
                "metrics": metrics,
                "experiment": "profile-matrix",
            })
            print(f"S3 {profile_case} profile {profile}: {metrics.get('status')}", flush=True)

        # Competitor comparison on a representative selection across size tiers.
        if not skip_competitors:
            chosen = [
                "V2-baseline/source-s3-1024B.bin",
                "V2-baseline/high-entropy-random-16384B.bin",
                "V2-baseline/source-s3-65536B.bin",
                "V3/structured-text-262144B.bin",
                "V3/high-entropy-random-1048576B.bin",
                "V3/far-match-1048576B.bin",
            ]
            tools = ("zstd", "brotli", "lz4", "7z")
            for label in chosen:
                source = staged[label]
                metrics = [_zip_case(source, runs=runs, timeout=timeout)]
                metrics.extend(_external_case(tool, source, runs=runs, timeout=timeout) for tool in tools)
                competitor_comparisons.append({"case": label, "sha256": _sha(source), "competitors": metrics})
                print(f"comparators {label}: complete", flush=True)
            cli_source = staged["V2-baseline/source-s3-1024B.bin"]
            cli_comparison = {
                "case": "V2-baseline/source-s3-1024B.bin",
                "sha256": _sha(cli_source),
                "metrics": _native_cli_case(cli_source, runs=runs, timeout=timeout),
            }

    return {
        "schema_version": "1.0.0",
        "campaign": "S3_COMPACT_V3",
        "environment": _toolchain(),
        "method": {
            "runs": runs,
            "untimed_warmup_runs": 1,
            "timeout_seconds_per_external_invocation": timeout,
            "input_staging": "all benchmark inputs copied to WSL /tmp; staging excluded from timed intervals",
            "s3_api": "NativeS3Codec and S3C V3 archive; in-process; warm shared library",
            "competitors": "ZIP through Python zipfile; Zstandard/Brotli/LZ4/7-Zip through CLI subprocesses",
            "full_size": "complete output archive/container stat size, including framing and metadata",
            "integrity": "SHA-256 verified after every decompression",
            "memory_peak_kib_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "v2_source_commit": "07d6f9e73493db05c4ab21e7deebd80ec758b812",
        },
        "s3_native_archive_runs": records,
        "same_kernel_native_interpreted": kernel_comparisons,
        "competitor_comparisons": competitor_comparisons,
        "native_cli_cold_start": cli_comparison,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--skip-competitors", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/s3-compact-v3/native-benchmark.json"),
    )
    args = parser.parse_args()
    if not 1 <= args.runs <= 10:
        parser.error("--runs must be in [1, 10]")
    if not 1 <= args.timeout_seconds <= 600:
        parser.error("--timeout-seconds must be in [1, 600]")
    result = run(runs=args.runs, timeout=args.timeout_seconds, skip_competitors=args.skip_competitors)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {len(result['s3_native_archive_runs'])} S3 measurements, "
        f"{len(result['same_kernel_native_interpreted'])} kernel comparisons, "
        f"and {len(result['competitor_comparisons'])} competitor cases"
    )
    print(f"result: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
