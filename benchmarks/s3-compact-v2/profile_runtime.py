"""Bounded phase profiler for the S3 Compact hosted RLE path.

Each size runs in a child process. A slow reference-interpreter case is
recorded as inconclusive when its per-size timeout expires.
"""

from __future__ import annotations

import argparse
import cProfile
import ctypes
import hashlib
import json
import pstats
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sample_bytes(size: int) -> bytes:
    seed = b"S3 Compact runtime profiling: reversible codecs, bytes, and blocks.\n"
    return (seed * ((size + len(seed) - 1) // len(seed)))[:size]


def _median_seconds(action, runs: int) -> float:
    values = []
    for _ in range(runs):
        start = time.perf_counter()
        action()
        values.append(time.perf_counter() - start)
    return statistics.median(values)


def python_rle_encode(raw: bytes) -> tuple[int, bytes]:
    pairs = bytearray()
    index = 0
    while index < len(raw):
        value = raw[index]
        count = 1
        index += 1
        while index < len(raw) and raw[index] == value and count < 255:
            count += 1
            index += 1
        pairs.extend((count, value))
    if len(pairs) + 1 < len(raw):
        return 1, bytes(pairs)
    return 0, raw


def python_rle_decode(codec: int, payload: bytes, expected: int) -> bytes:
    if codec == 0:
        if len(payload) != expected:
            raise ValueError("bad RAW length")
        return payload
    if codec != 1 or len(payload) % 2:
        raise ValueError("bad RLE packet")
    out = bytearray()
    for index in range(0, len(payload), 2):
        count = payload[index]
        if count == 0 or len(out) + count > expected:
            raise ValueError("invalid RLE run")
        out.extend(bytes((payload[index + 1],)) * count)
    if len(out) != expected:
        raise ValueError("bad RLE output length")
    return bytes(out)


def _profile_hot_functions(action) -> list[dict[str, object]]:
    profiler = cProfile.Profile()
    profiler.runcall(action)
    stats = pstats.Stats(profiler)
    rows = []
    for (filename, line, function), (primitive, calls, total, cumulative, _callers) in sorted(
        stats.stats.items(), key=lambda item: item[1][3], reverse=True
    ):
        if any(part in filename for part in ("ir_emulator.py", "dynamic.py")):
            rows.append({
                "function": f"{Path(filename).name}:{line}({function})",
                "calls": calls,
                "primitive_calls": primitive,
                "total_seconds": total,
                "cumulative_seconds": cumulative,
            })
        if len(rows) == 12:
            break
    return rows


def _process_peak_rss_bytes() -> int | None:
    """Return this worker process's peak resident/working set where available."""
    if sys.platform == "win32":
        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        get_memory = psapi.GetProcessMemoryInfo
        get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_ulong]
        get_memory.restype = ctypes.c_int
        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if get_memory(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
        return None
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except (ImportError, AttributeError, OSError):
        return None


def _worker(size: int, runs: int) -> dict[str, object]:
    import bootstrap.s3.pipeline as pipeline
    from bootstrap.s3.dynamic import DynamicBytes
    from bootstrap.s3.host_services import HostExecutionContext
    from bootstrap.s3.ir_emulator import ReferenceValue, _Cell, _execute_function
    from s3_compact.archive import compress_path, extract_archive
    from s3_compact.codec import S3Codec, _compiled_codec

    raw = sample_bytes(size)
    _compiled_codec.cache_clear()
    phase_seconds: dict[str, float] = {}
    phase_groups = {
        "syntax_and_specialization": ("parse_async_language_source", "specialize_generic_functions"),
        "semantic_analysis": ("analyze",),
        "ir_lowering_and_optimization": ("lower", "optimize_dynamic_ir", "optimize_ir"),
        "assembly_generation": ("generate_assembly",),
    }
    wrapped_names = {name for names in phase_groups.values() for name in names}
    originals = {name: getattr(pipeline, name) for name in wrapped_names}
    for name, original in originals.items():
        def timed(*args, _name=name, _original=original, **kwargs):
            started = time.perf_counter()
            try:
                return _original(*args, **kwargs)
            finally:
                phase_seconds[_name] = phase_seconds.get(_name, 0.0) + time.perf_counter() - started

        setattr(pipeline, name, timed)
    cold_start = time.perf_counter()
    try:
        _compiled_codec()
    finally:
        for name, original in originals.items():
            setattr(pipeline, name, original)
    cold_compile_seconds = time.perf_counter() - cold_start
    grouped_compile_seconds = {
        group: sum(phase_seconds.get(name, 0.0) for name in names)
        for group, names in phase_groups.items()
    }
    grouped_compile_seconds["compile_orchestration_and_validation"] = max(
        0.0, cold_compile_seconds - sum(grouped_compile_seconds.values())
    )
    cold_init_start = time.perf_counter()
    codec = S3Codec(max_block_bytes=max(size, 1))
    cold_codec_init_seconds = time.perf_counter() - cold_init_start
    warm_init = _median_seconds(lambda: S3Codec(max_block_bytes=max(size, 1)), runs)

    first_encode_start = time.perf_counter()
    s3_encoded = codec.encode_block(raw)
    first_encode_seconds = time.perf_counter() - first_encode_start
    first_decode_start = time.perf_counter()
    first_decoded = codec.decode_block(*s3_encoded, len(raw))
    first_decode_seconds = time.perf_counter() - first_decode_start
    if first_decoded != raw:
        raise AssertionError("cold S3 round-trip failed")
    if python_rle_encode(raw) != s3_encoded:
        raise AssertionError("Python diagnostic RLE differs from S3 output")
    if codec.decode_block(*s3_encoded, len(raw)) != raw:
        raise AssertionError("S3 RLE round-trip failed")

    python_packet = python_rle_encode(raw)
    python_decode_seconds = _median_seconds(
        lambda: python_rle_decode(*python_packet, len(raw)), runs
    )
    python_encode_seconds = _median_seconds(lambda: python_rle_encode(raw), runs)
    s3_encode_seconds = _median_seconds(lambda: codec.encode_block(raw), runs)
    s3_decode_seconds = _median_seconds(
        lambda: codec.decode_block(*s3_encoded, len(raw)), runs
    )

    conversion_seconds = _median_seconds(
        lambda: DynamicBytes(len(raw), _data=raw), runs
    )
    _module, functions, static_strings = _compiled_codec()
    profile_raw = raw[: min(len(raw), 76)]
    owner = DynamicBytes(len(profile_raw), _data=profile_raw)
    reference = ReferenceValue(_Cell(value=owner, initialized=True, mutable=False), 0, False)
    encode_function = functions["s3c_encode_block"]

    def execute_prepared() -> DynamicBytes:
        result = _execute_function(
            functions,
            encode_function,
            (reference,),
            (),
            static_strings,
            HostExecutionContext(),
        )
        if not isinstance(result, DynamicBytes):
            raise TypeError("S3 execution returned a non-bytes result")
        return result

    ir_execute_seconds = _median_seconds(execute_prepared, runs)
    prepared_result = execute_prepared()
    result_copy_seconds = _median_seconds(prepared_result.to_bytes, runs)
    hot_functions = _profile_hot_functions(execute_prepared)

    checksum_seconds = {
        "crc32_median": _median_seconds(lambda: zlib.crc32(raw), runs),
        "sha256_median": _median_seconds(lambda: hashlib.sha256(raw).digest(), runs),
    }
    class RawOnlyCodec:
        max_block_bytes = 1_048_576

        @staticmethod
        def encode_block(block: bytes) -> tuple[int, bytes]:
            return 0, block

        @staticmethod
        def decode_block(codec_id: int, payload: bytes, expected_length: int) -> bytes:
            if codec_id != 0 or len(payload) != expected_length:
                raise ValueError("invalid diagnostic RAW block")
            return payload

    host_archive_compress_seconds = None
    host_archive_decompress_seconds = None
    if size <= 16 * 1024:
        with tempfile.TemporaryDirectory(prefix="s3c-v2-profile-") as directory:
            root = Path(directory)
            source = root / "sample.bin"
            archive = root / "sample.s3c"
            destination = root / "extracted"
            source.write_bytes(raw)

            def archive_compress_only() -> None:
                if archive.exists():
                    archive.unlink()
                compress_path(source, archive, block_size=max(size, 1), codec=RawOnlyCodec())

            def archive_decompress_only() -> None:
                if destination.exists():
                    import shutil

                    shutil.rmtree(destination)
                extract_archive(archive, destination, codec=RawOnlyCodec())
                if (destination / "sample.bin").read_bytes() != raw:
                    raise AssertionError("host-only container round-trip failed")

            archive_compress_only()
            host_archive_compress_seconds = _median_seconds(archive_compress_only, runs)
            host_archive_decompress_seconds = _median_seconds(archive_decompress_only, runs)

    return {
        "size_bytes": size,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "runs": runs,
        "cold_s3_compile_seconds": cold_compile_seconds,
        "cold_compile_phase_seconds": grouped_compile_seconds,
        "cold_codec_init_after_compile_seconds": cold_codec_init_seconds,
        "warm_codec_init_seconds_median": warm_init,
        "cold_first_s3_encode_seconds": first_encode_seconds,
        "cold_first_s3_decode_seconds": first_decode_seconds,
        "python_to_dynamicbytes_conversion_seconds_median": conversion_seconds,
        "prepared_ir_dispatch_and_s3_loop_seconds_median": ir_execute_seconds,
        "result_bytes_copy_seconds_median": result_copy_seconds,
        "s3_encode_end_to_end_seconds_median": s3_encode_seconds,
        "s3_decode_end_to_end_seconds_median": s3_decode_seconds,
        "python_reference_rle_encode_seconds_median": python_encode_seconds,
        "python_reference_rle_decode_seconds_median": python_decode_seconds,
        "host_archive_raw_compress_seconds_median": host_archive_compress_seconds,
        "host_archive_raw_decompress_seconds_median": host_archive_decompress_seconds,
        "integrity_operation_seconds": checksum_seconds,
        "process_peak_rss_bytes": _process_peak_rss_bytes(),
        "s3_codec_id": s3_encoded[0],
        "s3_payload_bytes": len(s3_encoded[1]),
        "python_reference_codec_id": python_packet[0],
        "python_reference_payload_bytes": len(python_packet[1]),
        "cprofile_sample_input_bytes": len(profile_raw),
        "cprofile_top_runtime_functions": hot_functions,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[76, 1024, 16384, 65536])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=float, default=12)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/s3-compact-v2/runtime-profile.json"))
    parser.add_argument("--worker-size", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.runs < 1 or args.timeout_seconds <= 0 or any(size < 0 or size > 1_048_576 for size in args.sizes):
        parser.error("runs, timeout, or requested block size is outside its allowed range")

    if args.worker_size is not None:
        print(json.dumps(_worker(args.worker_size, args.runs), sort_keys=True))
        return 0

    measurements = []
    for size in args.sizes:
        try:
            child = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker-size", str(size), "--runs", str(args.runs)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=args.timeout_seconds,
                check=True,
            )
            measurements.append({"status": "complete", **json.loads(child.stdout)})
        except subprocess.TimeoutExpired:
            measurements.append({
                "status": "inconclusive_timeout",
                "size_bytes": size,
                "timeout_seconds": args.timeout_seconds,
            })
        except (subprocess.CalledProcessError, json.JSONDecodeError) as error:
            measurements.append({
                "status": "failed",
                "size_bytes": size,
                "detail": str(error),
                "stderr": getattr(error, "stderr", ""),
            })

    report = {
        "schema_version": "1.0.0",
        "method": "phase timings are untraced; process peak RSS is measured per child; each size has an independent timeout",
        "environment": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
        },
        "runs": args.runs,
        "timeout_seconds_per_size": args.timeout_seconds,
        "results": measurements,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"profile written to {args.output}")
    for item in measurements:
        if item["status"] == "complete":
            print(
                f"{item['size_bytes']:>7} B  S3 encode {item['s3_encode_end_to_end_seconds_median']:.6f}s  "
                f"Python RLE {item['python_reference_rle_encode_seconds_median']:.6f}s  "
                f"IR dispatch+loop {item['prepared_ir_dispatch_and_s3_loop_seconds_median']:.6f}s"
            )
        else:
            print(f"{item['size_bytes']:>7} B  {item['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
