"""One-operation subprocess worker for comparable process-level benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time
import zipfile

from s3_compact.archive import compress_path, extract_archive
from s3_compact.codec import MAX_BLOCK_BYTES
from s3_compact.native_engine import NativeS3Codec, NativeS3Engine


BLOCK_SIZE = 64 * 1024


def _s3_codec() -> NativeS3Codec:
    return NativeS3Codec(
        max_block_bytes=MAX_BLOCK_BYTES,
        profile="balanced",
        analysis_limit=BLOCK_SIZE,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("probe", "s3-compress", "s3-decompress", "zip-compress", "zip-decompress"))
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("destination", nargs="?", type=Path)
    args = parser.parse_args()

    process_started = time.perf_counter()
    initialization_seconds = 0.0
    timings: dict[str, float | bool] = {}
    if args.action == "probe":
        started = time.perf_counter()
        engine = NativeS3Engine(max_block_bytes=MAX_BLOCK_BYTES)
        initialization_seconds = time.perf_counter() - started
        timings = engine.initialization_timings
        operation_seconds = 0.0
    else:
        if args.input is None or args.output is None:
            parser.error("input and output paths are required")
        codec: NativeS3Codec | None = None
        if args.action.startswith("s3-"):
            started = time.perf_counter()
            codec = _s3_codec()
            initialization_seconds = time.perf_counter() - started
            timings = codec.engine.initialization_timings
        operation_started = time.perf_counter()
        if args.action == "s3-compress":
            compress_path(args.input, args.output, block_size=BLOCK_SIZE, codec=codec)
        elif args.action == "s3-decompress":
            if args.destination is None:
                parser.error("destination directory is required for decompression")
            extract_archive(args.input, args.destination, codec=codec)
        elif args.action == "zip-compress":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                info = zipfile.ZipInfo(args.input.name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, args.input.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        elif args.action == "zip-decompress":
            if args.destination is None:
                parser.error("destination directory is required for decompression")
            args.destination.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(args.input, "r") as archive:
                archive.extractall(args.destination)
        operation_seconds = time.perf_counter() - operation_started

    usage = resource.getrusage(resource.RUSAGE_SELF)
    report = {
        "action": args.action,
        "process_seconds": time.perf_counter() - process_started,
        "initialization_seconds": initialization_seconds,
        "operation_seconds": operation_seconds,
        "peak_rss_bytes": int(usage.ru_maxrss * 1024),
        "cpu_user_seconds": usage.ru_utime,
        "cpu_system_seconds": usage.ru_stime,
        "cache_timings": timings,
    }
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
