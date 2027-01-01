"""Command-line interface for the experimental .s3c archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from .archive import (
    ArchiveCancelledError,
    ArchiveProgress,
    DEFAULT_BLOCK_SIZE,
    DEFAULT_MAX_TOTAL_BYTES,
    compress_path,
    extract_archive,
    list_archive,
    test_archive,
)
from .codec import AdaptiveS3Codec, DEFAULT_ANALYSIS_LIMIT, DEFAULT_LZ77_WINDOW, MAX_BLOCK_BYTES, RAW_CODEC, RLE_CODEC
from .native_engine import LZ_EXT_CODEC, NativeEngineError, NativeS3Codec, NativeS3Engine, PROFILES, clear_native_cache
from .solid_archive import (
    EXPERIMENTAL_HYBRID_CODEC,
    MAX_TOTAL_BYTES as SOLID_MAX_TOTAL_BYTES,
    VERSION as SOLID_VERSION_V1,
    VERSION_V2 as SOLID_VERSION_V2,
    VERSION_V3 as SOLID_VERSION_V3,
    SolidBlockCodec,
    extract_solid_archive,
    list_solid_archive,
    pack_solid_directory,
    test_solid_archive,
)


class _SolidLZCodec:
    """Force the native LZ Extended encoder while retaining RAW fallback."""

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
        if codec_id in (RAW_CODEC, RLE_CODEC):
            return self.engine.decode_rle(codec_id, payload, expected_length)
        raise ValueError(f"solid LZ codec cannot decode codec id {codec_id}")


def _print_progress(event: ArchiveProgress, started: float) -> None:
    elapsed = time.perf_counter() - started
    rate = event.bytes_processed / max(elapsed, 1e-9) / (1024 * 1024)
    percent = 100.0 if event.file_size == 0 else 100 * event.bytes_processed / event.file_size
    label = f"{event.operation}: {event.file_index}/{event.file_count} {event.path} "
    message = f"{label}{event.bytes_processed}/{event.file_size} B ({percent:5.1f}%) {rate:.2f} MiB/s"
    sys.stderr.write("\r" + message)
    if event.bytes_processed >= event.file_size:
        sys.stderr.write("\n")
    sys.stderr.flush()


def _positive_int(value: str) -> int:
    try:
        parsed = int(value, 10)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value, 10)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="s3c", description="S3 Compact experimental lossless archiver")
    subparsers = parser.add_subparsers(dest="command", required=True)

    compress = subparsers.add_parser("compress", help="compress a file or directory")
    compress.add_argument("input", type=Path)
    compress.add_argument("-o", "--output", type=Path)
    compress.add_argument("--block-size", type=_positive_int, default=DEFAULT_BLOCK_SIZE)
    compress.add_argument("--lz-window", type=_positive_int, default=DEFAULT_LZ77_WINDOW)
    compress.add_argument("--analysis-limit", type=_positive_int, default=DEFAULT_ANALYSIS_LIMIT)
    compress.add_argument("--engine", choices=("interpreted", "native"), default="interpreted")
    compress.add_argument("--profile", choices=("fast", "balanced", "extreme"), default="balanced")
    compress.add_argument("--max-input-size", type=_positive_int, default=DEFAULT_MAX_TOTAL_BYTES)
    compress.add_argument("--force", action="store_true", help="replace the output archive")
    compress.add_argument("--progress", action="store_true", help="show per-file compression progress")

    decompress = subparsers.add_parser("decompress", help="verify and extract an archive")
    decompress.add_argument("archive", type=Path)
    decompress.add_argument("-o", "--output", type=Path, help="destination directory")
    decompress.add_argument("--max-output-size", type=_positive_int, default=DEFAULT_MAX_TOTAL_BYTES)
    decompress.add_argument("--force", action="store_true", help="replace files already in the destination")
    decompress.add_argument("--progress", action="store_true", help="show per-file extraction progress")

    listing = subparsers.add_parser("list", help="list archive entries and validate their structure")
    listing.add_argument("archive", type=Path)

    test = subparsers.add_parser("test", help="decode all blocks and verify checksums")
    test.add_argument("archive", type=Path)
    test.add_argument("--max-output-size", type=_positive_int, default=DEFAULT_MAX_TOTAL_BYTES)

    benchmark = subparsers.add_parser("benchmark", help="compare S3C, ZIP/DEFLATE, and available tools")
    benchmark.add_argument("input", type=Path)
    benchmark.add_argument("--block-size", type=_positive_int, default=DEFAULT_BLOCK_SIZE)
    benchmark.add_argument("--lz-window", type=_positive_int, default=DEFAULT_LZ77_WINDOW)
    benchmark.add_argument("--analysis-limit", type=_positive_int, default=DEFAULT_ANALYSIS_LIMIT)
    benchmark.add_argument("--runs", type=_positive_int, default=3)
    benchmark.add_argument("--json", dest="json_output", type=Path)

    solid = subparsers.add_parser(
        "solid", help="experimental S3SOLID directory archive commands"
    )
    solid_commands = solid.add_subparsers(dest="solid_command", required=True)

    solid_pack = solid_commands.add_parser("pack", help="pack a directory as an S3SOLID archive")
    solid_pack.add_argument("input", type=Path)
    solid_pack.add_argument("-o", "--output", type=Path)
    solid_pack.add_argument("--format-version", type=int, choices=(1, 2, 3), default=2)
    solid_pack.add_argument("--integrity-mode", choices=("file-sha256", "group-sha256"))
    solid_pack.add_argument("--group-size", type=_positive_int, default=MAX_BLOCK_BYTES)
    solid_pack.add_argument("--codec", choices=("auto", "raw", "lz", "huffman-experimental"), default="auto")
    solid_pack.add_argument("--index-codec", choices=("auto", "raw", "lz"), default="auto")
    solid_pack.add_argument("--profile", choices=("fast", "balanced", "extreme"), default="balanced")
    solid_pack.add_argument("--max-input-size", type=_positive_int, default=SOLID_MAX_TOTAL_BYTES)
    solid_pack.add_argument("--force", action="store_true", help="replace an existing archive")
    solid_pack.add_argument("--progress", action="store_true", help="show pack progress")

    solid_list = solid_commands.add_parser("list", help="list S3SOLID entries and metadata")
    solid_list.add_argument("archive", type=Path)
    solid_list.add_argument("--max-total-size", type=_positive_int, default=SOLID_MAX_TOTAL_BYTES)

    solid_test = solid_commands.add_parser("test", help="verify S3SOLID groups and configured integrity digests")
    solid_test.add_argument("archive", type=Path)
    solid_test.add_argument("--max-total-size", type=_positive_int, default=SOLID_MAX_TOTAL_BYTES)
    solid_test.add_argument(
        "--allow-experimental-huffman", action="store_true",
        help="allow the isolated experimental codec 0x80 decoder",
    )
    solid_test.add_argument("--progress", action="store_true", help="show verification progress")

    solid_extract = solid_commands.add_parser("extract", help="extract an S3SOLID archive")
    solid_extract.add_argument("archive", type=Path)
    solid_extract.add_argument("destination", type=Path)
    solid_extract.add_argument("--file", help="extract only this archive-relative path")
    solid_extract.add_argument("--max-output-size", type=_positive_int, default=SOLID_MAX_TOTAL_BYTES)
    solid_extract.add_argument("--force", action="store_true", help="replace files at the destination")
    solid_extract.add_argument(
        "--allow-experimental-huffman", action="store_true",
        help="allow the isolated experimental codec 0x80 decoder",
    )
    solid_extract.add_argument("--progress", action="store_true", help="show extraction progress")

    solid_benchmark = solid_commands.add_parser(
        "benchmark", help="compare S3SOLID v1 and v2 on one directory"
    )
    solid_benchmark.add_argument("input", type=Path)
    solid_benchmark.add_argument("--group-size", type=_positive_int, default=MAX_BLOCK_BYTES)
    solid_benchmark.add_argument("--codec", choices=("auto", "raw", "lz"), default="auto")
    solid_benchmark.add_argument("--index-codec", choices=("auto", "raw", "lz"), default="auto")
    solid_benchmark.add_argument("--profile", choices=("fast", "balanced", "extreme"), default="balanced")
    solid_benchmark.add_argument("--runs", type=_positive_int, default=3)
    solid_benchmark.add_argument("--json", dest="json_output", type=Path)

    subparsers.add_parser("cache-clear", help="remove cached native S3 libraries")

    return parser


def _solid_codec(name: str, profile: str, *, format_version: int | None = None):
    if name == "raw":
        return None, False, None
    if name == "auto":
        try:
            return NativeS3Codec(max_block_bytes=MAX_BLOCK_BYTES, profile=profile), True, None
        except NativeEngineError as error:
            return None, False, str(error)
    if name == "lz":
        return _SolidLZCodec(profile), True, None
    if name == "huffman-experimental":
        if format_version not in (SOLID_VERSION_V2, SOLID_VERSION_V3):
            raise ValueError("codec huffman-experimental requires --format-version 2 or 3")
        from .hybrid_experiment import HybridS3ExperimentalCodec

        return HybridS3ExperimentalCodec(profile=profile), True, None
    raise ValueError(f"unsupported solid codec selection: {name}")


def _solid_decoder(allow_experimental: bool, profile: str = "balanced") -> SolidBlockCodec | None:
    if not allow_experimental:
        return None
    from .hybrid_experiment import HybridS3ExperimentalCodec

    return HybridS3ExperimentalCodec(profile=profile)


def _print_solid_info(info, *, include_paths: bool = False) -> None:
    print(
        f"S3SOLID v{info.version}: {len(info.files)} file(s), {len(info.groups)} group(s), "
        f"{info.original_bytes} original bytes"
    )
    print(
        f"archive: {info.container_bytes} bytes  metadata: {info.metadata_bytes} bytes "
        f"({100 * info.metadata_bytes / max(info.container_bytes, 1):.1f}%)  "
        f"payload: {info.payload_bytes} bytes"
    )
    print(f"integrity: {info.integrity_mode}")
    codecs: dict[int, int] = {}
    for group in info.groups:
        codecs[group.codec_id] = codecs.get(group.codec_id, 0) + 1
    if codecs:
        labels = []
        for codec_id, count in sorted(codecs.items()):
            suffix = " (experimental)" if codec_id == EXPERIMENTAL_HYBRID_CODEC else ""
            labels.append(f"0x{codec_id:02x}={count}{suffix}")
        print("group codecs: " + ", ".join(labels))
    if info.version in (SOLID_VERSION_V2, SOLID_VERSION_V3):
        print("metadata components: " + ", ".join(
            f"{name}={size}" for name, size in info.index_components
        ))
    if include_paths:
        for entry in info.files:
            print(f"{entry.size:>12}  {entry.path}")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "compress":
            if args.block_size > MAX_BLOCK_BYTES:
                parser.error(f"--block-size cannot exceed {MAX_BLOCK_BYTES}")
            started = time.perf_counter()

            def progress(event: ArchiveProgress) -> None:
                if args.progress:
                    _print_progress(event, started)

            output, entries = compress_path(
                args.input,
                args.output,
                block_size=args.block_size,
                force=args.force,
                max_input_size=args.max_input_size,
                codec=(
                    NativeS3Codec(max_block_bytes=MAX_BLOCK_BYTES, profile=args.profile)
                    if args.engine == "native"
                    else AdaptiveS3Codec(
                        max_block_bytes=MAX_BLOCK_BYTES,
                        window_size=args.lz_window,
                        analysis_limit=args.analysis_limit,
                    )
                ),
                progress_callback=progress if args.progress else None,
            )
            original = sum(entry.size for entry in entries)
            stored = output.stat().st_size
            ratio = f"{100 * stored / original:.1f}%" if original else "n/a"
            elapsed = time.perf_counter() - started
            throughput = f"{original / max(elapsed, 1e-9) / (1024 * 1024):.2f} MiB/s" if original else "n/a"
            print(f"compressed: {output}")
            print(f"files: {len(entries)}  input: {original} bytes  archive: {stored} bytes  ratio: {ratio}")
            print(f"elapsed: {elapsed:.3f} s  throughput: {throughput}")
            return 0
        if args.command == "decompress":
            started = time.perf_counter()

            def progress(event: ArchiveProgress) -> None:
                if args.progress:
                    _print_progress(event, started)

            output, entries = extract_archive(
                args.archive,
                args.output,
                force=args.force,
                max_output_size=args.max_output_size,
                progress_callback=progress if args.progress else None,
            )
            total = sum(entry.size for entry in entries)
            elapsed = time.perf_counter() - started
            throughput = f"{total / max(elapsed, 1e-9) / (1024 * 1024):.2f} MiB/s" if total else "n/a"
            print(f"extracted {len(entries)} file(s), {total} bytes to {output}")
            print(f"elapsed: {elapsed:.3f} s  throughput: {throughput}")
            return 0
        if args.command == "list":
            entries = list_archive(args.archive)
            for entry in entries:
                print(f"{entry.size:>12}  {entry.block_count:>8} blocks  {entry.path}")
            print(f"{len(entries)} file(s); structure valid (payload integrity not checked)")
            return 0
        if args.command == "test":
            entries = test_archive(args.archive, max_output_size=args.max_output_size)
            print(f"archive OK: {len(entries)} file(s), all blocks and SHA-256 digests verified")
            return 0
        if args.command == "solid":
            started = time.perf_counter()
            if args.solid_command == "pack":
                if args.group_size > MAX_BLOCK_BYTES:
                    parser.error(f"--group-size cannot exceed {MAX_BLOCK_BYTES}")
                codec, compress, fallback = _solid_codec(
                    args.codec, args.profile, format_version=args.format_version
                )
                if fallback:
                    print(
                        f"s3c: native codec unavailable ({fallback}); using RAW solid groups",
                        file=sys.stderr,
                    )

                def progress(event: ArchiveProgress) -> None:
                    if args.progress:
                        _print_progress(event, started)

                output, info = pack_solid_directory(
                    args.input,
                    args.output,
                    max_group_bytes=args.group_size,
                    max_total_bytes=args.max_input_size,
                    force=args.force,
                    codec=codec,
                    compress=compress,
                    profile=args.profile,
                    format_version=args.format_version,
                    integrity_mode=args.integrity_mode,
                    index_codec=args.index_codec,
                    progress_callback=progress if args.progress else None,
                )
                elapsed = time.perf_counter() - started
                throughput = (
                    f"{info.original_bytes / max(elapsed, 1e-9) / (1024 * 1024):.2f} MiB/s"
                    if info.original_bytes else "n/a"
                )
                print(f"packed: {output}")
                _print_solid_info(info)
                print(f"elapsed: {elapsed:.3f} s  throughput: {throughput}")
                return 0
            if args.solid_command == "list":
                info = list_solid_archive(args.archive, max_total_bytes=args.max_total_size)
                _print_solid_info(info, include_paths=True)
                print("metadata valid (group payload integrity not checked)")
                return 0
            if args.solid_command == "test":
                decoder = _solid_decoder(args.allow_experimental_huffman)

                def progress(event: ArchiveProgress) -> None:
                    if args.progress:
                        _print_progress(event, started)

                info = test_solid_archive(
                    args.archive,
                    max_total_bytes=args.max_total_size,
                    codec=decoder,
                    progress_callback=progress if args.progress else None,
                )
                integrity_report = (
                    "group SHA-256 verified; file SHA-256 is not stored"
                    if info.integrity_mode == "group-sha256"
                    else "group CRC-32 and per-file SHA-256 verified"
                )
                print(
                    f"archive OK: S3SOLID v{info.version}, {len(info.files)} file(s), "
                    f"{integrity_report}"
                )
                return 0
            if args.solid_command == "extract":
                decoder = _solid_decoder(args.allow_experimental_huffman)

                def progress(event: ArchiveProgress) -> None:
                    if args.progress:
                        _print_progress(event, started)

                output, entries = extract_solid_archive(
                    args.archive,
                    args.destination,
                    path=args.file,
                    force=args.force,
                    max_output_size=args.max_output_size,
                    codec=decoder,
                    progress_callback=progress if args.progress else None,
                )
                total = sum(entry.size for entry in entries)
                elapsed = time.perf_counter() - started
                throughput = (
                    f"{total / max(elapsed, 1e-9) / (1024 * 1024):.2f} MiB/s"
                    if total else "n/a"
                )
                label = f"file '{args.file}'" if args.file else f"{len(entries)} file(s)"
                print(f"extracted {label}, {total} bytes to {output}")
                print(f"elapsed: {elapsed:.3f} s  throughput: {throughput}")
                return 0
            if args.solid_command == "benchmark":
                if args.group_size > MAX_BLOCK_BYTES:
                    parser.error(f"--group-size cannot exceed {MAX_BLOCK_BYTES}")
                from .solid_benchmark import run_solid_benchmark

                result = run_solid_benchmark(
                    args.input,
                    max_group_bytes=args.group_size,
                    codec_name=args.codec,
                    index_codec=args.index_codec,
                    profile=args.profile,
                    runs=args.runs,
                )
                if args.json_output:
                    args.json_output.parent.mkdir(parents=True, exist_ok=True)
                    args.json_output.write_text(
                        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                    )
                print(result["rendered"])
                if args.json_output:
                    print(f"JSON: {args.json_output}")
                return 0
        if args.command == "cache-clear":
            if clear_native_cache():
                print("native S3 cache cleared")
            else:
                print("native S3 cache is unavailable or disabled; nothing was removed", file=sys.stderr)
            return 0
        if args.command == "benchmark":
            from .benchmark import run_benchmark

            result = run_benchmark(
                args.input,
                block_size=args.block_size,
                runs=args.runs,
                lz_window_size=args.lz_window,
                analysis_limit=args.analysis_limit,
            )
            if args.json_output:
                args.json_output.parent.mkdir(parents=True, exist_ok=True)
                args.json_output.write_text(json.dumps(result.to_json(), indent=2) + "\n", encoding="utf-8")
            print(result.render_text())
            if args.json_output:
                print(f"JSON: {args.json_output}")
            return 0
    except ArchiveCancelledError:
        print("s3c: cancelled; incomplete archive or staging files were removed", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        print(f"s3c: error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("s3c: cancelled; incomplete archive or staging files were removed", file=sys.stderr)
        return 130
    parser.error("unsupported command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
