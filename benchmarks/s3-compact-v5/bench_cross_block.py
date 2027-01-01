#!/usr/bin/env python3
"""Research a Zstandard dictionary proxy for bounded cross-block history.

This does not implement or emulate codec ID 3. It compares independent
Zstandard frames with raw-content dictionaries, plus a one-frame solid
Zstandard reference. Each experimental frame uses the prior uncompressed
bytes in its checkpoint group as an external dictionary.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s3_compact.native_engine import NativeS3Codec


BLOCK_SIZE = 64 * 1024
HISTORY_SIZES = (4 * 1024, 16 * 1024, 32 * 1024, 64 * 1024)
CHECKPOINT_INTERVALS = (8, 16, 32, 64)
SMALL_FILES_RELATIVE = Path("datasets/wine-quality-records")
PARSER_RELATIVE = Path("projects/cpython-3.12.3/Parser/parser.c")


@dataclass(frozen=True)
class FileRecord:
    path: str
    offset: int
    size: int
    sha256: str


@dataclass(frozen=True)
class Dataset:
    name: str
    raw: bytes
    files: tuple[FileRecord, ...]
    paths_sha256: str


class Zstd:
    """Small, checked ctypes wrapper over libzstd's raw-content dictionary API."""

    def __init__(self) -> None:
        library_name = ctypes.util.find_library("zstd")
        if not library_name:
            raise RuntimeError("libzstd was not found; run this experiment in Linux/WSL with libzstd installed")
        self.library = ctypes.CDLL(library_name)
        lib = self.library
        lib.ZSTD_versionString.argtypes = []
        lib.ZSTD_versionString.restype = ctypes.c_char_p
        lib.ZSTD_createCCtx.argtypes = []
        lib.ZSTD_createCCtx.restype = ctypes.c_void_p
        lib.ZSTD_freeCCtx.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeCCtx.restype = ctypes.c_size_t
        lib.ZSTD_createDCtx.argtypes = []
        lib.ZSTD_createDCtx.restype = ctypes.c_void_p
        lib.ZSTD_freeDCtx.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeDCtx.restype = ctypes.c_size_t
        lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
        lib.ZSTD_compressBound.restype = ctypes.c_size_t
        self.compress_bound = int(lib.ZSTD_compressBound(BLOCK_SIZE))
        lib.ZSTD_compress_usingDict.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.ZSTD_compress_usingDict.restype = ctypes.c_size_t
        lib.ZSTD_decompress_usingDict.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ]
        lib.ZSTD_decompress_usingDict.restype = ctypes.c_size_t
        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        lib.ZSTD_isError.restype = ctypes.c_uint
        lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
        lib.ZSTD_getErrorName.restype = ctypes.c_char_p
        self.compressor = lib.ZSTD_createCCtx()
        self.decompressor = lib.ZSTD_createDCtx()
        if not self.compressor or not self.decompressor:
            self.close()
            raise MemoryError("could not allocate libzstd contexts")
        self.version = lib.ZSTD_versionString().decode("ascii", errors="replace")

    def close(self) -> None:
        if getattr(self, "compressor", None):
            self.library.ZSTD_freeCCtx(self.compressor)
            self.compressor = None
        if getattr(self, "decompressor", None):
            self.library.ZSTD_freeDCtx(self.decompressor)
            self.decompressor = None

    def _check(self, result: int, operation: str) -> int:
        if self.library.ZSTD_isError(result):
            detail = self.library.ZSTD_getErrorName(result).decode("ascii", errors="replace")
            raise RuntimeError(f"libzstd {operation} failed: {detail}")
        return int(result)

    @staticmethod
    def _input_buffer(raw: bytes):
        return ctypes.create_string_buffer(raw, len(raw)) if raw else None

    def compress(self, raw: bytes, dictionary: bytes = b"") -> bytes:
        capacity = int(self.library.ZSTD_compressBound(len(raw)))
        output = ctypes.create_string_buffer(max(1, capacity))
        source = self._input_buffer(raw)
        dict_buffer = self._input_buffer(dictionary)
        written = self._check(
            self.library.ZSTD_compress_usingDict(
                self.compressor,
                output,
                capacity,
                source,
                len(raw),
                dict_buffer,
                len(dictionary),
                3,
            ),
            "compression",
        )
        return output.raw[:written]

    def decompress(self, frame: bytes, expected_size: int, dictionary: bytes = b"") -> bytes:
        output = ctypes.create_string_buffer(max(1, expected_size))
        source = self._input_buffer(frame)
        dict_buffer = self._input_buffer(dictionary)
        written = self._check(
            self.library.ZSTD_decompress_usingDict(
                self.decompressor,
                output,
                expected_size,
                source,
                len(frame),
                dict_buffer,
                len(dictionary),
            ),
            "decompression",
        )
        if written != expected_size:
            raise ValueError(f"frame decoded to {written} bytes; expected {expected_size}")
        return output.raw[:written]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_datasets(corpus_root: Path) -> tuple[Dataset, Dataset]:
    parser_path = corpus_root / PARSER_RELATIVE
    small_root = corpus_root / SMALL_FILES_RELATIVE
    if not parser_path.is_file() or not small_root.is_dir():
        raise FileNotFoundError(
            "V4 corpus is missing. Run benchmarks/s3-compact-v4/fetch_corpus.py first, "
            "or pass --corpus-root pointing to its corpus-data/files directory."
        )

    parser_bytes = parser_path.read_bytes()
    parser = Dataset(
        "cpython-parser-c",
        parser_bytes,
        (FileRecord(PARSER_RELATIVE.as_posix(), 0, len(parser_bytes), _sha256(parser_bytes)),),
        _sha256(PARSER_RELATIVE.as_posix().encode("utf-8")),
    )

    records: list[FileRecord] = []
    contents = bytearray()
    paths_digest = hashlib.sha256()
    for path in sorted(item for item in small_root.rglob("*") if item.is_file()):
        if path.is_symlink():
            raise ValueError(f"symlink in source corpus is not supported: {path}")
        raw = path.read_bytes()
        relative = path.relative_to(corpus_root).as_posix()
        offset = len(contents)
        contents.extend(raw)
        records.append(FileRecord(relative, offset, len(raw), _sha256(raw)))
        paths_digest.update(relative.encode("utf-8"))
        paths_digest.update(b"\0")
    small = Dataset("uci-many-small-files-content-stream", bytes(contents), tuple(records), paths_digest.hexdigest())
    if len(records) != 6497 or len(small.raw) != 1_621_697:
        raise ValueError(
            f"V4 small-file corpus changed: got {len(records)} files and {len(small.raw)} bytes; "
            "expected 6,497 and 1,621,697"
        )
    return parser, small


def _blocks(raw: bytes) -> list[bytes]:
    return [raw[offset:offset + BLOCK_SIZE] for offset in range(0, len(raw), BLOCK_SIZE)]


def _update_history(history: bytes, raw: bytes, limit: int) -> bytes:
    if limit == 0:
        return b""
    return (history + raw)[-limit:]


def encode_dictionary_frames(zstd: Zstd, blocks: list[bytes], history_limit: int, checkpoint: int) -> list[bytes]:
    frames: list[bytes] = []
    history = b""
    for index, raw in enumerate(blocks):
        if index % checkpoint == 0:
            history = b""
        dictionary = history[-history_limit:] if history_limit else b""
        frames.append(zstd.compress(raw, dictionary))
        history = _update_history(history, raw, history_limit)
    return frames


def decode_sequential(zstd: Zstd, frames: list[bytes], blocks: list[bytes], history_limit: int, checkpoint: int) -> tuple[float, float]:
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    history = b""
    for index, (frame, expected) in enumerate(zip(frames, blocks, strict=True)):
        if index % checkpoint == 0:
            history = b""
        dictionary = history[-history_limit:] if history_limit else b""
        decoded = zstd.decompress(frame, len(expected), dictionary)
        if decoded != expected:
            raise AssertionError(f"sequential round-trip failed for block {index}")
        history = _update_history(history, decoded, history_limit)
    return time.perf_counter() - started_wall, time.process_time() - started_cpu


def decode_range_from_checkpoint(
    zstd: Zstd,
    frames: list[bytes],
    blocks: list[bytes],
    start_target: int,
    end_target: int,
    history_limit: int,
    checkpoint: int,
) -> tuple[list[bytes], int]:
    group_start = (start_target // checkpoint) * checkpoint
    history = b""
    selected: list[bytes] = []
    visited = 0
    for index in range(group_start, end_target + 1):
        if index % checkpoint == 0:
            history = b""
        dictionary = history[-history_limit:] if history_limit else b""
        decoded = zstd.decompress(frames[index], len(blocks[index]), dictionary)
        if decoded != blocks[index]:
            raise AssertionError(f"random-access replay failed at block {index}")
        if start_target <= index <= end_target:
            selected.append(decoded)
        history = _update_history(history, decoded, history_limit)
        visited += 1
    return selected, visited


def _file_targets(dataset: Dataset, maximum: int = 16) -> list[FileRecord]:
    files = [record for record in dataset.files if record.size > 0]
    if len(files) <= maximum:
        return files
    sorted_by_path = sorted(files, key=lambda item: item.path)
    indices = {round(index * (len(sorted_by_path) - 1) / (maximum - 1)) for index in range(maximum)}
    largest = max(range(len(files)), key=lambda index: (files[index].size, files[index].path))
    return sorted({sorted_by_path[index] for index in indices} | {files[largest]}, key=lambda item: item.path)


def _random_access_measurement(
    zstd: Zstd,
    dataset: Dataset,
    frames: list[bytes],
    blocks: list[bytes],
    history_limit: int,
    checkpoint: int,
) -> dict[str, object]:
    if dataset.name == "uci-many-small-files-content-stream":
        targets = _file_targets(dataset)
        target_details: list[dict[str, object]] = []
        visited_total = 0
        wall_times: list[float] = []
        cpu_times: list[float] = []
        for record in targets:
            first = record.offset // BLOCK_SIZE
            last = (record.offset + record.size - 1) // BLOCK_SIZE
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            selected, visited = decode_range_from_checkpoint(
                zstd, frames, blocks, first, last, history_limit, checkpoint
            )
            joined = b"".join(selected)
            within_first = record.offset - first * BLOCK_SIZE
            restored = joined[within_first:within_first + record.size]
            elapsed_wall, elapsed_cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
            if len(restored) != record.size or _sha256(restored) != record.sha256:
                raise AssertionError(f"single-file random extraction failed: {record.path}")
            visited_total += visited
            wall_times.append(elapsed_wall)
            cpu_times.append(elapsed_cpu)
            target_details.append({
                "path": record.path,
                "size": record.size,
                "sha256": record.sha256,
                "first_block": first,
                "last_block": last,
                "blocks_decoded_from_checkpoint": visited,
                "raw_bytes_decoded": sum(len(blocks[index]) for index in range((first // checkpoint) * checkpoint, last + 1)),
            })
        return {
            "kind": "single-file extraction from a flat indexed content stream",
            "targets": target_details,
            "target_count": len(target_details),
            "blocks_decoded_total": visited_total,
            "mean_blocks_decoded_per_target": visited_total / len(target_details) if target_details else 0,
            "median_wall_seconds_per_target": statistics.median(wall_times) if wall_times else 0,
            "median_cpu_seconds_per_target": statistics.median(cpu_times) if cpu_times else 0,
        }

    count = len(blocks)
    targets = sorted({round(index * (count - 1) / 7) for index in range(min(8, count))})
    visited_total = 0
    wall_times, cpu_times = [], []
    details = []
    for target in targets:
        start_wall, start_cpu = time.perf_counter(), time.process_time()
        selected, visited = decode_range_from_checkpoint(
            zstd, frames, blocks, target, target, history_limit, checkpoint
        )
        elapsed_wall, elapsed_cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
        if selected != [blocks[target]]:
            raise AssertionError(f"parser random block extraction failed: {target}")
        visited_total += visited
        wall_times.append(elapsed_wall)
        cpu_times.append(elapsed_cpu)
        details.append({
            "block": target,
            "blocks_decoded_from_checkpoint": visited,
            "raw_bytes_decoded": sum(len(blocks[index]) for index in range((target // checkpoint) * checkpoint, target + 1)),
        })
    return {
        "kind": "random block range from a flat indexed file stream",
        "targets": details,
        "target_count": len(details),
        "blocks_decoded_total": visited_total,
        "mean_blocks_decoded_per_target": visited_total / len(details) if details else 0,
        "median_wall_seconds_per_target": statistics.median(wall_times) if wall_times else 0,
        "median_cpu_seconds_per_target": statistics.median(cpu_times) if cpu_times else 0,
    }


def _corruption_model(block_count: int, checkpoint: int, history_limit: int) -> dict[str, object]:
    affected = []
    for index in range(block_count):
        if history_limit == 0:
            affected.append(0)
            continue
        group_end = min(block_count, ((index // checkpoint) + 1) * checkpoint)
        affected.append(max(0, group_end - index - 1))
    return {
        "method": "dependency-span calculation; one corrupted decoded block makes later dictionaries in its group untrusted",
        "max_additional_blocks_unavailable": max(affected, default=0),
        "mean_additional_blocks_unavailable_per_corrupted_block": statistics.mean(affected) if affected else 0,
        "independent_groups": math.ceil(block_count / checkpoint) if block_count else 0,
        "maximum_blocks_replayed_for_random_access": min(block_count, checkpoint),
    }


def run_dataset(zstd: Zstd, dataset: Dataset, *, runs: int, v3: NativeS3Codec) -> dict[str, object]:
    blocks = _blocks(dataset.raw)
    all_configs: list[dict[str, object]] = []
    for history_limit in HISTORY_SIZES:
        for checkpoint in CHECKPOINT_INTERVALS:
            run_records = []
            for run_number in range(runs):
                encode_wall_start, encode_cpu_start = time.perf_counter(), time.process_time()
                frames = encode_dictionary_frames(zstd, blocks, history_limit, checkpoint)
                encode_wall = time.perf_counter() - encode_wall_start
                encode_cpu = time.process_time() - encode_cpu_start
                decode_wall, decode_cpu = decode_sequential(
                    zstd, frames, blocks, history_limit, checkpoint
                )
                random_access = _random_access_measurement(
                    zstd, dataset, frames, blocks, history_limit, checkpoint
                )
                run_records.append({
                    "run": run_number + 1,
                    "frame_payload_bytes": sum(map(len, frames)),
                    "encode_wall_seconds": encode_wall,
                    "encode_cpu_seconds": encode_cpu,
                    "decode_wall_seconds": decode_wall,
                    "decode_cpu_seconds": decode_cpu,
                    "random_access": random_access,
                    "frame_stream_sha256": _sha256(b"".join(frames)),
                })
            sizes = {record["frame_payload_bytes"] for record in run_records}
            hashes = {record["frame_stream_sha256"] for record in run_records}
            if len(sizes) != 1 or len(hashes) != 1:
                raise AssertionError("Zstandard proxy emitted non-deterministic frames")
            encode_median = statistics.median(float(item["encode_wall_seconds"]) for item in run_records)
            decode_median = statistics.median(float(item["decode_wall_seconds"]) for item in run_records)
            random_records = [item["random_access"] for item in run_records]
            random_seconds = [float(item["random_access"]["median_wall_seconds_per_target"]) for item in run_records]
            all_configs.append({
                "history_limit_bytes": history_limit,
                "checkpoint_interval_blocks": checkpoint,
                "checkpoint_interval_bytes_max": checkpoint * BLOCK_SIZE,
                "frame_count": len(frames),
                "independent_group_count": math.ceil(len(frames) / checkpoint) if frames else 0,
                "frame_payload_bytes": next(iter(sizes)),
                "payload_ratio": next(iter(sizes)) / len(dataset.raw) if dataset.raw else 1.0,
                "payload_savings_vs_independent_frames_bytes": (
                    run_records[0]["independent_frame_payload_bytes"]
                    if "independent_frame_payload_bytes" in run_records[0]
                    else None
                ),
                "encode_median_wall_seconds": encode_median,
                "encode_median_mib_per_second": len(dataset.raw) / (1024 * 1024) / encode_median if encode_median else 0.0,
                "encode_median_cpu_seconds": statistics.median(float(item["encode_cpu_seconds"]) for item in run_records),
                "sequential_decode_median_wall_seconds": decode_median,
                "sequential_decode_mib_per_second": len(dataset.raw) / (1024 * 1024) / decode_median if decode_median else 0.0,
                "sequential_decode_median_cpu_seconds": statistics.median(float(item["decode_cpu_seconds"]) for item in run_records),
                "random_access": {
                    "target_count": random_records[0]["target_count"],
                    "mean_blocks_decoded_per_target": statistics.mean(
                        float(item["mean_blocks_decoded_per_target"]) for item in random_records
                    ),
                    "median_wall_seconds_per_target": statistics.median(random_seconds),
                    "median_cpu_seconds_per_target": statistics.median(
                        float(item["median_cpu_seconds_per_target"]) for item in random_records
                    ),
                    "representative_targets": random_records[0]["targets"],
                },
                "user_buffer_memory_floor_bytes": history_limit + 2 * BLOCK_SIZE + zstd.compress_bound,
                "user_buffer_memory_floor_components": {
                    "history": history_limit,
                    "input_block": BLOCK_SIZE,
                    "decoded_block": BLOCK_SIZE,
                    "compressed_frame_capacity": zstd.compress_bound,
                },
                "corruption_dependency": _corruption_model(len(frames), checkpoint, history_limit),
                "runs": run_records,
            })

    # Independent blocks are the no-history control; solid Zstandard is a
    # single continuous frame with no checkpoints. Neither is an S3 codec.
    independent_runs = []
    solid_runs = []
    for run_number in range(runs):
        started = time.perf_counter()
        independent = [zstd.compress(block) for block in blocks]
        independent_encode = time.perf_counter() - started
        independent_decode_start = time.perf_counter()
        independent_decoded = [zstd.decompress(frame, len(block)) for frame, block in zip(independent, blocks, strict=True)]
        independent_decode = time.perf_counter() - independent_decode_start
        if independent_decoded != blocks:
            raise AssertionError("independent-frame control failed round-trip")
        independent_runs.append({
            "run": run_number + 1,
            "payload_bytes": sum(map(len, independent)),
            "encode_wall_seconds": independent_encode,
            "decode_wall_seconds": independent_decode,
            "frame_stream_sha256": _sha256(b"".join(independent)),
        })

        started = time.perf_counter()
        solid = zstd.compress(dataset.raw)
        solid_encode = time.perf_counter() - started
        solid_decode_start = time.perf_counter()
        solid_decoded = zstd.decompress(solid, len(dataset.raw))
        solid_decode = time.perf_counter() - solid_decode_start
        if solid_decoded != dataset.raw:
            raise AssertionError("single-frame solid control failed round-trip")
        solid_runs.append({
            "run": run_number + 1,
            "payload_bytes": len(solid),
            "encode_wall_seconds": solid_encode,
            "decode_wall_seconds": solid_decode,
            "frame_sha256": _sha256(solid),
        })

    for config in all_configs:
        for record in config["runs"]:
            record["independent_frame_payload_bytes"] = independent_runs[0]["payload_bytes"]
        config["payload_savings_vs_independent_frames_bytes"] = (
            independent_runs[0]["payload_bytes"] - config["frame_payload_bytes"]
        )

    # V3 comparison here is content-only: the same concatenated stream split
    # into independent blocks, without per-file headers, paths or entry hashes.
    v3_runs = []
    for run_number in range(runs):
        encode_started = time.perf_counter()
        encode_cpu_started = time.process_time()
        stored = 0
        digest = hashlib.sha256()
        encoded_blocks = []
        for raw in blocks:
            codec_id, payload = v3.encode_block(raw)
            stored += len(payload)
            digest.update(bytes((codec_id,)))
            digest.update(payload)
            encoded_blocks.append((codec_id, payload, raw))
        encode_wall = time.perf_counter() - encode_started
        encode_cpu = time.process_time() - encode_cpu_started
        decode_started = time.perf_counter()
        decode_cpu_started = time.process_time()
        for codec_id, payload, raw in encoded_blocks:
            decoded = v3.decode_block(codec_id, payload, len(raw))
            if decoded != raw:
                raise AssertionError("V3 independent-block baseline failed round-trip")
        decode_wall = time.perf_counter() - decode_started
        decode_cpu = time.process_time() - decode_cpu_started
        v3_runs.append({
            "run": run_number + 1,
            "payload_bytes": stored,
            "encode_wall_seconds": encode_wall,
            "encode_cpu_seconds": encode_cpu,
            "decode_wall_seconds": decode_wall,
            "decode_cpu_seconds": decode_cpu,
            "stream_sha256": digest.hexdigest(),
        })

    return {
        "name": dataset.name,
        "input_bytes": len(dataset.raw),
        "input_sha256": _sha256(dataset.raw),
        "file_count": len(dataset.files),
        "path_sequence_sha256": dataset.paths_sha256,
        "block_count": len(blocks),
        "content_stream_only": True,
        "v3_independent_blocks_content_only": {
            "profile": "balanced",
            "payload_bytes": v3_runs[0]["payload_bytes"],
            "ratio": v3_runs[0]["payload_bytes"] / len(dataset.raw) if dataset.raw else 1.0,
            "encode_median_wall_seconds": statistics.median(float(item["encode_wall_seconds"]) for item in v3_runs),
            "decode_median_wall_seconds": statistics.median(float(item["decode_wall_seconds"]) for item in v3_runs),
            "encode_median_mib_per_second": len(dataset.raw) / (1024 * 1024) / statistics.median(float(item["encode_wall_seconds"]) for item in v3_runs),
            "decode_median_mib_per_second": len(dataset.raw) / (1024 * 1024) / statistics.median(float(item["decode_wall_seconds"]) for item in v3_runs),
            "runs": v3_runs,
            "omitted_container_metadata": "S3C header, per-file entries, paths, per-block headers and per-file index are excluded",
        },
        "zstd_independent_frames": {
            "payload_bytes": independent_runs[0]["payload_bytes"],
            "ratio": independent_runs[0]["payload_bytes"] / len(dataset.raw) if dataset.raw else 1.0,
            "encode_median_wall_seconds": statistics.median(float(item["encode_wall_seconds"]) for item in independent_runs),
            "decode_median_wall_seconds": statistics.median(float(item["decode_wall_seconds"]) for item in independent_runs),
            "runs": independent_runs,
        },
        "zstd_single_solid_frame_no_checkpoints": {
            "payload_bytes": solid_runs[0]["payload_bytes"],
            "ratio": solid_runs[0]["payload_bytes"] / len(dataset.raw) if dataset.raw else 1.0,
            "encode_median_wall_seconds": statistics.median(float(item["encode_wall_seconds"]) for item in solid_runs),
            "decode_median_wall_seconds": statistics.median(float(item["decode_wall_seconds"]) for item in solid_runs),
            "random_access_supported": False,
            "runs": solid_runs,
        },
        "history_checkpoint_experiments": all_configs,
    }


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=_positive_int, default=3)
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=ROOT / "benchmarks" / "s3-compact-v4" / "corpus-data" / "files",
        help="directory containing the V4 corpus 'projects' and 'datasets' trees",
    )
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()

    datasets = load_datasets(args.corpus_root)
    v3 = NativeS3Codec(profile="balanced")
    zstd = Zstd()
    try:
        results = [run_dataset(zstd, dataset, runs=args.runs, v3=v3) for dataset in datasets]
        report = {
            "schema_version": "1.0.0",
            "campaign": "S3_COMPACT_V5_CROSS_BLOCK_RESEARCH",
            "implementation_scope": "Zstandard 1.5.5 raw-content dictionary proxy; no S3 codec or archive format was changed",
            "runs": args.runs,
            "zstd_version": zstd.version,
            "s3c_v3_profile": "balanced",
            "block_size_bytes": BLOCK_SIZE,
            "history_sizes_bytes": list(HISTORY_SIZES),
            "checkpoint_intervals_blocks": list(CHECKPOINT_INTERVALS),
            "experimental_frame_metadata_included": False,
            "user_buffer_memory_floor_formula": "history_limit_bytes + 2 * block_size_bytes + ZSTD_compressBound(block_size_bytes); excludes libzstd context/workspace, Python objects, index, and retained benchmark frames",
            "random_access_method": "replay Zstandard frames from the nearest checkpoint; verify requested small file SHA-256 against the source index",
            "corruption_recovery_method": "dependency span is calculated from checkpoint intervals; this is not a fault-injection test of an S3 archive",
            "datasets": results,
        }
    finally:
        zstd.close()
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        sys.stdout.write(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
