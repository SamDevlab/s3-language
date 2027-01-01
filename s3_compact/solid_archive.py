"""Experimental S3 Solid Groups container for bounded independent file groups.

This prototype is intentionally separate from :mod:`s3_compact.archive` and is
not registered in the S3C production reader or CLI. Files are concatenated into
independent groups capped at one native codec block. A compact index maps each
file to one or more byte ranges and retains a SHA-256 digest per file.
"""

from __future__ import annotations

from bisect import bisect_right
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
import hashlib
import os
from pathlib import Path, PurePosixPath
import stat
import struct
import tempfile
from time import perf_counter
import zlib
from typing import BinaryIO, Callable, Iterable, Iterator, Protocol

from .archive import (
    ArchiveCancelledError,
    ArchiveProgress,
    ArchiveEntry,
    MAX_ARCHIVE_FILES,
    MAX_ARCHIVE_PATH_BYTES,
    MAX_U64,
    _assert_contained,
    _enumerate_inputs,
    _preflight_destinations,
    _register_archive_name,
    _safe_target,
    _validate_archive_path,
    _validate_block_lengths,
    _validate_name_set,
)
from .codec import MAX_BLOCK_BYTES, RAW_CODEC, RLE_CODEC
from .native_engine import LZ_EXT_CODEC, NativeEngineError, NativeS3Codec, NativeS3Engine, PROFILES


MAGIC = b"S3SOLID\x00"
VERSION = 1
VERSION_V2 = 2
VERSION_V3 = 3
_HEADER_PREFIX = struct.Struct("<8sHHIIQQ")
HEADER = struct.Struct("<8sHHIIQQ32s")
_V2_HEADER_PREFIX = struct.Struct("<8sHHIIIIQQQQQ")
V2_HEADER = struct.Struct("<8sHHIIIIQQQQQ32s")
_V3_HEADER_PREFIX = struct.Struct("<8sHHHIIIIQQQQQ")
V3_HEADER = struct.Struct("<8sHHHIIIIQQQQQ32s")
MAX_GROUPS = 100_000
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_INDEX_BYTES = 64 * 1024 * 1024
MAX_VARINT_BYTES = 10
_ALLOWED_CODECS = (RAW_CODEC, RLE_CODEC, LZ_EXT_CODEC)
EXPERIMENTAL_HYBRID_CODEC = 0x80
_SOLID_CODEC_IDS = (*_ALLOWED_CODECS, EXPERIMENTAL_HYBRID_CODEC)
V2_FLAG_EXPERIMENTAL_CODEC = 0x0001
V3_FLAG_EXPERIMENTAL_CODEC = 0x0001
V3_INTEGRITY_FILE_SHA256 = 1
V3_INTEGRITY_GROUP_SHA256 = 2
V3_INTEGRITY_MODES = {
    "file-sha256": V3_INTEGRITY_FILE_SHA256,
    "group-sha256": V3_INTEGRITY_GROUP_SHA256,
}
V2_PAGE_ENTRIES = 64
MAX_INDEX_PAGE_RAW_BYTES = V2_PAGE_ENTRIES * (MAX_ARCHIVE_PATH_BYTES + 32)
_V2_INDEX_CODEC_IDS = (RAW_CODEC, LZ_EXT_CODEC)


class SolidBlockCodec(Protocol):
    """Minimum codec interface needed by the experimental group container."""

    max_block_bytes: int

    def encode_block(self, raw: bytes) -> tuple[int, bytes]: ...

    def decode_block(self, codec_id: int, payload: bytes, expected_length: int) -> bytes: ...


@dataclass(frozen=True, slots=True)
class SolidSegment:
    """One contiguous file range in an independently decoded solid group."""

    group_id: int
    group_offset: int
    length: int


@dataclass(frozen=True, slots=True)
class SolidFileInfo:
    path: str
    size: int
    sha256: str | None
    segments: tuple[SolidSegment, ...]

    @property
    def group_ids(self) -> tuple[int, ...]:
        return tuple(segment.group_id for segment in self.segments)


@dataclass(frozen=True, slots=True)
class SolidGroupInfo:
    group_id: int
    raw_size: int
    payload_size: int
    codec_id: int
    crc32: int
    data_offset: int
    sha256: bytes | None = None


@dataclass(frozen=True, slots=True)
class SolidArchiveInfo:
    archive_path: Path
    files: tuple[SolidFileInfo, ...]
    groups: tuple[SolidGroupInfo, ...]
    file_index_bytes: int
    group_index_bytes: int
    metadata_sha256: str
    container_bytes: int
    version: int = VERSION
    header_size: int = HEADER.size
    group_capacity: int = MAX_BLOCK_BYTES
    index_components: tuple[tuple[str, int], ...] = ()
    integrity_mode: str = "file-sha256"

    @property
    def original_bytes(self) -> int:
        return sum(entry.size for entry in self.files)

    @property
    def metadata_bytes(self) -> int:
        return self.header_size + self.file_index_bytes + self.group_index_bytes

    @property
    def payload_bytes(self) -> int:
        return sum(group.payload_size for group in self.groups)


@dataclass(slots=True)
class SolidProfileMetric:
    """Accumulated time and work for one extraction profiling stage."""

    seconds: float = 0.0
    calls: int = 0
    items: int = 0
    bytes: int = 0


@dataclass(slots=True)
class SolidExtractionProfile:
    """Opt-in timings for archive inspection, decoding, and extraction work.

    A profile can be reused across calls; durations and counts are accumulated.
    ``operation_total`` intentionally contains the full public call duration and
    therefore overlaps the individual stage timers.
    """

    stages: dict[str, SolidProfileMetric] = field(default_factory=dict)

    @contextmanager
    def measure(
        self, stage: str, *, items: int = 0, byte_count: int = 0
    ) -> Iterator[None]:
        metric = self.stages.setdefault(stage, SolidProfileMetric())
        metric.calls += 1
        metric.items += items
        metric.bytes += byte_count
        started = perf_counter()
        try:
            yield
        finally:
            metric.seconds += perf_counter() - started

    def add_time(self, stage: str, seconds: float, *, calls: int = 1) -> None:
        metric = self.stages.setdefault(stage, SolidProfileMetric())
        metric.calls += calls
        metric.seconds += seconds

    def add_work(self, stage: str, *, items: int = 0, byte_count: int = 0) -> None:
        metric = self.stages.setdefault(stage, SolidProfileMetric())
        metric.items += items
        metric.bytes += byte_count

    def to_dict(self) -> dict[str, dict[str, float | int]]:
        """Return a JSON-ready snapshot of the accumulated stage metrics."""

        return {
            name: {
                "seconds": metric.seconds,
                "calls": metric.calls,
                "items": metric.items,
                "bytes": metric.bytes,
            }
            for name, metric in sorted(self.stages.items())
        }


def _profile_measure(
    profile: SolidExtractionProfile | None,
    stage: str,
    *,
    items: int = 0,
    byte_count: int = 0,
):
    if profile is None:
        return nullcontext()
    return profile.measure(stage, items=items, byte_count=byte_count)


@contextmanager
def _profiled_temporary_directory(
    *,
    prefix: str,
    directory: Path | None = None,
    profile: SolidExtractionProfile | None = None,
) -> Iterator[str]:
    manager = tempfile.TemporaryDirectory(prefix=prefix, dir=directory)
    with _profile_measure(profile, "temporary_workspace_setup", items=1):
        name = manager.__enter__()
    try:
        yield name
    finally:
        started = perf_counter() if profile is not None else 0.0
        try:
            manager.cleanup()
        finally:
            if profile is not None:
                profile.add_time("cleanup_and_finalization", perf_counter() - started)


@dataclass(frozen=True, slots=True)
class _PendingFile:
    path: str
    size: int
    digest: bytes
    segments: tuple[SolidSegment, ...]


@dataclass(frozen=True, slots=True)
class _V2IndexPage:
    first_file: int
    file_count: int
    raw_start: int
    file_bytes: int
    data_offset: int
    raw_size: int
    payload_size: int
    codec_id: int
    first_path: str


def _positive_limit(name: str, value: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be in [1, {maximum}]")


def _encode_varint(value: int) -> bytes:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_U64:
        raise ValueError("solid index integer is outside the unsigned 64-bit range")
    encoded = bytearray()
    while value >= 0x80:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _decode_varint(data: bytes, offset: int, end: int) -> tuple[int, int]:
    value = 0
    shift = 0
    start = offset
    for _ in range(MAX_VARINT_BYTES):
        if offset >= end:
            raise ValueError("truncated varint in solid index")
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            if offset - start > 1 and byte == 0:
                raise ValueError("non-canonical varint in solid index")
            if value > MAX_U64:
                raise ValueError("solid index varint exceeds 64-bit range")
            return value, offset
        shift += 7
    raise ValueError("overlong varint in solid index")


def _encode_file_index(files: Iterable[_PendingFile]) -> bytes:
    index = bytearray()
    for entry in files:
        path_bytes = entry.path.encode("utf-8")
        index.extend(_encode_varint(len(path_bytes)))
        index.extend(path_bytes)
        index.extend(_encode_varint(entry.size))
        index.extend(_encode_varint(len(entry.segments)))
        for segment in entry.segments:
            index.extend(_encode_varint(segment.group_id))
            index.extend(_encode_varint(segment.group_offset))
            index.extend(_encode_varint(segment.length))
        index.extend(entry.digest)
    return bytes(index)


def _encode_group_index(groups: Iterable[SolidGroupInfo]) -> bytes:
    index = bytearray()
    for group in groups:
        index.extend(_encode_varint(group.raw_size))
        index.extend(_encode_varint(group.payload_size))
        index.append(group.codec_id)
        index.extend(struct.pack("<I", group.crc32))
        index.extend(_encode_varint(group.data_offset))
    return bytes(index)


def _common_prefix_length(left: bytes, right: bytes) -> int:
    limit = min(len(left), len(right))
    offset = 0
    while offset < limit and left[offset] == right[offset]:
        offset += 1
    return offset


def _encode_v2_file_page(files: tuple[_PendingFile, ...]) -> bytes:
    """Front-code one bounded sorted path page and its file sizes."""

    page = bytearray()
    previous = b""
    for entry in files:
        path = entry.path.encode("utf-8")
        prefix = _common_prefix_length(previous, path) if previous else 0
        suffix = path[prefix:]
        page.extend(_encode_varint(prefix))
        page.extend(_encode_varint(len(suffix)))
        page.extend(suffix)
        page.extend(_encode_varint(entry.size))
        previous = path
    return bytes(page)


def _encode_v2_group_index(groups: Iterable[SolidGroupInfo]) -> bytes:
    """Store only each compressed size, codec, and CRC; raw offsets are derived."""

    index = bytearray()
    for group in groups:
        index.extend(_encode_varint(group.payload_size))
        index.append(group.codec_id)
        index.extend(struct.pack("<I", group.crc32))
    return bytes(index)


def _encode_v3_group_index(groups: Iterable[SolidGroupInfo], *, integrity_mode: str) -> bytes:
    """Encode bounded group extents with an integrity field selected by V3 mode."""

    index = bytearray()
    for group in groups:
        index.extend(_encode_varint(group.payload_size))
        index.append(group.codec_id)
        if integrity_mode == "group-sha256":
            if group.sha256 is None or len(group.sha256) != 32:
                raise ValueError("S3SOLID V3 group-sha256 mode requires one SHA-256 per group")
            index.extend(group.sha256)
        elif integrity_mode == "file-sha256":
            index.extend(struct.pack("<I", group.crc32))
        else:
            raise ValueError("unsupported S3SOLID V3 integrity mode")
    return bytes(index)


def _encode_v2_page_directory(pages: Iterable[_V2IndexPage]) -> bytes:
    directory = bytearray()
    for page in pages:
        first_path = page.first_path.encode("utf-8")
        for value in (
            page.first_file,
            page.file_count,
            page.raw_start,
            page.file_bytes,
            page.data_offset,
            page.raw_size,
            page.payload_size,
        ):
            directory.extend(_encode_varint(value))
        directory.append(page.codec_id)
        directory.extend(_encode_varint(len(first_path)))
        directory.extend(first_path)
    return bytes(directory)


def _build_v2_indexes(
    files: list[_PendingFile],
    groups: list[SolidGroupInfo],
    *,
    index_codec: str,
    profile: str,
    group_codec: SolidBlockCodec | None,
    include_file_sha: bool = True,
) -> tuple[bytes, bytes, bytes, bytes, tuple[_V2IndexPage, ...]]:
    if index_codec not in {"auto", "raw", "lz"}:
        raise ValueError("index_codec must be one of 'auto', 'raw', or 'lz'")
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {', '.join(sorted(PROFILES))}")

    engine = getattr(group_codec, "engine", None)
    if engine is not None and not isinstance(engine, NativeS3Engine):
        engine = None
    if index_codec in {"auto", "lz"} and files and engine is None:
        try:
            engine = NativeS3Engine(max_block_bytes=MAX_BLOCK_BYTES)
        except NativeEngineError:
            if index_codec == "lz":
                raise
            engine = None

    window_size, chain_limit = PROFILES[profile]
    pages: list[_V2IndexPage] = []
    page_payloads = bytearray()
    raw_start = 0
    for first_file in range(0, len(files), V2_PAGE_ENTRIES):
        entries = tuple(files[first_file:first_file + V2_PAGE_ENTRIES])
        raw_page = _encode_v2_file_page(entries)
        if len(raw_page) > MAX_INDEX_PAGE_RAW_BYTES:
            raise ValueError("solid v2 index page exceeds its configured raw-size limit")
        codec_id, payload = RAW_CODEC, raw_page
        if engine is not None and index_codec != "raw" and len(raw_page) >= 4:
            candidate_id, candidate = engine.encode_lz_extended(
                raw_page, window_size=window_size, chain_limit=chain_limit
            )
            if candidate_id == LZ_EXT_CODEC and len(candidate) < len(raw_page):
                codec_id, payload = candidate_id, candidate
        page_info = _V2IndexPage(
            first_file=first_file,
            file_count=len(entries),
            raw_start=raw_start,
            file_bytes=sum(entry.size for entry in entries),
            data_offset=len(page_payloads),
            raw_size=len(raw_page),
            payload_size=len(payload),
            codec_id=codec_id,
            first_path=entries[0].path,
        )
        pages.append(page_info)
        page_payloads.extend(payload)
        raw_start += sum(entry.size for entry in entries)

    page_directory = _encode_v2_page_directory(pages)
    sha_table = b"".join(entry.digest for entry in files) if include_file_sha else b""
    group_index = _encode_v2_group_index(groups)
    return page_directory, sha_table, group_index, bytes(page_payloads), tuple(pages)


def pack_solid_directory(
    source: Path | str,
    destination: Path | str | None = None,
    *,
    max_group_bytes: int = MAX_BLOCK_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
    force: bool = False,
    codec: SolidBlockCodec | None = None,
    compress: bool = True,
    profile: str = "balanced",
    format_version: int = VERSION_V2,
    integrity_mode: str | None = None,
    index_codec: str = "auto",
    progress_callback: Callable[[ArchiveProgress], None] | None = None,
) -> tuple[Path, SolidArchiveInfo]:
    """Pack a directory into bounded independent groups and a varint index.

    File bytes are concatenated in canonical path order. A file may span
    multiple groups; each file record retains an ordered list of segments and
    one SHA-256 digest. The codec is the existing native V3 codec and is not
    changed by this prototype.
    """

    _positive_limit("max_group_bytes", max_group_bytes, MAX_BLOCK_BYTES)
    if isinstance(format_version, bool) or format_version not in (VERSION, VERSION_V2, VERSION_V3):
        raise ValueError(f"format_version must be {VERSION}, {VERSION_V2}, or {VERSION_V3}")
    if format_version == VERSION_V3:
        if integrity_mode not in V3_INTEGRITY_MODES:
            raise ValueError("format_version=3 requires integrity_mode='file-sha256' or 'group-sha256'")
    elif integrity_mode is not None:
        raise ValueError("integrity_mode is only available with format_version=3")
    if isinstance(max_total_bytes, bool) or not isinstance(max_total_bytes, int) or not 0 <= max_total_bytes <= MAX_TOTAL_BYTES:
        raise ValueError(f"max_total_bytes must be in [0, {MAX_TOTAL_BYTES}]")
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"input directory does not exist: {source_path}")
    if source_path.is_symlink() or not source_path.is_dir():
        raise ValueError("S3 Solid input must be a regular directory")

    files = sorted(_enumerate_inputs(source_path), key=lambda item: item[0])
    if len(files) > MAX_ARCHIVE_FILES:
        raise ValueError(f"input contains more than {MAX_ARCHIVE_FILES} files")
    _validate_name_set(name for name, _ in files)
    declared_total = sum(path.stat().st_size for _, path in files)
    if declared_total > max_total_bytes:
        raise ValueError(f"input size {declared_total} exceeds configured limit {max_total_bytes}")

    output = Path(destination) if destination is not None else source_path.with_name(source_path.name + ".s3solid")
    if output.is_dir():
        raise IsADirectoryError(f"solid archive output is a directory: {output}")
    if (output.exists() or output.is_symlink()) and not force:
        raise FileExistsError(f"output already exists: {output}")
    resolved_source = source_path.resolve()
    resolved_output = output.resolve(strict=False)
    if resolved_output == resolved_source or resolved_source in resolved_output.parents:
        raise ValueError("solid archive output cannot be inside the input directory")
    if any(path.resolve() == resolved_output for _, path in files):
        raise ValueError("solid archive output cannot replace an input file")
    output.parent.mkdir(parents=True, exist_ok=True)

    if not isinstance(compress, bool):
        raise TypeError("compress must be a boolean")
    if not compress and codec is not None:
        raise ValueError("codec cannot be supplied when compress=False")
    active_codec: SolidBlockCodec | None
    if compress:
        active_codec = codec or NativeS3Codec(max_block_bytes=MAX_BLOCK_BYTES, profile=profile)
    else:
        active_codec = None
    if active_codec is not None and getattr(active_codec, "max_block_bytes", MAX_BLOCK_BYTES) < max_group_bytes:
        raise ValueError("codec block limit is smaller than max_group_bytes")

    pending_files: list[_PendingFile] = []
    groups: list[SolidGroupInfo] = []
    group_buffer = bytearray()
    total_read = 0

    def flush_group(payload_spool: BinaryIO) -> None:
        if not group_buffer:
            return
        if len(groups) >= MAX_GROUPS:
            raise ValueError(f"solid archive exceeds {MAX_GROUPS} groups")
        raw = bytes(group_buffer)
        if active_codec is None:
            codec_id, payload = RAW_CODEC, raw
        else:
            codec_id, payload = active_codec.encode_block(raw)
        if isinstance(codec_id, bool) or not isinstance(codec_id, int) or not 0 <= codec_id <= 255:
            raise ValueError("block codec returned an invalid solid codec id")
        if not isinstance(payload, bytes):
            raise ValueError("block codec returned a non-byte solid payload")
        if codec_id not in _SOLID_CODEC_IDS:
            raise ValueError(f"block codec returned unsupported solid codec id {codec_id}")
        _validate_solid_block_lengths(codec_id, len(raw), len(payload))
        data_offset = payload_spool.tell()
        payload_spool.write(payload)
        groups.append(SolidGroupInfo(
            len(groups), len(raw), len(payload), codec_id,
            zlib.crc32(raw) & 0xFFFFFFFF, data_offset,
            hashlib.sha256(raw).digest() if format_version == VERSION_V3 and integrity_mode == "group-sha256" else None,
        ))
        group_buffer.clear()

    temporary_path: Path | None = None
    try:
        with tempfile.TemporaryFile(mode="w+b") as payload_spool:
            for file_number, (archive_name, path) in enumerate(files, 1):
                before = path.stat(follow_symlinks=False)
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError(f"input contains a non-regular file: {path}")
                keep_file_digest = not (
                    format_version == VERSION_V3 and integrity_mode == "group-sha256"
                )
                digest = hashlib.sha256() if keep_file_digest else None
                segments: list[SolidSegment] = []
                file_size = 0
                open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
                descriptor = os.open(path, open_flags)
                with os.fdopen(descriptor, "rb") as input_stream:
                    opened = os.fstat(input_stream.fileno())
                    if (
                        not stat.S_ISREG(opened.st_mode)
                        or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
                    ):
                        raise ValueError(f"input changed before it could be read: {path}")
                    while True:
                        if len(group_buffer) == max_group_bytes:
                            flush_group(payload_spool)
                        capacity = max_group_bytes - len(group_buffer)
                        chunk = input_stream.read(capacity)
                        if not chunk:
                            break
                        total_read += len(chunk)
                        file_size += len(chunk)
                        if total_read > max_total_bytes or file_size > MAX_U64:
                            raise ValueError("input grew beyond the configured size limit")
                        if digest is not None:
                            digest.update(chunk)
                        segment = SolidSegment(len(groups), len(group_buffer), len(chunk))
                        if (
                            segments
                            and segments[-1].group_id == segment.group_id
                            and segments[-1].group_offset + segments[-1].length == segment.group_offset
                        ):
                            previous = segments[-1]
                            segments[-1] = SolidSegment(
                                previous.group_id,
                                previous.group_offset,
                                previous.length + segment.length,
                            )
                        else:
                            segments.append(segment)
                        group_buffer.extend(chunk)
                        if progress_callback is not None:
                            progress_callback(ArchiveProgress(
                                "solid-pack", archive_name, file_number, len(files), file_size, before.st_size
                            ))
                    if input_stream.read(1):
                        raise ValueError(f"input grew while being read: {path}")
                after = path.stat(follow_symlinks=False)
                if not (
                    file_size == before.st_size == after.st_size
                    and before.st_mtime_ns == after.st_mtime_ns
                    and (before.st_dev, before.st_ino) == (after.st_dev, after.st_ino)
                ):
                    raise ValueError(f"input changed while being read: {path}")
                pending_files.append(_PendingFile(
                    archive_name, file_size, digest.digest() if digest is not None else b"", tuple(segments)
                ))
            flush_group(payload_spool)
            if progress_callback is not None:
                progress_callback(ArchiveProgress(
                    "solid-pack", "", len(files), len(files), total_read, declared_total
                ))

            if format_version == VERSION:
                file_index = _encode_file_index(pending_files)
                group_index = _encode_group_index(groups)
                index_page_data = b""
                page_directory = b""
                sha_table = b""
                if (
                    len(file_index) > MAX_INDEX_BYTES
                    or len(group_index) > MAX_INDEX_BYTES
                    or len(file_index) + len(group_index) > MAX_INDEX_BYTES
                ):
                    raise ValueError("solid index exceeds the configured limit")
                header_prefix = _HEADER_PREFIX.pack(
                    MAGIC, VERSION, 0, len(pending_files), len(groups), len(file_index), len(group_index)
                )
                metadata_digest = hashlib.sha256(header_prefix + file_index + group_index).digest()
                header = HEADER.pack(
                    MAGIC, VERSION, 0, len(pending_files), len(groups),
                    len(file_index), len(group_index), metadata_digest,
                )
                file_index_bytes = len(file_index)
                header_size = HEADER.size
                index_components = (
                    ("header", HEADER.size),
                    ("file_records", len(file_index)),
                    ("group_index", len(group_index)),
                )
            elif format_version == VERSION_V2:
                page_directory, sha_table, group_index, index_page_data, pages = _build_v2_indexes(
                    pending_files,
                    groups,
                    index_codec=index_codec,
                    profile=profile,
                    group_codec=active_codec,
                )
                index_size = len(page_directory) + len(sha_table) + len(group_index) + len(index_page_data)
                if index_size > MAX_INDEX_BYTES:
                    raise ValueError("solid v2 index exceeds the configured limit")
                flags = V2_FLAG_EXPERIMENTAL_CODEC if any(
                    group.codec_id == EXPERIMENTAL_HYBRID_CODEC for group in groups
                ) else 0
                header_prefix = _V2_HEADER_PREFIX.pack(
                    MAGIC, VERSION_V2, flags, len(pending_files), len(groups), max_group_bytes,
                    len(pages), total_read, len(page_directory), len(index_page_data),
                    len(sha_table), len(group_index),
                )
                metadata_digest = hashlib.sha256(
                    header_prefix + page_directory + sha_table + group_index + index_page_data
                ).digest()
                header = V2_HEADER.pack(
                    MAGIC, VERSION_V2, flags, len(pending_files), len(groups), max_group_bytes,
                    len(pages), total_read, len(page_directory), len(index_page_data),
                    len(sha_table), len(group_index), metadata_digest,
                )
                file_index = page_directory + sha_table + index_page_data
                file_index_bytes = len(file_index)
                header_size = V2_HEADER.size
                index_components = (
                    ("header", V2_HEADER.size),
                    ("front_coded_page_directory", len(page_directory)),
                    ("sha256_table", len(sha_table)),
                    ("compressed_file_pages", len(index_page_data)),
                    ("group_index", len(group_index)),
                )
            else:
                page_directory, sha_table, _unused_group_index, index_page_data, pages = _build_v2_indexes(
                    pending_files,
                    groups,
                    index_codec=index_codec,
                    profile=profile,
                    group_codec=active_codec,
                    include_file_sha=integrity_mode == "file-sha256",
                )
                group_index = _encode_v3_group_index(groups, integrity_mode=integrity_mode or "")
                index_size = len(page_directory) + len(sha_table) + len(group_index) + len(index_page_data)
                if index_size > MAX_INDEX_BYTES:
                    raise ValueError("solid v3 index exceeds the configured limit")
                flags = V3_FLAG_EXPERIMENTAL_CODEC if any(
                    group.codec_id == EXPERIMENTAL_HYBRID_CODEC for group in groups
                ) else 0
                integrity_id = V3_INTEGRITY_MODES[integrity_mode or ""]
                header_prefix = _V3_HEADER_PREFIX.pack(
                    MAGIC, VERSION_V3, flags, integrity_id, len(pending_files), len(groups), max_group_bytes,
                    len(pages), total_read, len(page_directory), len(index_page_data), len(sha_table), len(group_index),
                )
                metadata_digest = hashlib.sha256(
                    header_prefix + page_directory + sha_table + group_index + index_page_data
                ).digest()
                header = V3_HEADER.pack(
                    MAGIC, VERSION_V3, flags, integrity_id, len(pending_files), len(groups), max_group_bytes,
                    len(pages), total_read, len(page_directory), len(index_page_data), len(sha_table),
                    len(group_index), metadata_digest,
                )
                file_index = page_directory + sha_table + index_page_data
                file_index_bytes = len(file_index)
                header_size = V3_HEADER.size
                index_components = (
                    ("header", V3_HEADER.size),
                    ("front_coded_page_directory", len(page_directory)),
                    ("sha256_table", len(sha_table)),
                    ("compressed_file_pages", len(index_page_data)),
                    ("group_index", len(group_index)),
                )
            with tempfile.NamedTemporaryFile(
                mode="w+b", prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False
            ) as archive:
                temporary_path = Path(archive.name)
                archive.write(header)
                if format_version == VERSION:
                    archive.write(file_index)
                    archive.write(group_index)
                else:
                    archive.write(page_directory)
                    archive.write(sha_table)
                    archive.write(group_index)
                    archive.write(index_page_data)
                payload_spool.seek(0)
                while chunk := payload_spool.read(1024 * 1024):
                    archive.write(chunk)
                archive.flush()
                os.fsync(archive.fileno())

        if (output.exists() or output.is_symlink()) and not force:
            raise FileExistsError(f"output already exists: {output}")
        if temporary_path is None:
            raise RuntimeError("temporary solid archive was not created")
        info = _parse_solid_archive(temporary_path, max_total_bytes=max_total_bytes)
        os.replace(temporary_path, output)
        temporary_path = None
        return output, replace(info, archive_path=output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def list_solid_archive(
    archive_path: Path | str,
    *,
    max_total_bytes: int = MAX_TOTAL_BYTES,
    profile: SolidExtractionProfile | None = None,
) -> SolidArchiveInfo:
    """Parse and validate the file/group indexes without decoding payloads."""

    started = perf_counter() if profile is not None else 0.0
    try:
        return _parse_solid_archive(
            Path(archive_path), max_total_bytes=max_total_bytes, profile=profile
        )
    finally:
        if profile is not None:
            profile.add_time("operation_total", perf_counter() - started)


def test_solid_archive(
    archive_path: Path | str,
    *,
    max_total_bytes: int = MAX_TOTAL_BYTES,
    codec: SolidBlockCodec | None = None,
    progress_callback: Callable[[ArchiveProgress], None] | None = None,
    profile: SolidExtractionProfile | None = None,
) -> SolidArchiveInfo:
    """Decode all groups and verify the archive's declared integrity mode."""

    started = perf_counter() if profile is not None else 0.0
    archive_file = Path(archive_path)
    try:
        info = _parse_solid_archive(
            archive_file, max_total_bytes=max_total_bytes, profile=profile
        )
        with _profiled_temporary_directory(
            prefix="s3solid-test-", profile=profile
        ) as stage_name:
            _materialize_and_verify(
                archive_file, info, info.files, Path(stage_name), codec,
                progress_callback=progress_callback, operation="solid-test", profile=profile,
            )
        return info
    finally:
        if profile is not None:
            profile.add_time("operation_total", perf_counter() - started)


def extract_solid_archive(
    archive_path: Path | str,
    destination: Path | str,
    *,
    path: str | None = None,
    force: bool = False,
    max_output_size: int = MAX_TOTAL_BYTES,
    codec: SolidBlockCodec | None = None,
    progress_callback: Callable[[ArchiveProgress], None] | None = None,
    profile: SolidExtractionProfile | None = None,
) -> tuple[Path, tuple[SolidFileInfo, ...]]:
    """Extract all files or one indexed path, decoding only referenced groups.

    A file spanning multiple groups requires decoding each of those groups;
    unrelated groups remain untouched during an individual extraction.
    """

    started = perf_counter() if profile is not None else 0.0
    try:
        return _extract_solid_archive_impl(
            archive_path,
            destination,
            path=path,
            force=force,
            max_output_size=max_output_size,
            codec=codec,
            progress_callback=progress_callback,
            profile=profile,
        )
    finally:
        if profile is not None:
            profile.add_time("operation_total", perf_counter() - started)


def _extract_solid_archive_impl(
    archive_path: Path | str,
    destination: Path | str,
    *,
    path: str | None,
    force: bool,
    max_output_size: int,
    codec: SolidBlockCodec | None,
    progress_callback: Callable[[ArchiveProgress], None] | None,
    profile: SolidExtractionProfile | None,
) -> tuple[Path, tuple[SolidFileInfo, ...]]:
    if (
        isinstance(max_output_size, bool)
        or not isinstance(max_output_size, int)
        or not 0 <= max_output_size <= MAX_TOTAL_BYTES
    ):
        raise ValueError(f"max_output_size must be in [0, {MAX_TOTAL_BYTES}]")
    archive_file = Path(archive_path)
    if path is None:
        info = _parse_solid_archive(
            archive_file, max_total_bytes=MAX_TOTAL_BYTES, profile=profile
        )
        selected = info.files
    else:
        canonical_path = _validate_archive_path(path, require_canonical=True)
        info = _parse_solid_archive(
            archive_file, max_total_bytes=MAX_TOTAL_BYTES,
            selected_path=canonical_path, profile=profile,
        )
        selected = tuple(entry for entry in info.files if entry.path == canonical_path)
        if not selected:
            raise FileNotFoundError(f"file is not present in solid archive: {canonical_path}")
    selected_total = sum(entry.size for entry in selected)
    if selected_total > max_output_size:
        raise ValueError("selected files exceed the configured output size limit")

    output_root = Path(destination)
    with _profile_measure(profile, "destination_setup", items=1):
        output_root.mkdir(parents=True, exist_ok=True)
    root_resolved = output_root.resolve()
    if not root_resolved.is_dir():
        raise NotADirectoryError(f"solid extraction target is not a directory: {output_root}")
    with _profiled_temporary_directory(
        prefix=".s3solid-stage-", directory=root_resolved, profile=profile
    ) as stage_name:
        with _profiled_temporary_directory(
            prefix=".s3solid-rollback-", directory=root_resolved, profile=profile
        ) as rollback_name:
            stage_root = Path(stage_name)
            rollback_root = Path(rollback_name)
            reserved = {stage_root.name, rollback_root.name}
            if any(PurePosixPath(entry.path).parts[0] in reserved for entry in selected):
                raise ValueError("solid archive path collides with a private extraction workspace")
            _materialize_and_verify(
                archive_file, info, selected, stage_root, codec,
                progress_callback=progress_callback, operation="solid-extract", profile=profile,
            )
            with _profile_measure(
                profile, "destination_preflight", items=len(selected)
            ):
                _preflight_destinations(root_resolved, selected, force=force)

            promoted: list[Path] = []
            backups: list[tuple[Path, Path]] = []
            try:
                with _profile_measure(
                    profile,
                    "destination_promotion",
                    items=len(selected),
                    byte_count=selected_total,
                ):
                    for entry in selected:
                        staged = stage_root.joinpath(*PurePosixPath(entry.path).parts)
                        target = _safe_target(root_resolved, entry.path)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        _assert_contained(root_resolved, target)
                        if target.exists():
                            if not force:
                                raise FileExistsError(f"extraction would overwrite existing file: {target}")
                            backup = rollback_root.joinpath(*PurePosixPath(entry.path).parts)
                            backup.parent.mkdir(parents=True, exist_ok=True)
                            os.replace(target, backup)
                            backups.append((target, backup))
                        promoted.append(target)
                        os.replace(staged, target)
            except BaseException:
                for target in reversed(promoted):
                    target.unlink(missing_ok=True)
                for target, backup in reversed(backups):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(backup, target)
                raise
    return output_root, tuple(selected)


def _materialize_and_verify(
    archive_path: Path,
    info: SolidArchiveInfo,
    selected: tuple[SolidFileInfo, ...],
    stage_root: Path,
    codec: SolidBlockCodec | None,
    *,
    progress_callback: Callable[[ArchiveProgress], None] | None = None,
    operation: str = "solid-extract",
    profile: SolidExtractionProfile | None = None,
) -> None:
    group_users: dict[int, list[tuple[SolidFileInfo, SolidSegment]]] = {}
    with _profile_measure(profile, "group_identification"):
        for entry in selected:
            for segment in entry.segments:
                group_users.setdefault(segment.group_id, []).append((entry, segment))
        group_ids = sorted(group_users)
    if profile is not None:
        profile.add_work(
            "group_identification",
            items=len(group_ids),
            byte_count=sum(info.groups[group_id].raw_size for group_id in group_ids),
        )

    with _profile_measure(profile, "stage_directory_creation"):
        directories = {
            parent
            for entry in selected
            for parent in PurePosixPath(entry.path).parents
            if parent != PurePosixPath(".")
        }
        for relative_directory in sorted(
            directories, key=lambda path: (len(path.parts), path.as_posix())
        ):
            stage_root.joinpath(*relative_directory.parts).mkdir(exist_ok=True)
        for entry in selected:
            if entry.size == 0:
                target = stage_root.joinpath(*PurePosixPath(entry.path).parts)
                target.touch(exist_ok=False)
    if profile is not None:
        profile.add_work(
            "stage_directory_creation",
            items=len(directories) + sum(entry.size == 0 for entry in selected),
        )

    file_digests = {
        entry.path: hashlib.sha256()
        for entry in selected
        if entry.sha256 is not None
    }

    with archive_path.open("rb") as archive:
        data_start = info.metadata_bytes
        for group_number, group_id in enumerate(group_ids, 1):
            group = info.groups[group_id]
            with _profile_measure(
                profile, "payload_read", items=1, byte_count=group.payload_size
            ):
                archive.seek(data_start + group.data_offset)
                payload = _read_exact(archive, group.payload_size, "solid group payload")
            if group.codec_id == RAW_CODEC:
                raw = payload
            else:
                if codec is None:
                    if group.codec_id != RLE_CODEC and group.codec_id != LZ_EXT_CODEC:
                        raise ValueError(f"solid group codec {group.codec_id} requires an explicit codec")
                    codec = NativeS3Codec(max_block_bytes=MAX_BLOCK_BYTES)
                with _profile_measure(
                    profile, "decompression", items=1, byte_count=group.raw_size
                ):
                    raw = codec.decode_block(group.codec_id, payload, group.raw_size)
            if len(raw) != group.raw_size:
                raise ValueError(f"solid group {group_id} decoded to an inconsistent size")
            if info.integrity_mode == "group-sha256":
                with _profile_measure(
                    profile, "group_sha256", items=1, byte_count=len(raw)
                ):
                    valid_group = group.sha256 is not None and hashlib.sha256(raw).digest() == group.sha256
                if not valid_group:
                    raise ValueError(f"solid group SHA-256 mismatch at group {group_id}")
            else:
                with _profile_measure(
                    profile, "group_crc32", items=1, byte_count=len(raw)
                ):
                    valid_group = zlib.crc32(raw) & 0xFFFFFFFF == group.crc32
                if not valid_group:
                    raise ValueError(f"solid group CRC-32 mismatch at group {group_id}")
            users = sorted(group_users[group_id], key=lambda pair: pair[1].group_offset)
            for entry, segment in users:
                target = stage_root.joinpath(*PurePosixPath(entry.path).parts)
                fragment = raw[segment.group_offset:segment.group_offset + segment.length]
                with _profile_measure(
                    profile, "staged_file_write", items=1, byte_count=segment.length
                ):
                    with target.open("ab") as output:
                        output.write(fragment)
                digest = file_digests.get(entry.path)
                if digest is not None:
                    with _profile_measure(
                        profile, "file_sha256_update", items=1, byte_count=len(fragment)
                    ):
                        digest.update(fragment)
            if progress_callback is not None:
                progress_callback(ArchiveProgress(
                    operation,
                    f"group-{group_id}",
                    group_number,
                    len(group_ids),
                    len(raw),
                    len(raw),
                ))

    for file_number, entry in enumerate(selected, 1):
        staged = stage_root.joinpath(*PurePosixPath(entry.path).parts)
        with _profile_measure(profile, "staged_file_validation", items=1):
            if not staged.is_file() or staged.stat().st_size != entry.size:
                raise ValueError(f"solid file size mismatch in '{entry.path}'")
        if entry.sha256 is not None:
            with _profile_measure(profile, "file_sha256_finalize", items=1):
                digest = file_digests[entry.path]
                if digest.hexdigest() != entry.sha256:
                    raise ValueError(f"solid file SHA-256 mismatch in '{entry.path}'")
        if progress_callback is not None:
            progress_callback(ArchiveProgress(
                operation, entry.path, file_number, len(selected), entry.size, entry.size
            ))


def _parse_solid_archive(
    archive_path: Path,
    *,
    max_total_bytes: int,
    selected_path: str | None = None,
    profile: SolidExtractionProfile | None = None,
) -> SolidArchiveInfo:
    with _profile_measure(profile, "archive_inspection", items=1, byte_count=10):
        with archive_path.open("rb") as archive:
            prefix = _read_exact(archive, 10, "solid archive prefix")
    magic, version = struct.unpack("<8sH", prefix)
    if magic != MAGIC:
        raise ValueError("invalid S3 Solid magic")
    if version == VERSION:
        return _parse_solid_archive_v1(
            archive_path, max_total_bytes=max_total_bytes, profile=profile
        )
    if version == VERSION_V2:
        return _parse_solid_archive_v2(
            archive_path,
            max_total_bytes=max_total_bytes,
            selected_path=selected_path,
            profile=profile,
        )
    if version == VERSION_V3:
        return _parse_solid_archive_v3(
            archive_path,
            max_total_bytes=max_total_bytes,
            selected_path=selected_path,
            profile=profile,
        )
    raise ValueError(f"unsupported S3 Solid version {version}")


def _parse_solid_archive_v1(
    archive_path: Path,
    *,
    max_total_bytes: int,
    profile: SolidExtractionProfile | None = None,
) -> SolidArchiveInfo:
    if isinstance(max_total_bytes, bool) or not isinstance(max_total_bytes, int) or not 0 <= max_total_bytes <= MAX_TOTAL_BYTES:
        raise ValueError(f"max_total_bytes must be in [0, {MAX_TOTAL_BYTES}]")
    with _profile_measure(profile, "archive_inspection", items=1):
        archive_size = archive_path.stat().st_size
    with archive_path.open("rb") as archive:
        with _profile_measure(profile, "archive_inspection", items=1, byte_count=HEADER.size):
            header_bytes = _read_exact(archive, HEADER.size, "solid archive header")
        (
            magic, version, flags, file_count, group_count,
            file_index_size, group_index_size, expected_metadata_digest,
        ) = HEADER.unpack(header_bytes)
        if magic != MAGIC:
            raise ValueError("invalid S3 Solid magic")
        if version != VERSION:
            raise ValueError(f"unsupported S3 Solid version {version}")
        if flags != 0:
            raise ValueError("unsupported S3 Solid flags")
        if file_count > MAX_ARCHIVE_FILES or group_count > MAX_GROUPS:
            raise ValueError("solid archive count exceeds configured limits")
        if file_index_size > MAX_INDEX_BYTES or group_index_size > MAX_INDEX_BYTES:
            raise ValueError("solid index exceeds configured limit")
        index_bytes = file_index_size + group_index_size
        if index_bytes > MAX_INDEX_BYTES or HEADER.size + index_bytes > archive_size:
            raise ValueError("solid archive indexes exceed the file bounds")
        with _profile_measure(
            profile,
            "metadata_read",
            items=2,
            byte_count=file_index_size + group_index_size,
        ):
            file_index = _read_exact(archive, file_index_size, "solid file index")
            group_index = _read_exact(archive, group_index_size, "solid group index")
        header_prefix = _HEADER_PREFIX.pack(
            magic, version, flags, file_count, group_count, file_index_size, group_index_size
        )
        with _profile_measure(
            profile,
            "metadata_integrity",
            items=1,
            byte_count=len(header_prefix) + len(file_index) + len(group_index),
        ):
            actual_metadata_digest = hashlib.sha256(header_prefix + file_index + group_index).digest()
        if actual_metadata_digest != expected_metadata_digest:
            raise ValueError("solid metadata SHA-256 mismatch")
        data_start = HEADER.size + index_bytes
        data_bytes = archive_size - data_start

    with _profile_measure(
        profile,
        "index_decode",
        items=file_count + group_count,
        byte_count=file_index_size + group_index_size,
    ):
        groups = _parse_group_index(group_index, group_count, data_bytes)
        files = _parse_file_index(file_index, file_count, groups, max_total_bytes)
        _validate_group_coverage(files, groups)
        if sum(group.payload_size for group in groups) != data_bytes:
            raise ValueError("solid archive contains trailing or missing group data")
    return SolidArchiveInfo(
        archive_path, files, groups, file_index_size, group_index_size,
        actual_metadata_digest.hex(), archive_size,
    )


def _parse_solid_archive_v2(
    archive_path: Path,
    *,
    max_total_bytes: int,
    selected_path: str | None,
    profile: SolidExtractionProfile | None = None,
) -> SolidArchiveInfo:
    if isinstance(max_total_bytes, bool) or not isinstance(max_total_bytes, int) or not 0 <= max_total_bytes <= MAX_TOTAL_BYTES:
        raise ValueError(f"max_total_bytes must be in [0, {MAX_TOTAL_BYTES}]")
    with _profile_measure(profile, "archive_inspection", items=1):
        archive_size = archive_path.stat().st_size
    with archive_path.open("rb") as archive:
        with _profile_measure(
            profile, "archive_inspection", items=1, byte_count=V2_HEADER.size
        ):
            header_bytes = _read_exact(archive, V2_HEADER.size, "solid v2 archive header")
        (
            magic, version, flags, file_count, group_count, group_capacity, page_count,
            total_raw_size, page_directory_size, page_data_size, sha_table_size,
            group_index_size, expected_metadata_digest,
        ) = V2_HEADER.unpack(header_bytes)
        if magic != MAGIC:
            raise ValueError("invalid S3 Solid magic")
        if version != VERSION_V2:
            raise ValueError(f"unsupported S3 Solid version {version}")
        if flags & ~V2_FLAG_EXPERIMENTAL_CODEC:
            raise ValueError("unsupported S3 Solid v2 flags")
        if file_count > MAX_ARCHIVE_FILES or group_count > MAX_GROUPS:
            raise ValueError("solid archive count exceeds configured limits")
        if not 1 <= group_capacity <= MAX_BLOCK_BYTES:
            raise ValueError("solid v2 group capacity is outside the native block limit")
        if total_raw_size > max_total_bytes:
            raise ValueError("solid archive output exceeds configured total size limit")
        expected_groups = (total_raw_size + group_capacity - 1) // group_capacity
        if group_count != expected_groups:
            raise ValueError("solid v2 group count does not match the declared raw size")
        expected_pages = (file_count + V2_PAGE_ENTRIES - 1) // V2_PAGE_ENTRIES
        if page_count != expected_pages:
            raise ValueError("solid v2 page count does not match the file count")
        if sha_table_size != file_count * 32:
            raise ValueError("solid v2 SHA-256 table size does not match the file count")
        index_size = page_directory_size + page_data_size + sha_table_size + group_index_size
        if index_size > MAX_INDEX_BYTES or V2_HEADER.size + index_size > archive_size:
            raise ValueError("solid v2 indexes exceed the configured or file bounds")
        with _profile_measure(
            profile,
            "metadata_read",
            items=4,
            byte_count=index_size,
        ):
            page_directory = _read_exact(archive, page_directory_size, "solid v2 page directory")
            sha_table = _read_exact(archive, sha_table_size, "solid v2 SHA-256 table")
            group_index = _read_exact(archive, group_index_size, "solid v2 group index")
            page_data = _read_exact(archive, page_data_size, "solid v2 index pages")
        prefix = _V2_HEADER_PREFIX.pack(
            magic, version, flags, file_count, group_count, group_capacity, page_count,
            total_raw_size, page_directory_size, page_data_size, sha_table_size, group_index_size,
        )
        with _profile_measure(profile, "metadata_integrity", items=1, byte_count=index_size + len(prefix)):
            actual_metadata_digest = hashlib.sha256(
                prefix + page_directory + sha_table + group_index + page_data
            ).digest()
        if actual_metadata_digest != expected_metadata_digest:
            raise ValueError("solid v2 metadata SHA-256 mismatch")
        data_bytes = archive_size - V2_HEADER.size - index_size

    with _profile_measure(
        profile,
        "index_decode",
        items=group_count + page_count,
        byte_count=group_index_size + page_directory_size,
    ):
        groups = _parse_v2_group_index(
            group_index,
            group_count,
            data_bytes,
            total_raw_size=total_raw_size,
            group_capacity=group_capacity,
            flags=flags,
        )
        pages = _parse_v2_page_directory(page_directory, page_count, file_count, total_raw_size, page_data_size)
        if sum(group.payload_size for group in groups) != data_bytes:
            raise ValueError("solid v2 group index does not cover the group data")

    if selected_path is None:
        with _profile_measure(
            profile, "index_decode", items=file_count, byte_count=page_data_size
        ):
            files = _decode_v2_file_pages(
                pages,
                page_data,
                sha_table,
                groups,
                group_capacity,
                total_raw_size,
                max_total_bytes,
            )
            _validate_name_set(entry.path for entry in files)
            _validate_group_coverage(files, groups)
            if sum(entry.size for entry in files) != total_raw_size:
                raise ValueError("solid v2 file sizes do not match the declared raw size")
    else:
        _validate_archive_path(selected_path, require_canonical=True)
        first_paths = [page.first_path for page in pages]
        page_id = bisect_right(first_paths, selected_path) - 1
        if page_id < 0:
            raise FileNotFoundError(f"file is not present in solid archive: {selected_path}")
        # The page directory gives restart paths, but not each page's final
        # path. Decode adjacent bounded pages to validate the selected page's
        # ordering boundary without scanning the complete index.
        page_start = max(0, page_id - 1)
        page_end = min(len(pages), page_id + 2)
        checked_pages = pages[page_start:page_end]
        with _profile_measure(
            profile,
            "index_decode",
            items=sum(page.file_count for page in checked_pages),
            byte_count=sum(page.payload_size for page in checked_pages),
        ):
            files = _decode_v2_file_pages(
                checked_pages,
                page_data,
                sha_table,
                groups,
                group_capacity,
                total_raw_size,
                max_total_bytes,
            )
        files = tuple(entry for entry in files if entry.path == selected_path)
        if not files:
            raise FileNotFoundError(f"file is not present in solid archive: {selected_path}")

    file_index_size = page_directory_size + sha_table_size + page_data_size
    return SolidArchiveInfo(
        archive_path=archive_path,
        files=files,
        groups=groups,
        file_index_bytes=file_index_size,
        group_index_bytes=group_index_size,
        metadata_sha256=actual_metadata_digest.hex(),
        container_bytes=archive_size,
        version=VERSION_V2,
        header_size=V2_HEADER.size,
        group_capacity=group_capacity,
        index_components=(
            ("header", V2_HEADER.size),
            ("front_coded_page_directory", page_directory_size),
            ("sha256_table", sha_table_size),
            ("compressed_file_pages", page_data_size),
            ("group_index", group_index_size),
        ),
    )


def _parse_solid_archive_v3(
    archive_path: Path,
    *,
    max_total_bytes: int,
    selected_path: str | None,
    profile: SolidExtractionProfile | None = None,
) -> SolidArchiveInfo:
    """Parse V3 pages with an explicit file- or group-level integrity contract."""

    if isinstance(max_total_bytes, bool) or not isinstance(max_total_bytes, int) or not 0 <= max_total_bytes <= MAX_TOTAL_BYTES:
        raise ValueError(f"max_total_bytes must be in [0, {MAX_TOTAL_BYTES}]")
    with _profile_measure(profile, "archive_inspection", items=1):
        archive_size = archive_path.stat().st_size
    with archive_path.open("rb") as archive:
        with _profile_measure(
            profile, "archive_inspection", items=1, byte_count=V3_HEADER.size
        ):
            header_bytes = _read_exact(archive, V3_HEADER.size, "solid v3 archive header")
        (
            magic, version, flags, integrity_id, file_count, group_count, group_capacity, page_count,
            total_raw_size, page_directory_size, page_data_size, sha_table_size,
            group_index_size, expected_metadata_digest,
        ) = V3_HEADER.unpack(header_bytes)
        if magic != MAGIC:
            raise ValueError("invalid S3 Solid magic")
        if version != VERSION_V3:
            raise ValueError(f"unsupported S3 Solid version {version}")
        if flags & ~V3_FLAG_EXPERIMENTAL_CODEC:
            raise ValueError("unsupported solid v3 flags")
        mode_by_id = {value: key for key, value in V3_INTEGRITY_MODES.items()}
        integrity_mode = mode_by_id.get(integrity_id)
        if integrity_mode is None:
            raise ValueError("unsupported solid v3 integrity mode")
        if file_count > MAX_ARCHIVE_FILES or group_count > MAX_GROUPS:
            raise ValueError("solid archive count exceeds configured limits")
        if not 1 <= group_capacity <= MAX_BLOCK_BYTES:
            raise ValueError("solid v3 group capacity is outside the native block limit")
        if total_raw_size > max_total_bytes:
            raise ValueError("solid archive output exceeds configured total size limit")
        expected_groups = (total_raw_size + group_capacity - 1) // group_capacity
        if group_count != expected_groups:
            raise ValueError("solid v3 group count does not match the declared raw size")
        expected_pages = (file_count + V2_PAGE_ENTRIES - 1) // V2_PAGE_ENTRIES
        if page_count != expected_pages:
            raise ValueError("solid v3 page count does not match the file count")
        expected_sha_table_size = file_count * 32 if integrity_mode == "file-sha256" else 0
        if sha_table_size != expected_sha_table_size:
            raise ValueError("solid v3 SHA-256 table size does not match the integrity mode")
        index_size = page_directory_size + page_data_size + sha_table_size + group_index_size
        if index_size > MAX_INDEX_BYTES or V3_HEADER.size + index_size > archive_size:
            raise ValueError("solid v3 indexes exceed the configured or file bounds")
        with _profile_measure(profile, "metadata_read", items=4, byte_count=index_size):
            page_directory = _read_exact(archive, page_directory_size, "solid v3 page directory")
            sha_table = _read_exact(archive, sha_table_size, "solid v3 SHA-256 table")
            group_index = _read_exact(archive, group_index_size, "solid v3 group index")
            page_data = _read_exact(archive, page_data_size, "solid v3 index pages")
        prefix = _V3_HEADER_PREFIX.pack(
            magic, version, flags, integrity_id, file_count, group_count, group_capacity, page_count,
            total_raw_size, page_directory_size, page_data_size, sha_table_size, group_index_size,
        )
        with _profile_measure(profile, "metadata_integrity", items=1, byte_count=index_size + len(prefix)):
            actual_metadata_digest = hashlib.sha256(
                prefix + page_directory + sha_table + group_index + page_data
            ).digest()
        if actual_metadata_digest != expected_metadata_digest:
            raise ValueError("solid v3 metadata SHA-256 mismatch")
        data_bytes = archive_size - V3_HEADER.size - index_size

    with _profile_measure(
        profile,
        "index_decode",
        items=group_count + page_count,
        byte_count=group_index_size + page_directory_size,
    ):
        groups = _parse_v3_group_index(
            group_index,
            group_count,
            data_bytes,
            total_raw_size=total_raw_size,
            group_capacity=group_capacity,
            flags=flags,
            integrity_mode=integrity_mode,
        )
        pages = _parse_v2_page_directory(page_directory, page_count, file_count, total_raw_size, page_data_size)
        if sum(group.payload_size for group in groups) != data_bytes:
            raise ValueError("solid v3 group index does not cover the group data")

    if selected_path is None:
        with _profile_measure(profile, "index_decode", items=file_count, byte_count=page_data_size):
            files = _decode_v2_file_pages(
                pages, page_data, sha_table, groups, group_capacity, total_raw_size, max_total_bytes
            )
            _validate_name_set(entry.path for entry in files)
            _validate_group_coverage(files, groups)
            if sum(entry.size for entry in files) != total_raw_size:
                raise ValueError("solid v3 file sizes do not match the declared raw size")
    else:
        _validate_archive_path(selected_path, require_canonical=True)
        first_paths = [page.first_path for page in pages]
        page_id = bisect_right(first_paths, selected_path) - 1
        if page_id < 0:
            raise FileNotFoundError(f"file is not present in solid archive: {selected_path}")
        checked_pages = pages[max(0, page_id - 1):min(len(pages), page_id + 2)]
        with _profile_measure(
            profile,
            "index_decode",
            items=sum(page.file_count for page in checked_pages),
            byte_count=sum(page.payload_size for page in checked_pages),
        ):
            files = _decode_v2_file_pages(
                checked_pages, page_data, sha_table, groups, group_capacity, total_raw_size, max_total_bytes
            )
        files = tuple(entry for entry in files if entry.path == selected_path)
        if not files:
            raise FileNotFoundError(f"file is not present in solid archive: {selected_path}")

    file_index_size = page_directory_size + sha_table_size + page_data_size
    return SolidArchiveInfo(
        archive_path=archive_path,
        files=files,
        groups=groups,
        file_index_bytes=file_index_size,
        group_index_bytes=group_index_size,
        metadata_sha256=actual_metadata_digest.hex(),
        container_bytes=archive_size,
        version=VERSION_V3,
        header_size=V3_HEADER.size,
        group_capacity=group_capacity,
        index_components=(
            ("header", V3_HEADER.size),
            ("front_coded_page_directory", page_directory_size),
            ("sha256_table", sha_table_size),
            ("compressed_file_pages", page_data_size),
            ("group_index", group_index_size),
        ),
        integrity_mode=integrity_mode,
    )


def _parse_v3_group_index(
    index: bytes,
    count: int,
    data_bytes: int,
    *,
    total_raw_size: int,
    group_capacity: int,
    flags: int,
    integrity_mode: str,
) -> tuple[SolidGroupInfo, ...]:
    groups: list[SolidGroupInfo] = []
    offset = 0
    data_offset = 0
    saw_experimental = False
    digest_size = 32 if integrity_mode == "group-sha256" else 4
    for group_id in range(count):
        payload_size, offset = _decode_varint(index, offset, len(index))
        if offset + 1 + digest_size > len(index):
            raise ValueError("truncated solid v3 group index entry")
        codec_id = index[offset]
        offset += 1
        if integrity_mode == "group-sha256":
            group_digest = index[offset:offset + 32]
            crc32 = 0
            offset += 32
        else:
            crc32 = struct.unpack_from("<I", index, offset)[0]
            group_digest = None
            offset += 4
        raw_size = min(group_capacity, total_raw_size - group_id * group_capacity)
        if raw_size <= 0:
            raise ValueError("solid v3 group has no declared raw bytes")
        if codec_id == EXPERIMENTAL_HYBRID_CODEC:
            saw_experimental = True
        if codec_id not in _SOLID_CODEC_IDS:
            raise ValueError(f"unsupported solid group codec id {codec_id}")
        if payload_size > data_bytes - data_offset:
            raise ValueError("solid v3 group payload exceeds the archive bounds")
        _validate_solid_block_lengths(codec_id, raw_size, payload_size)
        groups.append(SolidGroupInfo(group_id, raw_size, payload_size, codec_id, crc32, data_offset, group_digest))
        data_offset += payload_size
    if offset != len(index):
        raise ValueError("trailing bytes in solid v3 group index")
    if data_offset != data_bytes:
        raise ValueError("solid v3 group index does not cover the group data")
    if saw_experimental != bool(flags & V3_FLAG_EXPERIMENTAL_CODEC):
        raise ValueError("solid v3 experimental codec flag does not match its group index")
    return tuple(groups)


def _parse_v2_group_index(
    index: bytes,
    count: int,
    data_bytes: int,
    *,
    total_raw_size: int,
    group_capacity: int,
    flags: int,
) -> tuple[SolidGroupInfo, ...]:
    groups: list[SolidGroupInfo] = []
    offset = 0
    data_offset = 0
    saw_experimental = False
    for group_id in range(count):
        payload_size, offset = _decode_varint(index, offset, len(index))
        if offset + 5 > len(index):
            raise ValueError("truncated solid v2 group index entry")
        codec_id = index[offset]
        crc32 = struct.unpack_from("<I", index, offset + 1)[0]
        offset += 5
        raw_size = min(group_capacity, total_raw_size - group_id * group_capacity)
        if raw_size <= 0:
            raise ValueError("solid v2 group has no declared raw bytes")
        if codec_id == EXPERIMENTAL_HYBRID_CODEC:
            saw_experimental = True
        if codec_id not in _SOLID_CODEC_IDS:
            raise ValueError(f"unsupported solid group codec id {codec_id}")
        if payload_size > data_bytes - data_offset:
            raise ValueError("solid v2 group payload exceeds the archive bounds")
        _validate_solid_block_lengths(codec_id, raw_size, payload_size)
        groups.append(SolidGroupInfo(group_id, raw_size, payload_size, codec_id, crc32, data_offset))
        data_offset += payload_size
    if offset != len(index):
        raise ValueError("trailing bytes in solid v2 group index")
    if data_offset != data_bytes:
        raise ValueError("solid v2 group index does not cover the group data")
    if saw_experimental != bool(flags & V2_FLAG_EXPERIMENTAL_CODEC):
        raise ValueError("solid v2 experimental codec flag does not match its group index")
    return tuple(groups)


def _parse_v2_page_directory(
    directory: bytes,
    page_count: int,
    file_count: int,
    total_raw_size: int,
    page_data_size: int,
) -> tuple[_V2IndexPage, ...]:
    pages: list[_V2IndexPage] = []
    offset = 0
    expected_file = 0
    expected_raw_start = 0
    expected_data_offset = 0
    previous_first_path: str | None = None
    for page_id in range(page_count):
        first_file, offset = _decode_varint(directory, offset, len(directory))
        count, offset = _decode_varint(directory, offset, len(directory))
        raw_start, offset = _decode_varint(directory, offset, len(directory))
        file_bytes, offset = _decode_varint(directory, offset, len(directory))
        data_offset, offset = _decode_varint(directory, offset, len(directory))
        raw_size, offset = _decode_varint(directory, offset, len(directory))
        payload_size, offset = _decode_varint(directory, offset, len(directory))
        if offset >= len(directory):
            raise ValueError("truncated solid v2 page codec id")
        codec_id = directory[offset]
        offset += 1
        path_length, offset = _decode_varint(directory, offset, len(directory))
        if not 1 <= path_length <= MAX_ARCHIVE_PATH_BYTES or offset + path_length > len(directory):
            raise ValueError("solid v2 page path length is outside limits")
        try:
            first_path = directory[offset:offset + path_length].decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise ValueError("solid v2 page path is not valid UTF-8") from error
        offset += path_length
        _validate_archive_path(first_path, require_canonical=True)
        expected_count = min(V2_PAGE_ENTRIES, file_count - expected_file)
        if first_file != expected_file or count != expected_count or count == 0:
            raise ValueError("solid v2 page file ranges are invalid")
        if raw_start != expected_raw_start or file_bytes > total_raw_size - expected_raw_start:
            raise ValueError("solid v2 page raw extent is invalid")
        if data_offset != expected_data_offset or payload_size > page_data_size - expected_data_offset:
            raise ValueError("solid v2 page payload offset is invalid")
        if not 1 <= raw_size <= MAX_INDEX_PAGE_RAW_BYTES:
            raise ValueError("solid v2 page raw size exceeds its configured bound")
        if codec_id not in _V2_INDEX_CODEC_IDS:
            raise ValueError(f"unsupported solid v2 index codec id {codec_id}")
        if codec_id == RAW_CODEC and payload_size != raw_size:
            raise ValueError("solid v2 RAW index page size is inconsistent")
        if codec_id == LZ_EXT_CODEC and (raw_size < 4 or not 1 <= payload_size < raw_size):
            raise ValueError("solid v2 LZ index page size is invalid")
        if previous_first_path is not None and first_path <= previous_first_path:
            raise ValueError("solid v2 page paths are not in canonical order")
        pages.append(_V2IndexPage(
            first_file, count, raw_start, file_bytes, data_offset, raw_size, payload_size, codec_id, first_path
        ))
        previous_first_path = first_path
        expected_file += count
        expected_raw_start += file_bytes
        expected_data_offset += payload_size
    if offset != len(directory):
        raise ValueError("trailing bytes in solid v2 page directory")
    if (
        expected_file != file_count
        or expected_raw_start != total_raw_size
        or expected_data_offset != page_data_size
    ):
        raise ValueError("solid v2 page directory does not cover its sections")
    return tuple(pages)


def _decode_v2_file_pages(
    pages: Iterable[_V2IndexPage],
    page_data: bytes,
    sha_table: bytes,
    groups: tuple[SolidGroupInfo, ...],
    group_capacity: int,
    total_raw_size: int,
    max_total_bytes: int,
) -> tuple[SolidFileInfo, ...]:
    files: list[SolidFileInfo] = []
    previous_page_last: str | None = None
    for page in pages:
        payload = page_data[page.data_offset:page.data_offset + page.payload_size]
        if page.codec_id == RAW_CODEC:
            raw_page = payload
        else:
            engine = NativeS3Engine(max_block_bytes=MAX_BLOCK_BYTES)
            raw_page = engine.decode_lz_extended(LZ_EXT_CODEC, payload, page.raw_size)
        if len(raw_page) != page.raw_size:
            raise ValueError("solid v2 index page decoded to an inconsistent size")
        cursor = 0
        previous_path = b""
        page_total = 0
        page_files: list[SolidFileInfo] = []
        for local_index in range(page.file_count):
            prefix_length, cursor = _decode_varint(raw_page, cursor, len(raw_page))
            suffix_length, cursor = _decode_varint(raw_page, cursor, len(raw_page))
            if prefix_length > len(previous_path) or suffix_length > MAX_ARCHIVE_PATH_BYTES:
                raise ValueError("solid v2 front-coded path prefix or suffix is invalid")
            if suffix_length > len(raw_page) - cursor:
                raise ValueError("truncated solid v2 front-coded path")
            path_bytes = previous_path[:prefix_length] + raw_page[cursor:cursor + suffix_length]
            cursor += suffix_length
            if not 1 <= len(path_bytes) <= MAX_ARCHIVE_PATH_BYTES:
                raise ValueError("solid v2 path length is outside limits")
            try:
                path = path_bytes.decode("utf-8", errors="strict")
            except UnicodeDecodeError as error:
                raise ValueError("solid v2 path is not valid UTF-8") from error
            _validate_archive_path(path, require_canonical=True)
            if previous_path and path_bytes <= previous_path:
                raise ValueError("solid v2 page paths are not in canonical order")
            if local_index == 0 and path != page.first_path:
                raise ValueError("solid v2 page restart path does not match its first record")
            if local_index == 0 and previous_page_last is not None and path <= previous_page_last:
                raise ValueError("solid v2 paths are not in canonical order across pages")
            size, cursor = _decode_varint(raw_page, cursor, len(raw_page))
            absolute_start = page.raw_start + page_total
            if absolute_start > total_raw_size or size > total_raw_size - absolute_start:
                raise ValueError("solid v2 file extent exceeds the declared raw size")
            if size > max_total_bytes:
                raise ValueError("solid v2 file exceeds the configured total size limit")
            file_id = page.first_file + local_index
            digest_start = file_id * 32
            if sha_table:
                digest = sha_table[digest_start:digest_start + 32]
                if len(digest) != 32:
                    raise ValueError("truncated solid file SHA-256 table")
                file_sha256: str | None = digest.hex()
            else:
                file_sha256 = None
            segments = _segments_for_file(absolute_start, size, groups, group_capacity, total_raw_size)
            page_files.append(SolidFileInfo(path, size, file_sha256, segments))
            page_total += size
            previous_path = path_bytes
        if cursor != len(raw_page):
            raise ValueError("trailing bytes in solid v2 file page")
        if page_total != page.file_bytes:
            raise ValueError("solid v2 page file sizes do not match its declared extent")
        if page.raw_start + page_total > total_raw_size:
            raise ValueError("solid v2 page file sizes exceed the declared raw size")
        if page_files:
            previous_page_last = page_files[-1].path
        files.extend(page_files)
    return tuple(files)


def _segments_for_file(
    start: int,
    size: int,
    groups: tuple[SolidGroupInfo, ...],
    group_capacity: int,
    total_raw_size: int,
) -> tuple[SolidSegment, ...]:
    if start > total_raw_size or size > total_raw_size - start:
        raise ValueError("solid v2 file extent exceeds the declared raw size")
    segments: list[SolidSegment] = []
    cursor = start
    remaining = size
    while remaining:
        group_id = cursor // group_capacity
        if group_id >= len(groups):
            raise ValueError("solid v2 file references a missing group")
        group = groups[group_id]
        group_offset = cursor - group_id * group_capacity
        if group_offset >= group.raw_size:
            raise ValueError("solid v2 file references bytes outside a group")
        length = min(remaining, group.raw_size - group_offset)
        if length <= 0:
            raise ValueError("solid v2 file has an empty group segment")
        segments.append(SolidSegment(group_id, group_offset, length))
        cursor += length
        remaining -= length
    return tuple(segments)


def _parse_group_index(index: bytes, count: int, data_bytes: int) -> tuple[SolidGroupInfo, ...]:
    groups: list[SolidGroupInfo] = []
    offset = 0
    expected_data_offset = 0
    for group_id in range(count):
        raw_size, offset = _decode_varint(index, offset, len(index))
        payload_size, offset = _decode_varint(index, offset, len(index))
        if offset + 5 > len(index):
            raise ValueError("truncated solid group index entry")
        codec_id = index[offset]
        crc32 = struct.unpack_from("<I", index, offset + 1)[0]
        offset += 5
        data_offset, offset = _decode_varint(index, offset, len(index))
        if not 1 <= raw_size <= MAX_BLOCK_BYTES:
            raise ValueError("solid group raw size is outside the native block limit")
        if not 1 <= payload_size <= raw_size:
            raise ValueError("solid group payload size is invalid")
        if codec_id not in _SOLID_CODEC_IDS:
            raise ValueError(f"unsupported solid group codec id {codec_id}")
        _validate_solid_block_lengths(codec_id, raw_size, payload_size)
        if data_offset != expected_data_offset or data_offset + payload_size > data_bytes:
            raise ValueError("solid group data offset is invalid")
        groups.append(SolidGroupInfo(group_id, raw_size, payload_size, codec_id, crc32, data_offset))
        expected_data_offset += payload_size
    if offset != len(index):
        raise ValueError("trailing bytes in solid group index")
    if expected_data_offset != data_bytes:
        raise ValueError("solid group index does not cover the group data")
    return tuple(groups)


def _parse_file_index(
    index: bytes,
    count: int,
    groups: tuple[SolidGroupInfo, ...],
    max_total_bytes: int,
) -> tuple[SolidFileInfo, ...]:
    files: list[SolidFileInfo] = []
    names: list[str] = []
    offset = 0
    total_size = 0
    for _ in range(count):
        path_length, offset = _decode_varint(index, offset, len(index))
        if not 1 <= path_length <= MAX_ARCHIVE_PATH_BYTES or offset + path_length > len(index):
            raise ValueError("solid path length is outside limits")
        try:
            path = index[offset:offset + path_length].decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise ValueError("solid path is not valid UTF-8") from error
        offset += path_length
        _validate_archive_path(path, require_canonical=True)
        names.append(path)
        size, offset = _decode_varint(index, offset, len(index))
        segment_count, offset = _decode_varint(index, offset, len(index))
        if segment_count > MAX_GROUPS:
            raise ValueError("solid file has too many group segments")
        if size > max_total_bytes - total_size:
            raise ValueError("solid archive output exceeds configured total size limit")
        total_size += size
        segments: list[SolidSegment] = []
        segment_total = 0
        previous_group = -1
        for _segment_index in range(segment_count):
            group_id, offset = _decode_varint(index, offset, len(index))
            group_offset, offset = _decode_varint(index, offset, len(index))
            length, offset = _decode_varint(index, offset, len(index))
            if group_id >= len(groups) or group_id <= previous_group:
                raise ValueError("solid file group references are invalid or unordered")
            group = groups[group_id]
            if length == 0 or group_offset > group.raw_size or length > group.raw_size - group_offset:
                raise ValueError("solid file segment exceeds its group bounds")
            previous_group = group_id
            segment_total += length
            if segment_total > size:
                raise ValueError("solid file segments exceed the declared file size")
            segments.append(SolidSegment(group_id, group_offset, length))
        if segment_total != size:
            raise ValueError("solid file segments do not match the declared size")
        if size == 0 and segments:
            raise ValueError("empty solid file has group segments")
        if size > 0 and not segments:
            raise ValueError("non-empty solid file has no group segments")
        if offset + 32 > len(index):
            raise ValueError("truncated solid file SHA-256")
        digest = index[offset:offset + 32].hex()
        offset += 32
        files.append(SolidFileInfo(path, size, digest, tuple(segments)))
    if offset != len(index):
        raise ValueError("trailing bytes in solid file index")
    _validate_name_set(names)
    if names != sorted(names):
        raise ValueError("solid file index paths are not in canonical order")
    return tuple(files)


def _validate_group_coverage(
    files: tuple[SolidFileInfo, ...], groups: tuple[SolidGroupInfo, ...]
) -> None:
    coverage: list[list[tuple[int, int]]] = [[] for _ in groups]
    for entry in files:
        for segment in entry.segments:
            coverage[segment.group_id].append((segment.group_offset, segment.group_offset + segment.length))
    for group, ranges in zip(groups, coverage):
        position = 0
        for start, end in sorted(ranges):
            if start != position or end <= start:
                raise ValueError("solid group segments overlap or leave unindexed bytes")
            position = end
        if position != group.raw_size:
            raise ValueError("solid group contains bytes not referenced by its file index")


def _validate_solid_block_lengths(codec_id: int, raw_size: int, payload_size: int) -> None:
    if codec_id == EXPERIMENTAL_HYBRID_CODEC:
        if raw_size < 4 or not 1 <= payload_size < raw_size:
            raise ValueError("experimental hybrid solid group payload is invalid")
        return
    _validate_block_lengths(codec_id, raw_size, payload_size, version=3)


def _read_exact(stream: BinaryIO, size: int, description: str) -> bytes:
    if size < 0:
        raise ValueError(f"invalid {description} size")
    chunks = bytearray()
    while len(chunks) < size:
        chunk = stream.read(size - len(chunks))
        if not chunk:
            raise ValueError(f"truncated {description}")
        chunks.extend(chunk)
    return bytes(chunks)
