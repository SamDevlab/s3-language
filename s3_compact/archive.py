"""Versioned S3C container, streaming file operations, and path validation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import stat
import struct
import tempfile
import unicodedata
import zlib
from typing import BinaryIO, Callable, Iterable

from .codec import AdaptiveS3Codec, CodecError, LZ77_CODEC, MAX_BLOCK_BYTES, RAW_CODEC, RLE_CODEC, S3Codec


MAGIC = b"S3CMPACT"
VERSION = 2
VERSION_V3 = 3
SUPPORTED_VERSIONS = (1, 2, VERSION_V3)
HEADER = struct.Struct("<8sHHI")
ENTRY_HEADER = struct.Struct("<HHQII32s")
BLOCK_HEADER = struct.Struct("<BBHIII")
DEFAULT_BLOCK_SIZE = 4 * 1024
DEFAULT_MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_ARCHIVE_FILES = 100_000
MAX_ARCHIVE_PATH_BYTES = 4096
MAX_U32 = 0xFFFFFFFF
MAX_U64 = 0xFFFFFFFFFFFFFFFF
_WINDOWS_RESERVED = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ArchiveEntry:
    path: str
    size: int
    block_size: int
    block_count: int
    sha256: str
    stored_bytes: int


@dataclass(frozen=True, slots=True)
class BlockDecision:
    path: str
    block_index: int
    codec_id: int
    raw_size: int
    payload_size: int
    reason: str


@dataclass(frozen=True, slots=True)
class ArchiveProgress:
    operation: str
    path: str
    file_index: int
    file_count: int
    bytes_processed: int
    file_size: int


class ArchiveCancelledError(RuntimeError):
    """Raised by a progress callback to stop between blocks safely."""


def compress_path(
    source: Path | str,
    destination: Path | str | None = None,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    force: bool = False,
    max_input_size: int = DEFAULT_MAX_TOTAL_BYTES,
    codec: S3Codec | None = None,
    decision_callback: Callable[[BlockDecision], None] | None = None,
    progress_callback: Callable[[ArchiveProgress], None] | None = None,
) -> tuple[Path, tuple[ArchiveEntry, ...]]:
    """Compress one regular file or a directory tree into a single .s3c file."""

    source_path = Path(source)
    if not 1 <= block_size <= MAX_BLOCK_BYTES:
        raise ValueError(f"block size must be in [1, {MAX_BLOCK_BYTES}]")
    if isinstance(max_input_size, bool) or not isinstance(max_input_size, int) or max_input_size < 0:
        raise ValueError("max_input_size must be a non-negative integer")
    if not source_path.exists():
        raise FileNotFoundError(f"input does not exist: {source_path}")
    if source_path.is_symlink():
        raise ValueError("symbolic-link inputs are not supported")

    files = _enumerate_inputs(source_path)
    if len(files) > MAX_ARCHIVE_FILES:
        raise ValueError(f"input contains more than {MAX_ARCHIVE_FILES} files")
    total_size = sum(path.stat().st_size for _, path in files)
    if total_size > max_input_size:
        raise ValueError(f"input size {total_size} exceeds configured limit {max_input_size}")

    output = Path(destination) if destination is not None else source_path.with_name(source_path.name + ".s3c")
    output.parent.mkdir(parents=True, exist_ok=True)
    if source_path.is_file() and output.resolve(strict=False) == source_path.resolve():
        raise ValueError("archive output cannot replace the input file")
    if (output.exists() or output.is_symlink()) and not force:
        raise FileExistsError(f"output already exists: {output}")
    if output.is_dir():
        raise IsADirectoryError(f"output is a directory: {output}")
    if source_path.is_dir():
        resolved_output = output.resolve(strict=False)
        resolved_source = source_path.resolve()
        if resolved_output == resolved_source or resolved_source in resolved_output.parents:
            raise ValueError("archive output cannot be inside the input directory")
    if codec is None:
        codec = AdaptiveS3Codec(max_block_bytes=MAX_BLOCK_BYTES)
    archive_version = getattr(codec, "format_version", VERSION)
    if isinstance(archive_version, bool) or archive_version not in (VERSION, VERSION_V3):
        raise ValueError(f"unsupported S3C writer version {archive_version}")

    names = [name for name, _ in files]
    _validate_name_set(names)
    temporary_path: Path | None = None
    entries: list[ArchiveEntry] = []
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False
        ) as archive:
            temporary_path = Path(archive.name)
            archive.write(HEADER.pack(MAGIC, archive_version, 0, len(files)))
            input_total = 0
            for file_index, (archive_name, path) in enumerate(files, start=1):
                path_bytes = archive_name.encode("utf-8")
                before = path.stat()
                file_size = before.st_size
                if file_size < 0 or file_size > MAX_U64:
                    raise ValueError(f"file size is outside the format limit: {path}")
                block_count = (file_size + block_size - 1) // block_size
                if block_count > MAX_U32:
                    raise ValueError(f"file needs more than {MAX_U32} blocks: {path}")
                entry_offset = archive.tell()
                archive.write(ENTRY_HEADER.pack(
                    len(path_bytes), 0, file_size, block_size, block_count, bytes(32)
                ))
                archive.write(path_bytes)
                digest = hashlib.sha256()
                actual_size = 0
                actual_blocks = 0
                with path.open("rb") as input_stream:
                    while True:
                        raw = input_stream.read(block_size)
                        if not raw:
                            break
                        if actual_blocks >= block_count:
                            raise ValueError(f"input grew while being read: {path}")
                        input_total += len(raw)
                        if input_total > max_input_size:
                            raise ValueError("input grew beyond the configured size limit")
                        digest.update(raw)
                        encoder_with_reason = getattr(codec, "encode_block_with_reason", None)
                        if callable(encoder_with_reason):
                            choice = encoder_with_reason(raw)
                            codec_id, payload = choice.codec_id, choice.payload
                            decision_reason = choice.reason
                        else:
                            codec_id, payload = codec.encode_block(raw)
                            decision_reason = "codec_encode_block"
                        if not isinstance(payload, bytes):
                            raise CodecError("S3 codec returned a non-byte payload")
                        _validate_block_lengths(codec_id, len(raw), len(payload), version=archive_version)
                        if decision_callback is not None:
                            decision_callback(BlockDecision(
                                archive_name,
                                actual_blocks,
                                codec_id,
                                len(raw),
                                len(payload),
                                decision_reason,
                            ))
                        archive.write(BLOCK_HEADER.pack(
                            codec_id, 0, 0, len(raw), len(payload), zlib.crc32(raw) & MAX_U32
                        ))
                        archive.write(payload)
                        actual_size += len(raw)
                        actual_blocks += 1
                        if progress_callback is not None:
                            progress_callback(ArchiveProgress(
                                "compress", archive_name, file_index, len(files), actual_size, file_size
                            ))
                if file_size == 0 and progress_callback is not None:
                    progress_callback(ArchiveProgress("compress", archive_name, file_index, len(files), 0, 0))
                after = path.stat()
                if (actual_size, actual_blocks) != (file_size, block_count):
                    raise ValueError(f"input size changed while being read: {path}")
                if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
                    raise ValueError(f"input changed while being read: {path}")
                end = archive.tell()
                archive.seek(entry_offset)
                archive.write(ENTRY_HEADER.pack(
                    len(path_bytes), 0, file_size, block_size, block_count, digest.digest()
                ))
                archive.seek(end)
                entries.append(ArchiveEntry(
                    archive_name, file_size, block_size, block_count, digest.hexdigest(), end - entry_offset
                ))
            archive.flush()
            os.fsync(archive.fileno())

        if (output.exists() or output.is_symlink()) and not force:
            raise FileExistsError(f"output already exists: {output}")
        os.replace(temporary_path, output)
        temporary_path = None
        return output, tuple(entries)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def list_archive(archive_path: Path | str) -> tuple[ArchiveEntry, ...]:
    """Read and validate archive structure and block lengths, without decoding."""

    with Path(archive_path).open("rb") as archive:
        return _process_archive(
            archive, codec=None, max_total_bytes=DEFAULT_MAX_TOTAL_BYTES, stage_root=None
        )


def test_archive(
    archive_path: Path | str,
    *,
    max_output_size: int = DEFAULT_MAX_TOTAL_BYTES,
    codec: S3Codec | None = None,
) -> tuple[ArchiveEntry, ...]:
    """Decode every block and verify its CRC-32 and file SHA-256."""

    if max_output_size < 0:
        raise ValueError("max_output_size must be non-negative")
    with Path(archive_path).open("rb") as archive:
        return _process_archive(
            archive,
            codec=codec or _default_decoder(),
            max_total_bytes=max_output_size,
            stage_root=None,
        )


def extract_archive(
    archive_path: Path | str,
    destination: Path | str | None = None,
    *,
    force: bool = False,
    max_output_size: int = DEFAULT_MAX_TOTAL_BYTES,
    codec: S3Codec | None = None,
    progress_callback: Callable[[ArchiveProgress], None] | None = None,
) -> tuple[Path, tuple[ArchiveEntry, ...]]:
    """Verify into a private staging directory, then extract validated files."""

    archive_path = Path(archive_path)
    output_root = Path(destination) if destination is not None else Path.cwd() / archive_path.stem
    if max_output_size < 0:
        raise ValueError("max_output_size must be non-negative")
    output_root.mkdir(parents=True, exist_ok=True)
    root_resolved = output_root.resolve()
    if not root_resolved.is_dir():
        raise NotADirectoryError(f"extraction target is not a directory: {output_root}")

    with tempfile.TemporaryDirectory(prefix=".s3c-stage-", dir=root_resolved) as stage_name:
        with tempfile.TemporaryDirectory(prefix=".s3c-rollback-", dir=root_resolved) as rollback_name:
            stage_root = Path(stage_name)
            rollback_root = Path(rollback_name)
            with archive_path.open("rb") as archive:
                entries = _process_archive(
                    archive,
                    codec=codec or _default_decoder(),
                    max_total_bytes=max_output_size,
                    stage_root=stage_root,
                    progress_callback=progress_callback,
                )
            reserved_names = {stage_root.name, rollback_root.name}
            if any(PurePosixPath(entry.path).parts[0] in reserved_names for entry in entries):
                raise ValueError("archive path collides with a private extraction workspace")
            _preflight_destinations(root_resolved, entries, force=force)
            promoted: list[Path] = []
            backups: list[tuple[Path, Path]] = []
            try:
                for entry in entries:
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
    return output_root, entries


def _process_archive(
    archive: BinaryIO,
    *,
    codec: S3Codec | None,
    max_total_bytes: int,
    stage_root: Path | None,
    progress_callback: Callable[[ArchiveProgress], None] | None = None,
) -> tuple[ArchiveEntry, ...]:
    header_data = _read_exact(archive, HEADER.size, "archive header")
    magic, version, flags, file_count = HEADER.unpack(header_data)
    if magic != MAGIC:
        raise ValueError("invalid S3C magic")
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported S3C version {version}")
    if isinstance(codec, _DefaultArchiveDecoder):
        codec.set_version(version)
    if flags != 0:
        raise ValueError("unsupported S3C header flags")
    if file_count > MAX_ARCHIVE_FILES:
        raise ValueError(f"archive file count exceeds {MAX_ARCHIVE_FILES}")

    entries: list[ArchiveEntry] = []
    seen_names: set[str] = set()
    ancestor_names: set[str] = set()
    total_output = 0
    for file_index in range(1, file_count + 1):
        entry_offset = archive.tell()
        meta = _read_exact(archive, ENTRY_HEADER.size, "file entry header")
        path_length, reserved, file_size, block_size, block_count, expected_digest = ENTRY_HEADER.unpack(meta)
        if reserved != 0:
            raise ValueError("unsupported file entry flags")
        if not 1 <= path_length <= MAX_ARCHIVE_PATH_BYTES:
            raise ValueError("archive path length is outside limits")
        if not 1 <= block_size <= MAX_BLOCK_BYTES:
            raise ValueError("archive block size is outside limits")
        expected_blocks = (file_size + block_size - 1) // block_size
        if expected_blocks > MAX_U32 or block_count != expected_blocks:
            raise ValueError("file block count does not match its declared size")
        if file_size > max_total_bytes - total_output:
            raise ValueError("archive output exceeds the configured total size limit")
        total_output += file_size
        path_data = _read_exact(archive, path_length, "archive path")
        try:
            archive_name = path_data.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise ValueError("archive path is not valid UTF-8") from error
        _validate_archive_path(archive_name, require_canonical=True)
        _register_archive_name(archive_name, seen_names, ancestor_names)

        staged_path: Path | None = None
        staged_stream: BinaryIO | None = None
        if stage_root is not None:
            staged_path = stage_root.joinpath(*PurePosixPath(archive_name).parts)
            staged_path.parent.mkdir(parents=True, exist_ok=True)
            staged_stream = staged_path.open("xb")

        digest = hashlib.sha256()
        stored_bytes = ENTRY_HEADER.size + path_length
        remaining = file_size
        try:
            for _block_index in range(block_count):
                block_header = _read_exact(archive, BLOCK_HEADER.size, "block header")
                codec_id, block_flags, reserved, raw_size, payload_size, expected_crc = BLOCK_HEADER.unpack(block_header)
                if block_flags != 0 or reserved != 0:
                    raise ValueError("unsupported block flags")
                expected_raw = min(block_size, remaining)
                if raw_size != expected_raw or raw_size == 0:
                    raise ValueError("block raw size is inconsistent with the file entry")
                _validate_block_lengths(codec_id, raw_size, payload_size, version=version)
                if payload_size > 2 * block_size:
                    raise ValueError("compressed block exceeds the configured payload limit")
                stored_bytes += BLOCK_HEADER.size + payload_size
                if codec is None:
                    _skip_exact(archive, payload_size, "block payload")
                else:
                    payload = _read_exact(archive, payload_size, "block payload")
                    raw = codec.decode_block(codec_id, payload, raw_size)
                    if zlib.crc32(raw) & MAX_U32 != expected_crc:
                        raise ValueError(f"block CRC-32 mismatch in '{archive_name}'")
                    digest.update(raw)
                    if staged_stream is not None:
                        staged_stream.write(raw)
                    if progress_callback is not None:
                        progress_callback(ArchiveProgress(
                            "extract", archive_name, file_index, file_count, file_size - remaining + raw_size, file_size
                        ))
                remaining -= raw_size
            if remaining != 0:
                raise ValueError("file entry ended before its declared size")
            if codec is not None and digest.digest() != expected_digest:
                raise ValueError(f"file SHA-256 mismatch in '{archive_name}'")
            if file_size == 0 and progress_callback is not None:
                progress_callback(ArchiveProgress("extract", archive_name, file_index, file_count, 0, 0))
        finally:
            if staged_stream is not None:
                staged_stream.close()
        entries.append(ArchiveEntry(
            archive_name,
            file_size,
            block_size,
            block_count,
            expected_digest.hex(),
            stored_bytes,
        ))

    if archive.read(1):
        raise ValueError("trailing data after final S3C entry")
    return tuple(entries)


def _enumerate_inputs(source: Path) -> list[tuple[str, Path]]:
    if source.is_file():
        return [(_validate_archive_path(source.name), source)]
    if not source.is_dir():
        raise ValueError("input must be a regular file or directory")
    result: list[tuple[str, Path]] = []
    for root, directories, filenames in os.walk(source, topdown=True, followlinks=False):
        root_path = Path(root)
        directories.sort()
        filenames.sort()
        for directory in tuple(directories):
            candidate = root_path / directory
            if candidate.is_symlink():
                raise ValueError(f"symbolic-link directories are not supported: {candidate}")
        for filename in filenames:
            path = root_path / filename
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"input tree contains a non-regular file: {path}")
            name = path.relative_to(source).as_posix()
            result.append((_validate_archive_path(name), path))
    result.sort(key=lambda item: item[0])
    return result


def _validate_archive_path(name: str, *, require_canonical: bool = False) -> str:
    if not isinstance(name, str) or not name or "\x00" in name or "\\" in name:
        raise ValueError("archive path is empty or contains an invalid character")
    normalized = unicodedata.normalize("NFC", name)
    if require_canonical and normalized != name:
        raise ValueError("archive path is not in canonical Unicode form")
    if name.startswith("/") or ":" in name:
        raise ValueError("archive path must be relative and cannot include a drive")
    encoded = name.encode("utf-8", errors="strict")
    if not 1 <= len(encoded) <= MAX_ARCHIVE_PATH_BYTES:
        raise ValueError("archive path length is outside limits")
    parts = name.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("archive path contains an unsafe component")
    for part in parts:
        if part.endswith((".", " ")) or any(char in part for char in '<>:"|?*'):
            raise ValueError("archive path contains a non-portable component")
        if _WINDOWS_RESERVED.fullmatch(part):
            raise ValueError("archive path uses a reserved device name")
    return normalized


def _validate_name_set(names: Iterable[str]) -> None:
    seen: set[str] = set()
    ancestors: set[str] = set()
    for name in names:
        _register_archive_name(name, seen, ancestors)


def _register_archive_name(name: str, seen: set[str], ancestors: set[str]) -> None:
    """Validate one path against prior names in O(path depth), not O(file count)."""

    canonical = _validate_archive_path(name, require_canonical=True)
    key = canonical.casefold()
    if key in seen or key in ancestors:
        raise ValueError(f"archive contains colliding paths: {canonical}")
    parts = key.split("/")
    for index in range(1, len(parts)):
        parent = "/".join(parts[:index])
        if parent in seen:
            raise ValueError(f"archive contains colliding paths: {canonical}")
        ancestors.add(parent)
    seen.add(key)


def _validate_block_lengths(codec_id: int, raw_size: int, payload_size: int, *, version: int = VERSION) -> None:
    if codec_id == RAW_CODEC:
        if payload_size != raw_size:
            raise ValueError("RAW block payload length does not equal raw size")
    elif codec_id == RLE_CODEC:
        if payload_size < 2 or payload_size >= raw_size or payload_size % 2 != 0:
            raise ValueError("RLE block payload length is invalid")
    elif codec_id == LZ77_CODEC:
        if version < 2:
            raise ValueError("LZ77 block codec is not supported by S3C version 1")
        if raw_size < 4 or payload_size < 1 or payload_size >= raw_size:
            raise ValueError("LZ77 block payload length is invalid")
    elif codec_id == 3:
        if version < VERSION_V3:
            raise ValueError("LZ Extended block codec is only supported by S3C version 3")
        if raw_size < 4 or payload_size < 1 or payload_size >= raw_size:
            raise ValueError("LZ Extended block payload length is invalid")
    else:
        raise ValueError(f"unsupported block codec id {codec_id}")


class _DefaultArchiveDecoder:
    """Decode V1/V2 through the legacy codec and every V3 codec natively."""

    def __init__(self) -> None:
        self._legacy: AdaptiveS3Codec | None = None
        self._native = None
        self._version: int | None = None

    def set_version(self, version: int) -> None:
        self._version = version

    def decode_block(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        if self._version != VERSION_V3 and codec_id != 3:
            if self._legacy is None:
                self._legacy = AdaptiveS3Codec(max_block_bytes=MAX_BLOCK_BYTES)
            return self._legacy.decode_block(codec_id, payload, expected_length)
        if self._native is None:
            from .native_engine import NativeS3Codec

            self._native = NativeS3Codec(max_block_bytes=MAX_BLOCK_BYTES)
        return self._native.decode_block(codec_id, payload, expected_length)


def _default_decoder() -> _DefaultArchiveDecoder:
    return _DefaultArchiveDecoder()


def _read_exact(stream: BinaryIO, count: int, label: str) -> bytes:
    if count < 0:
        raise ValueError(f"negative byte count while reading {label}")
    data = stream.read(count)
    if len(data) != count:
        raise ValueError(f"truncated S3C {label}")
    return data


def _skip_exact(stream: BinaryIO, count: int, label: str) -> None:
    remaining = count
    while remaining:
        piece = stream.read(min(remaining, 1024 * 1024))
        if not piece:
            raise ValueError(f"truncated S3C {label}")
        remaining -= len(piece)


def _safe_target(root: Path, archive_name: str) -> Path:
    target = root.joinpath(*PurePosixPath(archive_name).parts)
    _assert_contained(root, target)
    return target


def _assert_contained(root: Path, target: Path) -> None:
    """Check lexical containment and reject symlinked parent components.

    Callers pass the already-resolved extraction root and a path assembled from
    a validated archive name. Walking only the parents avoids resolving the
    same root and target through the filesystem for every archived file.
    """

    try:
        relative = target.relative_to(root)
    except ValueError:
        raise ValueError(f"extraction path escapes destination: {target}")
    parent = root
    for component in relative.parts[:-1]:
        parent = parent / component
        try:
            metadata = parent.lstat()
        except FileNotFoundError:
            break
        if stat.S_ISLNK(metadata.st_mode):
            raise ValueError(f"extraction path contains a symbolic-link directory: {parent}")
        if not stat.S_ISDIR(metadata.st_mode):
            raise NotADirectoryError(f"extraction parent is not a directory: {parent}")


def _preflight_destinations(root: Path, entries: Iterable[ArchiveEntry], *, force: bool) -> None:
    for entry in entries:
        target = _safe_target(root, entry.path)
        parent = target.parent
        parent.mkdir(parents=True, exist_ok=True)
        _assert_contained(root, target)
        if target.exists():
            if target.is_dir():
                raise IsADirectoryError(f"extraction target is a directory: {target}")
            if not force:
                raise FileExistsError(f"extraction would overwrite existing file: {target}")
