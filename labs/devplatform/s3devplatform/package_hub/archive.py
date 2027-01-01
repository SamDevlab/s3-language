"""Bounded, non-extracting validation of source-package tar archives."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import tarfile
import tempfile
from typing import Any

from ..compiler import load_compiler_module


MAX_ARCHIVE_BYTES = 8 * 1024 * 1024
MAX_ARCHIVE_FILES = 512
MAX_MEMBER_BYTES = 2 * 1024 * 1024
MAX_TOTAL_UNCOMPRESSED_BYTES = 16 * 1024 * 1024


class PackageArchiveError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PackageArtifact:
    name: str
    version: str
    manifest_sha256: str
    source_paths: tuple[str, ...]
    total_source_bytes: int
    source_files: tuple[tuple[str, str], ...]

    @property
    def payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "manifest_sha256": self.manifest_sha256,
            "source_paths": list(self.source_paths),
            "total_source_bytes": self.total_source_bytes,
        }


def inspect_package_archive(body: bytes, *, expected_name: str, expected_version: str) -> PackageArtifact:
    if not isinstance(body, bytes) or not body or len(body) > MAX_ARCHIVE_BYTES:
        raise PackageArchiveError("package archive is empty or exceeds the compressed size limit")
    try:
        archive = tarfile.open(fileobj=io.BytesIO(body), mode="r:*")
    except (tarfile.TarError, OSError) as error:
        raise PackageArchiveError("package artifact is not a readable tar archive") from error
    with archive:
        members = archive.getmembers()
        if not members or len(members) > MAX_ARCHIVE_FILES:
            raise PackageArchiveError("package archive file count is invalid or exceeds limit")
        files: dict[str, bytes] = {}
        total = 0
        for member in members:
            name = _safe_member_name(member.name)
            if member.isdir():
                continue
            if not member.isfile():
                raise PackageArchiveError("symlinks, hardlinks, devices, and special archive members are forbidden")
            if name in files:
                raise PackageArchiveError("package archive contains a duplicate normalized path")
            if member.size < 0 or member.size > MAX_MEMBER_BYTES:
                raise PackageArchiveError("package archive member exceeds the per-file limit")
            total += member.size
            if total > MAX_TOTAL_UNCOMPRESSED_BYTES:
                raise PackageArchiveError("package archive exceeds the total uncompressed size limit")
            stream = archive.extractfile(member)
            if stream is None:
                raise PackageArchiveError("package archive member cannot be read")
            data = stream.read(member.size + 1)
            if len(data) != member.size:
                raise PackageArchiveError("package archive member size differs from its header")
            files[name] = data

    manifest_bytes = files.get("package.toml")
    if manifest_bytes is None:
        raise PackageArchiveError("package archive must contain package.toml at its root")
    manifest_parser = load_compiler_module("bootstrap.s3.package_dependencies").parse_package_manifest
    try:
        with tempfile.TemporaryDirectory(prefix="s3hub-manifest-") as temporary:
            manifest_path = Path(temporary) / "package.toml"
            manifest_path.write_bytes(manifest_bytes)
            manifest = manifest_parser(str(manifest_path))
    except Exception as error:
        raise PackageArchiveError(f"S3 package manifest is invalid: {str(error)[:512]}") from error
    if manifest.name != expected_name or manifest.version != expected_version:
        raise PackageArchiveError("package manifest identity differs from signed registry identity")
    source_paths = tuple(sorted(path for path in files if path.endswith(".s3")))
    if not source_paths:
        raise PackageArchiveError("package archive has no .s3 source files")
    try:
        source_files = tuple((path, files[path].decode("utf-8")) for path in source_paths)
    except UnicodeDecodeError as error:
        raise PackageArchiveError("package archive contains non-UTF-8 S3 source") from error
    import hashlib

    return PackageArtifact(
        name=manifest.name,
        version=manifest.version,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        source_paths=source_paths,
        total_source_bytes=sum(len(files[path]) for path in source_paths),
        source_files=source_files,
    )


def _safe_member_name(raw: str) -> str:
    if not isinstance(raw, str) or not raw or "\\" in raw or ":" in raw or "\x00" in raw:
        raise PackageArchiveError("package archive contains an invalid path")
    from pathlib import PurePosixPath

    path = PurePosixPath(raw)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise PackageArchiveError("package archive path traversal is forbidden")
    normalized = path.as_posix()
    if len(normalized) > 512:
        raise PackageArchiveError("package archive path exceeds the maximum length")
    return normalized
