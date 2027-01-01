"""Private, integrity-checked cache for compiled native artifacts.

The caller supplies a canonical fingerprint of every source, toolchain, ABI,
and flag that can affect its artifact. The cache deliberately does not infer
compiler state: incomplete fingerprints are an integration bug.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import Callable, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX hosts use the no-cache path
    fcntl = None  # type: ignore[assignment]


_CACHE_FORMAT = 1
_MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
_MAX_MANIFEST_BYTES = 16 * 1024
_SUFFIX_RE = re.compile(r"^\.[A-Za-z0-9][A-Za-z0-9._-]{0,15}$")
_KEY_RE = re.compile(r"^[0-9a-f]{64}$")


class NativeCacheError(RuntimeError):
    """A requested native artifact could not be built or validated."""


@dataclass(slots=True)
class CachedArtifact:
    """A verified artifact path; temporary fallback artifacts have an owner."""

    path: Path
    cache_hit: bool
    _temporary_directory: tempfile.TemporaryDirectory[str] | None = None

    def close(self) -> None:
        if self._temporary_directory is not None:
            self._temporary_directory.cleanup()
            self._temporary_directory = None

    def __enter__(self) -> "CachedArtifact":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def fingerprint_bytes(fingerprint: bytes | str | object) -> bytes:
    """Return a stable representation suitable for a cache key.

    Bytes are used verbatim; strings are UTF-8 encoded. Other JSON-compatible
    values are serialized with sorted keys and compact separators. Callers
    should include compiler versions, source digests, ABI, flags and platform.
    """

    if isinstance(fingerprint, bytes):
        return b"bytes\0" + fingerprint
    if isinstance(fingerprint, str):
        return b"utf8\0" + fingerprint.encode("utf-8")
    try:
        encoded = json.dumps(
            fingerprint,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise TypeError("fingerprint must be bytes, str, or JSON-serializable") from error
    return b"json\0" + encoded


class NativeBuildCache:
    """Build and reuse artifacts in a per-user, private, atomic cache.

    build(target) must create one regular file at the supplied target.
    validator(path) may raise if a new or cached artifact is incompatible.
    A failed or insecure cache is bypassed using a private temporary
    directory; cache failures do not cause unsafe loading.
    """

    def __init__(
        self,
        cache_dir: str | os.PathLike[str] | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self.cache_dir = (
            Path(cache_dir).expanduser().absolute()
            if cache_dir is not None
            else self.default_cache_dir().absolute()
        )
        self.enabled = enabled

    @staticmethod
    def default_cache_dir() -> Path:
        if os.name == "nt":
            base = os.environ.get("LOCALAPPDATA")
            parent = Path(base) if base else Path.home() / "AppData" / "Local"
        else:
            base = os.environ.get("XDG_CACHE_HOME")
            parent = Path(base) if base else Path.home() / ".cache"
        return parent / "s3-compact" / "native-v1"

    @staticmethod
    def key_for(fingerprint: bytes | str | object) -> str:
        digest = hashlib.sha256()
        digest.update(b"s3-compact-native-cache\0")
        digest.update(fingerprint_bytes(fingerprint))
        return digest.hexdigest()

    def get_or_build(
        self,
        fingerprint: bytes | str | object,
        build: Callable[[Path], object],
        *,
        suffix: str = ".so",
        validator: Callable[[Path], object] | None = None,
    ) -> CachedArtifact:
        if not _SUFFIX_RE.fullmatch(suffix):
            raise ValueError("suffix must be a short extension such as '.so'")
        if not callable(build):
            raise TypeError("build must be callable")
        if validator is not None and not callable(validator):
            raise TypeError("validator must be callable")

        key = self.key_for(fingerprint)
        if self.enabled and fcntl is not None and self._prepare_directory():
            build_started = False
            try:
                with self._namespace_lock(exclusive=False):
                    with self._key_lock(key):
                        cached = self._load_valid(key, suffix, validator)
                        if cached is not None:
                            return CachedArtifact(cached, cache_hit=True)
                        build_started = True
                        return self._build_cached(key, suffix, build, validator)
            except (OSError, NativeCacheError):
                if build_started:
                    raise
                # Cache use is optional. Any path/permission/lock failure falls
                # back to a private temporary artifact without trusting cache
                # contents.
                pass
        return self._build_temporary(build, suffix, validator)

    def clear(self) -> bool:
        """Remove cache entries in this namespace; return False if unsafe/unavailable."""

        if not self.enabled or fcntl is None or not self._prepare_directory():
            return False
        try:
            with self._namespace_lock(exclusive=True):
                for entry in self.cache_dir.iterdir():
                    if entry.name == ".namespace.lock":
                        continue
                    base_name = entry.name.removesuffix(".lock")
                    if _KEY_RE.fullmatch(base_name) or entry.name.startswith(".build-"):
                        _remove_path_safely(entry)
                return True
        except (OSError, NativeCacheError):
            return False

    def _prepare_directory(self) -> bool:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            info = self.cache_dir.lstat()
            if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
                return False
            if info.st_uid != os.geteuid():
                return False
            if info.st_mode & 0o7000:
                return False
            if stat.S_IMODE(info.st_mode) & 0o077:
                return False
            return True
        except (OSError, AttributeError):
            return False

    def _open_lock(self, path: Path) -> int:
        flags = os.O_CREAT | os.O_RDWR
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o600)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
            os.close(fd)
            raise NativeCacheError("cache lock is not a user-owned regular file")
        if stat.S_IMODE(info.st_mode) & 0o077:
            os.close(fd)
            raise NativeCacheError("cache lock permissions are not private")
        return fd

    @contextmanager
    def _namespace_lock(self, *, exclusive: bool) -> Iterator[None]:
        fd = self._open_lock(self.cache_dir / ".namespace.lock")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    @contextmanager
    def _key_lock(self, key: str) -> Iterator[None]:
        fd = self._open_lock(self.cache_dir / f"{key}.lock")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _load_valid(
        self,
        key: str,
        suffix: str,
        validator: Callable[[Path], object] | None,
    ) -> Path | None:
        directory = self.cache_dir / key
        if not _secure_directory(directory):
            if directory.exists() or directory.is_symlink():
                _remove_path_safely(directory)
            return None
        artifact = directory / f"artifact{suffix}"
        manifest_path = directory / "manifest.json"
        try:
            manifest_bytes = _read_secure_file(manifest_path, _MAX_MANIFEST_BYTES, readonly=True)
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            if (
                not isinstance(manifest, dict)
                or manifest.get("format") != _CACHE_FORMAT
                or manifest.get("key") != key
                or manifest.get("suffix") != suffix
                or type(manifest.get("size")) is not int
                or not isinstance(manifest.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", manifest["sha256"])
            ):
                raise NativeCacheError("cache manifest does not match requested artifact")
            artifact_bytes = _read_secure_file(artifact, _MAX_ARTIFACT_BYTES, readonly=True)
            if len(artifact_bytes) != manifest.get("size"):
                raise NativeCacheError("cached artifact size does not match manifest")
            if hashlib.sha256(artifact_bytes).hexdigest() != manifest.get("sha256"):
                raise NativeCacheError("cached artifact digest does not match manifest")
            if validator is not None:
                validator(artifact)
            return artifact
        except Exception:
            _remove_path_safely(directory)
            return None

    def _build_cached(
        self,
        key: str,
        suffix: str,
        build: Callable[[Path], object],
        validator: Callable[[Path], object] | None,
    ) -> CachedArtifact:
        final_dir = self.cache_dir / key
        temp_dir = Path(tempfile.mkdtemp(prefix=".build-", dir=self.cache_dir))
        os.chmod(temp_dir, 0o700)
        artifact = temp_dir / f"artifact{suffix}"
        try:
            build(artifact)
            _validate_built_file(artifact, max_bytes=_MAX_ARTIFACT_BYTES)
            if validator is not None:
                validator(artifact)
            artifact_bytes = artifact.read_bytes()
            digest = hashlib.sha256(artifact_bytes).hexdigest()
            os.chmod(artifact, 0o500)
            manifest = {
                "format": _CACHE_FORMAT,
                "key": key,
                "suffix": suffix,
                "sha256": digest,
                "size": len(artifact_bytes),
            }
            manifest_path = temp_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            os.chmod(manifest_path, 0o400)
            _fsync_file(artifact)
            _fsync_file(manifest_path)
            _fsync_directory(temp_dir)
            if final_dir.exists() or final_dir.is_symlink():
                _remove_path_safely(final_dir)
            os.replace(temp_dir, final_dir)
            _fsync_directory(self.cache_dir)
            return CachedArtifact(final_dir / artifact.name, cache_hit=False)
        except Exception:
            _remove_path_safely(temp_dir)
            raise

    @staticmethod
    def _build_temporary(
        build: Callable[[Path], object],
        suffix: str,
        validator: Callable[[Path], object] | None,
    ) -> CachedArtifact:
        temporary_directory = tempfile.TemporaryDirectory(prefix="s3-compact-native-")
        directory = Path(temporary_directory.name)
        try:
            os.chmod(directory, 0o700)
            artifact = directory / f"artifact{suffix}"
            build(artifact)
            _validate_built_file(artifact, max_bytes=_MAX_ARTIFACT_BYTES)
            if validator is not None:
                validator(artifact)
            return CachedArtifact(artifact, cache_hit=False, _temporary_directory=temporary_directory)
        except Exception:
            temporary_directory.cleanup()
            raise


def _secure_directory(path: Path) -> bool:
    try:
        info = path.lstat()
        return (
            stat.S_ISDIR(info.st_mode)
            and not stat.S_ISLNK(info.st_mode)
            and info.st_uid == os.geteuid()
            and stat.S_IMODE(info.st_mode) & 0o077 == 0
            and info.st_mode & 0o7000 == 0
        )
    except OSError:
        return False


def _read_secure_file(path: Path, max_bytes: int, *, readonly: bool) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o7000:
            raise NativeCacheError("cache content is not a user-owned regular file")
        mode = stat.S_IMODE(info.st_mode)
        if mode & 0o077 or info.st_mode & 0o7000 or (readonly and mode & 0o222):
            raise NativeCacheError("cache content permissions are unsafe")
        if info.st_size < 1 or info.st_size > max_bytes:
            raise NativeCacheError("cache content size is outside the allowed range")
        chunks = []
        remaining = max_bytes + 1
        while remaining:
            chunk = os.read(fd, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) != info.st_size or len(data) > max_bytes:
            raise NativeCacheError("cache content changed while being read")
        return data
    finally:
        os.close(fd)


def _validate_built_file(path: Path, *, max_bytes: int) -> None:
    try:
        info = path.lstat()
    except OSError as error:
        raise NativeCacheError("builder did not create its artifact") from error
    if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise NativeCacheError("builder output is not a regular file")
    if info.st_uid != os.geteuid() or not 1 <= info.st_size <= max_bytes:
        raise NativeCacheError("builder output has an invalid owner or size")


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _remove_path_safely(path: Path) -> None:
    """Remove a cache entry without ever traversing a symlink."""

    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        path.unlink()
    else:
        if info.st_uid != os.geteuid():
            raise NativeCacheError("refusing to remove a cache directory owned by another user")
        # rmtree does not follow symlinks; this cache tree is private to the
        # current uid and has only one expected artifact directory level.
        os.chmod(path, 0o700)
        shutil.rmtree(path)
