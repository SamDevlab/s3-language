"""Fail-closed reader for verified S3 v2 local registry snapshots."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from ..compiler import load_compiler_module
from .archive import PackageArtifact, inspect_package_archive


MAX_ENVELOPE_BYTES = 2 * 1024 * 1024
MAX_TRUST_STORE_BYTES = 64 * 1024
MAX_TRUSTED_KEYS = 64


class PackageHubError(RuntimeError):
    pass


class PackageHub:
    """A verified local registry consumer; publishing is deliberately absent."""

    def __init__(self, root: str | Path, *, expected_origin: str, trust_store_path: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.expected_origin = expected_origin
        self._modules = _compiler_modules()
        self._trust = self._load_trust(Path(trust_store_path).expanduser().resolve())
        self._envelope = self._load_envelope()
        verifier = self._modules["package_signatures"].CryptographyEd25519Verifier()
        trust = self._modules["signed_registry_index"].SignedRegistryIndexTrust(
            self._trust, verifier, expected_origin=expected_origin,
        )
        verified = trust.verify_vetted(self._envelope)
        if verified.is_err:
            error = verified.error_or(None)
            raise PackageHubError(f"signed registry index rejected ({error.code.value}): {error.detail}")
        self.verified_index = verified.value_or(None)
        if self.verified_index is None:
            raise PackageHubError("registry verifier returned no verified index")
        try:
            self.client = self._modules["registry_v2"].RegistryV2Client.from_verified_index(
                self.root, self.verified_index,
            )
        except Exception as error:
            raise PackageHubError(f"verified registry index violates registry v2 contract: {str(error)[:512]}") from error

    @property
    def origin(self) -> str:
        return self.verified_index.envelope.origin

    @property
    def publisher(self) -> str:
        return self.verified_index.envelope.publisher

    @property
    def generation(self) -> int:
        return self.verified_index.envelope.generation

    def list(self) -> tuple[dict[str, object], ...]:
        packages = self.verified_index.document.get("packages", ())
        if not isinstance(packages, list):
            raise PackageHubError("verified registry package list is invalid")
        return tuple(dict(item) for item in packages)

    def search(self, query: str) -> tuple[dict[str, object], ...]:
        if not isinstance(query, str) or not query.strip():
            raise PackageHubError("search query must be non-empty")
        term = query.casefold()
        return tuple(
            item for item in self.list()
            if term in str(item.get("name", "")).casefold()
        )

    def resolve(self, name: str, version: str):
        try:
            return self.client.resolve(name, version)
        except Exception as error:
            raise PackageHubError(f"dependency resolution failed: {str(error)[:512]}") from error

    def lock(self, name: str, version: str) -> dict[str, object]:
        """Return a deterministic digest-pinned lock document for this snapshot."""

        resolution = self.resolve(name, version)
        payload: dict[str, object] = {
            "format": "s3.devplatform.registry-lock.v1",
            "registry_origin": self.origin,
            "registry_generation": self.generation,
            "registry_key_id": self.verified_index.envelope.key_id,
            "root": {"name": resolution.root.name, "version": resolution.root.version,
                     "sha256": resolution.root.sha256},
            "packages": [
                {"name": item.name, "version": item.version, "sha256": item.sha256}
                for item in resolution.packages
            ],
        }
        canonical = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
        payload["lock_sha256"] = hashlib.sha256(canonical).hexdigest()
        return payload

    def fetch(self, name: str, version: str, *, cache_dir: str | Path) -> tuple[Path, ...]:
        resolution = self.resolve(name, version)
        root = Path(cache_dir).expanduser().resolve()
        output: list[Path] = []
        for lock in resolution.packages:
            try:
                body = self.client.fetch(lock)
            except Exception as error:
                raise PackageHubError(f"verified package fetch failed: {str(error)[:512]}") from error
            output.append(_cache_object(root, lock.sha256, body))
        return tuple(output)

    def inspect(self, name: str, version: str) -> tuple[dict[str, object], PackageArtifact]:
        resolution = self.resolve(name, version)
        lock = resolution.root
        try:
            body = self.client.fetch(lock)
        except Exception as error:
            raise PackageHubError(f"package integrity verification failed: {str(error)[:512]}") from error
        artifact = inspect_package_archive(body, expected_name=lock.name, expected_version=lock.version)
        return ({"name": lock.name, "version": lock.version, "sha256": lock.sha256, "bytes": len(body)}, artifact)

    def load_sources(self, name: str, version: str, *, max_source_bytes: int = 256 * 1024) -> dict[str, str]:
        """Load a verified dependency closure into memory for the current compiler.

        This does not extract files or execute them. Logical paths include the
        package digest to avoid collisions between immutable package versions.
        Multi-module programs should declare explicit, unique S3 module names.
        """

        if isinstance(max_source_bytes, bool) or not isinstance(max_source_bytes, int) or max_source_bytes <= 0:
            raise PackageHubError("maximum package source size must be a positive integer")
        resolution = self.resolve(name, version)
        sources: dict[str, str] = {}
        total_bytes = 0
        for lock in resolution.packages:
            try:
                body = self.client.fetch(lock)
            except Exception as error:
                raise PackageHubError(f"verified package fetch failed: {str(error)[:512]}") from error
            artifact = inspect_package_archive(body, expected_name=lock.name, expected_version=lock.version)
            for relative_path, source in artifact.source_files:
                source_bytes = source.encode("utf-8")
                total_bytes += len(source_bytes)
                if total_bytes > max_source_bytes:
                    raise PackageHubError(f"resolved source closure exceeds {max_source_bytes} byte limit")
                logical_path = f"packages/p_{lock.sha256[:24]}/{relative_path}"
                if logical_path in sources:
                    raise PackageHubError("resolved package closure contains a duplicate logical source path")
                sources[logical_path] = source
        return dict(sorted(sources.items()))

    @staticmethod
    def resolve_workspace(workspace_root: str | Path, root_name: str):
        """Use the compiler's existing source/revision lock resolver for local workspaces."""

        root = Path(workspace_root).expanduser().absolute()
        if root.is_symlink() or not root.is_dir():
            raise PackageHubError("workspace root must be a real directory")
        resolved_root = root.resolve(strict=True)
        manifest_paths: list[Path] = []
        visited_directories = 0
        def walk_error(error: OSError) -> None:
            raise PackageHubError(f"workspace scan failed: {error}")
        for current, directories, filenames in os.walk(resolved_root, followlinks=False, onerror=walk_error):
            visited_directories += 1
            if visited_directories > 4096:
                raise PackageHubError("workspace directory scan exceeds 4096 entries")
            directories.sort()
            for directory in tuple(directories):
                if (Path(current) / directory).is_symlink():
                    raise PackageHubError("workspace symlink directories are forbidden")
            if "package.toml" in filenames:
                manifest_paths.append(Path(current) / "package.toml")
                if len(manifest_paths) > 512:
                    raise PackageHubError("workspace manifest count exceeds 512")
        manifest_paths.sort(key=lambda item: item.as_posix())
        if not manifest_paths or len(manifest_paths) > 512:
            raise PackageHubError("workspace manifest count is zero or exceeds 512")
        package_api = load_compiler_module("bootstrap.s3.package_dependencies")
        manifests = {}
        total_bytes = 0
        for path in sorted(manifest_paths, key=lambda item: item.as_posix()):
            if path.is_symlink() or not path.resolve().is_relative_to(resolved_root):
                raise PackageHubError("workspace package manifests may not be symlinks or escape the root")
            size = path.stat().st_size
            total_bytes += size
            if size > 1024 * 1024 or total_bytes > 8 * 1024 * 1024:
                raise PackageHubError("workspace manifests exceed configured size limits")
            try:
                manifest = package_api.parse_package_manifest(str(path))
            except Exception as error:
                raise PackageHubError(f"workspace package manifest rejected: {str(error)[:512]}") from error
            if manifest.name in manifests:
                raise PackageHubError(f"duplicate workspace package identity: {manifest.name}")
            manifests[manifest.name] = manifest
        try:
            return package_api.PackageLock.resolve(root_name, manifests)
        except Exception as error:
            raise PackageHubError(f"workspace dependency resolution failed: {str(error)[:512]}") from error

    def _load_trust(self, path: Path):
        signature_module = self._modules["package_signatures"]
        raw = _read_json(path, MAX_TRUST_STORE_BYTES)
        if not isinstance(raw, dict) or set(raw) != {"format", "keys"} or raw.get("format") != "s3.devplatform.trust.v1":
            raise PackageHubError("trust store format is invalid")
        entries = raw.get("keys")
        if not isinstance(entries, list) or not 0 < len(entries) <= MAX_TRUSTED_KEYS:
            raise PackageHubError("trust store key list is empty or exceeds its limit")
        store = signature_module.PublicTrustStore(max_keys=MAX_TRUSTED_KEYS)
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"key_id", "publisher", "public_key_base64"}:
                raise PackageHubError("trust store contains an invalid key record")
            try:
                key_bytes = base64.b64decode(entry["public_key_base64"], validate=True)
            except (ValueError, TypeError) as error:
                raise PackageHubError("trust store public key is not valid base64") from error
            result = store.add(signature_module.TrustedPublicKey(entry["key_id"], entry["publisher"], key_bytes))
            if result.is_err:
                raise PackageHubError(f"trust store key rejected: {result.error_or(None).detail}")
        return store

    def _load_envelope(self):
        index_module = self._modules["signed_registry_index"]
        raw = _read_json(self.root / "index.signed.json", MAX_ENVELOPE_BYTES)
        expected = {"format", "origin", "publisher", "key_id", "generation", "index_base64", "signature_base64"}
        if not isinstance(raw, dict) or set(raw) != expected or raw.get("format") != "s3.devplatform.signed-index-envelope.v1":
            raise PackageHubError("signed index envelope format is invalid")
        try:
            index_bytes = base64.b64decode(raw["index_base64"], validate=True)
            signature = base64.b64decode(raw["signature_base64"], validate=True)
        except (ValueError, TypeError) as error:
            raise PackageHubError("signed index envelope contains invalid base64") from error
        try:
            return index_module.SignedIndexEnvelope(
                raw["origin"], raw["publisher"], raw["key_id"], raw["generation"], index_bytes, signature,
            )
        except (TypeError, ValueError) as error:
            raise PackageHubError("signed index envelope fields are malformed") from error


def _compiler_modules() -> dict[str, Any]:
    return {
        name: load_compiler_module(f"bootstrap.s3.{name}")
        for name in ("package_signatures", "signed_registry_index", "registry_v2", "registry_security")
    }


def _read_json(path: Path, maximum: int) -> object:
    security = load_compiler_module("bootstrap.s3.registry_security")
    try:
        data = security.read_bounded_bytes(path, maximum, label="Package Hub metadata")
        return json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    except Exception as error:
        raise PackageHubError(f"could not read bounded Package Hub metadata: {str(error)[:512]}") from error


def _no_duplicate_keys(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise PackageHubError(f"duplicate metadata key: {key}")
        result[key] = value
    return result


def _cache_object(root: Path, digest: str, body: bytes) -> Path:
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise PackageHubError("registry returned an invalid package digest")
    if hashlib.sha256(body).hexdigest() != digest:
        raise PackageHubError("registry package bytes do not match the signed digest")
    root.mkdir(parents=True, exist_ok=True)
    destination = root / digest[:2] / digest
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise PackageHubError("content-addressed cache target is a symlink")
    if destination.exists():
        if destination.is_file() and _file_sha256(destination) == digest:
            return destination
        raise PackageHubError("existing content-addressed cache object is corrupt")
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=".s3hub-", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(64 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()
