from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from s3_compact.native_cache import NativeBuildCache


def _write_payload(path: Path, payload: bytes, calls: list[str]) -> None:
    calls.append("build")
    path.write_bytes(payload)


def test_fingerprint_is_deterministic_and_invalidates_on_change(tmp_path: Path) -> None:
    cache = NativeBuildCache(tmp_path / "cache")
    calls: list[str] = []

    first = cache.get_or_build(
        {"compiler": "cc-1", "flags": ["-O2", "-fPIC"]},
        lambda path: _write_payload(path, b"artifact-one", calls),
    )
    first_path = first.path
    assert first.cache_hit is False
    assert first_path.read_bytes() == b"artifact-one"

    again = cache.get_or_build(
        {"flags": ["-O2", "-fPIC"], "compiler": "cc-1"},
        lambda path: _write_payload(path, b"should-not-build", calls),
    )
    assert again.cache_hit is True
    assert again.path == first_path
    assert calls == ["build"]

    changed = cache.get_or_build(
        {"compiler": "cc-2", "flags": ["-O2", "-fPIC"]},
        lambda path: _write_payload(path, b"artifact-two", calls),
    )
    assert changed.cache_hit is False
    assert changed.path != first_path
    assert changed.path.read_bytes() == b"artifact-two"
    assert calls == ["build", "build"]


def test_corrupted_artifact_is_rebuilt(tmp_path: Path) -> None:
    cache = NativeBuildCache(tmp_path / "cache")
    calls: list[str] = []
    first = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"valid", calls))

    os.chmod(first.path.parent, 0o700)
    os.chmod(first.path, 0o600)
    first.path.write_bytes(b"tampered")

    rebuilt = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"rebuilt", calls))
    assert rebuilt.cache_hit is False
    assert rebuilt.path.read_bytes() == b"rebuilt"
    assert calls == ["build", "build"]


def test_missing_artifact_is_rebuilt(tmp_path: Path) -> None:
    cache = NativeBuildCache(tmp_path / "cache")
    calls: list[str] = []
    first = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"old", calls))
    first.path.unlink()

    rebuilt = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"new", calls))
    assert rebuilt.cache_hit is False
    assert rebuilt.path.read_bytes() == b"new"
    assert calls == ["build", "build"]


def test_validator_rejects_incompatible_cached_artifact(tmp_path: Path) -> None:
    cache = NativeBuildCache(tmp_path / "cache")
    calls: list[str] = []

    def accepts_v1(path: Path) -> None:
        if path.read_bytes() != b"version-one":
            raise ValueError("artifact is incompatible with ABI v1")

    first = cache.get_or_build(
        "fixed-input",
        lambda path: _write_payload(path, b"version-one", calls),
        validator=accepts_v1,
    )
    assert first.path.read_bytes() == b"version-one"

    def accepts_v2(path: Path) -> None:
        if path.read_bytes() != b"version-two":
            raise ValueError("artifact is incompatible with ABI v2")

    rebuilt = cache.get_or_build(
        "fixed-input",
        lambda path: _write_payload(path, b"version-two", calls),
        validator=accepts_v2,
    )
    assert rebuilt.cache_hit is False
    assert rebuilt.path.read_bytes() == b"version-two"
    assert calls == ["build", "build"]


def test_symlink_artifact_is_rejected_without_following_target(tmp_path: Path) -> None:
    cache = NativeBuildCache(tmp_path / "cache")
    calls: list[str] = []
    first = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"trusted", calls))
    target = tmp_path / "outside.so"
    target.write_bytes(b"do-not-touch")

    first.path.unlink()
    first.path.symlink_to(target)
    rebuilt = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"fresh", calls))

    assert rebuilt.cache_hit is False
    assert rebuilt.path.read_bytes() == b"fresh"
    assert target.read_bytes() == b"do-not-touch"
    assert calls == ["build", "build"]


def test_insecure_cache_permissions_fall_back_to_temporary_artifact(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache = NativeBuildCache(cache_dir)
    calls: list[str] = []
    initial = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"one", calls))
    os.chmod(cache_dir, 0o755)

    fallback_a = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"two", calls))
    fallback_b = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"three", calls))

    assert fallback_a.cache_hit is False
    assert fallback_b.cache_hit is False
    assert fallback_a._temporary_directory is not None
    assert fallback_b._temporary_directory is not None
    assert fallback_a.path.read_bytes() == b"two"
    assert fallback_b.path.read_bytes() == b"three"
    assert calls == ["build", "build", "build"]
    fallback_a.close()
    fallback_b.close()
    os.chmod(cache_dir, 0o700)
    assert initial.path.exists()


def test_explicit_clear_removes_artifacts_and_rebuilds(tmp_path: Path) -> None:
    cache = NativeBuildCache(tmp_path / "cache")
    calls: list[str] = []
    first = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"one", calls))
    assert cache.clear() is True
    assert not first.path.parent.exists()

    second = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"two", calls))
    assert second.cache_hit is False
    assert second.path.read_bytes() == b"two"
    assert calls == ["build", "build"]


def test_disabled_cache_builds_in_private_temporary_directory(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache = NativeBuildCache(cache_dir, enabled=False)
    calls: list[str] = []

    first = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"one", calls))
    second = cache.get_or_build("fingerprint", lambda path: _write_payload(path, b"two", calls))

    assert first.cache_hit is False and second.cache_hit is False
    assert first._temporary_directory is not None
    assert second._temporary_directory is not None
    assert not cache_dir.exists()
    first.close()
    second.close()


def test_native_builder_failure_is_not_retried_as_cache_fallback(tmp_path: Path) -> None:
    cache = NativeBuildCache(tmp_path / "cache")
    calls: list[str] = []

    def fail(_path: Path) -> None:
        calls.append("build")
        raise FileNotFoundError("compiler is unavailable")

    with pytest.raises(FileNotFoundError, match="compiler is unavailable"):
        cache.get_or_build("fingerprint", fail)
    assert calls == ["build"]


@pytest.mark.skipif(os.name != "posix", reason="cross-process flock test requires POSIX")
def test_two_processes_racing_build_one_artifact(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    count_path = tmp_path / "build-count"
    project_root = Path(__file__).resolve().parents[1]
    child = textwrap.dedent(
        """
        import sys
        import time
        from pathlib import Path
        from s3_compact.native_cache import NativeBuildCache

        cache_dir = Path(sys.argv[1])
        count_path = Path(sys.argv[2])
        cache = NativeBuildCache(cache_dir)

        def build(target):
            with count_path.open("ab") as counter:
                counter.write(b"x")
                counter.flush()
            time.sleep(0.25)
            target.write_bytes(b"one-native-artifact")

        with cache.get_or_build({"compiler": "same", "abi": 4}, build) as result:
            if result.path.read_bytes() != b"one-native-artifact":
                raise SystemExit("bad artifact")
        """
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", child, str(cache_dir), str(count_path)],
            cwd=project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    results = [process.communicate(timeout=10) + (process.returncode,) for process in processes]

    assert [result[2] for result in results] == [0, 0], results
    assert count_path.read_bytes() == b"x"
