from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import platform
import sys

import pytest

from s3_compact.hybrid_experiment import NativeS3Huffman


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="native S3 Huffman cache test requires Linux x86-64",
)


def test_huffman_artifact_is_reused_across_instances(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("S3_COMPACT_NATIVE_CACHE_DIR", str(tmp_path / "native-cache"))
    monkeypatch.setenv("S3_COMPACT_NATIVE_CACHE", "1")

    cold = NativeS3Huffman()
    sample = (b"s3 compact v6 reusable huffman workspace " * 32) + bytes(range(64))
    encoded = cold.encode(sample)
    assert encoded is not None
    assert cold.decode(encoded, len(sample)) == sample

    warm = NativeS3Huffman()
    assert warm.cache_hit is True
    assert warm.build_seconds == 0
    assert warm.encode(sample) == encoded
    assert warm.decode(encoded, len(sample)) == sample


def test_reused_huffman_workspace_is_safe_for_concurrent_calls() -> None:
    codec = NativeS3Huffman()
    samples = [
        (b"thread-%d: alpha beta gamma delta " % index) * (index + 8)
        for index in range(12)
    ]

    def roundtrip(sample: bytes) -> bool:
        encoded = codec.encode(sample)
        return encoded is not None and codec.decode(encoded, len(sample)) == sample

    with ThreadPoolExecutor(max_workers=6) as workers:
        assert all(workers.map(roundtrip, samples))
