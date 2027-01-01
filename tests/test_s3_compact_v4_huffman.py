from __future__ import annotations

import platform
from pathlib import Path
import random
import runpy
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "benchmarks" / "s3-compact-v4" / "huffman_native_probe.py"
pytestmark = [
    pytest.mark.s3_native,
    pytest.mark.skipif(
        sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"},
        reason="native S3 Huffman probe requires Linux x86-64",
    ),
]


def test_native_huffman_general_alphabet_and_malformed_data() -> None:
    namespace = runpy.run_path(str(PROBE))
    result = namespace["run"]()

    assert result["scope"] == "general byte alphabets up to 256 symbols; max code length 15"
    checks = result["results"]
    assert checks["empty"]["roundtrip"] is True
    assert checks["single_odd_symbol"]["roundtrip"] is True
    assert checks["single_symbol"]["roundtrip"] is True
    assert checks["two_symbols_balanced"]["roundtrip"] is True
    assert checks["two_symbols_skewed"]["roundtrip"] is True
    assert checks["three_symbols"]["roundtrip"] is True
    assert checks["binary_extremes"]["roundtrip"] is True
    assert checks["text_and_code_like"]["roundtrip"] is True
    assert checks["all_256_byte_values"]["roundtrip"] is True
    assert checks["oversubscribed_table_rejected"] is True
    assert checks["incomplete_table_rejected"] is True
    assert checks["unordered_table_rejected"] is True
    assert checks["duplicate_table_rejected"] is True
    assert checks["overlong_code_rejected"] is True
    assert checks["truncated_table_rejected"] is True
    assert checks["nonzero_padding_rejected"] is True
    assert checks["truncated_stream_rejected"] is True
    assert checks["trailing_bytes_rejected"] is True
    assert checks["depth_over_15_returns_fallback"] is True


def test_native_huffman_deterministic_roundtrips_and_bounded_malformed_inputs() -> None:
    namespace = runpy.run_path(str(PROBE))
    engine = namespace["NativeHuffmanProbe"]()
    random_source = random.Random(0x5304)

    for _ in range(32):
        raw = random_source.randbytes(random_source.randrange(0, 4097))
        first_length, first_payload = engine.encode_bytes(raw)
        second_length, second_payload = engine.encode_bytes(raw)
        assert first_payload == second_payload
        assert first_length == second_length == len(first_payload)
        assert engine.decode_bytes(first_payload, len(raw)) == raw

    for _ in range(256):
        payload = random_source.randbytes(random_source.randrange(0, 65))
        expected_length = random_source.randrange(0, 1025)
        try:
            decoded = engine.decode_bytes(payload, expected_length)
        except ValueError:
            continue
        assert len(decoded) == expected_length
