from __future__ import annotations

import platform
import random
import struct
import sys

import pytest

from s3_compact.codec import CodecError
from s3_compact.hybrid_experiment import NativeS3Huffman


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="native S3 Huffman experiment requires Linux x86-64",
)


def _reference_decode(payload: bytes) -> bytes:
    raw_length, bit_count, symbol_count = struct.unpack_from("<IIH", payload)
    table_end = 10 + symbol_count * 2
    table = [
        (payload[offset], payload[offset + 1])
        for offset in range(10, table_end, 2)
    ]
    assert len(payload) - table_end == (bit_count + 7) // 8

    symbols_by_code: dict[tuple[int, int], int] = {}
    current_code = 0
    previous_length = 0
    for symbol, code_length in sorted(table, key=lambda entry: (entry[1], entry[0])):
        current_code <<= code_length - previous_length
        symbols_by_code[(code_length, current_code)] = symbol
        current_code += 1
        previous_length = code_length

    output = bytearray()
    code = 0
    code_length = 0
    for bit_index in range(bit_count):
        byte = payload[table_end + bit_index // 8]
        bit = (byte >> (7 - bit_index % 8)) & 1
        code = (code << 1) | bit
        code_length += 1
        symbol = symbols_by_code.get((code_length, code))
        if symbol is not None:
            output.append(symbol)
            code = 0
            code_length = 0
    assert code_length == 0
    assert len(output) == raw_length
    return bytes(output)


@pytest.fixture(scope="module")
def codec() -> NativeS3Huffman:
    return NativeS3Huffman()


def _long_code_sample() -> bytes:
    frequencies = [1, 1]
    while len(frequencies) < 16:
        frequencies.append(frequencies[-1] + frequencies[-2])
    return b"".join(bytes((symbol,)) * count for symbol, count in enumerate(frequencies))


def test_prefix_table_roundtrips_short_and_long_code_fixtures(codec: NativeS3Huffman) -> None:
    generator = random.Random(0x7C0DEC)
    inputs = [
        b"A" * 8192,
        bytes(range(16)) * 4096,
        _long_code_sample(),
        generator.randbytes(8192),
    ]
    for raw in inputs:
        payload = codec.encode(raw)
        assert payload is not None
        assert codec.decode(payload, len(raw)) == raw
        assert _reference_decode(payload) == raw

    long_payload = codec.encode(_long_code_sample())
    assert long_payload is not None
    table_count = struct.unpack_from("<H", long_payload, 8)[0]
    code_lengths = [long_payload[offset + 1] for offset in range(10, 10 + table_count * 2, 2)]
    assert max(code_lengths) > 8


def test_v5_encoded_payload_remains_decodable(codec: NativeS3Huffman) -> None:
    # Frozen output from the V5 decoder/encoder for a 206-byte sample.
    payload = bytes.fromhex(
        "ce00000085010000100020073507410142034302"
        "560761076207630769066c076d076f0770077406"
        "790600000000000000000000000000000000d6b5"
        "ad6b5ad6b5ad6b5ad6b5ad6b5ad6b5ad6b5e3bf6"
        "f7fbefff3cf1eb8f9c73d0"
    )
    raw = b"A" * 128 + b"BC" * 31 + b"V5 compatibility"
    assert len(raw) == 206
    assert codec.decode(payload, len(raw)) == raw
    assert _reference_decode(payload) == raw


def test_prefix_table_decoder_rejects_malformed_headers_tables_and_padding(codec: NativeS3Huffman) -> None:
    raw = b"AB" * 64 + b"A"
    valid = codec.encode(raw)
    assert valid is not None

    with pytest.raises(CodecError, match="rejected"):
        codec.decode(valid[:-1], len(raw))

    duplicate_symbol = bytearray(valid)
    duplicate_symbol[12] = duplicate_symbol[10]
    with pytest.raises(CodecError, match="rejected"):
        codec.decode(bytes(duplicate_symbol), len(raw))

    invalid_code_length = bytearray(valid)
    invalid_code_length[11] = 16
    with pytest.raises(CodecError, match="rejected"):
        codec.decode(bytes(invalid_code_length), len(raw))

    bad_padding = bytearray(valid)
    bad_padding[-1] |= 1
    with pytest.raises(CodecError, match="rejected"):
        codec.decode(bytes(bad_padding), len(raw))
