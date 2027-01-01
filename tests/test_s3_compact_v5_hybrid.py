from __future__ import annotations

import platform
import random
import struct
import sys

import pytest

from s3_compact.codec import CodecError, MAX_BLOCK_BYTES, RAW_CODEC, RLE_CODEC
from s3_compact.native_engine import LZ_EXT_CODEC, NativeS3Engine
from s3_compact.hybrid_experiment import (
    EXPERIMENTAL_LZ_HUFFMAN_CODEC,
    HybridS3ExperimentalCodec,
)


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="native S3 hybrid experiment requires Linux x86-64",
)


def _python_huffman_decode(payload: bytes) -> bytes:
    """Small independent canonical decoder used only as a test oracle."""

    raw_length, bit_count, symbol_count = struct.unpack_from("<IIH", payload)
    table_end = 10 + symbol_count * 2
    table = [
        (payload[offset], payload[offset + 1])
        for offset in range(10, table_end, 2)
    ]
    bitstream = payload[table_end:]
    assert len(bitstream) == (bit_count + 7) // 8

    code_by_length: dict[tuple[int, int], int] = {}
    current_code = 0
    previous_length = 0
    for symbol, code_length in sorted(table, key=lambda entry: (entry[1], entry[0])):
        current_code <<= code_length - previous_length
        code_by_length[(code_length, current_code)] = symbol
        current_code += 1
        previous_length = code_length

    output = bytearray()
    current_code = 0
    current_length = 0
    for bit_index in range(bit_count):
        byte = bitstream[bit_index // 8]
        bit = (byte >> (7 - bit_index % 8)) & 1
        current_code = (current_code << 1) | bit
        current_length += 1
        symbol = code_by_length.get((current_length, current_code))
        if symbol is not None:
            output.append(symbol)
            current_code = 0
            current_length = 0
    assert current_length == 0
    assert len(output) == raw_length
    return bytes(output)


@pytest.fixture(scope="module")
def codec() -> HybridS3ExperimentalCodec:
    return HybridS3ExperimentalCodec(max_block_bytes=MAX_BLOCK_BYTES)


def test_hybrid_block_roundtrips_and_is_deterministic(codec: HybridS3ExperimentalCodec) -> None:
    generator = random.Random(0x5635)
    inputs = [
        b"",
        b"A" * 8192,
        b"ABCD" * 1024,
        (b"user_id,status,region\n00042,active,north\n" * 96),
        generator.randbytes(8192),
        bytes(range(256)) * 32,
    ]
    for raw in inputs:
        first = codec.encode_block_with_reason(raw)
        second = codec.encode_block_with_reason(raw)
        assert (first.codec_id, first.payload, dict(first.candidate_sizes)) == (
            second.codec_id,
            second.payload,
            dict(second.candidate_sizes),
        )
        assert codec.decode_block(first.codec_id, first.payload, len(raw)) == raw
        assert first.codec_id in {RAW_CODEC, RLE_CODEC, LZ_EXT_CODEC, EXPERIMENTAL_LZ_HUFFMAN_CODEC}
        if first.codec_id == EXPERIMENTAL_LZ_HUFFMAN_CODEC:
            assert first.candidate_sizes["lz_huffman"] < first.candidate_sizes["lz_extended"]
            assert len(first.payload) == first.candidate_sizes["lz_huffman"]


def test_hybrid_is_selected_only_when_complete_huffman_payload_wins(codec: HybridS3ExperimentalCodec) -> None:
    raw = (
        b"static int process_record(const unsigned char *source, size_t length) { "
        b"return source[length ? length - 1 : 0]; }\n"
    ) * 100
    choice = codec.encode_block_with_reason(raw)

    assert choice.codec_id == EXPERIMENTAL_LZ_HUFFMAN_CODEC
    assert choice.reason == "lz_huffman_is_smallest_net_payload"
    assert choice.candidate_sizes["lz_huffman"] < choice.candidate_sizes["lz_extended"]
    assert choice.candidate_sizes["lz_huffman"] < choice.candidate_sizes["raw"]
    assert codec.decode_block(choice.codec_id, choice.payload, len(raw)) == raw


def test_huffman_roundtrip_differential_against_lz_extended_tokens(codec: HybridS3ExperimentalCodec) -> None:
    raw = (b"common-prefix: account=00001234; status=active; zone=west\n" * 128)
    engine = NativeS3Engine()
    lz_id, tokens = engine.encode_lz_extended(raw)
    assert lz_id == LZ_EXT_CODEC
    assert engine.decode_lz_extended(lz_id, tokens, len(raw)) == raw

    huffman = codec.huffman
    encoded = huffman.encode(tokens)
    assert encoded is not None
    decoded_tokens = huffman.decode(encoded, len(tokens))
    assert decoded_tokens == tokens
    assert _python_huffman_decode(encoded) == tokens
    assert engine.decode_lz_extended(lz_id, decoded_tokens, len(raw)) == raw


def test_huffman_deterministic_random_streams_match_reference_decoder(codec: HybridS3ExperimentalCodec) -> None:
    random_source = random.Random(0x8053)
    for _ in range(24):
        raw = random_source.randbytes(random_source.randrange(0, 2049))
        encoded = codec.huffman.encode(raw)
        assert encoded is not None
        assert codec.huffman.encode(raw) == encoded
        assert codec.huffman.decode(encoded, len(raw)) == raw
        assert _python_huffman_decode(encoded) == raw


def test_huffman_malformed_payloads_and_metadata_bounds_are_rejected(codec: HybridS3ExperimentalCodec) -> None:
    huffman = codec.huffman
    with pytest.raises(CodecError, match="shorter than its header"):
        huffman.decode(b"short", 0)

    valid = huffman.encode(b"ABABABAB" * 64)
    assert valid is not None
    with pytest.raises(CodecError, match="does not match"):
        huffman.decode(valid, 1)
    with pytest.raises(CodecError, match="rejected"):
        huffman.decode(valid[:-1], 512)
    with pytest.raises(CodecError, match="configured block limit"):
        huffman.decode(valid, MAX_BLOCK_BYTES + 1)

    random_source = random.Random(0xBAD503)
    for _ in range(256):
        malformed = random_source.randbytes(random_source.randrange(0, 65))
        expected = random_source.randrange(0, 1025)
        try:
            decoded = huffman.decode(malformed, expected)
        except CodecError:
            continue
        assert len(decoded) == expected


def test_hybrid_decoder_rejects_truncation_wrong_ids_and_oversized_blocks(codec: HybridS3ExperimentalCodec) -> None:
    with pytest.raises(CodecError, match="header"):
        codec.decode_block(EXPERIMENTAL_LZ_HUFFMAN_CODEC, b"tiny", 1024)
    with pytest.raises(CodecError, match="unknown experimental"):
        codec.decode_block(4, b"", 0)
    with pytest.raises(CodecError, match="configured block limit"):
        codec.decode_block(RAW_CODEC, b"x", MAX_BLOCK_BYTES + 1)
    with pytest.raises(CodecError, match="does not match"):
        codec.decode_block(RAW_CODEC, b"too long", 2)


def test_hybrid_encoder_rejects_oversized_input_and_invalid_tuning() -> None:
    with pytest.raises(ValueError, match="chain_limit"):
        HybridS3ExperimentalCodec(chain_limit=0)
    codec = HybridS3ExperimentalCodec(max_block_bytes=32)
    with pytest.raises(CodecError, match="configured block limit"):
        codec.encode_block(b"x" * 33)
