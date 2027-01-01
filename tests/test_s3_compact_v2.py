from __future__ import annotations

import hashlib
from pathlib import Path
import random
import struct
import zlib

import pytest

from s3_compact.archive import (
    BLOCK_HEADER,
    ENTRY_HEADER,
    HEADER,
    MAGIC,
    VERSION,
    compress_path,
    extract_archive,
    list_archive,
    test_archive as verify_archive,
)
from s3_compact.codec import (
    AdaptiveS3Codec,
    CodecError,
    LZ77S3Codec,
    LZ77_CODEC,
    RAW_CODEC,
    RLE_CODEC,
    S3Codec,
)


def _python_lz77_decode(tokens: bytes, expected_length: int) -> bytes:
    output = bytearray()
    cursor = 0
    while cursor < len(tokens):
        control = tokens[cursor]
        cursor += 1
        if control < 128:
            length = control + 1
            if cursor + length > len(tokens) or len(output) + length > expected_length:
                raise ValueError("invalid literal token")
            output.extend(tokens[cursor : cursor + length])
            cursor += length
            continue
        length = control - 125
        if cursor >= len(tokens):
            raise ValueError("truncated match token")
        distance = tokens[cursor]
        cursor += 1
        if not 1 <= distance <= min(255, len(output)) or len(output) + length > expected_length:
            raise ValueError("invalid match token")
        for _ in range(length):
            output.append(output[-distance])
    if len(output) != expected_length:
        raise ValueError("wrong LZ77 output length")
    return bytes(output)


def test_s3_lz77_roundtrip_and_python_decoder_agree() -> None:
    codec = AdaptiveS3Codec(window_size=64, analysis_limit=2048)
    randomizer = random.Random(0x533343)
    samples = (
        b"",
        b"A",
        b"ABC",
        bytes(range(256)),
        b"A" * 300,
        b"ABCD" * 40,
        b"north,temperature,23.5\n" * 16,
        bytes(randomizer.randrange(256) for _ in range(128)),
    )
    seen_lz77 = False
    for raw in samples:
        codec_id, payload = codec.encode_block(raw)
        assert codec.decode_block(codec_id, payload, len(raw)) == raw
        if codec_id == LZ77_CODEC:
            seen_lz77 = True
            assert _python_lz77_decode(payload, len(raw)) == raw
        elif codec_id == RAW_CODEC:
            assert payload == raw
    assert seen_lz77


def test_lz77_encoder_honors_window_and_analysis_bounds() -> None:
    codec = AdaptiveS3Codec(window_size=8, analysis_limit=128, max_block_bytes=1024)
    raw = b"abcdefgh" + b"abcdefgh" * 8
    codec_id, payload = codec.encode_block(raw)
    assert codec_id == LZ77_CODEC
    assert codec.decode_block(codec_id, payload, len(raw)) == raw
    assert codec.encode_block(b"A" * 129) == (RAW_CODEC, b"A" * 129)
    with pytest.raises(ValueError, match="window size"):
        AdaptiveS3Codec(window_size=256)
    with pytest.raises(ValueError, match="analysis limit"):
        AdaptiveS3Codec(analysis_limit=0)


@pytest.mark.parametrize(
    "tokens,expected_length",
    (
        (b"\x80\x01", 4),  # distance before any literal
        (b"\x80", 4),  # missing distance byte
        (b"\x00A\x80\x00", 5),  # zero distance
        (b"\x00A\xff\x01", 5),  # match expands past the declared result
        (b"\x7fAB", 4),  # literal token is truncated
        (b"\x00A", 4),  # output is shorter than declared
    ),
)
def test_lz77_decoder_rejects_invalid_references_and_lengths(tokens: bytes, expected_length: int) -> None:
    codec = AdaptiveS3Codec(analysis_limit=128)
    with pytest.raises(CodecError, match="rejected"):
        codec.decode_block(LZ77_CODEC, tokens, expected_length)


def test_lz77_valid_overlapping_match_decodes_exactly() -> None:
    codec = AdaptiveS3Codec(analysis_limit=128)
    tokens = bytes((0, ord("A"), 130, 1))  # literal A, then 5-byte distance-1 match
    assert codec.decode_block(LZ77_CODEC, tokens, 6) == b"AAAAAA"
    assert _python_lz77_decode(tokens, 6) == b"AAAAAA"


def test_lz77_maximum_match_length_roundtrips() -> None:
    codec = LZ77S3Codec(window_size=255, analysis_limit=256)
    codec_id, payload = codec.encode_block(b"A" * 131)
    assert codec_id == LZ77_CODEC
    assert payload[:4] == bytes((0, ord("A"), 255, 1))
    assert codec.decode_block(codec_id, payload, 131) == b"A" * 131


def test_v2_archive_uses_codec_id_2_and_roundtrips(tmp_path: Path) -> None:
    source = tmp_path / "periodic.bin"
    source.write_bytes(b"ABCD" * 100)
    archive, _ = compress_path(source, block_size=256)
    header = HEADER.unpack_from(archive.read_bytes())
    assert header[1] == VERSION == 2
    data = archive.read_bytes()
    path_length = ENTRY_HEADER.unpack_from(data, HEADER.size)[0]
    first_block = HEADER.size + ENTRY_HEADER.size + path_length
    codec_id = BLOCK_HEADER.unpack_from(data, first_block)[0]
    assert codec_id == LZ77_CODEC
    assert verify_archive(archive)[0].size == source.stat().st_size
    destination, _ = extract_archive(archive, tmp_path / "restored")
    assert (destination / source.name).read_bytes() == source.read_bytes()


def test_v1_fixture_remains_readable_and_v1_rejects_codec_id_2(tmp_path: Path) -> None:
    fixture_dir = Path(__file__).parent / "fixtures" / "s3_compact"
    fixture = fixture_dir / "v1-sample.s3c"
    expected = (fixture_dir / "v1-sample.bin").read_bytes()
    assert expected == b"A" * 64
    assert HEADER.unpack_from(fixture.read_bytes())[1] == 1
    assert verify_archive(fixture)[0].size == len(expected)
    destination, _ = extract_archive(fixture, tmp_path / "v1-out")
    assert (destination / "v1-sample.bin").read_bytes() == expected

    raw = b"AAAA"
    path = b"x"
    v1_lz = (
        HEADER.pack(MAGIC, 1, 0, 1)
        + ENTRY_HEADER.pack(1, 0, len(raw), len(raw), 1, hashlib.sha256(raw).digest())
        + path
        + BLOCK_HEADER.pack(LZ77_CODEC, 0, 0, len(raw), 4, zlib.crc32(raw))
        + bytes((0, ord("A"), 128, 1))
    )
    malformed = tmp_path / "v1-lz.s3c"
    malformed.write_bytes(v1_lz)
    with pytest.raises(ValueError, match="not supported by S3C version 1"):
        list_archive(malformed)


def test_v1_codec_remains_available_as_rle_baseline() -> None:
    codec = S3Codec()
    codec_id, payload = codec.encode_block(b"Q" * 300)
    assert codec_id == RLE_CODEC
    assert codec.decode_block(codec_id, payload, 300) == b"Q" * 300


def test_bounded_deterministic_lz77_decoder_fuzz() -> None:
    codec = AdaptiveS3Codec(analysis_limit=128)
    randomizer = random.Random(0x4C5A3737)
    for _ in range(64):
        expected_length = randomizer.randint(4, 96)
        payload_length = randomizer.randint(1, min(24, expected_length - 1))
        payload = bytes(randomizer.randrange(256) for _ in range(payload_length))
        try:
            decoded = codec.decode_block(LZ77_CODEC, payload, expected_length)
        except CodecError:
            continue
        assert len(decoded) == expected_length
