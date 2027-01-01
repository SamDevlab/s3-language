from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import pytest

import s3_compact.archive as archive_module
from s3_compact.archive import (
    BLOCK_HEADER,
    ENTRY_HEADER,
    HEADER,
    VERSION_V3,
    compress_path,
    extract_archive,
    test_archive as verify_archive,
)
from s3_compact.codec import CodecError, RAW_CODEC
from s3_compact.native_engine import LZ_EXT_CODEC, NativeS3Codec, NativeS3Engine
from bootstrap.s3.host_services import HostExecutionContext
from bootstrap.s3.ir_emulator import SliceValue, _Cell, _execute_function
from bootstrap.s3.pipeline import compile_sources


pytestmark = pytest.mark.s3_native


@lru_cache(maxsize=1)
def _interpreted_native_rle():
    root = Path(__file__).resolve().parents[1] / "s3_compact"
    sources = {
        name: (root / name).read_text(encoding="utf-8")
        for name in ("native_api.s3", "native_rle.s3", "native_lz_extended.s3")
    }
    compilation = compile_sources(sources, "O0", entry_module="native_api")
    functions = {function.name: function for function in compilation.ir.functions}
    return compilation.ir, functions


def _interpret_native_rle_encode(raw: bytes) -> tuple[int, bytes]:
    module, functions = _interpreted_native_rle()
    input_cells = tuple(_Cell(value, initialized=True, mutable=False) for value in raw)
    output_cells = tuple(_Cell(0, initialized=True, mutable=True) for _ in range(len(raw) + 1))
    input_slice = SliceValue(input_cells, 0, len(input_cells), mutable=False)
    output_slice = SliceValue(output_cells, 0, len(output_cells), mutable=True)
    arguments = (
        input_slice,
        len(raw),
        output_slice,
        len(output_cells),
    )
    function_name = "__s3mod_native_api__s3_native_rle_encode"
    result_length = _execute_function(
        functions,
        functions[function_name],
        arguments,
        None,
        {item.id: item.value for item in module.static_strings},
        HostExecutionContext(),
    )
    packet = bytes(int(cell.value) for cell in output_cells[:result_length])
    return packet[0], packet[1:]


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"abcd",
        b"abcde" * 20,
        b"A" * 4096,
        bytes(range(256)) * 4,
        bytes(range(256)) + b"\x00\xff\x00\xff" * 40,
    ],
)
def test_native_codecs_roundtrip_binary_blocks(raw: bytes) -> None:
    engine = NativeS3Engine()
    for encode, decode in (
        (engine.encode_rle, engine.decode_rle),
        (engine.encode_lz_extended, engine.decode_lz_extended),
    ):
        codec_id, payload = encode(raw)
        assert decode(codec_id, payload, len(raw)) == raw
        if codec_id == RAW_CODEC:
            assert payload == raw


def test_native_extended_lz_uses_distance_above_255() -> None:
    generator = random.Random(3309)
    prefix = bytes(generator.randrange(256) for _ in range(2048))
    raw = prefix * 2
    engine = NativeS3Engine()
    codec_id, payload = engine.encode_lz_extended(raw, window_size=65535, chain_limit=64)

    assert codec_id == LZ_EXT_CODEC
    cursor = 0
    distances: list[int] = []
    while cursor < len(payload):
        control = payload[cursor]
        cursor += 1
        if control < 128:
            cursor += control + 1
        else:
            distances.append(payload[cursor] | payload[cursor + 1] << 8)
            cursor += 2
    assert cursor == len(payload)
    assert max(distances) > 255
    assert engine.decode_lz_extended(codec_id, payload, len(raw)) == raw


def test_native_codec_profiles_and_repeated_calls() -> None:
    codec = NativeS3Codec(profile="extreme")
    assert codec.window_size == 65535
    assert codec.chain_limit > NativeS3Codec(profile="fast").chain_limit
    raw_blocks = [b"A" * 4096, b"abcd", bytes(range(256)) * 4] * 3
    for raw in raw_blocks:
        codec_id, payload = codec.encode_block(raw)
        assert codec.decode_block(codec_id, payload, len(raw)) == raw


def test_native_profiles_change_the_match_window_and_codec_choice() -> None:
    generator = random.Random(519)
    prefix = bytes(generator.randrange(256) for _ in range(8192))
    raw = prefix * 2
    fast = NativeS3Codec(profile="fast").encode_block_with_reason(raw)
    balanced = NativeS3Codec(profile="balanced").encode_block_with_reason(raw)
    assert fast.codec_id == RAW_CODEC
    assert balanced.codec_id == LZ_EXT_CODEC
    assert balanced.reason == "lz_extended_is_smallest_compressed_result"


def test_native_lz_fragmented_tokens_fit_the_worst_case_output_buffer() -> None:
    generator = random.Random(701)
    prefix = bytes(generator.randrange(256) for _ in range(32 * 1024))
    tail = bytes(generator.randrange(256) for _ in range(192 * 1024))
    raw = prefix + prefix + tail
    engine = NativeS3Engine()
    codec_id, payload = engine.encode_lz_extended(raw, window_size=4096, chain_limit=4)
    assert engine.decode_lz_extended(codec_id, payload, len(raw)) == raw


@pytest.mark.parametrize("raw", [b"A" * 512, bytes(range(256)) * 4, b"abcd"])
def test_interpreted_and_native_s3_rle_outputs_match(raw: bytes) -> None:
    native = NativeS3Engine().encode_rle(raw)
    assert _interpret_native_rle_encode(raw) == native


def test_native_decoder_rejects_truncated_and_wrong_codec_payloads() -> None:
    engine = NativeS3Engine()
    with pytest.raises(CodecError):
        engine.decode_lz_extended(LZ_EXT_CODEC, b"\x80\x01", 8)
    with pytest.raises(CodecError):
        engine.decode_lz_extended(2, b"abcd", 4)
    for payload, raw_size in (
        (b"\x80\x00\x00", 4),
        (b"\xff\x01\x00", 4),
        (b"\x7f", 8),
        (b"\x00", 1),
    ):
        with pytest.raises(CodecError):
            engine.decode_lz_extended(LZ_EXT_CODEC, payload, raw_size)


def test_native_decoder_deterministic_bounded_fuzz() -> None:
    engine = NativeS3Engine()
    generator = random.Random(0x5333)
    for _ in range(64):
        payload = bytes(generator.randrange(256) for _ in range(generator.randrange(0, 33)))
        expected_length = generator.randrange(4, 129)
        try:
            decoded = engine.decode_lz_extended(LZ_EXT_CODEC, payload, expected_length)
        except CodecError:
            continue
        assert len(decoded) == expected_length


def test_v3_archive_roundtrip_uses_codec_id_3_and_streamed_blocks(tmp_path) -> None:
    generator = random.Random(901)
    prefix = bytes(generator.randrange(256) for _ in range(2048))
    raw = prefix * 2 + b"\x00\xff" * 1024
    source = tmp_path / "real-binary.dat"
    source.write_bytes(raw)
    decisions = []
    archive, entries = compress_path(
        source,
        tmp_path / "real-binary.s3c",
        block_size=8192,
        codec=NativeS3Codec(profile="extreme"),
        decision_callback=decisions.append,
    )

    assert entries[0].size == len(raw)
    assert len(decisions) == 1
    assert decisions[0].codec_id == LZ_EXT_CODEC
    assert decisions[0].reason == "lz_extended_is_smallest_compressed_result"
    archive_bytes = archive.read_bytes()
    assert HEADER.unpack_from(archive_bytes)[1] == VERSION_V3
    path_length = ENTRY_HEADER.unpack_from(archive_bytes, HEADER.size)[0]
    block_offset = HEADER.size + ENTRY_HEADER.size + path_length
    assert BLOCK_HEADER.unpack_from(archive_bytes, block_offset)[0] == LZ_EXT_CODEC
    decoded_entries = verify_archive(archive)
    assert decoded_entries[0].sha256 == entries[0].sha256
    output, _ = extract_archive(archive, tmp_path / "restored")
    assert (output / source.name).read_bytes() == raw


def test_v2_writer_cannot_emit_extended_lz_codec(tmp_path) -> None:
    class InvalidV2Codec:
        def encode_block(self, raw: bytes) -> tuple[int, bytes]:
            return LZ_EXT_CODEC, b"x"

    source = tmp_path / "input.bin"
    source.write_bytes(b"\x00" * 8)
    with pytest.raises(ValueError, match="only supported by S3C version 3"):
        compress_path(source, tmp_path / "invalid.s3c", codec=InvalidV2Codec())
    assert not (tmp_path / "invalid.s3c").exists()


def test_v3_raw_blocks_also_decode_through_the_native_backend(tmp_path, monkeypatch) -> None:
    generator = random.Random(711)
    raw = bytes(generator.randrange(256) for _ in range(8192))
    source = tmp_path / "incompressible.bin"
    source.write_bytes(raw)
    decisions = []
    archive, _ = compress_path(
        source,
        tmp_path / "incompressible.s3c",
        block_size=len(raw),
        codec=NativeS3Codec(profile="fast"),
        decision_callback=decisions.append,
    )
    archive_bytes = archive.read_bytes()
    path_length = ENTRY_HEADER.unpack_from(archive_bytes, HEADER.size)[0]
    block_offset = HEADER.size + ENTRY_HEADER.size + path_length
    assert BLOCK_HEADER.unpack_from(archive_bytes, block_offset)[0] == RAW_CODEC
    assert decisions[0].reason == "high_entropy_sample_predicts_no_gain"

    def legacy_codec_must_not_be_constructed(**_kwargs):
        raise AssertionError("V3 decoding must not initialize the interpreted codec")

    monkeypatch.setattr(archive_module, "AdaptiveS3Codec", legacy_codec_must_not_be_constructed)
    assert verify_archive(archive)[0].size == len(raw)
    output, _ = extract_archive(archive, tmp_path / "raw-restored")
    assert (output / source.name).read_bytes() == raw


def test_v2_header_stays_the_default_for_interpreted_writer(tmp_path) -> None:
    source = tmp_path / "legacy.bin"
    source.write_bytes(b"A" * 64)
    archive, _ = compress_path(source)
    assert HEADER.unpack_from(archive.read_bytes())[1] == 2
