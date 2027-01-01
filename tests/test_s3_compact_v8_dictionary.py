from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import hmac
import platform
import random
import struct
import sys
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import NativeToolchain, generate_ffi_assembly
from bootstrap.s3.pipeline import compile_sources
from s3_compact.codec import CodecError


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="the isolated native S3 dictionary experiment requires Linux x86-64",
)


CODEC_ID = 0x81
MAGIC = b"S3D\x01"
RAW_MODE = 0
LZ_MODE = 1
MAX_HISTORY = 65_535
MAX_BLOCK = 1_048_576
HASH_SPACE = 65_536
CHECKPOINTS = (8, 16, 32, 64)
HEADER_PREFIX = struct.Struct("<4sBBHHHHII")
HEADER = struct.Struct("<4sBBHHHHII32s")
I64 = ctypes.c_int64
P_I16 = ctypes.POINTER(ctypes.c_int16)
P_I64 = ctypes.POINTER(ctypes.c_int64)


def _array_i16(data: bytes):
    result = (ctypes.c_int16 * max(1, len(data)))()
    for index, item in enumerate(data):
        result[index] = item
    return result


def _bytes_from_i16(values, length: int) -> bytes:
    result = bytearray(length)
    for index in range(length):
        value = int(values[index])
        if not 0 <= value <= 255:
            raise CodecError("S3 dictionary kernel returned an invalid byte")
        result[index] = value
    return bytes(result)


@pytest.fixture(scope="session")
def native_dictionary(tmp_path_factory):
    repository = Path(__file__).resolve().parents[1]
    source = (repository / "benchmarks" / "s3-compact-v8" / "dictionary" / "shared_dictionary.s3").read_text(encoding="utf-8")
    compilation = compile_sources(
        {"native_shared_dictionary.s3": source},
        "O0",
        entry_module="s3_compact_native_shared_dictionary",
    )
    if compilation.assembly is None:
        raise AssertionError("S3 dictionary module did not produce native assembly")
    assembly = generate_ffi_assembly(compilation.assembly, max_instructions=50_000_000_000)
    library_path = tmp_path_factory.mktemp("s3-dictionary-native") / "dictionary.so"
    NativeToolchain.detect().build_shared(assembly, library_path)
    library = ctypes.CDLL(str(library_path))

    encode = getattr(library, "__s3mod_s3_compact_native_shared_dictionary__s3_shared_dictionary_encode")
    encode.argtypes = [P_I16, I64, P_I16, I64, P_I64, I64]
    encode.restype = I64
    decode = getattr(library, "__s3mod_s3_compact_native_shared_dictionary__s3_shared_dictionary_decode")
    decode.argtypes = [P_I16, I64, P_I16, I64, P_I64, I64]
    decode.restype = I64
    return encode, decode


@dataclass(frozen=True, slots=True)
class DictionaryFrame:
    codec_id: int
    payload: bytes
    raw_length: int
    block_index: int
    checkpoint: bool


class NativeSharedDictionaryCodec:
    """Standalone V1 frame experiment; no S3C/S3SOLID integration."""

    def __init__(
        self,
        native_dictionary,
        *,
        history_limit: int = 32 * 1024,
        window_size: int | None = None,
        checkpoint_interval: int = 16,
        max_block_bytes: int = 64 * 1024,
        chain_limit: int = 8,
    ) -> None:
        if isinstance(history_limit, bool) or not isinstance(history_limit, int) or not 1 <= history_limit <= MAX_HISTORY:
            raise ValueError("history_limit must be in [1, 65,535]")
        if window_size is None:
            window_size = history_limit
        if isinstance(window_size, bool) or not isinstance(window_size, int) or not 1 <= window_size <= history_limit:
            raise ValueError("window_size must be in [1, history_limit]")
        if isinstance(checkpoint_interval, bool) or checkpoint_interval not in CHECKPOINTS:
            raise ValueError(f"checkpoint_interval must be one of {CHECKPOINTS}")
        if isinstance(max_block_bytes, bool) or not 1 <= max_block_bytes <= MAX_BLOCK - history_limit:
            raise ValueError("max_block_bytes plus history_limit must fit the 1 MiB native limit")
        if isinstance(chain_limit, bool) or not 1 <= chain_limit <= 128:
            raise ValueError("chain_limit must be in [1, 128]")
        self.encode_native, self.decode_native = native_dictionary[:2]
        self.history_limit = history_limit
        self.window_size = window_size
        self.checkpoint_interval = checkpoint_interval
        self.max_block_bytes = max_block_bytes
        self.chain_limit = chain_limit
        self.history = b""
        self.block_index = 0

    def encode_block(self, raw: bytes) -> DictionaryFrame:
        if not isinstance(raw, bytes):
            raise TypeError("raw block must be bytes")
        if len(raw) > self.max_block_bytes:
            raise CodecError("raw block exceeds configured limit")
        index = self.block_index
        checkpoint = index % self.checkpoint_interval == 0
        history = b"" if checkpoint else self.history[-self.history_limit:]
        combined = history + raw
        source = _array_i16(combined)
        output_capacity = max(3, 2 * len(raw) + 3)
        output = (ctypes.c_int16 * output_capacity)()
        scratch_length = HASH_SPACE + len(combined) + 3
        scratch = (ctypes.c_int64 * scratch_length)()
        scratch[0] = len(history)
        scratch[1] = self.window_size
        scratch[2] = self.chain_limit
        length = int(self.encode_native(source, len(combined), output, output_capacity, scratch, scratch_length))
        if not 1 <= length <= output_capacity:
            raise CodecError(f"native S3 dictionary encoder rejected block ({length})")
        mode = int(output[0])
        if mode not in (RAW_MODE, LZ_MODE):
            raise CodecError("native S3 dictionary encoder returned an unknown token mode")
        tokens = _bytes_from_i16(output[1:length], length - 1)
        if mode == RAW_MODE and len(tokens) != len(raw):
            raise CodecError("raw mode length mismatch")
        if mode == LZ_MODE and (not raw or len(tokens) >= len(raw)):
            raise CodecError("LZ mode is not smaller than the raw block")
        flags = 1 if checkpoint else 0
        prefix = HEADER_PREFIX.pack(
            MAGIC,
            flags,
            mode,
            len(history),
            self.history_limit,
            self.window_size,
            self.checkpoint_interval,
            len(raw),
            index,
        )
        digest = hashlib.sha256(prefix + raw).digest()
        self.history = (history + raw)[-self.history_limit:]
        self.block_index += 1
        return DictionaryFrame(CODEC_ID, prefix + digest + tokens, len(raw), index, checkpoint)

    def decode_block(self, frame: DictionaryFrame, expected_length: int | None = None) -> bytes:
        if frame.codec_id != CODEC_ID:
            raise CodecError("unknown dictionary codec ID")
        payload = frame.payload
        if len(payload) < HEADER.size:
            raise CodecError("short dictionary frame header")
        magic, flags, mode, history_length, history_limit, window, interval, raw_length, index, digest = HEADER.unpack_from(payload)
        if magic != MAGIC:
            raise CodecError("unsupported dictionary version")
        if flags & ~1 or mode not in (RAW_MODE, LZ_MODE):
            raise CodecError("invalid dictionary flags or mode")
        if index != self.block_index or frame.block_index != index:
            raise CodecError("dictionary block sequence mismatch")
        checkpoint = index % self.checkpoint_interval == 0
        if bool(flags & 1) != checkpoint or frame.checkpoint != checkpoint:
            raise CodecError("missing or unexpected checkpoint")
        if (history_limit, window, interval) != (self.history_limit, self.window_size, self.checkpoint_interval):
            raise CodecError("dictionary parameters do not match the decoder configuration")
        history = b"" if checkpoint else self.history[-self.history_limit:]
        if history_length != len(history):
            raise CodecError("required dictionary history is unavailable")
        if raw_length > self.max_block_bytes or len(history) + raw_length > MAX_BLOCK:
            raise CodecError("dictionary output exceeds configured limit")
        if expected_length is not None and expected_length != raw_length:
            raise CodecError("dictionary frame expected length mismatch")
        tokens = payload[HEADER.size:]
        if mode == RAW_MODE and len(tokens) != raw_length:
            raise CodecError("raw dictionary payload length mismatch")
        if mode == LZ_MODE and (raw_length == 0 or len(tokens) >= raw_length):
            raise CodecError("dictionary payload exceeds expansion limit")

        combined = history + tokens
        source = _array_i16(combined)
        output = (ctypes.c_int16 * max(1, raw_length))()
        scratch = (ctypes.c_int64 * 4)()
        scratch[0] = len(history)
        scratch[1] = mode
        scratch[2] = raw_length
        scratch[3] = self.window_size
        decoded = int(self.decode_native(source, len(combined), output, raw_length, scratch, 4))
        if decoded != raw_length:
            raise CodecError(f"native S3 dictionary decoder rejected block ({decoded})")
        raw = _bytes_from_i16(output, raw_length)
        actual_digest = hashlib.sha256(payload[:HEADER_PREFIX.size] + raw).digest()
        if not hmac.compare_digest(digest, actual_digest):
            raise CodecError("dictionary frame SHA-256 mismatch")
        self.history = (history + raw)[-self.history_limit:]
        self.block_index += 1
        return raw

    def seek_checkpoint(self, index: int) -> None:
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("checkpoint index must be non-negative")
        if index % self.checkpoint_interval:
            raise ValueError("random access must begin at a checkpoint")
        if self.block_index or self.history:
            raise CodecError("checkpoint seek requires a fresh decoder")
        self.block_index = index


def decode_range_from_checkpoint(
    native_dictionary,
    frames: list[DictionaryFrame],
    target_index: int,
    **configuration,
) -> tuple[bytes, int]:
    if not 0 <= target_index < len(frames):
        raise IndexError("target_index outside frame list")
    decoder = NativeSharedDictionaryCodec(native_dictionary, **configuration)
    start = target_index // decoder.checkpoint_interval * decoder.checkpoint_interval
    decoder.seek_checkpoint(start)
    target = b""
    visited = 0
    for index in range(start, target_index + 1):
        target = decoder.decode_block(frames[index], frames[index].raw_length)
        visited += 1
    return target, visited


def _repeated_blocks(count: int, size: int) -> list[bytes]:
    repeated = random.Random(0x8053).randbytes(size)
    return [
        repeated if index == 0 or index % 2 else random.Random(index + 1000).randbytes(size)
        for index in range(count)
    ]


@pytest.mark.parametrize("checkpoint", CHECKPOINTS)
def test_s3_native_cross_block_roundtrip_checkpoint_replay(native_dictionary, checkpoint: int) -> None:
    config = dict(
        history_limit=4096,
        checkpoint_interval=checkpoint,
        max_block_bytes=512,
        chain_limit=8,
    )
    encoder = NativeSharedDictionaryCodec(native_dictionary, **config)
    decoder = NativeSharedDictionaryCodec(native_dictionary, **config)
    raw_blocks = _repeated_blocks(checkpoint + 1, 512)
    frames = [encoder.encode_block(raw) for raw in raw_blocks]
    assert all(frame.codec_id == CODEC_ID for frame in frames)
    assert HEADER.unpack_from(frames[0].payload)[2] == RAW_MODE
    assert HEADER.unpack_from(frames[1].payload)[2] == LZ_MODE
    assert [frame.checkpoint for frame in frames] == [index % checkpoint == 0 for index in range(len(frames))]
    assert all(
        HEADER.unpack_from(frame.payload)[3] == 0
        for frame in frames
        if frame.checkpoint
    )
    for frame, expected in zip(frames, raw_blocks, strict=True):
        assert decoder.decode_block(frame, len(expected)) == expected

    target, visited = decode_range_from_checkpoint(
        native_dictionary,
        frames,
        checkpoint - 1,
        **config,
    )
    assert target == raw_blocks[checkpoint - 1]
    assert visited == checkpoint
    target, visited = decode_range_from_checkpoint(native_dictionary, frames, checkpoint, **config)
    assert target == raw_blocks[checkpoint]
    assert visited == 1


def test_s3_native_empty_and_incompressible_blocks_roundtrip(native_dictionary) -> None:
    config = dict(history_limit=4096, checkpoint_interval=8, max_block_bytes=512)
    encoder = NativeSharedDictionaryCodec(native_dictionary, **config)
    decoder = NativeSharedDictionaryCodec(native_dictionary, **config)
    raw_blocks = [b"", random.Random(0x81).randbytes(512)]
    frames = [encoder.encode_block(raw) for raw in raw_blocks]
    assert all(HEADER.unpack_from(frame.payload)[2] == RAW_MODE for frame in frames)
    assert [decoder.decode_block(frame, len(raw)) for frame, raw in zip(frames, raw_blocks, strict=True)] == raw_blocks


def test_s3_native_dictionary_corruption_is_rejected_before_return(native_dictionary) -> None:
    config = dict(history_limit=4096, checkpoint_interval=8, max_block_bytes=512, chain_limit=8)
    encoder = NativeSharedDictionaryCodec(native_dictionary, **config)
    frames = [encoder.encode_block(raw) for raw in _repeated_blocks(9, 512)]
    corrupted = bytearray(frames[4].payload)
    corrupted[HEADER_PREFIX.size] ^= 1
    bad = DictionaryFrame(
        frames[4].codec_id,
        bytes(corrupted),
        frames[4].raw_length,
        frames[4].block_index,
        frames[4].checkpoint,
    )

    decoder = NativeSharedDictionaryCodec(native_dictionary, **config)
    for frame in frames[:4]:
        decoder.decode_block(frame)
    with pytest.raises(CodecError, match="SHA-256"):
        decoder.decode_block(bad)
    assert decoder.block_index == 4

    replay = frames[:4] + [bad] + frames[5:]
    with pytest.raises(CodecError, match="SHA-256"):
        decode_range_from_checkpoint(native_dictionary, replay, 6, **config)


def test_s3_native_dictionary_invalid_distance_and_bounds(native_dictionary) -> None:
    config = dict(history_limit=4096, checkpoint_interval=8, max_block_bytes=512)
    decoder = NativeSharedDictionaryCodec(native_dictionary, **config)
    prefix = HEADER_PREFIX.pack(MAGIC, 1, LZ_MODE, 0, 4096, 4096, 8, 6, 0)
    malformed = prefix + bytes(32) + b"\x80\x01\x00"  # distance 1 with empty history/output
    frame = DictionaryFrame(CODEC_ID, malformed, 6, 0, True)
    with pytest.raises(CodecError, match="decoder rejected"):
        decoder.decode_block(frame)
    with pytest.raises(ValueError, match="65,535"):
        NativeSharedDictionaryCodec(native_dictionary, history_limit=65_536)
    with pytest.raises(ValueError, match="1 MiB"):
        NativeSharedDictionaryCodec(native_dictionary, history_limit=65_535, max_block_bytes=MAX_BLOCK)


def test_s3_comparison_boolean_semantics_are_recorded() -> None:
    # Execute through the repository's S3 compiler and emulator. Relational
    # operators return boolean trits (true=-1, false=0); <=> returns ordering.
    from bootstrap.s3.emulator import Emulator
    from bootstrap.s3.lexer import SyntaxMode
    from bootstrap.s3.pipeline import compile_source

    cases = {
        "2 < 3": -1,
        "2 > 3": 0,
        "3 > 2": -1,
        "2 <=> 3": -1,
        "2 <=> 2": 0,
        "3 <=> 2": 1,
    }
    for expression, expected in cases.items():
        compiled = compile_source(
            f"fn main() -> trit:\n    return {expression}\n",
            "O0",
            mode=SyntaxMode.V0_6,
        )
        assert Emulator(max_frames=32, max_instructions=10_000).execute(compiled.assembly) == expected
