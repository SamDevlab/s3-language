"""Hosted bridge that invokes the S3 codec functions for each bounded block."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from bootstrap.s3.dynamic import DynamicBytes
from bootstrap.s3.host_services import HostExecutionContext
from bootstrap.s3.ir_emulator import (
    ReferenceValue,
    _Cell,
    _execute_function,
)
from bootstrap.s3.pipeline import compile_source


MAX_BLOCK_BYTES = 1_048_576
RAW_CODEC = 0
RLE_CODEC = 1
LZ77_CODEC = 2
DEFAULT_LZ77_WINDOW = 255
DEFAULT_ANALYSIS_LIMIT = 4096


class CodecError(ValueError):
    """Raised when the S3 codec rejects a block or emits an invalid packet."""


@lru_cache(maxsize=1)
def _compiled_codec():
    source = Path(__file__).with_name("rle.s3").read_text(encoding="utf-8")
    compilation = compile_source(source, optimization="O0")
    functions = {function.name: function for function in compilation.ir.functions}
    expected = {"s3c_encode_block", "s3c_decode_block"}
    missing = expected - functions.keys()
    if missing:
        raise RuntimeError(f"S3 codec source is missing functions: {sorted(missing)}")
    static_strings = {item.id: item.value for item in compilation.ir.static_strings}
    return compilation.ir, functions, static_strings


@lru_cache(maxsize=1)
def _compiled_lz77_codec():
    source = Path(__file__).with_name("lz77.s3").read_text(encoding="utf-8")
    compilation = compile_source(source, optimization="O0")
    functions = {function.name: function for function in compilation.ir.functions}
    expected = {"s3c_lz77_encode_block", "s3c_lz77_decode_block"}
    missing = expected - functions.keys()
    if missing:
        raise RuntimeError(f"S3 LZ77 source is missing functions: {sorted(missing)}")
    static_strings = {item.id: item.value for item in compilation.ir.static_strings}
    return compilation.ir, functions, static_strings


class S3Codec:
    """Execute the project-owned S3 block codec through the hosted IR engine."""

    def __init__(self, *, max_block_bytes: int = MAX_BLOCK_BYTES) -> None:
        if isinstance(max_block_bytes, bool) or not isinstance(max_block_bytes, int):
            raise TypeError("max_block_bytes must be an integer")
        if not 1 <= max_block_bytes <= MAX_BLOCK_BYTES:
            raise ValueError(f"max_block_bytes must be in [1, {MAX_BLOCK_BYTES}]")
        self.max_block_bytes = max_block_bytes
        _compiled_codec()

    def encode_block(self, raw: bytes) -> tuple[int, bytes]:
        if not isinstance(raw, bytes):
            raise TypeError("raw block must be bytes")
        if len(raw) > self.max_block_bytes:
            raise CodecError("raw block exceeds the configured codec limit")
        packet = self._invoke("s3c_encode_block", raw)
        if len(packet) < 1:
            raise CodecError("S3 encoder returned an empty packet")
        codec = packet[0]
        payload = packet[1:]
        if codec == 2:
            raise CodecError("S3 encoder rejected a block above its size limit")
        if codec not in (RAW_CODEC, RLE_CODEC):
            raise CodecError(f"S3 encoder returned unknown codec id {codec}")
        if codec == RAW_CODEC and len(payload) != len(raw):
            raise CodecError("S3 RAW encoder returned an inconsistent length")
        if codec == RLE_CODEC and (len(payload) >= len(raw) or len(payload) % 2):
            raise CodecError("S3 RLE encoder returned a non-beneficial or malformed block")
        return codec, payload

    def decode_block(self, codec: int, payload: bytes, expected_length: int) -> bytes:
        if isinstance(codec, bool) or not isinstance(codec, int):
            raise TypeError("codec id must be an integer")
        if codec not in (RAW_CODEC, RLE_CODEC):
            raise CodecError(f"unknown codec id {codec}")
        if isinstance(expected_length, bool) or not isinstance(expected_length, int):
            raise TypeError("expected output length must be an integer")
        if not 0 <= expected_length <= self.max_block_bytes:
            raise CodecError("expected output length exceeds the configured codec limit")
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        if codec == RAW_CODEC and len(payload) != expected_length:
            raise CodecError("RAW payload length does not match the declared size")
        if codec == RLE_CODEC and (
            len(payload) == 0 or len(payload) >= expected_length or len(payload) % 2
        ):
            raise CodecError("RLE payload length is invalid")
        packet = bytes((codec,)) + payload
        result = self._invoke("s3c_decode_block", packet, expected_length)
        if not result or result[0] != 0:
            raise CodecError("S3 decoder rejected a malformed block")
        raw = result[1:]
        if len(raw) != expected_length:
            raise CodecError("S3 decoder returned an inconsistent output length")
        return raw

    @staticmethod
    def _invoke(function_name: str, raw: bytes, expected_length: int | None = None) -> bytes:
        _module, functions, static_strings = _compiled_codec()
        return S3Codec._invoke_functions(functions, static_strings, function_name, raw, expected_length)

    @staticmethod
    def _invoke_functions(
        functions,
        static_strings,
        function_name: str,
        raw: bytes,
        expected_length: int | None = None,
        trailing_arguments: tuple[object, ...] = (),
    ) -> bytes:
        function = functions[function_name]
        owner = DynamicBytes(len(raw), _data=raw)
        cell = _Cell(value=owner, initialized=True, mutable=False)
        reference = ReferenceValue(cell, 0, mutable=False)
        arguments: tuple[object, ...] = (reference, *trailing_arguments)
        if expected_length is not None:
            arguments += (expected_length,)
        result = _execute_function(
            functions,
            function,
            arguments,
            (),
            static_strings,
            HostExecutionContext(),
        )
        if not isinstance(result, DynamicBytes):
            raise CodecError("S3 codec returned a value that is not bytes")
        return result.to_bytes()


class LZ77S3Codec(S3Codec):
    """Bounded RAW/LZ77 codec for the version 2 container."""

    def __init__(
        self,
        *,
        max_block_bytes: int = MAX_BLOCK_BYTES,
        window_size: int = DEFAULT_LZ77_WINDOW,
        analysis_limit: int | None = None,
    ) -> None:
        super().__init__(max_block_bytes=max_block_bytes)
        if isinstance(window_size, bool) or not isinstance(window_size, int) or not 1 <= window_size <= 255:
            raise ValueError("LZ77 window size must be in [1, 255]")
        if analysis_limit is None:
            analysis_limit = min(DEFAULT_ANALYSIS_LIMIT, max_block_bytes)
        if (
            isinstance(analysis_limit, bool)
            or not isinstance(analysis_limit, int)
            or not 1 <= analysis_limit <= max_block_bytes
        ):
            raise ValueError("analysis limit must be in [1, max_block_bytes]")
        self.window_size = window_size
        self.analysis_limit = analysis_limit
        _compiled_lz77_codec()

    def encode_block(self, raw: bytes) -> tuple[int, bytes]:
        if not isinstance(raw, bytes):
            raise TypeError("raw block must be bytes")
        if len(raw) > self.max_block_bytes:
            raise CodecError("raw block exceeds the configured codec limit")
        if len(raw) > self.analysis_limit:
            return RAW_CODEC, raw

        if len(raw) < 4:
            return RAW_CODEC, raw
        _module, functions, static_strings = _compiled_lz77_codec()
        packet = self._invoke_functions(
            functions,
            static_strings,
            "s3c_lz77_encode_block",
            raw,
            trailing_arguments=(self.window_size,),
        )
        if not packet:
            raise CodecError("S3 LZ77 encoder returned an empty packet")
        lz_codec = packet[0]
        lz_payload = packet[1:]
        if lz_codec == LZ77_CODEC:
            if len(raw) < 4 or len(lz_payload) >= len(raw):
                raise CodecError("S3 LZ77 encoder returned a non-beneficial block")
            return LZ77_CODEC, lz_payload
        elif lz_codec == RAW_CODEC:
            if lz_payload != raw:
                raise CodecError("S3 LZ77 RAW fallback changed the input")
        else:
            raise CodecError(f"S3 LZ77 encoder returned invalid status or codec {lz_codec}")
        return RAW_CODEC, raw

    def decode_block(self, codec: int, payload: bytes, expected_length: int) -> bytes:
        if codec != LZ77_CODEC:
            return super().decode_block(codec, payload, expected_length)
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        if isinstance(expected_length, bool) or not isinstance(expected_length, int):
            raise TypeError("expected output length must be an integer")
        if not 4 <= expected_length <= self.max_block_bytes:
            raise CodecError("LZ77 output length exceeds the configured codec limit")
        if not 1 <= len(payload) < expected_length:
            raise CodecError("LZ77 token payload length is invalid")
        _module, functions, static_strings = _compiled_lz77_codec()
        result = self._invoke_functions(
            functions,
            static_strings,
            "s3c_lz77_decode_block",
            payload,
            expected_length,
        )
        if not result or result[0] != 0:
            raise CodecError("S3 LZ77 decoder rejected malformed tokens")
        restored = result[1:]
        if len(restored) != expected_length:
            raise CodecError("S3 LZ77 decoder returned an inconsistent output length")
        return restored


class AdaptiveS3Codec(LZ77S3Codec):
    """Bounded RAW/RLE/LZ77 selector for the version 2 container."""

    def encode_block(self, raw: bytes) -> tuple[int, bytes]:
        if not isinstance(raw, bytes):
            raise TypeError("raw block must be bytes")
        if len(raw) > self.max_block_bytes:
            raise CodecError("raw block exceeds the configured codec limit")
        if len(raw) > self.analysis_limit:
            return RAW_CODEC, raw
        rle_codec, rle_payload = S3Codec.encode_block(self, raw)
        lz_codec, lz_payload = LZ77S3Codec.encode_block(self, raw)
        if lz_codec == LZ77_CODEC and len(lz_payload) < len(rle_payload):
            return lz_codec, lz_payload
        return rle_codec, rle_payload
