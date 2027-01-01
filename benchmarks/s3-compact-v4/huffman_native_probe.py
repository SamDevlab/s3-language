"""Bounded execution probe for the isolated native S3 Huffman codec."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bootstrap.s3.backends.x86_64 import NativeToolchain, generate_ffi_assembly
from bootstrap.s3.pipeline import compile_sources


SCRATCH_CELLS = 3643
MAX_BLOCK_BYTES = 1024 * 1024
INSTRUCTION_BUDGET = 50_000_000_000
I16 = ctypes.c_int16
I64 = ctypes.c_int64
I16_PTR = ctypes.POINTER(I16)
I64_PTR = ctypes.POINTER(I64)


def _array(values: bytes | bytearray | list[int], *, minimum: int = 1):
    result_type = I16 * max(minimum, len(values))
    result = result_type()
    for index, value in enumerate(values):
        result[index] = value
    return result


class NativeHuffmanProbe:
    def __init__(self) -> None:
        source_path = ROOT / "s3_compact" / "experimental_huffman.s3"
        compilation = compile_sources(
            {"experimental_huffman.s3": source_path.read_text(encoding="utf-8")},
            "O0",
            entry_module="s3_compact_native_huffman",
        )
        if compilation.assembly is None:
            raise RuntimeError("S3 Huffman compilation produced no assembly")
        assembly = generate_ffi_assembly(
            compilation.assembly,
            max_instructions=INSTRUCTION_BUDGET,
        )
        self.temporary = tempfile.TemporaryDirectory(prefix="s3c-v4-huffman-probe-")
        self.library_path = Path(self.temporary.name) / "libs3huffman.so"
        toolchain = NativeToolchain.detect()
        toolchain.build_shared(assembly, self.library_path)
        self.library = ctypes.CDLL(str(self.library_path))
        self.encode = getattr(
            self.library,
            "__s3mod_s3_compact_native_huffman__s3_native_huffman_encode",
        )
        self.encode.argtypes = [I16_PTR, I64, I16_PTR, I64, I64_PTR, I64]
        self.encode.restype = I64
        self.decode = getattr(
            self.library,
            "__s3mod_s3_compact_native_huffman__s3_native_huffman_decode",
        )
        self.decode.argtypes = [I16_PTR, I64, I64, I16_PTR, I64, I64_PTR, I64]
        self.decode.restype = I64

    def encode_bytes(self, raw: bytes) -> tuple[int, bytes]:
        if len(raw) > MAX_BLOCK_BYTES:
            raise ValueError("probe input exceeds the S3 block limit")
        source = _array(raw)
        capacity = 10 + 2 * 256 + (15 * len(raw) + 7) // 8
        output = _array(bytes(capacity), minimum=capacity)
        scratch = (I64 * SCRATCH_CELLS)()
        length = int(
            self.encode(
                source,
                len(raw),
                output,
                capacity,
                scratch,
                SCRATCH_CELLS,
            )
        )
        if length < 0:
            raise ValueError(f"native Huffman encoder returned status {length}")
        return length, bytes(int(output[index]) for index in range(length))

    def encode_status(self, raw: bytes) -> int:
        if len(raw) > MAX_BLOCK_BYTES:
            raise ValueError("probe input exceeds the S3 block limit")
        source = _array(raw)
        capacity = 10 + 2 * 256 + (15 * len(raw) + 7) // 8
        output = _array(bytes(capacity), minimum=capacity)
        scratch = (I64 * SCRATCH_CELLS)()
        return int(
            self.encode(
                source,
                len(raw),
                output,
                capacity,
                scratch,
                SCRATCH_CELLS,
            )
        )

    def decode_bytes(self, payload: bytes, expected_length: int) -> bytes:
        source = _array(payload)
        output = _array(bytes(max(1, expected_length)))
        scratch = (I64 * SCRATCH_CELLS)()
        length = int(
            self.decode(
                source,
                len(payload),
                expected_length,
                output,
                max(1, expected_length),
                scratch,
                SCRATCH_CELLS,
            )
        )
        if length < 0:
            raise ValueError("native Huffman decoder rejected the payload")
        if length != expected_length:
            raise AssertionError("native Huffman decoder returned the wrong output length")
        return bytes(int(output[index]) for index in range(length))


def run() -> dict[str, object]:
    engine = NativeHuffmanProbe()
    text = (
        b"static int tokenize(const uint8_t *src, size_t len) { "
        b"return src[len ? len - 1 : 0]; }\n"
    ) * 32
    cases = {
        "empty": b"",
        "single_odd_symbol": b"A" * 257,
        "single_symbol": b"Z" * 4096,
        "two_symbols_balanced": b"AB" * 4096,
        "two_symbols_skewed": b"A" * 4089 + b"B" * 7,
        "three_symbols": bytes((0, 1, 2)) * 512,
        "binary_extremes": b"\x00\xff" * 1024,
        "text_and_code_like": text,
        "all_256_byte_values": bytes(range(256)) * 8,
    }
    results: dict[str, object] = {}
    for name, raw in cases.items():
        payload_length, payload = engine.encode_bytes(raw)
        decoded = engine.decode_bytes(payload, len(raw))
        if decoded != raw:
            raise AssertionError(f"native Huffman round-trip failed for {name}")
        results[name] = {
            "input_bytes": len(raw),
            "encoded_bytes": payload_length,
            "roundtrip": True,
        }

    raw = b"AB"
    _, payload = engine.encode_bytes(raw)
    try:
        engine.decode_bytes(payload[:-1], len(raw))
    except ValueError:
        results["truncated_stream_rejected"] = True
    else:
        raise AssertionError("decoder accepted a truncated payload")

    bad_padding = bytearray(payload)
    bad_padding[-1] |= 1
    try:
        engine.decode_bytes(bytes(bad_padding), len(raw))
    except ValueError:
        results["nonzero_padding_rejected"] = True
    else:
        raise AssertionError("decoder accepted nonzero padding bits")

    def malformed_payload(raw_length: int, bit_count: int, pairs: list[tuple[int, int]], data: bytes) -> bytes:
        payload = bytearray(10)
        payload[0:4] = raw_length.to_bytes(4, "little")
        payload[4:8] = bit_count.to_bytes(4, "little")
        payload[8:10] = len(pairs).to_bytes(2, "little")
        for symbol, length in pairs:
            payload.extend((symbol, length))
        payload.extend(data)
        return bytes(payload)

    invalid_tables = {
        "oversubscribed_table_rejected": malformed_payload(3, 3, [(0, 1), (1, 1), (2, 1)], b"\x00"),
        "incomplete_table_rejected": malformed_payload(3, 6, [(0, 2), (1, 2), (2, 2)], b"\x00"),
        "unordered_table_rejected": malformed_payload(2, 2, [(66, 1), (65, 1)], b"\x00"),
        "duplicate_table_rejected": malformed_payload(2, 2, [(65, 1), (65, 1)], b"\x00"),
        "overlong_code_rejected": malformed_payload(1, 1, [(65, 16)], b"\x00"),
    }
    for name, bad in invalid_tables.items():
        try:
            engine.decode_bytes(bad, int.from_bytes(bad[:4], "little"))
        except ValueError:
            results[name] = True
        else:
            raise AssertionError(f"decoder accepted malformed Huffman table: {name}")

    truncated_table = bytearray(10)
    truncated_table[0:4] = (1).to_bytes(4, "little")
    truncated_table[4:8] = (1).to_bytes(4, "little")
    truncated_table[8:10] = (2).to_bytes(2, "little")
    truncated_table.extend((65, 1))
    try:
        engine.decode_bytes(bytes(truncated_table), 1)
    except ValueError:
        results["truncated_table_rejected"] = True
    else:
        raise AssertionError("decoder accepted a truncated sparse table")

    _, valid_payload = engine.encode_bytes(b"AB")
    try:
        engine.decode_bytes(valid_payload + b"\x00", 2)
    except ValueError:
        results["trailing_bytes_rejected"] = True
    else:
        raise AssertionError("decoder accepted bytes after the declared bitstream")

    # Fibonacci frequencies create a deepest code longer than 15 bits.
    fib_counts = [1, 1]
    while len(fib_counts) < 17:
        fib_counts.append(fib_counts[-1] + fib_counts[-2])
    deep_input = b"".join(bytes((symbol,)) * count for symbol, count in enumerate(fib_counts))
    fallback_status = engine.encode_status(deep_input)
    if fallback_status != -2:
        raise AssertionError(f"expected max-code-length fallback -2, got {fallback_status}")
    results["depth_over_15_returns_fallback"] = True

    return {
        "codec": "experimental native S3 canonical Huffman",
        "scope": "general byte alphabets up to 256 symbols; max code length 15",
        "max_block_bytes": MAX_BLOCK_BYTES,
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
