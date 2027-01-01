"""Estimate zero-order entropy-coding opportunity on actual S3 LZ token streams."""

from __future__ import annotations

from collections import Counter
import heapq
import json
import math
from pathlib import Path
import struct
import sys
import time
import tracemalloc


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _huffman_cost(frequencies: Counter[int]) -> tuple[int, int]:
    heap: list[tuple[int, int, tuple[int, int] | int]] = []
    sequence = 0
    for symbol, frequency in frequencies.items():
        heapq.heappush(heap, (frequency, sequence, symbol))
        sequence += 1
    if len(heap) == 1:
        return heap[0][0], 1
    nodes: dict[int, tuple[int, int] | int] = {}
    while len(heap) > 1:
        left_weight, _, left = heapq.heappop(heap)
        right_weight, _, right = heapq.heappop(heap)
        node_id = -sequence - 1
        nodes[node_id] = (left, right)
        heapq.heappush(heap, (left_weight + right_weight, sequence, node_id))
        sequence += 1
    root = heap[0][2]
    stack = [(root, 0)]
    bit_cost = 0
    max_depth = 0
    while stack:
        item, depth = stack.pop()
        if isinstance(item, int) and item >= 0:
            bit_cost += frequencies[item] * max(1, depth)
            max_depth = max(max_depth, max(1, depth))
        else:
            left, right = nodes[item]  # type: ignore[index]
            stack.append((left, depth + 1))
            stack.append((right, depth + 1))
    return bit_cost, max_depth


def _canonical_lengths(frequencies: Counter[int]) -> dict[int, int]:
    heap: list[tuple[int, int, int]] = []
    nodes: dict[int, tuple[int, int]] = {}
    sequence = 0
    for symbol, frequency in frequencies.items():
        heapq.heappush(heap, (frequency, sequence, symbol))
        sequence += 1
    if len(heap) == 1:
        return {heap[0][2]: 1}
    while len(heap) > 1:
        left_weight, _, left = heapq.heappop(heap)
        right_weight, _, right = heapq.heappop(heap)
        node_id = -sequence - 1
        nodes[node_id] = (left, right)
        heapq.heappush(heap, (left_weight + right_weight, sequence, node_id))
        sequence += 1
    lengths: dict[int, int] = {}
    stack = [(heap[0][2], 0)]
    while stack:
        item, depth = stack.pop()
        if item >= 0:
            lengths[item] = max(1, depth)
        else:
            left, right = nodes[item]
            stack.extend(((left, depth + 1), (right, depth + 1)))
    return lengths


def _canonical_codes(lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
    codes: dict[int, tuple[int, int]] = {}
    code = 0
    previous_length = 0
    for symbol, length in sorted(lengths.items(), key=lambda pair: (pair[1], pair[0])):
        code <<= length - previous_length
        codes[symbol] = (code, length)
        code += 1
        previous_length = length
    return codes


def _huffman_encode(data: bytes) -> bytes:
    frequencies: Counter[int] = Counter(data)
    lengths = _canonical_lengths(frequencies)
    codes = _canonical_codes(lengths)
    bitstream = bytearray()
    accumulator = 0
    bit_count = 0
    for symbol in data:
        code, length = codes[symbol]
        accumulator = (accumulator << length) | code
        bit_count += length
        while bit_count >= 8:
            bit_count -= 8
            bitstream.append((accumulator >> bit_count) & 0xFF)
            accumulator &= (1 << bit_count) - 1
    if bit_count:
        bitstream.append((accumulator << (8 - bit_count)) & 0xFF)
    table = b"".join(bytes((symbol, lengths[symbol])) for symbol in sorted(lengths))
    return b"HUF1" + struct.pack("<IH", len(data), len(lengths)) + table + bitstream


def _huffman_decode(encoded: bytes) -> bytes:
    if len(encoded) < 10 or encoded[:4] != b"HUF1":
        raise ValueError("invalid research Huffman header")
    expected_length, symbol_count = struct.unpack_from("<IH", encoded, 4)
    table_end = 10 + symbol_count * 2
    if table_end > len(encoded):
        raise ValueError("truncated research Huffman table")
    lengths = {
        encoded[10 + index * 2]: encoded[11 + index * 2]
        for index in range(symbol_count)
    }
    if len(lengths) != symbol_count or any(not 1 <= length <= 255 for length in lengths.values()):
        raise ValueError("invalid research Huffman table")
    codes = _canonical_codes(lengths)
    by_code = {(length, code): symbol for symbol, (code, length) in codes.items()}
    max_length = max(lengths.values(), default=0)
    data = encoded[table_end:]
    output = bytearray()
    code = 0
    length = 0
    for byte in data:
        for shift in range(7, -1, -1):
            code = (code << 1) | ((byte >> shift) & 1)
            length += 1
            symbol = by_code.get((length, code))
            if symbol is not None:
                output.append(symbol)
                code = 0
                length = 0
                if len(output) == expected_length:
                    return bytes(output)
            elif length >= max_length:
                raise ValueError("invalid research Huffman code")
    raise ValueError("truncated research Huffman bitstream")


def _measure_huffman(payload: bytes, *, runs: int = 3) -> dict[str, object]:
    encoded = _huffman_encode(payload)
    if _huffman_decode(encoded) != payload:
        raise RuntimeError("research Huffman round-trip mismatch")
    encode_times = []
    decode_times = []
    for _ in range(runs + 1):
        started = time.perf_counter()
        result = _huffman_encode(payload)
        encode_elapsed = time.perf_counter() - started
        started = time.perf_counter()
        decoded = _huffman_decode(result)
        decode_elapsed = time.perf_counter() - started
        if decoded != payload:
            raise RuntimeError("research Huffman round-trip mismatch")
        if encode_times:
            encode_times.append(encode_elapsed)
            decode_times.append(decode_elapsed)
        else:
            # Discard one untimed-state warm-up sample.
            encode_times.append(encode_elapsed)
            decode_times.append(decode_elapsed)
    encode_times = encode_times[-runs:]
    decode_times = decode_times[-runs:]
    tracemalloc.start()
    _huffman_encode(payload)
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "complete_bytes": len(encoded),
        "encode_wall_seconds_runs": encode_times,
        "decode_wall_seconds_runs": decode_times,
        "encode_wall_seconds_median": sorted(encode_times)[runs // 2],
        "decode_wall_seconds_median": sorted(decode_times)[runs // 2],
        "encode_mib_per_second": len(payload) / 1048576 / sorted(encode_times)[runs // 2],
        "decode_mib_per_second": len(payload) / 1048576 / sorted(decode_times)[runs // 2],
        "python_peak_tracemalloc_bytes_encode": peak_memory,
        "roundtrip_verified": True,
        "runs": runs,
    }


def _analyze(path: Path) -> dict[str, object]:
    from s3_compact.native_engine import LZ_EXT_CODEC, NativeS3Engine

    raw = path.read_bytes()
    engine = NativeS3Engine()
    started = time.perf_counter()
    codec_id, payload = engine.encode_lz_extended(raw, window_size=32768, chain_limit=16)
    encode_seconds = time.perf_counter() - started
    if codec_id != LZ_EXT_CODEC:
        return {
            "input": path.name,
            "original_bytes": len(raw),
            "status": "no_lz_extended_payload",
            "native_encode_seconds": encode_seconds,
        }
    frequencies: Counter[int] = Counter(payload)
    bit_cost, max_code_length = _huffman_cost(frequencies)
    entropy_bits = sum(frequency * math.log2(len(payload) / frequency) for frequency in frequencies.values())
    table_bytes = 10 + 2 * len(frequencies)  # HUF1 header plus sparse symbol/code-length pairs
    huffman_bytes = (bit_cost + 7) // 8
    rans_ideal_bytes = math.ceil(entropy_bits / 8)
    return {
        "input": path.name,
        "original_bytes": len(raw),
        "codec_id": codec_id,
        "lz_extended_payload_bytes": len(payload),
        "token_stream_symbol_count": len(frequencies),
        "canonical_huffman": {
            "estimated_bitstream_bytes_before_table": huffman_bytes,
            "estimated_sparse_table_bytes": table_bytes,
            "estimated_complete_bytes": huffman_bytes + table_bytes,
            "max_code_length_bits": max_code_length,
            "estimated_savings_bytes_vs_lz_payload": len(payload) - huffman_bytes - table_bytes,
            "status": "zero-order ideal length model; no bitstream encoder or decoder implemented",
        },
        "python_huffman_prototype": {
            **_measure_huffman(payload),
            "scope": "research-only canonical Huffman byte-token stream; not part of S3C",
        },
        "rans": {
            "zero_order_entropy_lower_bound_bytes": rans_ideal_bytes,
            "estimated_sparse_table_bytes": table_bytes,
            "assumed_state_bytes": 4,
            "estimated_complete_lower_bound_bytes": rans_ideal_bytes + table_bytes + 4,
            "status": "entropy lower-bound estimate only; normalization and state transitions not implemented",
        },
        "native_lz_extended_encode_seconds": encode_seconds,
    }


def main() -> int:
    cases = (
        ROOT / "benchmarks/s3-compact-v2/corpus/source-s3-1024B.bin",
        ROOT / "benchmarks/s3-compact-v3/corpus/structured-text-262144B.bin",
        ROOT / "benchmarks/s3-compact-v3/corpus/far-match-262144B.bin",
    )
    result = {
        "schema_version": "1.0.0",
        "scope": "post-LZ Extended zero-order byte-token estimates; not an implemented entropy codec",
        "method": "Optimal Huffman code lengths from symbol counts; rANS comparison uses the Shannon lower bound, sparse 2-byte symbol/length table, and 4-byte state assumption.",
        "references": [
            "https://www.rfc-editor.org/rfc/rfc1951",
            "https://arxiv.org/abs/1311.2540",
        ],
        "results": [_analyze(path) for path in cases],
    }
    output = Path(__file__).resolve().parent / "entropy-results.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"result: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
