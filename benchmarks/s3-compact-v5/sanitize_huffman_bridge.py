#!/usr/bin/env python3
"""ASan/UBSan smoke test for the V5 byte/tryte bridge.

The S3 Huffman symbols are stubs here. This checks the C bridge's byte
conversion, argument bounds, allocation/free paths, and empty buffers, but it
does not instrument or validate the S3 Huffman kernel itself.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from s3_compact.hybrid_experiment import _BYTE_BRIDGE_SOURCE


STUBS_AND_TEST = r"""
#include <stdint.h>
#include <stddef.h>
#include <string.h>

int64_t __s3mod_s3_compact_native_huffman__s3_native_huffman_encode(
    const int16_t *input, int64_t input_length, int16_t *output,
    int64_t output_capacity, int64_t *scratch, int64_t scratch_cells) {
    (void)scratch;
    (void)scratch_cells;
    if (input_length > output_capacity) return -1;
    for (int64_t i = 0; i < input_length; ++i) output[i] = input[i];
    return input_length;
}

int64_t __s3mod_s3_compact_native_huffman__s3_native_huffman_decode(
    const int16_t *input, int64_t input_length, int64_t expected_length,
    int16_t *output, int64_t output_capacity, int64_t *scratch,
    int64_t scratch_cells) {
    (void)scratch;
    (void)scratch_cells;
    if (input_length != expected_length || expected_length > output_capacity) return -1;
    for (int64_t i = 0; i < input_length; ++i) output[i] = input[i];
    return input_length;
}

int main(void) {
    const uint8_t source[] = {0, 1, 127, 128, 255};
    uint8_t encoded[16] = {0};
    uint8_t decoded[16] = {0};
    if (s3v5_huffman_encode_bytes(source, 5, encoded, sizeof encoded) != 5) return 1;
    if (memcmp(source, encoded, 5) != 0) return 2;
    if (s3v5_huffman_decode_bytes(encoded, 5, 5, decoded, sizeof decoded) != 5) return 3;
    if (memcmp(source, decoded, 5) != 0) return 4;
    if (s3v5_huffman_encode_bytes(NULL, 0, encoded, sizeof encoded) != 0) return 5;
    if (s3v5_huffman_decode_bytes(NULL, 0, 0, decoded, sizeof decoded) != 0) return 6;
    if (s3v5_huffman_encode_bytes(source, -1, encoded, sizeof encoded) != -1) return 7;
    if (s3v5_huffman_encode_bytes(source, 5, encoded, 4) != -1) return 8;
    if (s3v5_huffman_decode_bytes(encoded, 5, 5, decoded, 4) != -1) return 9;
    if (s3v5_huffman_decode_bytes(encoded, -1, 5, decoded, sizeof decoded) != -1) return 10;
    return 0;
}
"""


def main() -> int:
    source = _BYTE_BRIDGE_SOURCE + "\n" + STUBS_AND_TEST
    with tempfile.TemporaryDirectory(prefix="s3c-v5-asan-") as directory:
        c_path = Path(directory) / "bridge_smoke.c"
        binary_path = Path(directory) / "bridge_smoke"
        c_path.write_text(source, encoding="utf-8")
        subprocess.run(
            [
                "cc", "-std=c11", "-O1", "-g", "-Wall", "-Wextra",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(c_path), "-o", str(binary_path),
            ],
            check=True,
        )
        subprocess.run([str(binary_path)], check=True)
    print("ASan/UBSan byte-bridge smoke test passed (kernel symbols stubbed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
