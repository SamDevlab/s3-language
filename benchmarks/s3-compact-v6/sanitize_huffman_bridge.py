#!/usr/bin/env python3
"""Run the V6 Huffman C bridge with ASan/UBSan and stub S3 kernel symbols.

This validates bridge memory handling only. The generated S3 Huffman assembly
is deliberately not claimed as sanitizer-instrumented by this harness.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from s3_compact.hybrid_experiment import _BYTE_BRIDGE_SOURCE  # noqa: E402


_STUBS_AND_HARNESS = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

int64_t __s3mod_s3_compact_native_huffman__s3_native_huffman_encode(
    const int16_t *input, int64_t input_length, int16_t *output,
    int64_t output_capacity, int64_t *scratch, int64_t scratch_capacity) {
    if (input_length < 0 || input_length > output_capacity ||
        (input_length > 0 && (input == NULL || output == NULL)) ||
        scratch == NULL || scratch_capacity < 1) return -3;
    for (int64_t i = 0; i < input_length; ++i) output[i] = input[i];
    scratch[0] = input_length;
    return input_length;
}

int64_t __s3mod_s3_compact_native_huffman__s3_native_huffman_decode(
    const int16_t *input, int64_t input_length, int64_t expected_length,
    int16_t *output, int64_t output_capacity, int64_t *scratch,
    int64_t scratch_capacity) {
    if (expected_length < 0 || expected_length > input_length ||
        expected_length > output_capacity ||
        (expected_length > 0 && (input == NULL || output == NULL)) ||
        scratch == NULL || scratch_capacity < 1) return -3;
    for (int64_t i = 0; i < expected_length; ++i) output[i] = input[i];
    scratch[0] = expected_length;
    return expected_length;
}

void *s3v6_huffman_workspace_create(void);
void s3v6_huffman_workspace_destroy(void *);
int64_t s3v6_huffman_encode_bytes(void *, const uint8_t *, int64_t, uint8_t *, int64_t);
int64_t s3v6_huffman_decode_bytes(void *, const uint8_t *, int64_t, int64_t, uint8_t *, int64_t);

int main(void) {
    const uint8_t source[] = {0, 1, 127, 255};
    uint8_t encoded[16] = {0};
    uint8_t decoded[8] = {0};
    void *workspace = s3v6_huffman_workspace_create();
    if (workspace == NULL) return 10;
    if (s3v6_huffman_encode_bytes(workspace, source, 4, encoded, sizeof(encoded)) != 4) return 11;
    if (memcmp(source, encoded, 4) != 0) return 12;
    if (s3v6_huffman_decode_bytes(workspace, encoded, 4, 4, decoded, sizeof(decoded)) != 4) return 13;
    if (memcmp(source, decoded, 4) != 0) return 14;
    if (s3v6_huffman_encode_bytes(workspace, NULL, 0, encoded, 0) != 0) return 15;
    if (s3v6_huffman_encode_bytes(workspace, NULL, 1, encoded, sizeof(encoded)) >= 0) return 16;
    if (s3v6_huffman_encode_bytes(workspace, source, 4, encoded, -1) >= 0) return 17;
    s3v6_huffman_workspace_destroy(workspace);
    puts("ASan/UBSan V6 Huffman bridge smoke passed (S3 kernel symbols stubbed)");
    return 0;
}
"""


def main() -> int:
    if sys.platform != "linux":
        raise SystemExit("ASan/UBSan bridge harness requires Linux")
    compiler = shutil.which("cc")
    if compiler is None:
        raise SystemExit("C compiler 'cc' is required")
    with tempfile.TemporaryDirectory(prefix="s3c-v6-huffman-asan-") as name:
        root = Path(name)
        source = root / "huffman_bridge_asan.c"
        executable = root / "huffman_bridge_asan"
        source.write_text(_BYTE_BRIDGE_SOURCE + _STUBS_AND_HARNESS, encoding="utf-8")
        subprocess.run(
            [
                compiler, "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(source), "-o", str(executable),
            ],
            check=True,
            shell=False,
            timeout=30,
        )
        environment = os.environ.copy()
        environment["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
        environment["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        completed = subprocess.run(
            [str(executable)],
            check=False,
            shell=False,
            capture_output=True,
            text=True,
            timeout=15,
            env=environment,
        )
        if completed.returncode:
            raise RuntimeError(
                f"sanitizer harness failed ({completed.returncode}):\n"
                f"{completed.stdout}{completed.stderr}"
            )
        print(completed.stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
