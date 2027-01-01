"""Experimental block-level LZ Extended + native S3 Huffman codec.

This module is deliberately outside the S3C archive reader/writer. Its hybrid
codec identifier is local to this experiment and must not be serialized into
an S3C archive. The Huffman kernel is compiled independently from the V3
library, while LZ and RLE candidates use the existing NativeS3Engine.
"""

from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
import platform
from pathlib import Path
import struct
import subprocess
import sys
import sysconfig
import tempfile
import time
from threading import RLock
from typing import Mapping
import weakref

from bootstrap.s3.backends.x86_64 import NativeToolchain, generate_ffi_assembly
from bootstrap.s3.pipeline import compile_sources

from .codec import CodecError, MAX_BLOCK_BYTES, RAW_CODEC, RLE_CODEC
from .native_engine import (
    LZ_EXT_CODEC,
    MAX_CHAIN_LIMIT,
    MAX_LZ_WINDOW,
    PROFILES,
    NativeS3Engine,
)
from .native_cache import NativeBuildCache


# Deliberately outside the S3C codec ID range used by the archive. This value
# exists only in HybridBlockChoice and is never written by this module.
EXPERIMENTAL_LZ_HUFFMAN_CODEC = 0x80
HUFFMAN_SCRATCH_CELLS = 3643
HUFFMAN_HEADER_BYTES = 10
HUFFMAN_MAX_TABLE_BYTES = 512
HUFFMAN_MAX_PAYLOAD_BYTES = (
    HUFFMAN_HEADER_BYTES
    + HUFFMAN_MAX_TABLE_BYTES
    + (15 * MAX_BLOCK_BYTES + 7) // 8
)
HUFFMAN_INSTRUCTION_BUDGET = 50_000_000_000
HUFFMAN_OPTIMIZATION_LEVEL = "O0"
HUFFMAN_CACHE_ABI = 2
_I64 = ctypes.c_int64
_U8 = ctypes.POINTER(ctypes.c_uint8)
_VOID_P = ctypes.c_void_p
_C_FLAGS = ("-std=c11", "-O2", "-fPIC", "-Wall", "-Wextra")


_BYTE_BRIDGE_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>

#define S3V5_MAX_BLOCK 1048576
#define S3V5_SCRATCH_CELLS 3643
#define S3V5_MAX_HUFFMAN_PAYLOAD (10 + 512 + (15 * S3V5_MAX_BLOCK + 7) / 8)
#define S3V5_ALLOCATION_FAILURE -10

typedef struct {
    int16_t *expanded;
    size_t expanded_capacity;
    int16_t *result;
    size_t result_capacity;
    int64_t *scratch;
} s3v6_huffman_workspace;

static int s3v6_reserve_i16(int16_t **buffer, size_t *capacity, size_t requested) {
    if (requested <= *capacity) return 0;
    if (requested > SIZE_MAX / sizeof(int16_t)) return -1;
    int16_t *resized = (int16_t *)realloc(*buffer, requested * sizeof(int16_t));
    if (resized == NULL) return -1;
    *buffer = resized;
    *capacity = requested;
    return 0;
}

void *s3v6_huffman_workspace_create(void) {
    s3v6_huffman_workspace *workspace = (s3v6_huffman_workspace *)calloc(1, sizeof(*workspace));
    if (workspace == NULL) return NULL;
    workspace->scratch = (int64_t *)calloc(S3V5_SCRATCH_CELLS, sizeof(int64_t));
    if (workspace->scratch == NULL) {
        free(workspace);
        return NULL;
    }
    return workspace;
}

void s3v6_huffman_workspace_destroy(void *opaque) {
    s3v6_huffman_workspace *workspace = (s3v6_huffman_workspace *)opaque;
    if (workspace == NULL) return;
    free(workspace->expanded);
    free(workspace->result);
    free(workspace->scratch);
    free(workspace);
}

extern int64_t __s3mod_s3_compact_native_huffman__s3_native_huffman_encode(
    const int16_t *, int64_t, int16_t *, int64_t, int64_t *, int64_t);
extern int64_t __s3mod_s3_compact_native_huffman__s3_native_huffman_decode(
    const int16_t *, int64_t, int64_t, int16_t *, int64_t, int64_t *, int64_t);

static void s3v5_expand(const uint8_t *input, int64_t length, int16_t *output) {
    for (int64_t i = 0; i < length; ++i) output[i] = input[i];
}

static int64_t s3v5_copy_bytes(const int16_t *input, int64_t length,
                               uint8_t *output, int64_t capacity) {
    if (length < 0 || length > capacity || (length > 0 && (input == NULL || output == NULL))) return -3;
    for (int64_t i = 0; i < length; ++i) {
        if (input[i] < 0 || input[i] > 255) return -3;
        output[i] = (uint8_t)input[i];
    }
    return length;
}

int64_t s3v6_huffman_encode_bytes(void *opaque, const uint8_t *input, int64_t input_length,
                                 uint8_t *output, int64_t output_capacity) {
    s3v6_huffman_workspace *workspace = (s3v6_huffman_workspace *)opaque;
    if (input_length < 0 || input_length > S3V5_MAX_BLOCK || output == NULL ||
        output_capacity < 0 || output_capacity > S3V5_MAX_HUFFMAN_PAYLOAD ||
        (input_length > 0 && input == NULL) || workspace == NULL) return -1;
    const int64_t input_cells = input_length > 0 ? input_length : 1;
    const int64_t output_cells = output_capacity > 0 ? output_capacity : 1;
    if (s3v6_reserve_i16(&workspace->expanded, &workspace->expanded_capacity, (size_t)input_cells) != 0 ||
        s3v6_reserve_i16(&workspace->result, &workspace->result_capacity, (size_t)output_cells) != 0)
        return S3V5_ALLOCATION_FAILURE;
    s3v5_expand(input, input_length, workspace->expanded);
    int64_t length = __s3mod_s3_compact_native_huffman__s3_native_huffman_encode(
        workspace->expanded, input_length, workspace->result, output_capacity,
        workspace->scratch, S3V5_SCRATCH_CELLS);
    if (length >= 0) length = s3v5_copy_bytes(workspace->result, length, output, output_capacity);
    return length;
}

int64_t s3v6_huffman_decode_bytes(void *opaque, const uint8_t *payload, int64_t payload_length,
                                 int64_t expected_length, uint8_t *output,
                                 int64_t output_capacity) {
    s3v6_huffman_workspace *workspace = (s3v6_huffman_workspace *)opaque;
    if (payload_length < 0 || payload_length > S3V5_MAX_HUFFMAN_PAYLOAD ||
        expected_length < 0 || expected_length > S3V5_MAX_BLOCK ||
        output_capacity < expected_length || output == NULL ||
        (payload_length > 0 && payload == NULL) || workspace == NULL) return -1;
    const int64_t input_cells = payload_length > 0 ? payload_length : 1;
    const int64_t output_cells = expected_length > 0 ? expected_length : 1;
    if (s3v6_reserve_i16(&workspace->expanded, &workspace->expanded_capacity, (size_t)input_cells) != 0 ||
        s3v6_reserve_i16(&workspace->result, &workspace->result_capacity, (size_t)output_cells) != 0)
        return S3V5_ALLOCATION_FAILURE;
    s3v5_expand(payload, payload_length, workspace->expanded);
    int64_t length = __s3mod_s3_compact_native_huffman__s3_native_huffman_decode(
        workspace->expanded, payload_length, expected_length, workspace->result, output_capacity,
        workspace->scratch, S3V5_SCRATCH_CELLS);
    if (length >= 0) length = s3v5_copy_bytes(workspace->result, length, output, output_capacity);
    return length;
}
"""


def _maximum_payload_size(input_size: int) -> int:
    return HUFFMAN_HEADER_BYTES + HUFFMAN_MAX_TABLE_BYTES + (15 * input_size + 7) // 8


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _huffman_tool_identity(path: str | None) -> dict[str, str | None]:
    if path is None:
        return {"path": None, "sha256": None, "version": None}
    resolved = Path(path).resolve(strict=True)
    try:
        version_run = subprocess.run(
            [str(resolved), "--version"],
            capture_output=True,
            text=True,
            check=False,
            shell=False,
            timeout=5.0,
        )
        version = f"exit={version_run.returncode};{(version_run.stdout + version_run.stderr).strip()[:4096]}"
    except (OSError, subprocess.TimeoutExpired) as error:
        version = f"unavailable:{type(error).__name__}"
    return {"path": str(resolved), "sha256": _sha256_file(resolved), "version": version}


def _huffman_fingerprint(source_path: Path, bridge_source: str, toolchain: NativeToolchain) -> dict[str, object]:
    compiler_root = source_path.parents[1] / "bootstrap" / "s3"
    compiler_sources = {
        path.relative_to(compiler_root).as_posix(): _sha256_file(path)
        for path in sorted(compiler_root.rglob("*.py"))
        if "__pycache__" not in path.parts
    }
    return {
        "cache_abi": HUFFMAN_CACHE_ABI,
        "s3_source": _sha256_file(source_path),
        "bridge_source": hashlib.sha256(bridge_source.encode("utf-8")).hexdigest(),
        "compiler_python_sources": compiler_sources,
        "tools": {
            "cc": _huffman_tool_identity(toolchain.compiler),
            "as": _huffman_tool_identity(toolchain.assembler),
            "ld": _huffman_tool_identity(toolchain.linker),
        },
        "s3_compilation": {
            "optimization": HUFFMAN_OPTIMIZATION_LEVEL,
            "entry_module": "s3_compact_native_huffman",
            "instruction_budget": HUFFMAN_INSTRUCTION_BUDGET,
            "ffi_abi": 2,
        },
        "c_flags": list(_C_FLAGS),
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine().lower(),
            "endianness": sys.byteorder,
            "libc": platform.libc_ver(),
            "python_implementation": sys.implementation.name,
            "python_version": sys.version,
            "python_soabi": sysconfig.get_config_var("SOABI"),
            "python_multiarch": sysconfig.get_config_var("MULTIARCH"),
        },
    }


def _validate_huffman_shared_object(path: Path) -> None:
    with path.open("rb") as artifact:
        header = artifact.read(20)
    if (
        len(header) != 20
        or header[:4] != b"\x7fELF"
        or header[4] != 2
        or header[5] != 1
        or struct.unpack_from("<H", header, 16)[0] != 3
        or struct.unpack_from("<H", header, 18)[0] != 62
    ):
        raise NativeEngineUnavailable("cached Huffman artifact is not an ELF x86-64 shared object")


class NativeS3Huffman:
    """Bounded bytes wrapper around the isolated native S3 Huffman functions."""

    def __init__(self) -> None:
        if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
            raise NativeEngineUnavailable("native S3 Huffman experiment requires Linux x86-64")
        root = Path(__file__).resolve().parent
        source_path = root / "experimental_huffman.s3"
        toolchain = NativeToolchain.detect()
        source = source_path.read_text(encoding="utf-8")
        fingerprint_started = time.perf_counter()
        fingerprint = _huffman_fingerprint(source_path, _BYTE_BRIDGE_SOURCE, toolchain)
        self.fingerprint_seconds = time.perf_counter() - fingerprint_started
        self.cache = NativeBuildCache(
            os.environ.get("S3_COMPACT_NATIVE_CACHE_DIR"),
            enabled=os.environ.get("S3_COMPACT_NATIVE_CACHE", "1").casefold() not in {"0", "false", "off"},
        )
        build_seconds = 0.0

        def build(output_path: Path) -> None:
            nonlocal build_seconds
            build_started = time.perf_counter()
            compilation = compile_sources(
                {source_path.name: source}, HUFFMAN_OPTIMIZATION_LEVEL,
                entry_module="s3_compact_native_huffman",
            )
            if compilation.assembly is None:
                raise NativeEngineUnavailable("Huffman S3 compilation produced no assembly")
            assembly = generate_ffi_assembly(
                compilation.assembly, max_instructions=HUFFMAN_INSTRUCTION_BUDGET
            )
            with tempfile.TemporaryDirectory(prefix="s3c-v6-huffman-objects-") as temporary_name:
                temporary = Path(temporary_name)
                c_source = temporary / "huffman_byte_bridge.c"
                object_path = temporary / "huffman_byte_bridge.o"
                c_source.write_text(_BYTE_BRIDGE_SOURCE, encoding="utf-8")
                completed = subprocess.run(
                    [toolchain.compiler, *_C_FLAGS, "-c", str(c_source), "-o", str(object_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                    shell=False,
                    timeout=30.0,
                )
                if completed.returncode:
                    detail = completed.stderr.strip() or completed.stdout.strip()
                    raise NativeEngineUnavailable(f"Huffman byte bridge compilation failed: {detail}")
                toolchain.build_shared(assembly, output_path, extra_objects=(object_path,))
            build_seconds += time.perf_counter() - build_started

        cache_started = time.perf_counter()
        try:
            self._cache_artifact = self.cache.get_or_build(
                fingerprint,
                build,
                suffix=".so",
                validator=_validate_huffman_shared_object,
            )
        except Exception as error:
            raise NativeEngineUnavailable(f"could not prepare cached native Huffman library: {error}") from error
        self.cache_seconds = time.perf_counter() - cache_started
        self.build_seconds = build_seconds
        self.cache_hit = self._cache_artifact.cache_hit
        self._library_path = self._cache_artifact.path
        try:
            self._library = ctypes.CDLL(str(self._library_path))
        except OSError as error:
            self._cache_artifact.close()
            raise NativeEngineUnavailable(f"could not load native Huffman library: {error}") from error
        atexit.register(self._cache_artifact.close)
        self._create_workspace = self._library.s3v6_huffman_workspace_create
        self._create_workspace.argtypes = []
        self._create_workspace.restype = _VOID_P
        self._destroy_workspace = self._library.s3v6_huffman_workspace_destroy
        self._destroy_workspace.argtypes = [_VOID_P]
        self._destroy_workspace.restype = None
        self._encode = self._library.s3v6_huffman_encode_bytes
        self._encode.argtypes = [_VOID_P, _U8, _I64, _U8, _I64]
        self._encode.restype = _I64
        self._decode = self._library.s3v6_huffman_decode_bytes
        self._decode.argtypes = [_VOID_P, _U8, _I64, _I64, _U8, _I64]
        self._decode.restype = _I64
        self._workspace = self._create_workspace()
        if not self._workspace:
            self._cache_artifact.close()
            raise NativeEngineUnavailable("could not allocate native Huffman workspace")
        self._workspace_lock = RLock()
        # Keep the native library handle reachable through the finalizer callback.
        self._workspace_finalizer = weakref.finalize(
            self, self._destroy_workspace, self._workspace
        )

    def encode(self, token_bytes: bytes) -> bytes | None:
        """Return the complete Huffman payload, or None for the 15-bit fallback."""

        if not isinstance(token_bytes, bytes):
            raise TypeError("Huffman input must be bytes")
        if len(token_bytes) > MAX_BLOCK_BYTES:
            raise CodecError("Huffman input exceeds the configured block limit")
        capacity = _maximum_payload_size(len(token_bytes))
        input_buffer = ctypes.create_string_buffer(max(1, len(token_bytes)))
        if token_bytes:
            ctypes.memmove(input_buffer, token_bytes, len(token_bytes))
        output_buffer = ctypes.create_string_buffer(capacity)
        with self._workspace_lock:
            result = int(self._encode(
                self._workspace,
                ctypes.cast(input_buffer, _U8), len(token_bytes),
                ctypes.cast(output_buffer, _U8), capacity,
            ))
            if result == -2:
                return None
            if result < 0 or result > capacity:
                raise CodecError(f"native Huffman encoder failed with status {result}")
            return ctypes.string_at(output_buffer, result)

    def decode(self, payload: bytes, expected_length: int) -> bytes:
        """Decode an exact-size byte stream, rejecting out-of-bound metadata."""

        if not isinstance(payload, bytes):
            raise TypeError("Huffman payload must be bytes")
        if isinstance(expected_length, bool) or not isinstance(expected_length, int):
            raise TypeError("expected Huffman length must be an integer")
        if not 0 <= expected_length <= MAX_BLOCK_BYTES:
            raise CodecError("expected Huffman output exceeds the configured block limit")
        if len(payload) < HUFFMAN_HEADER_BYTES:
            raise CodecError("Huffman payload is shorter than its header")
        if len(payload) > _maximum_payload_size(expected_length):
            raise CodecError("Huffman payload exceeds the declared output bound")
        declared_length = struct.unpack_from("<I", payload)[0]
        if declared_length != expected_length:
            raise CodecError("Huffman declared token size does not match the expected size")
        input_buffer = ctypes.create_string_buffer(max(1, len(payload)))
        ctypes.memmove(input_buffer, payload, len(payload))
        output_buffer = ctypes.create_string_buffer(max(1, expected_length))
        with self._workspace_lock:
            result = int(self._decode(
                self._workspace,
                ctypes.cast(input_buffer, _U8), len(payload), expected_length,
                ctypes.cast(output_buffer, _U8), expected_length,
            ))
            if result < 0:
                raise CodecError(f"native Huffman decoder rejected the payload (status {result})")
            if result != expected_length:
                raise CodecError("native Huffman decoder returned an inconsistent output size")
            return ctypes.string_at(output_buffer, result)


class NativeEngineUnavailable(RuntimeError):
    """The experimental native S3 Huffman library could not be prepared."""


@lru_cache(maxsize=1)
def _native_huffman() -> NativeS3Huffman:
    return NativeS3Huffman()


@dataclass(frozen=True, slots=True)
class HybridBlockChoice:
    codec_id: int
    payload: bytes
    reason: str
    candidate_sizes: Mapping[str, int]


class HybridS3ExperimentalCodec:
    """Select RAW, RLE, LZ Extended, or LZ+Huffman by complete payload size.

    The experimental hybrid ID is private to this class; this codec does not
    implement the archive protocol and must not be passed to ``compress_path``.
    """

    def __init__(
        self,
        *,
        max_block_bytes: int = MAX_BLOCK_BYTES,
        profile: str = "balanced",
        window_size: int | None = None,
        chain_limit: int | None = None,
    ) -> None:
        if isinstance(max_block_bytes, bool) or not isinstance(max_block_bytes, int):
            raise TypeError("max_block_bytes must be an integer")
        if not 1 <= max_block_bytes <= MAX_BLOCK_BYTES:
            raise ValueError(f"max_block_bytes must be in [1, {MAX_BLOCK_BYTES}]")
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(sorted(PROFILES))}")
        profile_window, profile_chain = PROFILES[profile]
        if window_size is None:
            window_size = profile_window
        if chain_limit is None:
            chain_limit = profile_chain
        if isinstance(window_size, bool) or not isinstance(window_size, int) or not 1 <= window_size <= MAX_LZ_WINDOW:
            raise ValueError(f"window_size must be in [1, {MAX_LZ_WINDOW}]")
        if isinstance(chain_limit, bool) or not isinstance(chain_limit, int) or not 1 <= chain_limit <= MAX_CHAIN_LIMIT:
            raise ValueError(f"chain_limit must be in [1, {MAX_CHAIN_LIMIT}]")
        self.max_block_bytes = max_block_bytes
        self.profile = profile
        self.window_size = window_size
        self.chain_limit = chain_limit
        self.engine = NativeS3Engine(max_block_bytes=max_block_bytes)
        self.huffman = _native_huffman()

    def encode_block(self, raw: bytes) -> tuple[int, bytes]:
        choice = self.encode_block_with_reason(raw)
        return choice.codec_id, choice.payload

    def encode_block_with_reason(self, raw: bytes) -> HybridBlockChoice:
        self._check_raw(raw)
        sizes: dict[str, int] = {"raw": len(raw)}
        candidates: dict[int, bytes] = {RAW_CODEC: raw}

        rle_id, rle_payload = self.engine.encode_rle(raw)
        sizes["rle"] = len(rle_payload)
        if rle_id == RLE_CODEC:
            candidates[RLE_CODEC] = rle_payload

        lz_id, lz_payload = self.engine.encode_lz_extended(
            raw, window_size=self.window_size, chain_limit=self.chain_limit
        )
        sizes["lz_extended"] = len(lz_payload)
        if lz_id == LZ_EXT_CODEC:
            candidates[LZ_EXT_CODEC] = lz_payload
            huffman_payload = self.huffman.encode(lz_payload)
            if huffman_payload is not None:
                sizes["lz_huffman"] = len(huffman_payload)
                if len(huffman_payload) < len(lz_payload):
                    candidates[EXPERIMENTAL_LZ_HUFFMAN_CODEC] = huffman_payload
            else:
                sizes["lz_huffman"] = -2  # Explicit 15-bit code-length fallback.
        else:
            sizes["lz_huffman"] = -1  # No LZ token stream was produced.

        order = {RAW_CODEC: 0, RLE_CODEC: 1, LZ_EXT_CODEC: 2, EXPERIMENTAL_LZ_HUFFMAN_CODEC: 3}
        selected_id, selected_payload = min(
            candidates.items(), key=lambda item: (len(item[1]), order[item[0]])
        )
        labels = {
            RAW_CODEC: "raw_is_smallest",
            RLE_CODEC: "rle_is_smallest",
            LZ_EXT_CODEC: "lz_extended_is_smallest",
            EXPERIMENTAL_LZ_HUFFMAN_CODEC: "lz_huffman_is_smallest_net_payload",
        }
        return HybridBlockChoice(
            selected_id,
            selected_payload,
            labels[selected_id],
            dict(sizes),
        )

    def decode_block(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        if isinstance(codec_id, bool) or not isinstance(codec_id, int):
            raise TypeError("codec id must be an integer")
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        if isinstance(expected_length, bool) or not isinstance(expected_length, int):
            raise TypeError("expected output length must be an integer")
        if not 0 <= expected_length <= self.max_block_bytes:
            raise CodecError("expected output exceeds the configured block limit")

        if codec_id == RAW_CODEC:
            if len(payload) != expected_length:
                raise CodecError("RAW payload length does not match the declared size")
            return payload
        if codec_id == RLE_CODEC:
            return self.engine.decode_rle(codec_id, payload, expected_length)
        if codec_id == LZ_EXT_CODEC:
            return self.engine.decode_lz_extended(codec_id, payload, expected_length)
        if codec_id != EXPERIMENTAL_LZ_HUFFMAN_CODEC:
            raise CodecError(f"unknown experimental codec id {codec_id}")

        if expected_length < 4:
            raise CodecError("LZ+Huffman output is below the LZ minimum block length")
        if len(payload) < HUFFMAN_HEADER_BYTES:
            raise CodecError("LZ+Huffman payload is shorter than the Huffman header")
        token_length = struct.unpack_from("<I", payload)[0]
        if token_length < 1 or token_length >= expected_length or token_length > self.max_block_bytes:
            raise CodecError("LZ+Huffman token length is outside the bounded LZ range")
        tokens = self.huffman.decode(payload, token_length)
        if len(tokens) >= expected_length:
            raise CodecError("decoded LZ token stream is not smaller than its output bound")
        return self.engine.decode_lz_extended(LZ_EXT_CODEC, tokens, expected_length)

    def _check_raw(self, raw: bytes) -> None:
        if not isinstance(raw, bytes):
            raise TypeError("raw block must be bytes")
        if len(raw) > self.max_block_bytes:
            raise CodecError("raw block exceeds the configured block limit")


__all__ = [
    "EXPERIMENTAL_LZ_HUFFMAN_CODEC",
    "HybridBlockChoice",
    "HybridS3ExperimentalCodec",
    "NativeEngineUnavailable",
    "NativeS3Huffman",
]
