"""Experimental native S3 codec bridge for bounded 16-bit tryte slices.

The S3 kernels never allocate dynamic buffers. The caller owns all input,
output, and scratch storage for the duration of each call.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
import platform
import sys
import sysconfig
import struct
import tempfile
from pathlib import Path
import subprocess
from threading import RLock
import atexit
import time

from bootstrap.s3.backends.x86_64 import NativeToolchain, generate_ffi_assembly
from bootstrap.s3.pipeline import compile_sources

from .codec import CodecError, MAX_BLOCK_BYTES, RAW_CODEC, RLE_CODEC
from .native_cache import NativeBuildCache


LZ_EXT_CODEC = 3
MAX_LZ_WINDOW = 65535
HASH_SPACE = 65536
MAX_CHAIN_LIMIT = 128
NATIVE_INSTRUCTION_BUDGET = 50_000_000_000
DEFAULT_WINDOW_SIZE = 32768
DEFAULT_CHAIN_LIMIT = 16
PROFILES: dict[str, tuple[int, int]] = {
    "fast": (4096, 4),
    "balanced": (32768, 16),
    "extreme": (MAX_LZ_WINDOW, 64),
}

_U8 = ctypes.POINTER(ctypes.c_uint8)
_I64_VALUE = ctypes.c_int64
_C_COMPILER_FLAGS = ("-std=c11", "-O2", "-fPIC")
_S3_OPTIMIZATION_LEVEL = "O0"


class NativeEngineError(RuntimeError):
    """The native backend could not be built or returned an invalid result."""


@dataclass(frozen=True, slots=True)
class CodecChoice:
    codec_id: int
    payload: bytes
    reason: str


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tool_identity(path: str | None) -> dict[str, str | None]:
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
        version = (version_run.stdout + version_run.stderr).strip()[:4096]
        version = f"exit={version_run.returncode};{version}"
    except (OSError, subprocess.TimeoutExpired) as error:
        version = f"unavailable:{type(error).__name__}"
    return {"path": str(resolved), "sha256": _hash_file(resolved), "version": version}


def _source_tree_digests(root: Path) -> list[tuple[str, str]]:
    return [
        (path.relative_to(root).as_posix(), _hash_file(path))
        for path in sorted(root.rglob("*.py"))
        if "__pycache__" not in path.parts
    ]


def _native_cache_fingerprint(root: Path, sources: dict[str, str], toolchain: NativeToolchain) -> dict[str, object]:
    repository_root = root.parent
    compiler_root = repository_root / "bootstrap" / "s3"
    native_files = sorted(
        path for path in root.iterdir()
        if path.is_file() and path.name.startswith("native_") and path.suffix in {".c", ".h", ".s3"}
    )
    return {
        "cache_abi": 4,
        "s3_sources": {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in sorted(sources.items())},
        "native_c_and_headers": {path.name: _hash_file(path) for path in native_files if path.suffix in {".c", ".h"}},
        "compiler_python_sources": _source_tree_digests(compiler_root),
        "compiler_tools": {
            "cc": _tool_identity(toolchain.compiler),
            "as": _tool_identity(toolchain.assembler),
            "ld": _tool_identity(toolchain.linker),
        },
        "s3_compilation": {"optimization": _S3_OPTIMIZATION_LEVEL, "entry_module": "native_api"},
        "c_flags": list(_C_COMPILER_FLAGS),
        "ffi": {"instruction_budget": NATIVE_INSTRUCTION_BUDGET, "format_abi": 4},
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


def _validate_native_shared_object(path: Path) -> None:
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
        raise NativeEngineError("cached native artifact is not an ELF x86-64 shared object")


class _NativeLibrary:
    def __init__(self) -> None:
        total_started = time.perf_counter()
        if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
            raise NativeEngineError("S3 native codecs require Linux x86-64")
        if sys.byteorder != "little":
            raise NativeEngineError("the S3 native ABI requires a little-endian Linux x86-64 host")

        root = Path(__file__).resolve().parent
        sources = {
            path.name: path.read_text(encoding="utf-8")
            for path in sorted(root.glob("native_*.s3"))
        }
        if "native_api.s3" not in sources:
            raise NativeEngineError("native S3 API source is missing")
        bridge_source_bytes = {
            path.name: path.read_bytes()
            for path in sorted(root.glob("native_*.c")) + sorted(root.glob("native_*.h"))
        }
        c_source_names = sorted(path.name for path in root.glob("native_*.c"))
        if not c_source_names:
            raise NativeEngineError("native C bridge source is missing")
        toolchain = NativeToolchain.detect()
        fingerprint_started = time.perf_counter()
        fingerprint = _native_cache_fingerprint(root, sources, toolchain)
        fingerprint["native_c_and_headers"] = {
            name: hashlib.sha256(content).hexdigest()
            for name, content in sorted(bridge_source_bytes.items())
        }
        self.fingerprint_seconds = time.perf_counter() - fingerprint_started
        self.cache = NativeBuildCache(
            os.environ.get("S3_COMPACT_NATIVE_CACHE_DIR"),
            enabled=os.environ.get("S3_COMPACT_NATIVE_CACHE", "1").casefold() not in {"0", "false", "off"},
        )

        build_seconds = 0.0

        def build(output: Path) -> None:
            nonlocal build_seconds
            build_started = time.perf_counter()
            compilation = compile_sources(sources, _S3_OPTIMIZATION_LEVEL, entry_module="native_api")
            if compilation.assembly is None:
                raise NativeEngineError("S3 native codec compilation produced no assembly")
            assembly = generate_ffi_assembly(
                compilation.assembly,
                max_instructions=NATIVE_INSTRUCTION_BUDGET,
            )
            with tempfile.TemporaryDirectory(prefix="s3c-v4-objects-") as temporary_name:
                temporary = Path(temporary_name)
                for name, content in bridge_source_bytes.items():
                    (temporary / name).write_bytes(content)
                objects: list[Path] = []
                for source_name in c_source_names:
                    source_path = temporary / source_name
                    object_path = temporary / f"{Path(source_name).stem}.o"
                    completed = subprocess.run(
                        [toolchain.compiler, *_C_COMPILER_FLAGS, "-I", str(temporary), "-c", str(source_path), "-o", str(object_path)],
                        check=False,
                        capture_output=True,
                        text=True,
                        shell=False,
                        timeout=30.0,
                    )
                    if completed.returncode != 0:
                        detail = completed.stderr.strip() or completed.stdout.strip()
                        raise NativeEngineError(f"native C bridge compilation failed: {detail}")
                    objects.append(object_path)
                toolchain.build_shared(assembly, output, extra_objects=tuple(objects))
            build_seconds += time.perf_counter() - build_started

        self.fingerprint = fingerprint
        cache_started = time.perf_counter()
        self.cache_artifact = self.cache.get_or_build(
            fingerprint,
            build,
            suffix=".so",
            validator=_validate_native_shared_object,
        )
        self.cache_seconds = time.perf_counter() - cache_started
        self.native_build_seconds = build_seconds
        self.cache_hit = self.cache_artifact.cache_hit
        self.library_path = self.cache_artifact.path
        load_started = time.perf_counter()
        try:
            self.library = ctypes.CDLL(str(self.library_path))
            self._configure_functions()
        except (OSError, NativeEngineError) as error:
            if not self.cache_hit:
                self.cache_artifact.close()
                raise NativeEngineError(f"could not load the newly built S3 native library: {error}") from error
            self.cache.clear()
            self.cache_artifact.close()
            self.cache_artifact = NativeBuildCache(
                self.cache.cache_dir, enabled=False
            ).get_or_build(fingerprint, build, suffix=".so", validator=_validate_native_shared_object)
            self.library_path = self.cache_artifact.path
            self.cache_hit = False
            try:
                self.library = ctypes.CDLL(str(self.library_path))
                self._configure_functions()
            except (OSError, NativeEngineError) as rebuild_error:
                self.cache_artifact.close()
                raise NativeEngineError(f"could not load the rebuilt S3 native library: {rebuild_error}") from rebuild_error
        self.library_load_seconds = time.perf_counter() - load_started
        atexit.register(self.cache_artifact.close)
        workspace_started = time.perf_counter()
        try:
            self._allocate_reusable_buffers()
        except Exception:
            self._destroy_workspace()
            self.cache_artifact.close()
            raise
        self.workspace_seconds = time.perf_counter() - workspace_started
        self.total_initialization_seconds = time.perf_counter() - total_started

    def _symbol(self, name: str):
        symbol_name = f"__s3mod_native_api__{name}"
        try:
            return getattr(self.library, symbol_name)
        except AttributeError as error:
            raise NativeEngineError(f"native S3 library is missing ABI symbol {symbol_name}") from error

    def _c_symbol(self, name: str):
        try:
            return getattr(self.library, name)
        except AttributeError as error:
            raise NativeEngineError(f"native S3 bridge is missing C symbol {name}") from error

    def _configure_functions(self) -> None:
        self.rle_encode = self._c_symbol("s3c_v3_native_rle_encode")
        self.rle_encode.argtypes = [_U8, _I64_VALUE, _U8, _I64_VALUE]
        self.rle_encode.restype = _I64_VALUE

        self.rle_decode = self._c_symbol("s3c_v3_native_rle_decode")
        self.rle_decode.argtypes = [_I64_VALUE, _U8, _I64_VALUE, _I64_VALUE, _U8, _I64_VALUE]
        self.rle_decode.restype = _I64_VALUE

        self.lz_encode = self._c_symbol("s3c_v3_native_lz_ext_encode")
        self.lz_encode.argtypes = [_U8, _I64_VALUE, _U8, _I64_VALUE, _I64_VALUE, _I64_VALUE]
        self.lz_encode.restype = _I64_VALUE

        self.lz_decode = self._c_symbol("s3c_v3_native_lz_ext_decode")
        self.lz_decode.argtypes = [_I64_VALUE, _U8, _I64_VALUE, _I64_VALUE, _U8, _I64_VALUE]
        self.lz_decode.restype = _I64_VALUE

        self.workspace_create = self._c_symbol("s3c_v4_native_workspace_create")
        self.workspace_create.argtypes = [_I64_VALUE]
        self.workspace_create.restype = ctypes.c_void_p
        self.workspace_destroy = self._c_symbol("s3c_v4_native_workspace_destroy")
        self.workspace_destroy.argtypes = [ctypes.c_void_p]
        self.workspace_destroy.restype = None
        self.rle_encode_reuse = self._c_symbol("s3c_v4_native_workspace_rle_encode")
        self.rle_encode_reuse.argtypes = [ctypes.c_void_p, _U8, _I64_VALUE, _U8, _I64_VALUE]
        self.rle_encode_reuse.restype = _I64_VALUE
        self.lz_encode_reuse = self._c_symbol("s3c_v4_native_workspace_lz_ext_encode")
        self.lz_encode_reuse.argtypes = [
            ctypes.c_void_p, _U8, _I64_VALUE, _U8, _I64_VALUE, _I64_VALUE, _I64_VALUE
        ]
        self.lz_encode_reuse.restype = _I64_VALUE
        self.rle_decode_reuse = self._c_symbol("s3c_v4_native_workspace_rle_decode")
        self.rle_decode_reuse.argtypes = [
            ctypes.c_void_p, _I64_VALUE, _U8, _I64_VALUE, _I64_VALUE, _U8, _I64_VALUE
        ]
        self.rle_decode_reuse.restype = _I64_VALUE
        self.lz_decode_reuse = self._c_symbol("s3c_v4_native_workspace_lz_ext_decode")
        self.lz_decode_reuse.argtypes = [
            ctypes.c_void_p, _I64_VALUE, _U8, _I64_VALUE, _I64_VALUE, _U8, _I64_VALUE
        ]
        self.lz_decode_reuse.restype = _I64_VALUE

    def _allocate_reusable_buffers(self) -> None:
        self.workspace = self.workspace_create(MAX_BLOCK_BYTES)
        if not self.workspace:
            raise NativeEngineError("could not allocate the bounded reusable native workspace")
        self.input_buffer = ctypes.create_string_buffer(MAX_BLOCK_BYTES)
        self.packet_buffer = ctypes.create_string_buffer(2 * MAX_BLOCK_BYTES + 3)
        self.decoded_buffer = ctypes.create_string_buffer(MAX_BLOCK_BYTES)
        atexit.register(self._destroy_workspace)

    def _destroy_workspace(self) -> None:
        workspace = getattr(self, "workspace", None)
        if workspace:
            self.workspace_destroy(workspace)
            self.workspace = None


@lru_cache(maxsize=1)
def _native_library() -> _NativeLibrary:
    return _NativeLibrary()


def clear_native_cache() -> bool:
    """Clear the native artifact cache for this process configuration."""

    if _native_library.cache_info().currsize:
        return _native_library().cache.clear()
    cache = NativeBuildCache(
        os.environ.get("S3_COMPACT_NATIVE_CACHE_DIR"),
        enabled=os.environ.get("S3_COMPACT_NATIVE_CACHE", "1").casefold() not in {"0", "false", "off"},
    )
    return cache.clear()


class NativeS3Engine:
    """Call the compiled S3 RLE and LZ Extended kernels over real byte blocks."""

    _call_lock = RLock()

    def __init__(self, *, max_block_bytes: int = MAX_BLOCK_BYTES) -> None:
        if isinstance(max_block_bytes, bool) or not isinstance(max_block_bytes, int):
            raise TypeError("max_block_bytes must be an integer")
        if not 1 <= max_block_bytes <= MAX_BLOCK_BYTES:
            raise ValueError(f"max_block_bytes must be in [1, {MAX_BLOCK_BYTES}]")
        self.max_block_bytes = max_block_bytes
        self._native = _native_library()

    @property
    def cache_hit(self) -> bool:
        """Whether this process loaded a previously built native artifact."""

        return self._native.cache_hit

    @property
    def initialization_timings(self) -> dict[str, float | bool]:
        return {
            "cache_hit": self._native.cache_hit,
            "fingerprint_seconds": self._native.fingerprint_seconds,
            "cache_seconds": self._native.cache_seconds,
            "native_build_seconds": self._native.native_build_seconds,
            "library_load_seconds": self._native.library_load_seconds,
            "workspace_seconds": self._native.workspace_seconds,
            "total_initialization_seconds": self._native.total_initialization_seconds,
        }

    def encode_rle(self, raw: bytes) -> tuple[int, bytes]:
        self._check_raw(raw)
        with self._call_lock:
            if raw:
                ctypes.memmove(self._native.input_buffer, raw, len(raw))
            packet_length = int(self._native.rle_encode_reuse(
                self._native.workspace,
                _byte_pointer(self._native.input_buffer), len(raw),
                _byte_pointer(self._native.packet_buffer), len(self._native.packet_buffer),
            ))
            packet = (
                ctypes.string_at(self._native.packet_buffer, packet_length)
                if 1 <= packet_length <= len(self._native.packet_buffer)
                else b""
            )
        return self._read_packet(packet, packet_length, raw_length=len(raw), allowed=(RAW_CODEC, RLE_CODEC))

    def encode_lz_extended(
        self,
        raw: bytes,
        *,
        window_size: int = DEFAULT_WINDOW_SIZE,
        chain_limit: int = DEFAULT_CHAIN_LIMIT,
    ) -> tuple[int, bytes]:
        self._check_raw(raw)
        if isinstance(window_size, bool) or not isinstance(window_size, int) or not 1 <= window_size <= MAX_LZ_WINDOW:
            raise ValueError(f"window_size must be in [1, {MAX_LZ_WINDOW}]")
        if isinstance(chain_limit, bool) or not isinstance(chain_limit, int) or not 1 <= chain_limit <= MAX_CHAIN_LIMIT:
            raise ValueError(f"chain_limit must be in [1, {MAX_CHAIN_LIMIT}]")
        # Literal runs and minimum-length matches can fragment the token stream;
        # reserve the proven 2*n+1 upper bound plus ABI slack for empty inputs.
        with self._call_lock:
            if raw:
                ctypes.memmove(self._native.input_buffer, raw, len(raw))
            packet_length = int(self._native.lz_encode_reuse(
                self._native.workspace,
                _byte_pointer(self._native.input_buffer),
                len(raw),
                _byte_pointer(self._native.packet_buffer),
                len(self._native.packet_buffer),
                window_size,
                chain_limit,
            ))
            packet = (
                ctypes.string_at(self._native.packet_buffer, packet_length)
                if 1 <= packet_length <= len(self._native.packet_buffer)
                else b""
            )
        return self._read_packet(packet, packet_length, raw_length=len(raw), allowed=(RAW_CODEC, LZ_EXT_CODEC))

    def decode_rle(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        return self._decode(self._native.rle_decode_reuse, codec_id, payload, expected_length)

    def decode_lz_extended(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        return self._decode(self._native.lz_decode_reuse, codec_id, payload, expected_length)

    def _decode(self, function, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        if isinstance(codec_id, bool) or not isinstance(codec_id, int):
            raise TypeError("codec id must be an integer")
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        if len(payload) > self.max_block_bytes:
            raise CodecError("native payload exceeds the configured codec limit")
        if isinstance(expected_length, bool) or not isinstance(expected_length, int):
            raise TypeError("expected_length must be an integer")
        if not 0 <= expected_length <= self.max_block_bytes:
            raise CodecError("expected output length exceeds the configured codec limit")
        with self._call_lock:
            if payload:
                ctypes.memmove(self._native.input_buffer, payload, len(payload))
            decoded_length = int(function(
                self._native.workspace,
                codec_id,
                _byte_pointer(self._native.input_buffer),
                len(payload),
                expected_length,
                _byte_pointer(self._native.decoded_buffer),
                len(self._native.decoded_buffer),
            ))
            decoded = (
                ctypes.string_at(self._native.decoded_buffer, decoded_length)
                if decoded_length == expected_length
                else b""
            )
        if decoded_length != expected_length:
            if decoded_length < 0:
                messages = {
                    -1: "invalid native S3 decoder arguments or buffer capacity",
                    -2: "native S3 decoder could not allocate bounded working memory",
                    -3: "native S3 decoder rejected the block or returned an invalid tryte",
                }
                raise CodecError(messages.get(decoded_length, f"native S3 decoder failed with status {decoded_length}"))
            raise CodecError("native S3 decoder returned an inconsistent output length")
        return decoded

    def _check_raw(self, raw: bytes) -> None:
        if not isinstance(raw, bytes):
            raise TypeError("raw block must be bytes")
        if len(raw) > self.max_block_bytes:
            raise CodecError("raw block exceeds the configured native codec limit")

    @staticmethod
    def _read_packet(
        output: bytes,
        packet_length: int,
        *,
        raw_length: int,
        allowed: tuple[int, ...],
    ) -> tuple[int, bytes]:
        if packet_length < 0:
            messages = {
                -1: "invalid native S3 encoder arguments or buffer capacity",
                -2: "native S3 encoder could not allocate bounded working memory",
                -3: "native S3 encoder rejected its result or returned an invalid tryte",
            }
            raise CodecError(messages.get(packet_length, f"native S3 encoder failed with status {packet_length}"))
        if not 1 <= packet_length <= len(output):
            raise CodecError("native S3 encoder returned an invalid result length")
        codec_id = output[0]
        if codec_id not in allowed:
            raise CodecError(f"native S3 encoder returned unknown codec id {codec_id}")
        payload = output[1:packet_length]
        if codec_id == RAW_CODEC and len(payload) != raw_length:
            raise CodecError("native S3 RAW encoder returned an inconsistent length")
        if codec_id in (RLE_CODEC, LZ_EXT_CODEC) and len(payload) >= raw_length:
            raise CodecError("native S3 encoder returned a non-beneficial compressed block")
        return codec_id, payload


class NativeS3Codec:
    """Deterministic RLE/LZ Extended selector for S3C version 3 archives."""

    format_version = 3

    def __init__(
        self,
        *,
        max_block_bytes: int = MAX_BLOCK_BYTES,
        profile: str = "balanced",
        window_size: int | None = None,
        chain_limit: int | None = None,
        analysis_limit: int | None = None,
        engine: NativeS3Engine | None = None,
    ) -> None:
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        profile_window, profile_chain = PROFILES[profile]
        window_size = profile_window if window_size is None else window_size
        chain_limit = profile_chain if chain_limit is None else chain_limit
        if isinstance(window_size, bool) or not isinstance(window_size, int) or not 1 <= window_size <= MAX_LZ_WINDOW:
            raise ValueError(f"window_size must be in [1, {MAX_LZ_WINDOW}]")
        if isinstance(chain_limit, bool) or not isinstance(chain_limit, int) or not 1 <= chain_limit <= MAX_CHAIN_LIMIT:
            raise ValueError(f"chain_limit must be in [1, {MAX_CHAIN_LIMIT}]")
        if analysis_limit is None:
            analysis_limit = max_block_bytes
        if isinstance(analysis_limit, bool) or not isinstance(analysis_limit, int) or not 1 <= analysis_limit <= max_block_bytes:
            raise ValueError("analysis_limit must be within the configured block limit")
        self.max_block_bytes = max_block_bytes
        self.profile = profile
        self.window_size = window_size
        self.chain_limit = chain_limit
        self.analysis_limit = analysis_limit
        self.engine = engine or NativeS3Engine(max_block_bytes=max_block_bytes)

    def encode_block(self, raw: bytes) -> tuple[int, bytes]:
        choice = self.encode_block_with_reason(raw)
        return choice.codec_id, choice.payload

    def encode_block_with_reason(self, raw: bytes) -> CodecChoice:
        """Encode one block and explain the deterministic codec selection."""
        if not isinstance(raw, bytes):
            raise TypeError("raw block must be bytes")
        if len(raw) > self.max_block_bytes:
            raise CodecError("raw block exceeds the configured codec limit")
        if len(raw) > self.analysis_limit:
            return CodecChoice(RAW_CODEC, raw, "block_exceeds_analysis_limit")
        if _predicts_incompressible(raw):
            return CodecChoice(RAW_CODEC, raw, "high_entropy_sample_predicts_no_gain")
        rle_id, rle_payload = self.engine.encode_rle(raw)
        best_id, best_payload = rle_id, rle_payload
        best_reason = "rle_is_smallest_compressed_result" if rle_id == RLE_CODEC else "no_compressed_result_yet"
        if len(raw) >= 4:
            lz_id, lz_payload = self.engine.encode_lz_extended(
                raw,
                window_size=self.window_size,
                chain_limit=self.chain_limit,
            )
            if lz_id == LZ_EXT_CODEC and len(lz_payload) < len(best_payload):
                best_id, best_payload = lz_id, lz_payload
                best_reason = "lz_extended_is_smallest_compressed_result"
        if best_id == RAW_CODEC:
            return CodecChoice(RAW_CODEC, best_payload, "neither_codec_reduced_payload_size")
        return CodecChoice(best_id, best_payload, best_reason)

    def decode_block(self, codec_id: int, payload: bytes, expected_length: int) -> bytes:
        if codec_id == LZ_EXT_CODEC:
            return self.engine.decode_lz_extended(codec_id, payload, expected_length)
        if codec_id in (RAW_CODEC, RLE_CODEC):
            return self.engine.decode_rle(codec_id, payload, expected_length)
        raise CodecError(f"unknown codec id {codec_id}")


def _byte_input(raw: bytes) -> ctypes.Array:
    return ctypes.create_string_buffer(raw, max(1, len(raw)))


def _byte_pointer(value: ctypes.Array) -> _U8:
    return ctypes.cast(value, _U8)


def _predicts_incompressible(raw: bytes) -> bool:
    """Use bounded deterministic samples to skip codecs on obviously random blocks."""

    if len(raw) < 512:
        return False
    for distance in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
        if len(raw) >= distance + 256 and raw[:256] == raw[distance : distance + 256]:
            return False
    sample_size = min(4096, len(raw))
    offsets = {0, max(0, len(raw) - sample_size), max(0, len(raw) // 2 - sample_size // 2)}
    offsets.add(min(len(raw) - sample_size, 32768))
    samples = [raw[offset : offset + sample_size] for offset in sorted(offsets)]
    if any(
        samples[left] == samples[right]
        for left in range(len(samples))
        for right in range(left + 1, len(samples))
    ):
        return False
    window_size = min(256, len(raw) // 2)
    window_offsets = {
        0,
        max(0, len(raw) // 4 - window_size // 2),
        max(0, len(raw) // 2 - window_size // 2),
        max(0, 3 * len(raw) // 4 - window_size // 2),
        len(raw) - window_size,
    }
    windows = [raw[offset : offset + window_size] for offset in sorted(window_offsets)]
    if len(set(windows)) != len(windows):
        return False
    for sample in samples:
        if len(set(sample)) < 250:
            return False
        adjacent_repeats = sum(sample[index] == sample[index - 1] for index in range(1, len(sample)))
        if adjacent_repeats / (len(sample) - 1) > 0.01:
            return False
    return True
