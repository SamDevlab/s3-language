"""Closed scalar FFI signature contracts for the M1.34 boundary."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from dataclasses import dataclass
from enum import Enum
from threading import Lock

from . import pipeline as _pipeline_mod
from .backends import x86_64 as _x86_64_mod
from .backends.x86_64.backend import generate_ffi_assembly as _REAL_GENERATE_FFI_ASSEMBLY
from .backends.x86_64.toolchain import (
    NativeToolchain as _REAL_NATIVE_TOOLCHAIN,
    alias_cached_ffi_artifact,
    assembly_program_digest,
    compiler_fingerprint,
    load_cached_ffi_artifact,
    store_cached_ffi_artifact,
)
from .emulator import DEFAULT_MAX_FRAMES, DEFAULT_MAX_INSTRUCTIONS
from .lexer import SyntaxMode
from .optimizer import OptimizationLevel
from .pipeline import (
    compile_source as _REAL_COMPILE_SOURCE,
    resolve_predictive_exact_flag,
)


class FFIError(ValueError):
    """Raised when an external signature is outside the supported contract."""


class FFIType(Enum):
    """Closed foreign types with an explicit native ABI class."""

    TRIT = "trit"
    TRYTE = "tryte"
    I64 = "i64"
    F64 = "f64"
    BYTES_VIEW = "bytes_view"
    TEXT_VIEW = "text_view"

    @property
    def abi_class(self) -> str:
        if self is FFIType.F64:
            return "float"
        if self in (FFIType.BYTES_VIEW, FFIType.TEXT_VIEW):
            return "memory"
        return "integer"

    @property
    def is_buffer_view(self) -> bool:
        return self in (FFIType.BYTES_VIEW, FFIType.TEXT_VIEW)


_SYMBOL = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ABI_VERSION = re.compile(r"^s3-ffi/[0-9]+\.[0-9]+$")


@dataclass(frozen=True, slots=True)
class FFISignature:
    """A named external function signature over the closed FFI type set."""

    symbol: str
    parameters: tuple[FFIType, ...]
    result: FFIType

    def __post_init__(self) -> None:
        if not _SYMBOL.fullmatch(self.symbol):
            raise FFIError(f"invalid external symbol {self.symbol!r}")
        if not isinstance(self.result, FFIType):
            raise FFIError("external result must be an FFIType")
        if any(not isinstance(parameter, FFIType) for parameter in self.parameters):
            raise FFIError("external parameters must be scalar FFI types")

    @property
    def integer_parameter_count(self) -> int:
        return sum(parameter.abi_class == "integer" for parameter in self.parameters)

    @property
    def float_parameter_count(self) -> int:
        return sum(parameter.abi_class == "float" for parameter in self.parameters)

    @property
    def buffer_parameter_count(self) -> int:
        return sum(parameter.is_buffer_view for parameter in self.parameters)


@dataclass(frozen=True, slots=True)
class FFIContract:
    """Explicit ABI envelope; it does not expose raw pointers to S3 code."""

    version: str = "s3-ffi/1.0"
    calling_convention: str = "sysv-amd64"
    integer_widths: tuple[tuple[str, int], ...] = (("i64", 64), ("trit", 8), ("tryte", 64))
    boolean_representation: str = "i8-0-or-1"
    return_convention: str = "scalar-or-explicit-status"
    struct_layout: str = "abi-marked-only"
    error_convention: str = "explicit-status"
    buffer_convention: str = "pointer-plus-length-call-scoped"
    ownership_transfer: str = "caller-retains-unless-explicit"
    raw_pointers_contained: bool = True
    thread_safety: str = "single-thread-per-loaded-image"
    concurrency_model: str = "process-isolated-or-externally-serialized"

    def __post_init__(self) -> None:
        if _ABI_VERSION.fullmatch(self.version) is None:
            raise FFIError("FFI contract version is invalid")
        if self.calling_convention not in {"sysv-amd64", "c-platform-default"}:
            raise FFIError("unsupported FFI calling convention")
        if not self.raw_pointers_contained:
            raise FFIError("raw pointers must remain contained inside the FFI boundary")
        if self.thread_safety != "single-thread-per-loaded-image":
            raise FFIError(
                "FFI ABI uses shared per-image runtime state (__s3_frame_count, __s3_instruction_count/__s3_instruction_remaining) and cannot claim concurrent thread-safety"
            )
        if self.concurrency_model != "process-isolated-or-externally-serialized":
            raise FFIError("unsupported FFI concurrency model")
        if tuple(sorted(self.integer_widths)) != self.integer_widths or any(width <= 0 for _, width in self.integer_widths):
            raise FFIError("integer widths must be sorted and positive")

    @property
    def payload(self) -> dict[str, object]:
        return {
            "version": self.version,
            "calling_convention": self.calling_convention,
            "integer_widths": dict(self.integer_widths),
            "boolean_representation": self.boolean_representation,
            "return_convention": self.return_convention,
            "struct_layout": self.struct_layout,
            "error_convention": self.error_convention,
            "buffer_convention": self.buffer_convention,
            "ownership_transfer": self.ownership_transfer,
            "raw_pointers_contained": self.raw_pointers_contained,
            "thread_safety": self.thread_safety,
            "concurrency_model": self.concurrency_model,
        }


def validate_contract(signature: FFISignature, contract: FFIContract | None = None) -> FFIContract:
    """Validate the closed signature and return the explicit ABI contract."""

    validate_signature(signature)
    resolved = contract or FFIContract()
    if signature.buffer_parameter_count and resolved.buffer_convention != "pointer-plus-length-call-scoped":
        raise FFIError("buffer signatures require the bounded call-scoped convention")
    return resolved


def _hash_extra_objects(hasher: "hashlib._Hash", extra_objects: tuple[Path, ...]) -> bool:
    for extra in extra_objects:
        try:
            data = extra.resolve().read_bytes()
        except OSError:
            return False
        hasher.update(b"\0extra:")
        hasher.update(data)
    return True


def _source_ffi_cache_key(
    *,
    compiler: str,
    source: str,
    optimization: OptimizationLevel,
    mode: SyntaxMode,
    max_instructions: int,
    max_frames: int = DEFAULT_MAX_FRAMES,
    native_policy: str | None,
    extra_objects: tuple[Path, ...],
    predictive_exact: bool = False,
    predictive_small_t_cutoff: int | None = None,
    allow_fp_reassociation: bool = False,
    instruction_budget_mode: str | None = None,
    selective_hp_cost_model: bool = False,
) -> str | None:
    hasher = hashlib.sha256()
    hasher.update(f"ffi_src_v1\0{compiler_fingerprint()}\0{compiler}\0".encode("utf-8"))
    hasher.update(hashlib.sha256(source.encode("utf-8")).hexdigest().encode("ascii"))
    cutoff_part = "" if predictive_small_t_cutoff is None else str(int(predictive_small_t_cutoff))
    budget_part = str(instruction_budget_mode or "")
    hp_part = "1" if selective_hp_cost_model else "0"
    hasher.update(
        f"\0{optimization.value}\0{mode.value}\0{max_instructions}\0{max_frames}\0"
        f"{native_policy or ''}\0{'1' if predictive_exact else '0'}\0"
        f"{cutoff_part}\0{'1' if allow_fp_reassociation else '0'}\0"
        f"{budget_part}\0{hp_part}".encode("utf-8")
    )
    if not _hash_extra_objects(hasher, extra_objects):
        return None
    return hasher.hexdigest()


def _assembly_ffi_cache_key(
    *,
    compiler: str,
    ordinary_assembly: object,
    max_instructions: int,
    max_frames: int = DEFAULT_MAX_FRAMES,
    native_policy: str | None,
    extra_objects: tuple[Path, ...],
    instruction_budget_mode: str | None = None,
    selective_hp_cost_model: bool = False,
) -> str | None:
    hasher = hashlib.sha256()
    hasher.update(f"ffi_asm_v1\0{compiler_fingerprint()}\0{compiler}\0".encode("utf-8"))
    hasher.update(assembly_program_digest(ordinary_assembly).encode("ascii"))
    hasher.update(
        f"\0{max_instructions}\0{max_frames}\0{native_policy or ''}\0"
        f"{str(instruction_budget_mode or '')}\0{'1' if selective_hp_cost_model else '0'}".encode("utf-8")
    )
    if not _hash_extra_objects(hasher, extra_objects):
        return None
    return hasher.hexdigest()


def _build_shared_from_compilation(
    compilation: object,
    output: Path,
    *,
    extra_objects: tuple[Path, ...] = (),
    keep_assembly: Path | None = None,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    native_policy: str | None = None,
    instruction_budget_mode: str | None = None,
    selective_hp_cost_model: bool = False,
    extra_cache_keys: tuple[str, ...] = (),
) -> Path:
    from .pipeline import CompilationResult

    if not isinstance(compilation, CompilationResult):
        raise TypeError("compilation must be a CompilationResult")

    _, ordinary_assembly = compilation.require_ordinary_artifacts()
    can_cache = (
        _x86_64_mod.generate_ffi_assembly is _REAL_GENERATE_FFI_ASSEMBLY
        and _x86_64_mod.NativeToolchain is _REAL_NATIVE_TOOLCHAIN
    )
    toolchain = _x86_64_mod.NativeToolchain.detect() if can_cache else None
    asm_key: str | None = None
    if can_cache and toolchain is not None:
        asm_key = _assembly_ffi_cache_key(
            compiler=toolchain.compiler,
            ordinary_assembly=ordinary_assembly,
            max_instructions=max_instructions,
            max_frames=max_frames,
            native_policy=native_policy,
            extra_objects=extra_objects,
            instruction_budget_mode=instruction_budget_mode,
            selective_hp_cost_model=selective_hp_cost_model,
        )
        if asm_key is not None and load_cached_ffi_artifact(
            asm_key, output, keep_assembly=keep_assembly
        ):
            for key in extra_cache_keys:
                if key:
                    alias_cached_ffi_artifact(asm_key, key)
            return output.resolve()

    extra_gen_kwargs: dict[str, object] = {}
    if instruction_budget_mode is not None:
        extra_gen_kwargs["instruction_budget_mode"] = instruction_budget_mode
    if selective_hp_cost_model:
        extra_gen_kwargs["selective_hp_cost_model"] = selective_hp_cost_model
    assembly = _x86_64_mod.generate_ffi_assembly(
        ordinary_assembly,
        max_frames=max_frames,
        max_instructions=max_instructions,
        native_policy=native_policy,
        **extra_gen_kwargs,
    )
    if toolchain is None:
        toolchain = _x86_64_mod.NativeToolchain.detect()
    built = toolchain.build_shared(
        assembly,
        output,
        extra_objects=extra_objects,
        keep_assembly=keep_assembly,
    )
    if can_cache:
        store_keys = (*(key for key in extra_cache_keys if key), *([asm_key] if asm_key else []))
        for key in store_keys:
            store_cached_ffi_artifact(key, built, assembly)
    return built


def build_shared_library(
    source: str,
    output: Path,
    *,
    extra_objects: tuple[Path, ...] = (),
    keep_assembly: Path | None = None,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    native_policy: str | None = None,
    optimization: OptimizationLevel | str = OptimizationLevel.O0,
    mode: SyntaxMode = SyntaxMode.V0_6,
    predictive_exact: bool | None = None,
    predictive_small_t_cutoff: int | None = None,
    allow_fp_reassociation: bool = False,
    instruction_budget_mode: str | None = None,
    selective_hp_cost_model: bool = False,
) -> Path:
    """Compile ordinary S3 source into a real Linux FFI shared object."""

    opt_level = OptimizationLevel.parse(optimization)
    effective_predictive = resolve_predictive_exact_flag(predictive_exact)
    can_cache = (
        _pipeline_mod.compile_source is _REAL_COMPILE_SOURCE
        and _x86_64_mod.generate_ffi_assembly is _REAL_GENERATE_FFI_ASSEMBLY
        and _x86_64_mod.NativeToolchain is _REAL_NATIVE_TOOLCHAIN
    )
    src_key: str | None = None
    if can_cache:
        toolchain = _x86_64_mod.NativeToolchain.detect()
        src_key = _source_ffi_cache_key(
            compiler=toolchain.compiler,
            source=source,
            optimization=opt_level,
            mode=mode,
            max_instructions=max_instructions,
            max_frames=max_frames,
            native_policy=native_policy,
            extra_objects=extra_objects,
            predictive_exact=effective_predictive,
            predictive_small_t_cutoff=predictive_small_t_cutoff,
            allow_fp_reassociation=allow_fp_reassociation,
            instruction_budget_mode=instruction_budget_mode,
            selective_hp_cost_model=selective_hp_cost_model,
        )
        if src_key is not None and load_cached_ffi_artifact(
            src_key, output, keep_assembly=keep_assembly
        ):
            return output.resolve()

    result = _pipeline_mod.compile_source(
        source,
        optimization,
        mode=mode,
        predictive_exact=effective_predictive,
        predictive_small_t_cutoff=predictive_small_t_cutoff,
        allow_fp_reassociation=allow_fp_reassociation,
    )
    return _build_shared_from_compilation(
        result,
        output,
        extra_objects=extra_objects,
        keep_assembly=keep_assembly,
        max_instructions=max_instructions,
        max_frames=max_frames,
        native_policy=native_policy,
        instruction_budget_mode=instruction_budget_mode,
        selective_hp_cost_model=selective_hp_cost_model,
        extra_cache_keys=(src_key,) if src_key is not None else (),
    )


def build_shared_library_from_compilation(
    compilation: object,
    output: Path,
    *,
    extra_objects: tuple[Path, ...] = (),
    keep_assembly: Path | None = None,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    native_policy: str | None = None,
    instruction_budget_mode: str | None = None,
    selective_hp_cost_model: bool = False,
) -> Path:
    """Build a shared library from an already compiled S3 result.

    This keeps callers such as the persistent compute runtime on the existing
    CompilationCache path instead of compiling the same source a second time.
    """

    return _build_shared_from_compilation(
        compilation,
        output,
        extra_objects=extra_objects,
        keep_assembly=keep_assembly,
        max_instructions=max_instructions,
        max_frames=max_frames,
        native_policy=native_policy,
        instruction_budget_mode=instruction_budget_mode,
        selective_hp_cost_model=selective_hp_cost_model,
    )


def validate_signature(signature: FFISignature) -> FFISignature:
    """Return a validated signature for callers that accept user data."""

    if not isinstance(signature, FFISignature):
        raise FFIError("expected FFISignature")
    return signature


@dataclass(frozen=True, slots=True)
class FFIHandle:
    """Opaque, process-local handle; its integer is not a native pointer."""

    value: int

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, int) or self.value <= 0:
            raise FFIError("FFI handle must be a positive opaque integer")


class FFIBufferRegistry:
    """Bounded ownership registry for call-scoped FFI byte buffers."""

    def __init__(self, *, max_buffers: int = 256, max_bytes: int = 1 << 20) -> None:
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (max_buffers, max_bytes)):
            raise ValueError("FFI buffer bounds must be positive integers")
        self.max_buffers = max_buffers
        self.max_bytes = max_bytes
        self._buffers: dict[FFIHandle, bytearray] = {}
        self._next = 1
        self._lock = Lock()

    def acquire(self, data: bytes | bytearray) -> FFIHandle:
        if not isinstance(data, (bytes, bytearray)):
            raise FFIError("FFI buffer data must be bytes")
        if len(data) > self.max_bytes:
            raise FFIError("FFI buffer exceeds bound")
        with self._lock:
            if len(self._buffers) >= self.max_buffers:
                raise FFIError("FFI buffer count exceeds bound")
            handle = FFIHandle(self._next)
            self._next += 1
            self._buffers[handle] = bytearray(data)
            return handle

    def view(self, handle: FFIHandle) -> bytes:
        with self._lock:
            try:
                return bytes(self._buffers[handle])
            except KeyError as error:
                raise FFIError("FFI handle is closed or unknown") from error

    def write(self, handle: FFIHandle, data: bytes | bytearray) -> None:
        if not isinstance(data, (bytes, bytearray)) or len(data) > self.max_bytes:
            raise FFIError("FFI buffer data exceeds bound")
        with self._lock:
            if handle not in self._buffers:
                raise FFIError("FFI handle is closed or unknown")
            self._buffers[handle] = bytearray(data)

    def release(self, handle: FFIHandle) -> None:
        with self._lock:
            if self._buffers.pop(handle, None) is None:
                raise FFIError("FFI handle is closed or unknown")
