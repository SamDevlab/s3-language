"""Experimental persistent execution for bounded S3 numeric kernels.

S3 Compute V1 intentionally exposes one narrow ABI: an immutable i64 input
slice, two i64 dimensions, a mutable i64 output slice, and an i64 status. Native
buffers are caller-owned ``array('q')`` objects pinned for the duration of each
call. S3 source never receives a raw pointer value.
"""

from __future__ import annotations

import ctypes
import hashlib
import platform
import shutil
import tempfile
import time
from array import array
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from threading import RLock
from typing import Any
from weakref import ReferenceType, ref

from .backends.x86_64 import NativeToolchain, generate_ffi_assembly
from .backends.x86_64.toolchain import (
    assembly_program_digest,
    compiler_fingerprint,
    load_cached_ffi_artifact,
    store_cached_ffi_artifact,
)
from .ffi import FFIContract
from .ir import IRType
from .ir_emulator import IRExecutionError, execute_ir
from .lexer import SyntaxMode
from .optimizer import OptimizationLevel
from .pipeline import CompilationCache, CompilationCacheInfo, CompilationResult

_REAL_NATIVE_TOOLCHAIN = NativeToolchain
_REAL_GENERATE_FFI_ASSEMBLY = generate_ffi_assembly


COMPUTE_ABI_VERSION = "s3-compute/1.0"
DEFAULT_MAX_CELLS = 16_777_216
DEFAULT_COMPUTE_MAX_INSTRUCTIONS = 100_000_000
_I64_MAX = (1 << 63) - 1
_I64_BYTES = ctypes.sizeof(ctypes.c_int64)
_I64_POINTER = ctypes.POINTER(ctypes.c_int64)


class ComputeError(RuntimeError):
    """Base error for S3 Compute runtime failures."""


class ComputeBackendError(ComputeError):
    """Raised when the requested backend or kernel ABI is unavailable."""


class KernelClosedError(ComputeError):
    """Raised when a closed kernel handle is used."""


class KernelExecutionError(ComputeError):
    """Raised when an S3 kernel returns a non-zero status."""

    def __init__(self, status: int) -> None:
        self.status = status
        super().__init__(f"S3 kernel returned status {status}")


class KernelTrapError(ComputeError):
    """Raised when native S3 code hits a checked runtime failure."""

    def __init__(self) -> None:
        self.status = 1
        super().__init__("native S3 kernel trapped (bounds, frame, instruction, or runtime check)")


class ComputeBackend(str, Enum):
    NATIVE = "native"
    HOSTED = "hosted"


@dataclass(frozen=True, slots=True)
class KernelPreparationMetrics:
    backend: str
    compilation_ns: int
    compilation_cache_hit: bool
    native_codegen_ns: int
    native_build_ns: int
    library_load_ns: int


@dataclass(frozen=True, slots=True)
class KernelExecutionResult:
    backend: str
    status: int
    elapsed_ns: int
    kernel_ns: int
    host_calls: int
    input_bytes: int
    output_bytes: int
    copied_bytes: int


@dataclass(frozen=True, slots=True)
class KernelMetrics:
    calls: int
    elapsed_ns: int
    kernel_ns: int
    input_bytes: int
    output_bytes: int
    copied_bytes: int


@dataclass(frozen=True, slots=True)
class NativeKernelArtifact:
    """A copied native kernel library and the metadata needed to call it."""

    path: Path
    kernel_symbol: str
    entry_symbol: str
    source_sha256: str
    abi_version: str


class S3ComputeRuntime:
    """Process-local S3 compiler cache and explicit native/hosted preparation."""

    def __init__(
        self,
        *,
        backend: ComputeBackend | str = ComputeBackend.NATIVE,
        optimization: OptimizationLevel | str = OptimizationLevel.O1,
        max_compilations: int = 32,
        max_cells: int = DEFAULT_MAX_CELLS,
        max_instructions: int = DEFAULT_COMPUTE_MAX_INSTRUCTIONS,
        native_policy: str | None = None,
        instruction_budget_mode: str | None = None,
        selective_hp_cost_model: bool = False,
    ) -> None:
        try:
            self.backend = ComputeBackend(backend)
        except (TypeError, ValueError) as error:
            raise ValueError("backend must be 'native' or 'hosted'") from error
        if isinstance(max_cells, bool) or not isinstance(max_cells, int) or max_cells <= 0:
            raise ValueError("max_cells must be a positive integer")
        if isinstance(max_instructions, bool) or not isinstance(max_instructions, int) or max_instructions <= 0:
            raise ValueError("max_instructions must be a positive integer")
        self.optimization = OptimizationLevel.parse(optimization)
        self.max_cells = max_cells
        self.max_instructions = max_instructions
        self.native_policy = native_policy
        self.instruction_budget_mode = instruction_budget_mode
        self.selective_hp_cost_model = bool(selective_hp_cost_model)
        self._compilation_cache = CompilationCache(max_entries=max_compilations)
        self._handles: set[KernelHandle] = set()
        self._lock = RLock()
        self._closed = False

    @property
    def compilation_cache_info(self) -> CompilationCacheInfo:
        return self._compilation_cache.info()

    def prepare_kernel(
        self,
        source: str,
        symbol: str = "conway_step",
        *,
        mode: SyntaxMode = SyntaxMode.V0_6,
    ) -> "KernelHandle":
        """Compile or reuse source and prepare one exported i64-grid function."""

        if not isinstance(source, str):
            raise TypeError("source must be S3 source text")
        if not isinstance(symbol, str) or not symbol.isidentifier():
            raise ValueError("kernel symbol must be a valid identifier")
        if not isinstance(mode, SyntaxMode):
            raise TypeError("mode must be a SyntaxMode")

        with self._lock:
            if self._closed:
                raise KernelClosedError("compute runtime is closed")
            before = self._compilation_cache.info()
            started = time.perf_counter_ns()
            compilation = self._compilation_cache.compile(
                source, self.optimization, mode=mode
            )
            compilation_ns = time.perf_counter_ns() - started
            after = self._compilation_cache.info()
            cache_hit = after.hits > before.hits
            _validate_grid_kernel(compilation, symbol)
            source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()

            if self.backend is ComputeBackend.HOSTED:
                handle = KernelHandle(
                    symbol=symbol,
                    backend=self.backend,
                    source_hash=source_hash,
                    optimization=self.optimization.value,
                    compilation=compilation,
                    max_cells=self.max_cells,
                    runtime_reference=ref(self),
                    preparation=KernelPreparationMetrics(
                        backend=self.backend.value,
                        compilation_ns=compilation_ns,
                        compilation_cache_hit=cache_hit,
                        native_codegen_ns=0,
                        native_build_ns=0,
                        library_load_ns=0,
                    ),
                )
                self._handles.add(handle)
                return handle

            _require_linux_x86_64()
            _, ordinary_assembly = compilation.require_ordinary_artifacts()
            wrapper_base = f"__s3_compute_{source_hash[:16]}"
            suffix = 0
            while wrapper_base in source or any(
                wrapper_base in item.name for item in ordinary_assembly.functions
            ):
                suffix += 1
                wrapper_base = f"__s3_compute_{source_hash[:16]}_{suffix}"
            recovery_symbol = f"{wrapper_base}_recover_error"
            invoke_symbol = f"{wrapper_base}_invoke"

            temporary = tempfile.TemporaryDirectory(prefix="s3-compute-kernel-")
            shared_object = Path(temporary.name) / "kernel.so"
            library = None
            function = None
            try:
                toolchain = NativeToolchain.detect()
                can_cache = (
                    generate_ffi_assembly is _REAL_GENERATE_FFI_ASSEMBLY
                    and NativeToolchain is _REAL_NATIVE_TOOLCHAIN
                    and type(toolchain) is _REAL_NATIVE_TOOLCHAIN
                )
                cache_key: str | None = None
                cache_hit = False
                native_codegen_ns = 0
                native_build_ns = 0
                if can_cache:
                    cache_started = time.perf_counter_ns()
                    extra_key = ""
                    if self.instruction_budget_mode is not None or self.selective_hp_cost_model:
                        extra_key = f"\0{self.instruction_budget_mode or ''}\0{int(self.selective_hp_cost_model)}"
                    key_material = (
                        f"compute_l3_v1\0{compiler_fingerprint()}\0{toolchain.compiler}\0"
                        f"{assembly_program_digest(ordinary_assembly)}\0{symbol}\0"
                        f"{wrapper_base}\0{recovery_symbol}\0{self.max_instructions}\0"
                        f"{self.native_policy or ''}\0{COMPUTE_ABI_VERSION}{extra_key}"
                    )
                    cache_key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
                    if load_cached_ffi_artifact(cache_key, shared_object):
                        native_build_ns = time.perf_counter_ns() - cache_started
                        cache_hit = True
                if not cache_hit:
                    started = time.perf_counter_ns()
                    codegen_kwargs: dict[str, Any] = {}
                    if self.instruction_budget_mode is not None:
                        codegen_kwargs["instruction_budget_mode"] = self.instruction_budget_mode
                    if self.selective_hp_cost_model:
                        codegen_kwargs["selective_hp_cost_model"] = True
                    native_assembly = generate_ffi_assembly(
                        ordinary_assembly,
                        max_instructions=self.max_instructions,
                        native_policy=self.native_policy,
                        recoverable_error_handler=recovery_symbol,
                        **codegen_kwargs,
                    )
                    native_assembly, invoke_symbol = _append_compute_ffi_wrapper(
                        native_assembly,
                        kernel_symbol=symbol,
                        wrapper_base=wrapper_base,
                        recovery_symbol=recovery_symbol,
                        max_instructions=self.max_instructions,
                    )
                    native_codegen_ns = time.perf_counter_ns() - started
                    started = time.perf_counter_ns()
                    toolchain.build_shared(native_assembly, shared_object)
                    native_build_ns = time.perf_counter_ns() - started
                    if cache_key is not None:
                        store_cached_ffi_artifact(cache_key, shared_object, native_assembly)
                started = time.perf_counter_ns()
                library = ctypes.CDLL(str(shared_object))
                function = getattr(library, invoke_symbol)
                function.argtypes = [
                    _I64_POINTER,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    _I64_POINTER,
                    ctypes.c_int64,
                    _I64_POINTER,
                ]
                function.restype = ctypes.c_int64
                library_load_ns = time.perf_counter_ns() - started
            except BaseException:
                function = None
                try:
                    if library is not None:
                        _unload_native_library(library)
                finally:
                    temporary.cleanup()
                raise

            handle = KernelHandle(
                symbol=symbol,
                backend=self.backend,
                source_hash=source_hash,
                optimization=self.optimization.value,
                compilation=compilation,
                max_cells=self.max_cells,
                runtime_reference=ref(self),
                native_function=function,
                native_library=library,
                native_library_path=shared_object,
                native_invoke_symbol=invoke_symbol,
                temporary_directory=temporary,
                preparation=KernelPreparationMetrics(
                    backend=self.backend.value,
                    compilation_ns=compilation_ns,
                    compilation_cache_hit=cache_hit,
                    native_codegen_ns=native_codegen_ns,
                    native_build_ns=native_build_ns,
                    library_load_ns=library_load_ns,
                ),
            )
            self._handles.add(handle)
            return handle

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handles = tuple(self._handles)
            self._handles.clear()
        for handle in handles:
            handle.close()

    def _forget_handle(self, handle: "KernelHandle") -> None:
        with self._lock:
            self._handles.discard(handle)

    def __enter__(self) -> "S3ComputeRuntime":
        if self._closed:
            raise KernelClosedError("compute runtime is closed")
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()


class KernelHandle:
    """Loaded S3 grid kernel; each call uses the same compiled code and module."""

    def __init__(
        self,
        *,
        symbol: str,
        backend: ComputeBackend,
        source_hash: str,
        optimization: str,
        compilation: CompilationResult,
        max_cells: int,
        preparation: KernelPreparationMetrics,
        runtime_reference: ReferenceType[S3ComputeRuntime] | None = None,
        native_function: Any = None,
        native_library: Any = None,
        native_library_path: Path | None = None,
        native_invoke_symbol: str | None = None,
        temporary_directory: tempfile.TemporaryDirectory[str] | None = None,
    ) -> None:
        self.symbol = symbol
        self.backend = backend
        self.source_hash = source_hash
        self.abi_version = COMPUTE_ABI_VERSION
        self.ffi_contract = FFIContract()
        self.optimization = optimization
        self.preparation = preparation
        self._compilation = compilation if backend is ComputeBackend.HOSTED else None
        self._native_function = native_function
        self._native_library = native_library
        self._native_library_path = native_library_path
        self._native_invoke_symbol = native_invoke_symbol
        self._temporary_directory = temporary_directory
        self._runtime_reference = runtime_reference
        self._max_cells = max_cells
        self._closed = False
        self._lock = RLock()
        self._calls = 0
        self._elapsed_ns = 0
        self._kernel_ns = 0
        self._input_bytes = 0
        self._output_bytes = 0
        self._copied_bytes = 0

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def metrics(self) -> KernelMetrics:
        with self._lock:
            return KernelMetrics(
                calls=self._calls,
                elapsed_ns=self._elapsed_ns,
                kernel_ns=self._kernel_ns,
                input_bytes=self._input_bytes,
                output_bytes=self._output_bytes,
                copied_bytes=self._copied_bytes,
            )

    def export_native_artifact(self, destination: Path) -> NativeKernelArtifact:
        """Copy the loaded native library while its handle is protected from close."""

        target = Path(destination)
        with self._lock:
            if self._closed:
                raise KernelClosedError("kernel handle is closed")
            if (
                self.backend is not ComputeBackend.NATIVE
                or self._native_library is None
                or self._native_library_path is None
                or self._native_invoke_symbol is None
            ):
                raise ComputeBackendError("only a prepared native kernel can be exported")
            source = self._native_library_path
            if not source.is_file():
                raise ComputeBackendError("prepared native library is unavailable")
            target.parent.mkdir(parents=True, exist_ok=True)
            created = False
            try:
                with source.open("rb") as source_file, target.open("xb") as target_file:
                    created = True
                    shutil.copyfileobj(source_file, target_file)
            except BaseException:
                if created:
                    try:
                        target.unlink()
                    except FileNotFoundError:
                        pass
                raise
            return NativeKernelArtifact(
                path=target,
                kernel_symbol=self.symbol,
                entry_symbol=self._native_invoke_symbol,
                source_sha256=self.source_hash,
                abi_version=self.abi_version,
            )

    def execute(
        self,
        input_buffer: array,
        width: int,
        height: int,
        output_buffer: array,
    ) -> KernelExecutionResult:
        """Run one full grid generation using pinned caller-owned i64 arrays."""

        with self._lock:
            if self._closed:
                raise KernelClosedError("kernel handle is closed")
        started = time.perf_counter_ns()
        cell_count = _validate_grid_buffers(
            input_buffer,
            width,
            height,
            output_buffer,
            max_cells=self._max_cells,
        )
        input_view = memoryview(input_buffer)
        output_view = memoryview(output_buffer)
        try:
            input_address = input_buffer.buffer_info()[0]
            output_address = output_buffer.buffer_info()[0]
            input_end = input_address + cell_count * _I64_BYTES
            output_end = output_address + len(output_view) * _I64_BYTES
            if input_address < output_end and output_address < input_end:
                raise ValueError("input and output buffers must not overlap")

            with self._lock:
                if self._closed:
                    raise KernelClosedError("kernel handle is closed")
                function_started = time.perf_counter_ns()
                if self.backend is ComputeBackend.NATIVE:
                    function = self._native_function
                    if function is None:
                        raise KernelClosedError("native kernel handle is closed")
                    trap_flag = ctypes.c_int64(0)
                    status = int(
                        function(
                            ctypes.cast(input_address, _I64_POINTER),
                            len(input_view),
                            width,
                            height,
                            ctypes.cast(output_address, _I64_POINTER),
                            len(output_view),
                            ctypes.byref(trap_flag),
                        )
                    )
                    if trap_flag.value:
                        raise KernelTrapError()
                    copied_bytes = 0
                else:
                    compilation = self._compilation
                    if compilation is None or compilation.ir is None:
                        raise ComputeBackendError("hosted kernel IR is unavailable")
                    try:
                        status = int(
                            execute_ir(
                                compilation.ir,
                                entry=self.symbol,
                                arguments=(input_buffer, width, height, output_buffer),
                            )
                        )
                    except IRExecutionError as error:
                        raise ComputeError(f"hosted S3 kernel failed: {error}") from error
                    copied_bytes = (
                        len(input_view) + len(output_view) * 2
                    ) * _I64_BYTES
                kernel_ns = time.perf_counter_ns() - function_started
                elapsed_ns = time.perf_counter_ns() - started
                if status != 0:
                    raise KernelExecutionError(status)
                input_bytes = cell_count * _I64_BYTES
                output_bytes = cell_count * _I64_BYTES
                self._calls += 1
                self._elapsed_ns += elapsed_ns
                self._kernel_ns += kernel_ns
                self._input_bytes += input_bytes
                self._output_bytes += output_bytes
                self._copied_bytes += copied_bytes
                return KernelExecutionResult(
                    backend=self.backend.value,
                    status=status,
                    elapsed_ns=elapsed_ns,
                    kernel_ns=kernel_ns,
                    host_calls=1,
                    input_bytes=input_bytes,
                    output_bytes=output_bytes,
                    copied_bytes=copied_bytes,
                )
        finally:
            input_view.release()
            output_view.release()

    def close(self) -> None:
        runtime = None
        try:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                self._native_function = None
                library = self._native_library
                self._native_library = None
                self._native_library_path = None
                self._native_invoke_symbol = None
                self._compilation = None
                temporary = self._temporary_directory
                self._temporary_directory = None
                runtime_reference = self._runtime_reference
                self._runtime_reference = None
                runtime = (
                    runtime_reference()
                    if runtime_reference is not None
                    else None
                )
                try:
                    if library is not None:
                        _unload_native_library(library)
                finally:
                    if temporary is not None:
                        temporary.cleanup()
        finally:
            if runtime is not None:
                runtime._forget_handle(self)

    def __enter__(self) -> "KernelHandle":
        if self._closed:
            raise KernelClosedError("kernel handle is closed")
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()


def _validate_grid_kernel(compilation: CompilationResult, symbol: str) -> None:
    if compilation.ir is None:
        raise ComputeBackendError("async S3 source has no ordinary grid-kernel IR")
    function = next(
        (item for item in compilation.ir.functions if item.name == symbol), None
    )
    if function is None or not function.exported:
        raise ComputeBackendError(f"S3 kernel '{symbol}' must be an exported function")
    if function.return_type is not IRType.I64 or len(function.parameters) != 6:
        raise ComputeBackendError(
            "grid kernel ABI is (readonly i64 slice, i64, i64, mutable i64 slice) -> i64"
        )
    first, first_length, width, height, output, output_length = function.parameters
    if not (
        first.type is IRType.REFERENCE
        and first.reference_target is IRType.I64
        and first.reference_is_slice
        and not first.reference_mutable
        and first.slice_length_register == first_length.register
        and first_length.type is IRType.I64
        and width.type is IRType.I64
        and height.type is IRType.I64
        and output.type is IRType.REFERENCE
        and output.reference_target is IRType.I64
        and output.reference_is_slice
        and output.reference_mutable
        and output.slice_length_register == output_length.register
        and output_length.type is IRType.I64
    ):
        raise ComputeBackendError(
            "grid kernel ABI is (readonly i64 slice, i64, i64, mutable i64 slice) -> i64"
        )


def _validate_grid_buffers(
    input_buffer: object,
    width: object,
    height: object,
    output_buffer: object,
    *,
    max_cells: int,
) -> int:
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (width, height)):
        raise TypeError("grid dimensions must be integers")
    if width <= 0 or height <= 0:
        raise ValueError("grid dimensions must be positive")
    if width > _I64_MAX or height > _I64_MAX or width > _I64_MAX // height:
        raise ValueError("grid dimensions overflow the i64 ABI")
    cell_count = width * height
    if cell_count > max_cells:
        raise ValueError(f"grid exceeds configured limit of {max_cells} cells")
    _validate_i64_array(input_buffer, "input")
    _validate_i64_array(output_buffer, "output")
    if len(input_buffer) != cell_count:
        raise ValueError("input length must equal width * height")
    if len(output_buffer) < cell_count:
        raise ValueError("output capacity is smaller than width * height")
    return cell_count


def _validate_i64_array(value: object, name: str) -> None:
    if not isinstance(value, array) or value.typecode != "q" or value.itemsize != _I64_BYTES:
        raise TypeError(f"{name} must be a signed 64-bit array('q') buffer")
    view = memoryview(value)
    try:
        if (
            view.ndim != 1
            or view.itemsize != _I64_BYTES
            or view.format != "q"
            or not view.c_contiguous
            or view.readonly
        ):
            raise TypeError(f"{name} must be a contiguous writable i64 buffer")
    finally:
        view.release()


def _require_linux_x86_64() -> None:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise ComputeBackendError(
            "native S3 Compute V1 requires Linux x86-64; select backend='hosted' explicitly"
        )


def _append_compute_ffi_wrapper(
    assembly: str,
    *,
    kernel_symbol: str,
    wrapper_base: str,
    recovery_symbol: str,
    max_instructions: int,
) -> tuple[str, str]:
    """Add a call-scoped budget reset and recoverable native FFI boundary."""

    base = wrapper_base
    invoke_symbol = f"{base}_invoke"
    active_frame = f"{base}_active_frame"

    if "__s3_instruction_remaining:" in assembly:
        reset_budget = "\n".join(
            (
                f"    movabs rax, {max_instructions}",
                "    mov qword ptr [rip + __s3_instruction_remaining], rax",
            )
        )
    elif "__s3_instruction_count:" in assembly:
        reset_budget = "    mov qword ptr [rip + __s3_instruction_count], 0"
    else:
        raise ComputeBackendError("native FFI artifact has no instruction-budget state")

    boundary = f"""
.section .text
.globl {invoke_symbol}
.type {invoke_symbol}, @function
{invoke_symbol}:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    mov r11, qword ptr [rbp + 16]
    mov qword ptr [rbp - 48], r11
    mov qword ptr [r11], 0
{reset_budget}
    mov qword ptr [rip + __s3_frame_count], 0
    mov qword ptr [rip + {active_frame}], rbp
    call {kernel_symbol}
    mov qword ptr [rip + {active_frame}], 0
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
.size {invoke_symbol}, .-{invoke_symbol}

.type {recovery_symbol}, @function
{recovery_symbol}:
    mov r10, qword ptr [rip + {active_frame}]
    test r10, r10
    jz .L{base}_invalid_recovery
    mov qword ptr [rip + {active_frame}], 0
    mov qword ptr [rip + __s3_frame_count], 0
    mov r11, qword ptr [r10 - 48]
    mov qword ptr [r11], 1
    mov rbx, qword ptr [r10 - 8]
    mov r12, qword ptr [r10 - 16]
    mov r13, qword ptr [r10 - 24]
    mov r14, qword ptr [r10 - 32]
    mov r15, qword ptr [r10 - 40]
    mov rbp, qword ptr [r10]
    lea rsp, [r10 + 8]
    xor eax, eax
    ret
.L{base}_invalid_recovery:
    ud2
.size {recovery_symbol}, .-{recovery_symbol}

.section .bss
.align 8
{active_frame}:
    .zero 8
"""
    return f"{assembly.rstrip()}\n{boundary.lstrip()}", invoke_symbol


def _unload_native_library(library: Any) -> None:
    """Explicitly release a Linux CDLL handle after active calls have stopped."""

    handle = getattr(library, "_handle", 0)
    if not handle:
        return
    try:
        import _ctypes

        dlclose = _ctypes.dlclose
    except (ImportError, AttributeError) as error:
        raise ComputeBackendError("Python runtime cannot unload native S3 libraries") from error
    dlclose(handle)
    library._handle = 0
