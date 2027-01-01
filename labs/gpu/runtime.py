from __future__ import annotations

import logging
import struct
import time
from dataclasses import dataclass
from typing import Any, Callable

from labs.gpu.wgsl_lowering import CompiledGpuKernel

_GPU_LOGGER = logging.getLogger("s3.gpu.runtime")


class GpuRuntimeError(RuntimeError):
    """Raised when GPU initialization, compilation, or dispatch fails."""


class GpuIntegrityError(GpuRuntimeError):
    """Raised when GPU buffer integrity or safe size bounds fail."""


SAFE_BUFFER_BYTES = 32768 * 4  # 131072 bytes (provisional safe per-buffer limit observed on RX 580)


@dataclass(frozen=True)
class GpuBufferLimits:
    """Distinguishes per-buffer bytes, total resident bytes, simultaneous buffers, and provisional status."""

    per_buffer_bytes: int = SAFE_BUFFER_BYTES
    total_resident_bytes: int = SAFE_BUFFER_BYTES * 4
    max_simultaneous_buffers: int = 8
    provisional: bool = True

    def validate_buffers(self, buffer_sizes: dict[str, int], *, allow_unsafe: bool = False) -> None:
        if allow_unsafe:
            return
        if len(buffer_sizes) > self.max_simultaneous_buffers:
            raise GpuIntegrityError(
                f"simultaneous storage buffers ({len(buffer_sizes)}) exceed safe limit ({self.max_simultaneous_buffers})"
            )
        total = 0
        for name, nbytes in buffer_sizes.items():
            if nbytes > self.per_buffer_bytes:
                raise GpuIntegrityError(
                    f"buffer '{name}' ({nbytes} bytes) exceeds provisional safe per-buffer limit ({self.per_buffer_bytes} bytes); "
                    "pass allow_unsafe_buffers=True only for disposable diagnostic data"
                )
            total += nbytes
        if total > self.total_resident_bytes:
            raise GpuIntegrityError(
                f"total resident buffer bytes ({total}) exceeds safe aggregate limit ({self.total_resident_bytes} bytes)"
            )


@dataclass(frozen=True)
class GpuDeviceInfo:
    name: str
    vendor: str
    driver: str
    backend: str
    adapter_type: str
    is_physical: bool
    max_buffer_size: int
    max_compute_workgroup_size_x: int
    max_compute_workgroup_size_y: int
    max_compute_invocations_per_workgroup: int
    max_compute_workgroups_per_dimension: int


@dataclass(frozen=True)
class GpuExecutionResult:
    gpu_device_name: str
    gpu_vendor: str
    gpu_driver: str
    gpu_backend: str
    gpu_is_physical: bool
    shader_compiled: bool
    s3_source_hash: str
    gpu_kernel_hash: str
    dispatch_success: bool
    readback_success: bool
    outputs: dict[str, Any]
    pipeline_s: float
    h2d_s: float
    kernel_and_d2h_s: float
    total_s: float
    workgroups: tuple[int, int, int]
    workgroup_size: tuple[int, int, int]
    buffer_bytes: int
    dispatch_s: float = 0.0
    d2h_s: float = 0.0
    integrity_verified: bool = False


def _import_wgpu() -> Any:
    try:
        import wgpu  # type: ignore
    except ImportError as exc:
        raise GpuRuntimeError(
            "wgpu package is not installed in this Python environment"
        ) from exc
    return wgpu


def discover_gpu_devices() -> list[GpuDeviceInfo]:
    wgpu = _import_wgpu()
    devices: list[GpuDeviceInfo] = []
    for adapter in wgpu.gpu.enumerate_adapters_sync():
        info = adapter.info
        adapter_type = str(info.get("adapter_type", "Unknown"))
        is_physical = adapter_type in {"DiscreteGPU", "IntegratedGPU"}
        limits = getattr(adapter, "limits", {}) or {}
        devices.append(
            GpuDeviceInfo(
                name=str(info.get("device", "Unknown")),
                vendor=str(info.get("vendor", "")),
                driver=str(info.get("description", "") or info.get("vendor", "")),
                backend=str(info.get("backend_type", "Unknown")),
                adapter_type=adapter_type,
                is_physical=is_physical,
                max_buffer_size=int(limits.get("max_buffer_size", 268435456)),
                max_compute_workgroup_size_x=int(limits.get("max_compute_workgroup_size_x", 256)),
                max_compute_workgroup_size_y=int(limits.get("max_compute_workgroup_size_y", 256)),
                max_compute_invocations_per_workgroup=int(
                    limits.get("max_compute_invocations_per_workgroup", 256)
                ),
                max_compute_workgroups_per_dimension=int(
                    limits.get("max_compute_workgroups_per_dimension", 65535)
                ),
            )
        )
    return devices


def _pack_uniforms(kernel: CompiledGpuKernel, scalars: dict[str, int | float]) -> bytes:
    if not kernel.uniform_fields:
        return b""
    chunks = bytearray()
    for uf in kernel.uniform_fields:
        if uf.name not in scalars:
            raise GpuRuntimeError(f"missing uniform scalar parameter '{uf.name}'")
        val = scalars[uf.name]
        if uf.wgsl_type == "i32":
            chunks.extend(struct.pack("<i", int(val)))
        else:
            chunks.extend(struct.pack("<f", float(val)))
    # WebGPU uniform buffers must be >= 16 bytes and 16-byte aligned
    while len(chunks) < 16 or (len(chunks) % 16) != 0:
        chunks.extend(b"\x00\x00\x00\x00")
    return bytes(chunks)


class GpuRuntime:
    """Managed wgpu compute runtime for S3 GPU kernels."""

    def __init__(
        self,
        *,
        require_physical: bool = True,
        preferred_backend: str = "Vulkan",
        max_buffer_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self._wgpu = _import_wgpu()
        self.max_buffer_bytes = max_buffer_bytes
        adapters = list(self._wgpu.gpu.enumerate_adapters_sync())
        if not adapters:
            raise GpuRuntimeError("no wgpu adapters found")

        def _score(ad: Any) -> tuple[int, int]:
            info = ad.info
            atype = str(info.get("adapter_type", "Unknown"))
            backend = str(info.get("backend_type", "Unknown"))
            phys_score = 2 if atype == "DiscreteGPU" else (1 if atype == "IntegratedGPU" else 0)
            backend_score = 2 if backend == preferred_backend else (1 if backend in {"Vulkan", "D3D12"} else 0)
            return (phys_score, backend_score)

        adapters.sort(key=_score, reverse=True)
        chosen = adapters[0]
        info = chosen.info
        atype = str(info.get("adapter_type", "Unknown"))
        is_physical = atype in {"DiscreteGPU", "IntegratedGPU"}
        if require_physical and not is_physical:
            raise GpuRuntimeError(
                f"GPU_PHYSICAL_EXECUTION=BLOCKED: best adapter is software ({info.get('device')}, {atype})"
            )

        self.adapter = chosen
        self.device = chosen.request_device_sync()
        limits = getattr(self.device, "limits", {}) or {}
        self.device_info = GpuDeviceInfo(
            name=str(info.get("device", "Unknown")),
            vendor=str(info.get("vendor", "")),
            driver=str(info.get("description", "") or info.get("vendor", "")),
            backend=str(info.get("backend_type", "Unknown")),
            adapter_type=atype,
            is_physical=is_physical,
            max_buffer_size=int(limits.get("max_buffer_size", 268435456)),
            max_compute_workgroup_size_x=int(limits.get("max_compute_workgroup_size_x", 256)),
            max_compute_workgroup_size_y=int(limits.get("max_compute_workgroup_size_y", 256)),
            max_compute_invocations_per_workgroup=int(
                limits.get("max_compute_invocations_per_workgroup", 256)
            ),
            max_compute_workgroups_per_dimension=int(
                limits.get("max_compute_workgroups_per_dimension", 65535)
            ),
        )
        self._pipeline_cache: dict[str, tuple[Any, Any]] = {}

    def _get_or_compile_pipeline(self, kernel: CompiledGpuKernel) -> tuple[Any, Any, float]:
        cached = self._pipeline_cache.get(kernel.gpu_kernel_hash)
        if cached is not None:
            return cached[0], cached[1], 0.0

        t0 = time.perf_counter()
        wgpu = self._wgpu
        shader = self.device.create_shader_module(code=kernel.wgsl_source)
        bg_entries = []
        for b in kernel.bindings:
            if b.kind == "storage_ro":
                btype = wgpu.BufferBindingType.read_only_storage
            elif b.kind == "storage_rw":
                btype = wgpu.BufferBindingType.storage
            else:
                btype = wgpu.BufferBindingType.uniform
            bg_entries.append(
                {
                    "binding": b.binding,
                    "visibility": wgpu.ShaderStage.COMPUTE,
                    "buffer": {"type": btype},
                }
            )
        bgl = self.device.create_bind_group_layout(entries=bg_entries)
        pl = self.device.create_pipeline_layout(bind_group_layouts=[bgl])
        pipeline = self.device.create_compute_pipeline(
            layout=pl,
            compute={"module": shader, "entry_point": "main"},
        )
        pipeline_s = time.perf_counter() - t0
        self._pipeline_cache[kernel.gpu_kernel_hash] = (pipeline, bgl)
        return pipeline, bgl, pipeline_s

    def execute(
        self,
        kernel: CompiledGpuKernel,
        buffers: dict[str, memoryview | bytes | Any],
        scalars: dict[str, int | float],
        *,
        workgroups: tuple[int, int, int],
        readback_names: tuple[str, ...] | None = None,
        verify_integrity: bool = True,
        enforce_safe_bounds: bool = True,
        allow_unsafe_buffers: bool = False,
    ) -> GpuExecutionResult:
        effective_safe_bounds = enforce_safe_bounds and not allow_unsafe_buffers
        wgpu = self._wgpu
        t_total0 = time.perf_counter()
        pipeline, bgl, pipeline_s = self._get_or_compile_pipeline(kernel)

        wg_x, wg_y, wg_z = workgroups
        limit_wg = self.device_info.max_compute_workgroups_per_dimension
        if wg_x < 1 or wg_y < 1 or wg_z < 1 or max(wg_x, wg_y, wg_z) > limit_wg:
            raise GpuRuntimeError(f"workgroups {workgroups} exceed device limit {limit_wg}")

        t_h2d0 = time.perf_counter()
        gpu_buffers: dict[str, Any] = {}
        bind_entries = []
        total_buf_bytes = 0
        storage_sizes: dict[str, int] = {}
        rw_names: list[str] = []

        try:
            for b in kernel.bindings:
                if b.kind == "uniform":
                    ubytes = _pack_uniforms(kernel, scalars)
                    total_buf_bytes += len(ubytes)
                    ubuf = self.device.create_buffer_with_data(
                        data=ubytes,
                        usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                    )
                    gpu_buffers[b.name] = ubuf
                    bind_entries.append({"binding": b.binding, "resource": {"buffer": ubuf, "offset": 0, "size": len(ubytes)}})
                else:
                    if b.name not in buffers:
                        raise GpuRuntimeError(f"missing storage buffer '{b.name}'")
                    raw = memoryview(buffers[b.name]).cast("B")
                    nbytes = len(raw)
                    if nbytes == 0:
                        raise GpuRuntimeError(f"buffer '{b.name}' cannot be empty")
                    storage_sizes[b.name] = nbytes
                    if effective_safe_bounds:
                        GpuBufferLimits().validate_buffers(storage_sizes, allow_unsafe=False)
                    total_buf_bytes += nbytes
                    if total_buf_bytes > self.max_buffer_bytes:
                        raise GpuRuntimeError(
                            f"total buffer bytes ({total_buf_bytes}) exceeds safety limit ({self.max_buffer_bytes})"
                        )
                    usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
                    if b.kind == "storage_rw" or verify_integrity:
                        usage |= wgpu.BufferUsage.COPY_SRC
                    if b.kind == "storage_rw":
                        rw_names.append(b.name)
                    gbuf = self.device.create_buffer_with_data(data=raw, usage=usage)
                    gpu_buffers[b.name] = gbuf
                    if verify_integrity:
                        rb = self.device.queue.read_buffer(gbuf)
                        if bytes(rb) != bytes(raw):
                            raise GpuIntegrityError(
                                f"H2D buffer integrity verification failed on '{b.name}' ({nbytes} bytes)"
                            )
                    bind_entries.append({"binding": b.binding, "resource": {"buffer": gbuf, "offset": 0, "size": nbytes}})

            bind_group = self.device.create_bind_group(layout=bgl, entries=bind_entries)
            h2d_s = time.perf_counter() - t_h2d0

            t_k0 = time.perf_counter()
            encoder = self.device.create_command_encoder()
            cpass = encoder.begin_compute_pass()
            cpass.set_pipeline(pipeline)
            cpass.set_bind_group(0, bind_group)
            cpass.dispatch_workgroups(wg_x, wg_y, wg_z)
            cpass.end()
            self.device.queue.submit([encoder.finish()])
            self.device.queue.on_submitted_work_done_sync()
            dispatch_s = time.perf_counter() - t_k0

            t_d2h0 = time.perf_counter()
            targets = tuple(rw_names) if readback_names is None else readback_names
            outputs: dict[str, memoryview] = {}
            for name in targets:
                outputs[name] = self.device.queue.read_buffer(gpu_buffers[name])
            d2h_s = time.perf_counter() - t_d2h0
            kernel_and_d2h_s = dispatch_s + d2h_s
        finally:
            for gbuf in gpu_buffers.values():
                gbuf.destroy()

        total_s = time.perf_counter() - t_total0
        return GpuExecutionResult(
            gpu_device_name=self.device_info.name,
            gpu_vendor=self.device_info.vendor,
            gpu_driver=self.device_info.driver,
            gpu_backend=self.device_info.backend,
            gpu_is_physical=self.device_info.is_physical,
            shader_compiled=True,
            s3_source_hash=kernel.s3_source_hash,
            gpu_kernel_hash=kernel.gpu_kernel_hash,
            dispatch_success=True,
            readback_success=True,
            outputs=outputs,
            pipeline_s=pipeline_s,
            h2d_s=h2d_s,
            kernel_and_d2h_s=kernel_and_d2h_s,
            total_s=total_s,
            workgroups=workgroups,
            workgroup_size=kernel.workgroup_size,
            buffer_bytes=total_buf_bytes,
            dispatch_s=dispatch_s,
            d2h_s=d2h_s,
        )

    def execute_pingpong(
        self,
        kernel: CompiledGpuKernel,
        ping_name: str,
        pong_name: str,
        buffers: dict[str, memoryview | bytes | Any],
        scalars: dict[str, int | float],
        *,
        steps: int,
        workgroups: tuple[int, int, int],
        readback_names: tuple[str, ...] | None = None,
        verify_integrity: bool = True,
        enforce_safe_bounds: bool = True,
        allow_unsafe_buffers: bool = False,
    ) -> GpuExecutionResult:
        """Execute a stencil/automata kernel for `steps` iterations with GPU-resident ping-pong buffers."""
        if steps < 1:
            raise GpuRuntimeError(f"steps must be >= 1, got {steps}")
        if ping_name == pong_name:
            raise GpuRuntimeError(f"ping and pong buffers must be distinct (aliasing '{ping_name}' forbidden)")
        effective_safe_bounds = enforce_safe_bounds and not allow_unsafe_buffers
        wgpu = self._wgpu
        t_total0 = time.perf_counter()
        pipeline, bgl, pipeline_s = self._get_or_compile_pipeline(kernel)

        wg_x, wg_y, wg_z = workgroups
        limit_wg = self.device_info.max_compute_workgroups_per_dimension
        if wg_x < 1 or wg_y < 1 or wg_z < 1 or max(wg_x, wg_y, wg_z) > limit_wg:
            raise GpuRuntimeError(f"workgroups {workgroups} exceed device limit {limit_wg}")

        t_h2d0 = time.perf_counter()
        gpu_buffers: dict[str, Any] = {}
        buf_sizes: dict[str, int] = {}
        storage_sizes: dict[str, int] = {}
        total_buf_bytes = 0

        try:
            for b in kernel.bindings:
                if b.kind == "uniform":
                    ubytes = _pack_uniforms(kernel, scalars)
                    total_buf_bytes += len(ubytes)
                    ubuf = self.device.create_buffer_with_data(
                        data=ubytes,
                        usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                    )
                    gpu_buffers[b.name] = ubuf
                    buf_sizes[b.name] = len(ubytes)
                else:
                    if b.name not in buffers:
                        raise GpuRuntimeError(f"missing storage buffer '{b.name}'")
                    raw = memoryview(buffers[b.name]).cast("B")
                    nbytes = len(raw)
                    if nbytes == 0:
                        raise GpuRuntimeError(f"buffer '{b.name}' cannot be empty")
                    storage_sizes[b.name] = nbytes
                    if effective_safe_bounds:
                        GpuBufferLimits().validate_buffers(storage_sizes, allow_unsafe=False)
                    total_buf_bytes += nbytes
                    if total_buf_bytes > self.max_buffer_bytes:
                        raise GpuRuntimeError(
                            f"total buffer bytes ({total_buf_bytes}) exceeds safety limit ({self.max_buffer_bytes})"
                        )
                    usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
                    gbuf = self.device.create_buffer_with_data(data=raw, usage=usage)
                    gpu_buffers[b.name] = gbuf
                    buf_sizes[b.name] = nbytes
                    if verify_integrity:
                        rb = self.device.queue.read_buffer(gbuf)
                        if bytes(rb) != bytes(raw):
                            raise GpuIntegrityError(
                                f"H2D ping-pong integrity verification failed on '{b.name}' ({nbytes} bytes)"
                            )

            if ping_name not in gpu_buffers or pong_name not in gpu_buffers:
                raise GpuRuntimeError(f"ping/pong buffers '{ping_name}'/'{pong_name}' must exist in kernel bindings")
            if buf_sizes[ping_name] != buf_sizes[pong_name]:
                raise GpuRuntimeError(
                    f"ping/pong buffer size mismatch: '{ping_name}'={buf_sizes[ping_name]}B != '{pong_name}'={buf_sizes[pong_name]}B"
                )

            def _make_bg(swap: bool) -> Any:
                entries = []
                for b in kernel.bindings:
                    target_name = b.name
                    if swap:
                        if b.name == ping_name:
                            target_name = pong_name
                        elif b.name == pong_name:
                            target_name = ping_name
                    entries.append(
                        {
                            "binding": b.binding,
                            "resource": {
                                "buffer": gpu_buffers[target_name],
                                "offset": 0,
                                "size": buf_sizes[target_name],
                            },
                        }
                    )
                return self.device.create_bind_group(layout=bgl, entries=entries)

            bg_even = _make_bg(False)
            bg_odd = _make_bg(True)
            h2d_s = time.perf_counter() - t_h2d0

            t_k0 = time.perf_counter()
            encoder = self.device.create_command_encoder()
            for step in range(steps):
                cpass = encoder.begin_compute_pass()
                cpass.set_pipeline(pipeline)
                cpass.set_bind_group(0, bg_even if (step % 2 == 0) else bg_odd)
                cpass.dispatch_workgroups(wg_x, wg_y, wg_z)
                cpass.end()
            self.device.queue.submit([encoder.finish()])
            self.device.queue.on_submitted_work_done_sync()
            dispatch_s = time.perf_counter() - t_k0

            t_d2h0 = time.perf_counter()
            final_buf_name = pong_name if (steps % 2 == 1) else ping_name
            targets = (final_buf_name,) if readback_names is None else readback_names
            outputs: dict[str, memoryview] = {}
            for name in targets:
                outputs[name] = self.device.queue.read_buffer(gpu_buffers[name])
            if readback_names is None:
                outputs["final"] = outputs[final_buf_name]
            d2h_s = time.perf_counter() - t_d2h0
            kernel_and_d2h_s = dispatch_s + d2h_s
        finally:
            for gbuf in gpu_buffers.values():
                gbuf.destroy()

        total_s = time.perf_counter() - t_total0
        return GpuExecutionResult(
            gpu_device_name=self.device_info.name,
            gpu_vendor=self.device_info.vendor,
            gpu_driver=self.device_info.driver,
            gpu_backend=self.device_info.backend,
            gpu_is_physical=self.device_info.is_physical,
            shader_compiled=True,
            s3_source_hash=kernel.s3_source_hash,
            gpu_kernel_hash=kernel.gpu_kernel_hash,
            dispatch_success=True,
            readback_success=True,
            outputs=outputs,
            pipeline_s=pipeline_s,
            h2d_s=h2d_s,
            kernel_and_d2h_s=kernel_and_d2h_s,
            total_s=total_s,
            workgroups=workgroups,
            workgroup_size=kernel.workgroup_size,
            buffer_bytes=total_buf_bytes,
            dispatch_s=dispatch_s,
            d2h_s=d2h_s,
        )


class GpuResidentSession:
    """Persistent GPU buffer & bind-group residency for multi-dispatch workloads."""

    def __init__(
        self,
        runtime: GpuRuntime,
        kernel: CompiledGpuKernel,
        buffers: dict[str, memoryview | bytes | Any],
        scalars: dict[str, int | float],
        *,
        verify_integrity: bool = True,
        enforce_safe_bounds: bool = True,
        allow_unsafe_buffers: bool = False,
    ) -> None:
        self.runtime = runtime
        self.kernel = kernel
        self._closed = False
        self._pending_unsynced = False
        effective_safe_bounds = enforce_safe_bounds and not allow_unsafe_buffers
        wgpu = runtime._wgpu
        self.pipeline, self.bgl, self.pipeline_s = runtime._get_or_compile_pipeline(kernel)
        self.gpu_buffers: dict[str, Any] = {}
        self.buf_sizes: dict[str, int] = {}
        storage_sizes: dict[str, int] = {}
        entries = []
        try:
            for b in kernel.bindings:
                if b.kind == "uniform":
                    ubytes = _pack_uniforms(kernel, scalars)
                    gbuf = runtime.device.create_buffer_with_data(
                        data=ubytes, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
                    )
                    self.gpu_buffers[b.name] = gbuf
                    self.buf_sizes[b.name] = len(ubytes)
                else:
                    if b.name not in buffers:
                        raise GpuRuntimeError(f"missing storage buffer '{b.name}'")
                    raw = memoryview(buffers[b.name]).cast("B")
                    nbytes = len(raw)
                    if nbytes == 0:
                        raise GpuRuntimeError(f"buffer '{b.name}' cannot be empty")
                    storage_sizes[b.name] = nbytes
                    if effective_safe_bounds:
                        GpuBufferLimits().validate_buffers(storage_sizes, allow_unsafe=False)
                    usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
                    gbuf = runtime.device.create_buffer_with_data(data=raw, usage=usage)
                    self.gpu_buffers[b.name] = gbuf
                    self.buf_sizes[b.name] = nbytes
                    if verify_integrity:
                        rb = runtime.device.queue.read_buffer(gbuf)
                        if bytes(rb) != bytes(raw):
                            raise GpuIntegrityError(
                                f"H2D resident integrity verification failed on '{b.name}' ({nbytes} bytes)"
                            )
                entries.append(
                    {
                        "binding": b.binding,
                        "resource": {"buffer": self.gpu_buffers[b.name], "offset": 0, "size": self.buf_sizes[b.name]},
                    }
                )
            self.bind_group = runtime.device.create_bind_group(layout=self.bgl, entries=entries)
        except Exception:
            self.close()
            raise

    def dispatch(self, workgroups: tuple[int, int, int], *, sync: bool = True) -> float:
        if self._closed:
            raise GpuRuntimeError("cannot dispatch on a closed GpuResidentSession")
        t0 = time.perf_counter()
        enc = self.runtime.device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self.pipeline)
        cp.set_bind_group(0, self.bind_group)
        cp.dispatch_workgroups(*workgroups)
        cp.end()
        self.runtime.device.queue.submit([enc.finish()])
        if sync:
            self.runtime.device.queue.on_submitted_work_done_sync()
            self._pending_unsynced = False
        else:
            self._pending_unsynced = True
        return time.perf_counter() - t0

    def readback(self, name: str) -> memoryview:
        if self._closed:
            raise GpuRuntimeError("cannot readback from a closed GpuResidentSession")
        if self._pending_unsynced:
            self.runtime.device.queue.on_submitted_work_done_sync()
            self._pending_unsynced = False
        return self.runtime.device.queue.read_buffer(self.gpu_buffers[name])

    def close(self) -> None:
        if self._closed:
            return
        for b in self.gpu_buffers.values():
            b.destroy()
        self.gpu_buffers.clear()
        self._closed = True


def recommend_execution_target(
    *,
    op_kind: str,
    num_elements: int,
    steps: int = 1,
    requires_f64: bool = False,
    physical_gpu_available: bool = True,
    max_safe_elements: int = 32768,
    element_bytes: int = 4,
    num_buffers: int = 2,
    provisional_safe_bytes: int = SAFE_BUFFER_BYTES,
) -> tuple[str, str]:
    """Conservative CPU vs GPU auto-dispatch policy grounded in bytes, elements, precision, and transfer cost."""
    if requires_f64:
        return ("cpu", "strict_f64_required_wgsl_is_f32")
    if not physical_gpu_available:
        return ("cpu", "no_physical_gpu_adapter")
    per_buf_bytes = num_elements * element_bytes
    if num_elements > max_safe_elements or per_buf_bytes > provisional_safe_bytes:
        return ("cpu", "exceeds_provisional_safe_buffer_bounds")
    if num_buffers > GpuBufferLimits().max_simultaneous_buffers:
        return ("cpu", "exceeds_safe_simultaneous_buffer_count")
    if op_kind in {"stencil2d", "wave2d", "conway", "ca"} and steps >= 8 and num_elements >= 4096:
        return ("gpu", "multi_step_resident_pingpong_amortizes_transfer")
    if op_kind in {"matmul", "gemm"}:
        return ("cpu", "matmul_unqualified_or_cpu_faster_on_rx580")
    if num_elements < 32768 and steps == 1:
        return ("cpu", "host_dispatch_transfer_overhead_exceeds_compute")
    return ("cpu", "conservative_default_single_dispatch")


@dataclass(frozen=True)
class GpuQualificationContract:
    """Separates device availability from scientific workload qualification and integrity."""

    gpu_device_available: bool
    gpu_device_qualified: bool
    gpu_workload_qualified: bool
    gpu_buffer_integrity: bool
    gpu_result_validated: bool
    gpu_fallback_available: bool
    reason: str
    device_name: str = ""
    backend: str = ""
    op_kind: str = ""
    num_elements: int = 0
    buffer_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "GPU_DEVICE_AVAILABLE": self.gpu_device_available,
            "GPU_DEVICE_QUALIFIED": self.gpu_device_qualified,
            "GPU_WORKLOAD_QUALIFIED": self.gpu_workload_qualified,
            "GPU_BUFFER_INTEGRITY": self.gpu_buffer_integrity,
            "GPU_RESULT_VALIDATED": self.gpu_result_validated,
            "GPU_FALLBACK_AVAILABLE": self.gpu_fallback_available,
            "reason": self.reason,
            "device_name": self.device_name,
            "backend": self.backend,
            "op_kind": self.op_kind,
            "num_elements": self.num_elements,
            "buffer_bytes": self.buffer_bytes,
        }


def _is_rx580_device(device_name: str) -> bool:
    lowered = device_name.lower()
    return "rx 580" in lowered or "rx580" in lowered or "polaris" in lowered


def qualify_gpu_workload(
    *,
    device_info: GpuDeviceInfo | None,
    op_kind: str,
    num_elements: int,
    steps: int = 1,
    requires_f64: bool = False,
    element_bytes: int = 4,
    num_buffers: int = 2,
    buffer_integrity_ok: bool = True,
    result_validated: bool = False,
    fallback_available: bool = True,
    failure_count: int = 0,
    max_safe_elements: int = 16384,
    provisional_safe_bytes: int = SAFE_BUFFER_BYTES,
) -> GpuQualificationContract:
    """Evaluate the 6-flag qualification contract for a GPU device and scientific workload."""
    device_available = device_info is not None and device_info.is_physical
    device_name = device_info.name if device_info is not None else ""
    backend = device_info.backend if device_info is not None else ""
    per_buf_bytes = num_elements * element_bytes

    if not device_available:
        return GpuQualificationContract(
            gpu_device_available=False,
            gpu_device_qualified=False,
            gpu_workload_qualified=False,
            gpu_buffer_integrity=buffer_integrity_ok,
            gpu_result_validated=result_validated,
            gpu_fallback_available=fallback_available,
            reason="no_physical_gpu_device",
            device_name=device_name,
            backend=backend,
            op_kind=op_kind,
            num_elements=num_elements,
            buffer_bytes=per_buf_bytes,
        )

    is_rx580 = _is_rx580_device(device_name)
    # Device is only qualified for conservative workloads; RX 580 has observed intermittent corruption
    device_qualified = (failure_count == 0) and buffer_integrity_ok

    target, target_reason = recommend_execution_target(
        op_kind=op_kind,
        num_elements=num_elements,
        steps=steps,
        requires_f64=requires_f64,
        physical_gpu_available=device_available,
        max_safe_elements=max_safe_elements,
        element_bytes=element_bytes,
        num_buffers=num_buffers,
        provisional_safe_bytes=provisional_safe_bytes,
    )

    # Even if recommend_execution_target says 'gpu', RX 580 matmul/gemm or any prior failure disqualifies it.
    if op_kind in {"matmul", "gemm"} and is_rx580:
        workload_qualified = False
        reason = "matmul_disqualified_on_rx580_stochastic_corruption"
    elif failure_count > 0:
        workload_qualified = False
        reason = f"disqualified_by_prior_failures({failure_count})"
    elif not buffer_integrity_ok:
        workload_qualified = False
        reason = "buffer_integrity_failed"
    else:
        workload_qualified = target == "gpu"
        reason = target_reason

    return GpuQualificationContract(
        gpu_device_available=device_available,
        gpu_device_qualified=device_qualified,
        gpu_workload_qualified=workload_qualified,
        gpu_buffer_integrity=buffer_integrity_ok,
        gpu_result_validated=result_validated,
        gpu_fallback_available=fallback_available,
        reason=reason,
        device_name=device_name,
        backend=backend,
        op_kind=op_kind,
        num_elements=num_elements,
        buffer_bytes=per_buf_bytes,
    )


@dataclass(frozen=True)
class GpuFallbackExecutionResult:
    """Structured result from guarded GPU execution with verifiable CPU fallback."""

    actual_backend: str
    fallback_used: bool
    fallback_reason: str
    value: Any
    contract: GpuQualificationContract


def execute_with_cpu_fallback(
    *,
    device_info: GpuDeviceInfo | None,
    op_kind: str,
    num_elements: int,
    gpu_fn: Callable[[], Any],
    cpu_fallback_fn: Callable[[], Any],
    validate_fn: Callable[[Any], bool] | None = None,
    steps: int = 1,
    requires_f64: bool = False,
    element_bytes: int = 4,
    num_buffers: int = 2,
    failure_count: int = 0,
    allow_gpu_override: bool = False,
) -> GpuFallbackExecutionResult:
    """Execute on GPU only if qualified and validated; otherwise fall back to CPU with explicit logging."""
    contract = qualify_gpu_workload(
        device_info=device_info,
        op_kind=op_kind,
        num_elements=num_elements,
        steps=steps,
        requires_f64=requires_f64,
        element_bytes=element_bytes,
        num_buffers=num_buffers,
        failure_count=failure_count,
    )
    if not (contract.gpu_device_qualified and contract.gpu_workload_qualified) and not allow_gpu_override:
        _GPU_LOGGER.warning(
            "GPU workload '%s' (elements=%d, device=%s) routed to CPU fallback: %s",
            op_kind,
            num_elements,
            contract.device_name or "none",
            contract.reason,
        )
        cpu_val = cpu_fallback_fn()
        return GpuFallbackExecutionResult(
            actual_backend="cpu",
            fallback_used=True,
            fallback_reason=contract.reason,
            value=cpu_val,
            contract=contract,
        )

    try:
        gpu_val = gpu_fn()
        is_valid = True if validate_fn is None else bool(validate_fn(gpu_val))
        if not is_valid:
            raise GpuIntegrityError(f"output validation failed for GPU workload '{op_kind}'")
        validated_contract = GpuQualificationContract(
            gpu_device_available=contract.gpu_device_available,
            gpu_device_qualified=contract.gpu_device_qualified,
            gpu_workload_qualified=contract.gpu_workload_qualified,
            gpu_buffer_integrity=True,
            gpu_result_validated=True,
            gpu_fallback_available=True,
            reason="gpu_validated",
            device_name=contract.device_name,
            backend=contract.backend,
            op_kind=op_kind,
            num_elements=num_elements,
            buffer_bytes=contract.buffer_bytes,
        )
        return GpuFallbackExecutionResult(
            actual_backend="gpu",
            fallback_used=False,
            fallback_reason="",
            value=gpu_val,
            contract=validated_contract,
        )
    except Exception as exc:
        reason = f"gpu_runtime_fallback:{type(exc).__name__}:{exc}"
        _GPU_LOGGER.warning(
            "GPU workload '%s' failed (%s); falling back to CPU", op_kind, reason
        )
        failed_contract = GpuQualificationContract(
            gpu_device_available=contract.gpu_device_available,
            gpu_device_qualified=False,
            gpu_workload_qualified=False,
            gpu_buffer_integrity=not isinstance(exc, GpuIntegrityError),
            gpu_result_validated=False,
            gpu_fallback_available=True,
            reason=reason,
            device_name=contract.device_name,
            backend=contract.backend,
            op_kind=op_kind,
            num_elements=num_elements,
            buffer_bytes=contract.buffer_bytes,
        )
        cpu_val = cpu_fallback_fn()
        return GpuFallbackExecutionResult(
            actual_backend="cpu",
            fallback_used=True,
            fallback_reason=reason,
            value=cpu_val,
            contract=failed_contract,
        )
