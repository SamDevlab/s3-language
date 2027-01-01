from labs.gpu.eligibility import GpuEligibilityError, GpuEligibilityReport, analyze_gpu_eligibility
from labs.gpu.matmul_tiled_v2 import build_matmul_v3_kernel, build_tiled_matmul_kernel
from labs.gpu.runtime import (
    SAFE_BUFFER_BYTES,
    GpuBufferLimits,
    GpuDeviceInfo,
    GpuExecutionResult,
    GpuIntegrityError,
    GpuResidentSession,
    GpuRuntime,
    GpuRuntimeError,
    discover_gpu_devices,
    recommend_execution_target,
)
from labs.gpu.wgsl_lowering import CompiledGpuKernel, GpuBindingSpec, GpuUniformField, compile_s3_to_wgsl

__all__ = [
    "CompiledGpuKernel",
    "GpuBindingSpec",
    "GpuBufferLimits",
    "GpuDeviceInfo",
    "GpuEligibilityError",
    "GpuEligibilityReport",
    "GpuExecutionResult",
    "GpuIntegrityError",
    "GpuResidentSession",
    "GpuRuntime",
    "GpuRuntimeError",
    "GpuUniformField",
    "SAFE_BUFFER_BYTES",
    "analyze_gpu_eligibility",
    "build_matmul_v3_kernel",
    "build_tiled_matmul_kernel",
    "compile_s3_to_wgsl",
    "discover_gpu_devices",
    "recommend_execution_target",
]
