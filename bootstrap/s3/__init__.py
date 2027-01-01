"""S3 reference bootstrap compiler, artifacts, optimizer, and emulator."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .optimizer import OptimizationLevel
from .pipeline import CompilationCache, CompilationCacheInfo, compile_source, run_source

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "deserialize_ir": (".ir_serialization", "deserialize_ir"),
    "serialize_ir": (".ir_serialization", "serialize_ir"),
    "compile_program": (".whole_program", "compile_program"),
    "COMPUTE_ABI_VERSION": (".compute", "COMPUTE_ABI_VERSION"),
    "ComputeBackend": (".compute", "ComputeBackend"),
    "ComputeError": (".compute", "ComputeError"),
    "DEFAULT_COMPUTE_MAX_INSTRUCTIONS": (".compute", "DEFAULT_COMPUTE_MAX_INSTRUCTIONS"),
    "KernelClosedError": (".compute", "KernelClosedError"),
    "KernelExecutionError": (".compute", "KernelExecutionError"),
    "KernelExecutionResult": (".compute", "KernelExecutionResult"),
    "KernelHandle": (".compute", "KernelHandle"),
    "KernelMetrics": (".compute", "KernelMetrics"),
    "KernelPreparationMetrics": (".compute", "KernelPreparationMetrics"),
    "KernelTrapError": (".compute", "KernelTrapError"),
    "NativeKernelArtifact": (".compute", "NativeKernelArtifact"),
    "S3ComputeRuntime": (".compute", "S3ComputeRuntime"),
    "KernelDefinition": (".compute_toolkit", "KernelDefinition"),
    "PreparedS3Kernel": (".compute_toolkit", "PreparedS3Kernel"),
    "S3ComputeToolkit": (".compute_toolkit", "S3ComputeToolkit"),
    "ValueDomain": (".compute_toolkit", "ValueDomain"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "OptimizationLevel",
    "COMPUTE_ABI_VERSION",
    "DEFAULT_COMPUTE_MAX_INSTRUCTIONS",
    "ComputeBackend",
    "ComputeError",
    "KernelClosedError",
    "KernelExecutionError",
    "KernelExecutionResult",
    "KernelHandle",
    "KernelMetrics",
    "KernelPreparationMetrics",
    "KernelTrapError",
    "NativeKernelArtifact",
    "S3ComputeRuntime",
    "KernelDefinition",
    "ValueDomain",
    "PreparedS3Kernel",
    "S3ComputeToolkit",
    "CompilationCache",
    "CompilationCacheInfo",
    "compile_source",
    "deserialize_ir",
    "run_source",
    "serialize_ir",
]
