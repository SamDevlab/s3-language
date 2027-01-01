"""Executable WebAssembly Core backend for the S3 bootstrap.

Promoted from ``labs/wasm`` in v1.2.0 so the core CLI (``s3 build-wasm``) can use
it without importing a lab. The target name stays ``wasm32-core-s3-experimental``:
the module format and host ABI may still change between minor versions.
"""

from bootstrap.s3.backends.wasm_core.backend import (
    DEFAULT_MAX_ACTIVATION_FRAMES,
    DEFAULT_MAX_BATCH_SIZE,
    DEFAULT_WASM_INSTRUCTION_LIMIT,
    EXPERIMENTAL_WASM_CORE_TARGET,
    BatchBufferABI,
    ExperimentalWasmArtifact,
    FixedBufferABI,
    MemoryObjectAnalysis,
    WasmCoreError,
    WasmUnsupportedControlFlow,
    WasmUnsupportedOpcode,
    WasmUnsupportedType,
    compile_assembly_to_wasm,
    compile_result_to_wasm,
    compile_source_to_wasm,
    pack_batch_cells,
    unpack_batch_cells,
    wasm_build_manifest,
)

__all__ = [
    "BatchBufferABI",
    "DEFAULT_MAX_ACTIVATION_FRAMES",
    "DEFAULT_MAX_BATCH_SIZE",
    "DEFAULT_WASM_INSTRUCTION_LIMIT",
    "EXPERIMENTAL_WASM_CORE_TARGET",
    "ExperimentalWasmArtifact",
    "FixedBufferABI",
    "MemoryObjectAnalysis",
    "WasmCoreError",
    "WasmUnsupportedControlFlow",
    "WasmUnsupportedOpcode",
    "WasmUnsupportedType",
    "compile_assembly_to_wasm",
    "compile_result_to_wasm",
    "compile_source_to_wasm",
    "pack_batch_cells",
    "unpack_batch_cells",
    "wasm_build_manifest",
]
