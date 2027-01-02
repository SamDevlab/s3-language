"""Executable WebAssembly Core lowering for verified scalar and array S3.

This backend intentionally does not implement the separate WASI target.  It
consumes official verified S3 Assembly, reuses the official CFG and dominator
algorithms through a small Assembly-to-CFG adapter, and emits a deterministic
no-import WebAssembly Core module. Private arrays use a bounded activation
arena; exported wrappers reset the arena before each host call so traps cannot
leave stale frame state for the next invocation.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable

from bootstrap.s3 import ast
from bootstrap.s3.assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyMemoryObject,
    AssemblyOpcode as Op,
    AssemblyParameter,
    AssemblyProgram,
    AssemblyType as Ty,
)
from bootstrap.s3.assembly_verifier import AssemblyVerifier
from bootstrap.s3.cfg import CFGNode, ControlFlowGraph
from bootstrap.s3.dominance import DominatorTree
from bootstrap.s3.emulator import (
    DEFAULT_MAX_INSTRUCTIONS,
    DEFAULT_MAX_MEMORY_TRITS,
)
from bootstrap.s3.ir import BITWISE_INTRINSIC_SIGNATURES, IRBasicBlock
from bootstrap.s3.lexer import SyntaxMode
from bootstrap.s3.numeric import I64_MAX
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.ternary import (
    TRIT_MAX,
    TRIT_MIN,
    TRYTE_MAX,
    TRYTE_MIN,
)
from bootstrap.s3.pipeline import compile_source
from bootstrap.s3.verifier import verify_ir


EXPERIMENTAL_WASM_CORE_TARGET = "wasm32-core-s3-experimental"
DEFAULT_WASM_INSTRUCTION_LIMIT = DEFAULT_MAX_INSTRUCTIONS
DEFAULT_MAX_ACTIVATION_FRAMES = 32
MAX_ACTIVATION_FRAMES = 64
MAX_ACTIVATION_ARENA_BYTES = (1 << 31) - 1
DEFAULT_MAX_BATCH_SIZE = 256
_SCALAR_TYPES = {Ty.TRIT, Ty.TRYTE, Ty.I64, Ty.F64}
_NON_MAIN_PORTABLE_TYPES = {Ty.TRIT, Ty.TRYTE, Ty.I64, Ty.F64, Ty.STRING}
HOST_EXTENSION_TYPES = frozenset({Ty.BYTES, Ty.TEXT, Ty.VECTOR})
HOST_EXTENSION_PREFIXES = (
    "bytes_",
    "text_",
    "tryte_vector_",
    "i64_vector_",
    "f64_vector_",
    "i64_map_",
    "text_i64_map_",
    "i64_set_",
    "resource_",
    "host_capability_",
    "__s3_composite_vector__",
)


def is_host_extension_builtin(name: str | None) -> bool:
    return bool(name) and name.startswith(HOST_EXTENSION_PREFIXES)


_MEMORY_ELEMENT_TYPES = {Ty.TRIT, Ty.TRYTE}
# Eight-byte cells. f64 registers and cells carry the IEEE-754 binary64 bit
# pattern inside the same i64 storage used for i64, so loads, stores, moves and
# calls are bit-exact; only arithmetic reinterprets the bits as f64.
_EIGHT_BYTE_TYPES = {Ty.I64, Ty.F64}
# Host-provided slices (`&[T]` / `&mut [T]` parameters) live in linear memory
# above the private activation arena, starting at the exported heap base.
_SLICE_ELEMENT_TYPES = {Ty.I64, Ty.F64}
_PACKED_SLICE_ELEMENT_TYPES = {Ty.TRIT, Ty.TRYTE, Ty.I64, Ty.F64}
_BITWISE_INTRINSICS = frozenset(BITWISE_INTRINSIC_SIGNATURES.keys()) | frozenset({"sqrt"})
_SLICE_HEAP_MAX_PAGES = 16_384  # 1 GiB ceiling for host slice data
_HEAP_BASE_GLOBAL = 5
_HEAP_BASE_EXPORT = "s3_heap_base"
_WASM_PAGE_SIZE = 65_536
_WASM32_MAX_PAGES = 65_536
_SUPPORTED_OPS = {
    Op.TCONST,
    Op.TCONST_STR,
    Op.TMOV,
    Op.TINV,
    Op.TADD,
    Op.TNDIFF,
    Op.TMUL,
    Op.TDIV,
    Op.TMIN,
    Op.TMAX,
    Op.TREL,
    Op.TCMP,
    Op.TCALL,
    Op.TLOAD,
    Op.TSTORE,
    Op.TRET,
    Op.TJMP,
    Op.TBR3,
    Op.TCVT,
    Op.TADDR,
    Op.TREFLOAD,
    Op.TREFSTORE,
    Op.TAGGADDR,
    Op.TAGGLOAD,
    Op.TAGGFIELDADDR,
    Op.TSLEN,
    Op.TSLOAD,
    Op.TSSTORE,
    Op.TSLICE_NO_ALIAS,
}
_VAL_I32 = 0x7F
_VAL_I64 = 0x7E
_VAL_F64 = 0x7C
_VAL_V128 = 0x7B
_BITNET2B_SHUF_CONST = bytes((0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3))
_BITNET2B_MUL_CONST = struct.pack("<8H", 64, 16, 4, 1, 64, 16, 4, 1)
_BITNET2B_MUL14_CONST = struct.pack("<8H", 16384, 4096, 1024, 256, 16384, 4096, 1024, 256)


def _f64_bits(value: float | int) -> int:
    """Return the signed i64 holding the binary64 bit pattern of ``value``."""

    return struct.unpack("<q", struct.pack("<d", float(value)))[0]


def _slice_element_bytes(target: Ty | None) -> int:
    if target is Ty.TRIT:
        return 1
    if target is Ty.TRYTE:
        return 2
    return 8


def _slice_pairs(
    function: AssemblyFunction,
    *,
    allow_packed_slices: bool = False,
) -> dict[int, int]:
    """Map each slice-reference parameter register to its length register.

    The S3 C-ABI lowers ``&[T]`` to a reference register immediately followed
    by an i64 length parameter; the pair is the only form accepted here.
    """

    allowed = _PACKED_SLICE_ELEMENT_TYPES if allow_packed_slices else _SLICE_ELEMENT_TYPES
    pairs: dict[int, int] = {}
    parameters = function.parameters
    for position, parameter in enumerate(parameters):
        if parameter.type is not Ty.REFERENCE:
            continue
        if not parameter.reference_is_slice:
            if function.exported:
                raise WasmUnsupportedType(
                    f"exported function '{function.name}' parameter r{parameter.register} is a "
                    "scalar reference; only slice references are supported across the host boundary"
                )
            continue
        if parameter.reference_target not in allowed:
            target = parameter.reference_target
            raise WasmUnsupportedType(
                f"function '{function.name}' slice r{parameter.register} has element type "
                f"{'unknown' if target is None else target.value}; slices support i64 and f64"
            )
        if position + 1 >= len(parameters) or parameters[position + 1].type is not Ty.I64:
            raise WasmUnsupportedType(
                f"function '{function.name}' slice r{parameter.register} is not followed by its i64 length"
            )
        pairs[parameter.register] = parameters[position + 1].register
    return pairs


def _local_slice_registers(function: AssemblyFunction) -> dict[int, tuple[Ty, bool]]:
    """Map local slice registers created by TADDR(reference_is_slice=True) or TMOV."""
    local_slices: dict[int, tuple[Ty, bool]] = {}
    for block in function.blocks:
        for ins in block.instructions:
            if ins.opcode is Op.TADDR and ins.reference_is_slice and ins.reference_target is not None:
                local_slices[ins.registers[0]] = (ins.reference_target, ins.reference_mutable)
            elif ins.opcode is Op.TMOV and ins.registers[1] in local_slices:
                local_slices[ins.registers[0]] = local_slices[ins.registers[1]]
    return local_slices


_DEFINING_OPS = {
    Op.TCONST,
    Op.TCONST_STR,
    Op.TMOV,
    Op.TINV,
    Op.TADD,
    Op.TNDIFF,
    Op.TMUL,
    Op.TDIV,
    Op.TMIN,
    Op.TMAX,
    Op.TREL,
    Op.TCMP,
    Op.TLOAD,
    Op.TCVT,
    Op.TADDR,
    Op.TREFLOAD,
    Op.TAGGADDR,
    Op.TAGGLOAD,
    Op.TAGGFIELDADDR,
    Op.TSLEN,
    Op.TSLOAD,
    Op.TSLICE_NO_ALIAS,
}


def _validate_slice_uses(function: AssemblyFunction, pairs: dict[int, int]) -> None:
    """Fail closed unless every slice access uses an intact slice pair."""

    parameters = {item.register: item for item in function.parameters}
    local_slices = _local_slice_registers(function)
    protected = set(pairs) | set(pairs.values())
    for block in function.blocks:
        for instruction in block.instructions:
            op = instruction.opcode
            if op in _DEFINING_OPS:
                defined: tuple[int, ...] = (instruction.registers[0],)
            elif op is Op.TCALL:
                defined = instruction.result_registers
            else:
                defined = ()
            clobbered = protected.intersection(defined)
            if clobbered:
                raise WasmUnsupportedType(
                    f"function '{function.name}' redefines slice register r{min(clobbered)}"
                )
            if op in {Op.TSLEN, Op.TSLOAD, Op.TSSTORE}:
                expected = 3 if op is Op.TSLEN else 4
                if len(instruction.registers) != expected:
                    raise WasmUnsupportedOpcode(
                        f"function '{function.name}': malformed {op.value}"
                    )
                reference, length = (
                    instruction.registers[0:2]
                    if op is Op.TSSTORE
                    else instruction.registers[1:3]
                )
                if reference in pairs:
                    if pairs.get(reference) != length:
                        raise WasmUnsupportedType(
                            f"function '{function.name}': {op.value} must use a slice parameter and its own length"
                        )
                    target = parameters[reference].reference_target
                    mutable = parameters[reference].reference_mutable
                elif reference in local_slices:
                    target, mutable = local_slices[reference]
                else:
                    raise WasmUnsupportedType(
                        f"function '{function.name}': {op.value} must use a slice parameter and its own length"
                    )
                if op is Op.TSLOAD:
                    value_register = instruction.registers[0]
                elif op is Op.TSSTORE:
                    value_register = instruction.registers[3]
                    if not mutable:
                        raise WasmUnsupportedType(
                            f"function '{function.name}' stores into shared slice r{reference}"
                        )
                else:
                    continue
                if function.type_of(value_register) is not target:
                    raise WasmUnsupportedType(
                        f"function '{function.name}': {op.value} value r{value_register} does not match the slice element type"
                    )
                continue
            if op is Op.TSLICE_NO_ALIAS:
                if len(instruction.registers) != 5:
                    raise WasmUnsupportedOpcode(f"function '{function.name}': malformed TSLICE_NO_ALIAS")
                _, ref_a, len_a, ref_b, len_b = instruction.registers
                if (ref_a in pairs and pairs[ref_a] != len_a) or (ref_b in pairs and pairs[ref_b] != len_b):
                    raise WasmUnsupportedType(
                        f"function '{function.name}': TSLICE_NO_ALIAS must pair slice parameters with their lengths"
                    )
                continue
            if op is Op.TCALL:
                continue  # argument pairing is checked against the callee when emitting
            used = set(pairs).intersection(instruction.registers)
            if used:
                raise WasmUnsupportedOpcode(
                    f"function '{function.name}': {op.value} cannot use slice reference r{min(used)}"
                )


class WasmCoreError(ValueError):
    """Base class for rejected or invalid experimental backend inputs."""


class WasmHostExtensionError(WasmCoreError):
    """Raised when a program uses a Host Extension outside the S3 2.0 Portable Core."""


class WasmUnsupportedType(WasmCoreError):
    """The scalar subset cannot represent an Assembly type."""


class WasmUnsupportedOpcode(WasmCoreError):
    """An Assembly operation is not implemented by this backend."""


class WasmUnsupportedControlFlow(WasmCoreError):
    """A valid CFG cannot be represented by the available lowering plans."""


@dataclass(frozen=True, slots=True)
class FunctionAnalysis:
    name: str
    block_count: int
    reachable_block_count: int
    edge_count: int
    natural_loop_headers: tuple[str, ...]
    lowering: str
    promoted_memory_cells: tuple[str, ...]
    logical_memory_trits: int = 0
    memory_layout: tuple[MemoryObjectAnalysis, ...] = ()


@dataclass(frozen=True, slots=True)
class MemoryObjectAnalysis:
    """Deterministic physical plan for one verified logical frame object."""

    function: str
    index: int
    element_type: str
    length: int
    mutable: bool
    logical_trits: int
    storage: str
    physical_data_offset: int | None
    initialization_offset: int | None
    physical_element_bytes: int | None
    initialization_tracking: str
    lifetime: str
    promotion_eligible: bool


@dataclass(frozen=True, slots=True)
class FixedBufferABI:
    identifier: str
    version: int
    function: str
    export_name: str
    memory_export: str
    cell_bytes: int
    cell_encoding: str
    input_offset: int
    input_cells: int
    input_bytes: int
    input_types: tuple[str, ...]
    output_offset: int
    output_cells: int
    output_bytes: int
    output_types: tuple[str, ...]
    activation_arena_bytes: int
    memory_bytes: int
    success_status: int = 0
    invalid_input_status: int = -4
    invalid_output_status: int = -5


@dataclass(frozen=True, slots=True)
class BatchBufferABI:
    identifier: str
    version: int
    function: str
    export_name: str
    memory_export: str
    cell_bytes: int
    cell_encoding: str
    max_batch_size: int
    input_offset: int
    input_stride_cells: int
    input_stride_bytes: int
    input_types: tuple[str, ...]
    output_offset: int
    output_stride_cells: int
    output_stride_bytes: int
    output_types: tuple[str, ...]
    activation_arena_bytes: int
    memory_bytes: int
    success_status: int = 0
    invalid_input_status: int = -4
    invalid_output_status: int = -5
    invalid_count_status: int = -6


@dataclass(frozen=True, slots=True)
class ExperimentalWasmArtifact:
    target: str
    module_bytes: bytes
    module_sha256: str
    source_sha256: str
    ir_sha256: str
    assembly_sha256: str
    compiler_sha256: str
    wasm_instruction_limit: int
    analyses: tuple[FunctionAnalysis, ...]
    supported_opcodes: tuple[str, ...]
    supported_types: tuple[str, ...]
    wasm_memory_pages: int = 0
    wasm_memory_bytes: int = 0
    supported_memory_element_types: tuple[str, ...] = ("trit", "tryte")
    maximum_fixed_array_length: int = 365
    maximum_activation_frames: int = DEFAULT_MAX_ACTIVATION_FRAMES
    maximum_frame_bytes: int = 0
    activation_arena_bytes: int = 0
    fixed_buffer_abi: FixedBufferABI | None = None
    batch_buffer_abi: BatchBufferABI | None = None
    fixed_buffer_abis: tuple[FixedBufferABI, ...] = ()
    batch_buffer_abis: tuple[BatchBufferABI, ...] = ()
    # Set when any function takes slices: the host writes slice data at or
    # above this byte offset of the exported `memory` and passes (pointer,
    # length) pairs; the module traps on any pair outside that window.
    slice_heap_base: int | None = None


@dataclass(frozen=True, slots=True)
class _MemoryStorage:
    memory: AssemblyMemoryObject
    promoted: bool
    logical_trits: int
    element_bytes: int
    data_offset: int | None = None
    initialization_offset: int | None = None


@dataclass(frozen=True, slots=True)
class _ProgramMemoryLayout:
    by_function: dict[str, tuple[_MemoryStorage, ...]]
    pages: int
    physical_bytes: int
    maximum_frame_bytes: int
    maximum_activation_frames: int
    activation_arena_bytes: int
    reg_mem_offsets: dict[str, dict[int, int]] = field(default_factory=dict)
    agg_table_offsets: dict[str, dict[tuple[str, int], int]] = field(default_factory=dict)
    frame_sizes: dict[str, int] = field(default_factory=dict)
    aggregate_field_indices: dict[tuple[str, tuple[str, ...]], int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _FixedBufferPlan:
    abi: FixedBufferABI
    function: AssemblyFunction
    memory_pages: int
    end_offset: int


@dataclass(frozen=True, slots=True)
class _BatchBufferPlan:
    abi: BatchBufferABI
    function: AssemblyFunction
    memory_pages: int
    end_offset: int


@dataclass(frozen=True, slots=True)
class _LoopPlan:
    header: str
    latch: str
    body_entry: str
    body_blocks: tuple[str, ...]
    condition_blocks: frozenset[str]
    test_block: str
    exit_routes: tuple[tuple[str, str, int], ...]
    exit_join: str


@dataclass(frozen=True, slots=True)
class _NestedLoopNode:
    header: str
    members: frozenset[str]
    exit_join: str
    exit_trampolines: frozenset[str]
    parent: str | None


@dataclass(frozen=True, slots=True)
class _NestedLoopPlan:
    loops_by_header: dict[str, _NestedLoopNode]
    all_exit_trampolines: frozenset[str]


@dataclass(slots=True)
class _FunctionContext:
    function: AssemblyFunction
    cfg: ControlFlowGraph
    dominators: DominatorTree
    labels: dict[str, int]
    registers: dict[int, int]
    register_flags: dict[int, int]
    memory_values: dict[int, int]
    memory_flags: dict[int, int]
    memory_storage: dict[int, _MemoryStorage]
    pc_local: int
    scratch_local: int
    memory_value_local: int
    memory_index_i32_local: int
    local_types: tuple[int, ...]
    promoted_cells: tuple[str, ...]
    loop: _LoopPlan | None
    lowering: str
    reachable: set[str]
    frame_base_local: int
    frame_size: int
    activation_arena_bytes: int
    maximum_activation_frames: int
    fuel_local: int = 0
    fast_i32_base: int = 0
    fast_i64_base: int = 0
    nested_loops: _NestedLoopPlan | None = None
    safe_reg_reads: frozenset[tuple[str, int, int]] = frozenset()
    safe_mem_reads: frozenset[tuple[str, int, int]] = frozenset()
    regs_needing_flags: frozenset[int] = frozenset()
    mems_needing_flags: frozenset[int] = frozenset()
    allow_packed_slices: bool = False
    enable_simd: bool = False
    simd_v128_base: int = 0
    reg_mem_offsets: dict[int, int] = field(default_factory=dict)
    agg_table_offsets: dict[tuple[str, int], int] = field(default_factory=dict)
    aggregate_field_indices: dict[tuple[str, tuple[str, ...]], int] = field(default_factory=dict)
    local_slices: dict[int, tuple[Ty, bool]] = field(default_factory=dict)


class _Code:
    """Small symbolic label stack used to encode Wasm structured branches."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.labels: list[str] = []
        self._if_counter = 0

    def op(self, opcode: int) -> None:
        self.data.append(opcode)

    def u32(self, value: int) -> None:
        self.data.extend(_uleb(value))

    def i64(self, value: int) -> None:
        self.data.extend(_sleb(value))

    def i32(self, value: int) -> None:
        if 0 <= value < (1 << 32) and value > (1 << 31) - 1:
            value -= 1 << 32
        if not -(1 << 31) <= value <= (1 << 31) - 1:
            raise WasmCoreError("i32 immediate is outside the wasm32 bit range")
        self.data.extend(_sleb(value))

    def local_get(self, index: int) -> None:
        self.op(0x20)
        self.u32(index)

    def local_set(self, index: int) -> None:
        self.op(0x21)
        self.u32(index)

    def local_tee(self, index: int) -> None:
        self.op(0x22)
        self.u32(index)

    def simd(self, opcode: int) -> None:
        self.op(0xFD)
        self.u32(opcode)

    def v128_const(self, raw16: bytes) -> None:
        if len(raw16) != 16:
            raise WasmCoreError("v128.const requires exactly 16 bytes")
        self.simd(0x0C)
        self.data.extend(raw16)

    def v128_load(self, align: int, offset: int) -> None:
        self.simd(0x00)
        self.u32(align)
        self.u32(offset)

    def v128_load8x8_s(self, align: int, offset: int) -> None:
        self.simd(0x01)
        self.u32(align)
        self.u32(offset)

    def v128_store(self, align: int, offset: int) -> None:
        self.simd(0x0B)
        self.u32(align)
        self.u32(offset)

    def v128_load32_zero(self, align: int, offset: int) -> None:
        self.simd(0x5C)
        self.u32(align)
        self.u32(offset)

    def i8x16_swizzle(self) -> None:
        self.simd(0x0E)

    def i16x8_splat(self) -> None:
        self.simd(0x10)

    def i32x4_splat(self) -> None:
        self.simd(0x11)

    def f64x2_splat(self) -> None:
        self.simd(0x14)

    def i32x4_extract_lane(self, lane: int) -> None:
        self.simd(0x1B)
        self.op(lane)

    def f64x2_extract_lane(self, lane: int) -> None:
        self.simd(0x21)
        self.op(lane)

    def f64x2_replace_lane(self, lane: int) -> None:
        self.simd(0x22)
        self.op(lane)

    def i8x16_shuffle(self, lanes16: bytes) -> None:
        if len(lanes16) != 16:
            raise WasmCoreError("i8x16.shuffle requires 16 lane bytes")
        self.simd(0x0D)
        self.data.extend(lanes16)

    def v128_store64_lane(self, align: int, offset: int, lane: int) -> None:
        self.simd(0x5B)
        self.u32(align)
        self.u32(offset)
        self.op(lane)

    def v128_or(self) -> None:
        self.simd(0x50)

    def i32x4_eq(self) -> None:
        self.simd(0x37)

    def f64x2_eq(self) -> None:
        self.simd(0x47)

    def i16x8_narrow_i32x4_s(self) -> None:
        self.simd(0x85)

    def i32x4_bitmask(self) -> None:
        self.simd(0xA4)

    def i32x4_shr_s(self) -> None:
        self.simd(0xAC)

    def i64x2_bitmask(self) -> None:
        self.simd(0xC4)

    def f64x2_abs(self) -> None:
        self.simd(0xEC)

    def f64x2_add(self) -> None:
        self.simd(0xF0)

    def f64x2_mul(self) -> None:
        self.simd(0xF2)

    def f64x2_min(self) -> None:
        self.simd(0xF4)

    def f64x2_max(self) -> None:
        self.simd(0xF5)

    def f64x2_pmin(self) -> None:
        self.simd(0xF6)

    def f64x2_pmax(self) -> None:
        self.simd(0xF7)

    def i32x4_trunc_sat_f64x2_s_zero(self) -> None:
        self.simd(0xFC)

    def f64x2_convert_low_i32x4_s(self) -> None:
        self.simd(0xFE)

    def i16x8_eq(self) -> None:
        self.simd(0x2D)

    def v128_and(self) -> None:
        self.simd(0x4E)

    def i16x8_extend_low_i8x16_u(self) -> None:
        self.simd(0x89)

    def i16x8_extend_high_i8x16_u(self) -> None:
        self.simd(0x8A)

    def i16x8_shr_u(self) -> None:
        self.simd(0x8D)

    def i16x8_sub(self) -> None:
        self.simd(0x91)

    def i16x8_mul(self) -> None:
        self.simd(0x95)

    def i16x8_min_s(self) -> None:
        self.simd(0x96)

    def i16x8_max_s(self) -> None:
        self.simd(0x98)

    def i32x4_add(self) -> None:
        self.simd(0xAE)

    def i32x4_dot_i16x8_s(self) -> None:
        self.simd(0xBA)

    def global_get(self, index: int) -> None:
        self.op(0x23)
        self.u32(index)

    def global_set(self, index: int) -> None:
        self.op(0x24)
        self.u32(index)

    def branch(self, label: str) -> None:
        self.op(0x0C)
        self._branch_depth(label)

    def branch_if(self, label: str) -> None:
        self.op(0x0D)
        self._branch_depth(label)

    def branch_table(self, labels: Iterable[str], default: str) -> None:
        targets = tuple(labels)
        self.op(0x0E)
        self.u32(len(targets))
        for label in targets:
            self._branch_depth(label)
        self._branch_depth(default)

    def _branch_depth(self, label: str) -> None:
        try:
            depth = self.labels[::-1].index(label)
        except ValueError as error:
            raise WasmUnsupportedControlFlow(
                f"internal Wasm label '{label}' is not active"
            ) from error
        self.u32(depth)

    def block(self, kind: str, label: str, body: Callable[[], None]) -> None:
        opcode = {"block": 0x02, "loop": 0x03}[kind]
        self.op(opcode)
        self.op(0x40)  # empty block type
        self.labels.append(label)
        body()
        self.op(0x0B)
        self.labels.pop()

    def if_else(
        self,
        then_body: Callable[[], None],
        else_body: Callable[[], None],
        *,
        result_type: int | None = None,
    ) -> None:
        label = f"$if{self._if_counter}"
        self._if_counter += 1
        self.op(0x04)
        self.op(0x40 if result_type is None else result_type)
        self.labels.append(label)
        then_body()
        self.op(0x05)
        else_body()
        self.op(0x0B)
        self.labels.pop()


def _uleb(value: int) -> bytes:
    if value < 0:
        raise WasmCoreError("unsigned LEB128 cannot encode a negative value")
    result = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        result.append(byte | 0x80 if value else byte)
        if not value:
            return bytes(result)


def _sleb(value: int) -> bytes:
    result = bytearray()
    more = True
    while more:
        byte = value & 0x7F
        value >>= 7
        sign = byte & 0x40
        more = not ((value == 0 and not sign) or (value == -1 and sign))
        result.append(byte | 0x80 if more else byte)
    return bytes(result)


def _name(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return _uleb(len(encoded)) + encoded


def _canonical_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return {"__f64_nonfinite__": "nan"}
        return {"__f64_nonfinite__": "+inf" if value > 0 else "-inf"}
    if is_dataclass(value):
        return {
            item.name: _canonical_value(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, (tuple, list)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _canonical_value(value[key])
            for key in sorted(value, key=str)
        }
    return value


def _vector(items: Iterable[bytes]) -> bytes:
    values = tuple(items)
    return _uleb(len(values)) + b"".join(values)


def _section(section_id: int, payload: bytes) -> bytes:
    return bytes((section_id,)) + _uleb(len(payload)) + payload


def _compiler_fingerprint() -> str:
    backend_dir = Path(__file__).parent
    s3_root = Path(ast.__file__).resolve().parent
    repository_root = s3_root.parents[1]
    candidates = (
        backend_dir / "backend.py",
        s3_root / "ast.py",
        s3_root / "pipeline.py",
        s3_root / "lexer.py",
        s3_root / "parser.py",
        s3_root / "semantic.py",
        s3_root / "optimizer.py",
        s3_root / "assembly.py",
        s3_root / "lowering.py",
        s3_root / "codegen.py",
        s3_root / "verifier.py",
        s3_root / "ir_emulator.py",
        s3_root / "assembly_verifier.py",
        s3_root / "cfg.py",
        s3_root / "dominance.py",
        s3_root / "emulator.py",
        repository_root / "spec" / "memory.md",
    )
    digest = hashlib.sha256()
    for path in candidates:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        try:
            data = path.read_bytes()
        except OSError:
            data = b""
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def _reject_unsupported_i64_array_declarations(program: ast.Program) -> None:
    def visit(value: object) -> Iterable[object]:
        yield value
        if is_dataclass(value) and not isinstance(value, type):
            for field in fields(value):
                yield from visit(getattr(value, field.name))
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from visit(item)

    for node in visit(program):
        if not isinstance(node, ast.VariableDeclaration):
            continue
        element_type = node.type_name
        if not isinstance(element_type, ast.ArrayType):
            continue
        while isinstance(element_type, ast.ArrayType):
            element_type = element_type.element_type
        if element_type is ast.TypeName.I64:
            raise WasmUnsupportedType(
                f"source array '{node.name}' has unsupported i64 elements; "
                "fixed arrays in the experimental backend support trit and tryte"
            )


def _to_cfg(function: AssemblyFunction) -> ControlFlowGraph:
    """Adapt Assembly labels to the official CFG's name-edge contract.

    DominatorTree only observes node names, predecessor/successor sets and the
    entry.  Empty IRBasicBlock payloads make that boundary explicit instead of
    pretending Assembly blocks are IR blocks.
    """

    nodes = {
        block.label: CFGNode(block.label, IRBasicBlock(block.label, ()))
        for block in function.blocks
    }
    if not function.blocks:
        raise WasmUnsupportedControlFlow(
            f"function '{function.name}' has no Assembly blocks"
        )
    for block in function.blocks:
        terminator = block.instructions[-1]
        if terminator.opcode is Op.TJMP:
            successors = terminator.labels
        elif terminator.opcode is Op.TBR3:
            successors = terminator.labels
        else:
            successors = ()
        for successor in successors:
            if successor not in nodes:
                raise WasmUnsupportedControlFlow(
                    f"function '{function.name}' references missing label '{successor}'"
                )
            nodes[block.label].successors.add(successor)
            nodes[successor].predecessors.add(block.label)
    return ControlFlowGraph(function.blocks[0].label, nodes)


def _targets(block: AssemblyBlock) -> tuple[str, ...]:
    term = block.instructions[-1]
    if term.opcode is Op.TJMP:
        return term.labels
    if term.opcode is Op.TBR3:
        return term.labels
    return ()


def _natural_loops(
    cfg: ControlFlowGraph,
    dominators: DominatorTree,
) -> tuple[tuple[str, str, frozenset[str]], ...]:
    loops: list[tuple[str, str, frozenset[str]]] = []
    for source in sorted(cfg.reachable_nodes()):
        for header in sorted(cfg.nodes[source].successors):
            if not dominators.dominates(header, source):
                continue
            members = {header, source}
            pending = [source]
            while pending:
                node = pending.pop()
                for predecessor in cfg.nodes[node].predecessors:
                    if predecessor not in members:
                        members.add(predecessor)
                        if predecessor != header:
                            pending.append(predecessor)
            loops.append((header, source, frozenset(members)))
    return tuple(loops)


def _single_natural_loop_plan(
    function: AssemblyFunction,
    cfg: ControlFlowGraph,
    dominators: DominatorTree,
    loops: tuple[tuple[str, str, frozenset[str]], ...],
) -> _LoopPlan | None:
    if len(loops) != 1:
        return None
    header, latch, members = loops[0]
    if any(
        target in members and source not in members
        for target in members
        for source in cfg.nodes[target].predecessors
    ):
        # The header may have one preheader; no other node may be a side entry.
        if any(
            target != header and source not in members
            for target in members
            for source in cfg.nodes[target].predecessors
        ):
            return None
    if cfg.nodes[header].predecessors - members and len(cfg.nodes[header].predecessors - members) > 1:
        return None
    blocks = {block.label: block for block in function.blocks}
    pre_cur = cfg.entry_name
    pre_seen: set[str] = set()
    while pre_cur != header:
        if pre_cur in pre_seen or pre_cur not in blocks:
            return None
        pre_seen.add(pre_cur)
        pre_term = blocks[pre_cur].instructions[-1]
        if pre_term.opcode is not Op.TJMP or len(pre_term.labels) != 1:
            return None
        pre_cur = pre_term.labels[0]
    latches = [
        name
        for name in members
        if blocks[name].instructions[-1].opcode is Op.TJMP
        and blocks[name].instructions[-1].labels == (header,)
    ]
    if latches != [latch]:
        return None

    tests: list[tuple[str, str, tuple[str, ...]]] = []
    for name in members:
        term = blocks[name].instructions[-1]
        if term.opcode is not Op.TBR3:
            continue
        inside = [label for label in term.labels if label in members]
        outside = tuple(label for label in term.labels if label not in members)
        if len(inside) == 1 and len(outside) == 2:
            tests.append((name, inside[0], outside))
    if len(tests) != 1:
        return None
    test_block, body_entry, exit_targets = tests[0]

    body: list[str] = []
    current = body_entry
    visited: set[str] = set()
    while current != header:
        if current not in members or current in visited:
            return None
        visited.add(current)
        body.append(current)
        term = blocks[current].instructions[-1]
        if term.opcode is not Op.TJMP or len(term.labels) != 1:
            return None
        current = term.labels[0]
    if not body or body[-1] != latch:
        return None

    condition = frozenset(members - set(body))
    if test_block not in condition:
        return None
    for name in condition:
        if name == test_block:
            continue
        term = blocks[name].instructions[-1]
        if term.opcode is Op.TJMP:
            if term.labels[0] not in condition:
                return None
        elif term.opcode is Op.TBR3:
            if any(label not in condition for label in term.labels):
                return None
        else:
            return None

    # Exit trampolines may only contain the jump into one shared continuation.
    destinations: list[str] = []
    routes: list[tuple[str, str, int]] = []
    for index, target in enumerate(exit_targets):
        block = blocks[target]
        if len(block.instructions) == 1 and block.instructions[0].opcode is Op.TJMP:
            destination = block.instructions[0].labels[0]
            routes.append((target, destination, index))
        else:
            destination = target
            routes.append((target, destination, index))
        destinations.append(destination)
    if len(set(destinations)) != 1:
        return None
    exit_join = destinations[0]
    if exit_join in members:
        return None

    # The condition subgraph must be acyclic and every path must reach the test.
    state: dict[str, int] = {}

    def visit(name: str) -> bool:
        if name == test_block:
            return True
        if name not in condition:
            return False
        if state.get(name) == 1:
            return False
        if state.get(name) == 2:
            return True
        state[name] = 1
        successors = tuple(
            successor
            for successor in cfg.nodes[name].successors
            if successor in condition
        )
        if not successors or not all(visit(successor) for successor in successors):
            return False
        state[name] = 2
        return True

    if not visit(header) or set(state) != set(condition - {test_block}):
        return None
    return _LoopPlan(
        header,
        latch,
        body_entry,
        tuple(body),
        condition,
        test_block,
        tuple(routes),
        exit_join,
    )


def _memory_index_constants(function: AssemblyFunction) -> dict[int, int]:
    definitions: dict[int, list[AssemblyInstruction]] = {}
    for block in function.blocks:
        for instruction in block.instructions:
            if instruction.opcode in {
                Op.TCONST,
                Op.TMOV,
                Op.TINV,
                Op.TADD,
                Op.TNDIFF,
                Op.TMUL,
                Op.TDIV,
                Op.TREL,
                Op.TCMP,
                Op.TLOAD,
                Op.TCVT,
                Op.TSLEN,
                Op.TSLOAD,
            }:
                definitions.setdefault(instruction.registers[0], []).append(instruction)
            elif instruction.opcode is Op.TCALL:
                for register in instruction.result_registers:
                    definitions.setdefault(register, []).append(instruction)

    parameter_registers = {item.register for item in function.parameters}
    cache: dict[int, int | None] = {}
    active: set[int] = set()

    def resolve(register: int) -> int | None:
        if register in cache:
            return cache[register]
        if register in active or register in parameter_registers:
            return None
        candidates = definitions.get(register, ())
        if len(candidates) != 1:
            return None
        active.add(register)
        instruction = candidates[0]
        value: int | None = None
        if instruction.opcode is Op.TCONST and isinstance(instruction.immediate, int) and not isinstance(instruction.immediate, bool):
            value = instruction.immediate
        elif instruction.opcode is Op.TMOV:
            value = resolve(instruction.registers[1])
        active.remove(register)
        cache[register] = value
        return value

    for register in definitions:
        resolve(register)
    return {register: value for register, value in cache.items() if value is not None}


def _validate_supported_subset(
    program: AssemblyProgram,
    *,
    maximum_activation_frames: int,
    allow_i64_arrays: bool = False,
    allow_packed_slices: bool = False,
) -> _ProgramMemoryLayout:
    functions = {function.name: function for function in program.functions}
    if len(functions) != len(program.functions):
        raise WasmCoreError("duplicate Assembly function name")
    memory_candidates: dict[
        str, tuple[tuple[AssemblyMemoryObject, bool, int, int], ...]
    ] = {}
    addr_taken_regs_by_fn: dict[str, set[int]] = {}
    agg_tables_by_fn: dict[str, list[tuple[str, int, int]]] = {}
    aggregate_field_indices: dict[tuple[str, tuple[str, ...]], int] = {}
    for function in program.functions:
        if function.external:
            raise WasmUnsupportedOpcode(
                f"external function '{function.name}' is outside the no-import experimental subset"
            )
        for result_type in function.result_types:
            if result_type in HOST_EXTENSION_TYPES:
                raise WasmHostExtensionError(
                    f"function '{function.name}' returns '{result_type.value}', which is a Host Extension outside the S3 2.0 Portable Core (WASM linear-memory runtime deferred to v2.1)"
                )
        if not function.result_types or any(
            result_type not in _NON_MAIN_PORTABLE_TYPES
            for result_type in function.result_types
        ):
            raise WasmUnsupportedType(
                f"function '{function.name}' has an empty or unsupported result group"
            )
        if function.name == "main" and (
            function.result_width != 1 or function.result_types[0] not in _SCALAR_TYPES
        ):
            raise WasmUnsupportedType(
                "experimental WebAssembly entry function 'main' must return one scalar"
            )
        for parameter in function.parameters:
            if parameter.type in HOST_EXTENSION_TYPES:
                raise WasmHostExtensionError(
                    f"function '{function.name}' parameter r{parameter.register} uses '{parameter.type.value}', which is a Host Extension outside the S3 2.0 Portable Core"
                )
        for register, type_name in function.all_register_types.items():
            if type_name in HOST_EXTENSION_TYPES:
                raise WasmHostExtensionError(
                    f"function '{function.name}' register r{register} uses '{type_name.value}', which is a Host Extension outside the S3 2.0 Portable Core"
                )
        for block in function.blocks:
            for instruction in block.instructions:
                if instruction.opcode is Op.TCALL and is_host_extension_builtin(instruction.callee):
                    raise WasmHostExtensionError(
                        f"function '{function.name}' calls '{instruction.callee}', which is a Host Extension outside the S3 2.0 Portable Core (WASM linear-memory runtime deferred to v2.1)"
                    )
        pairs = _slice_pairs(function, allow_packed_slices=allow_packed_slices)
        for parameter in function.parameters:
            if parameter.type not in _NON_MAIN_PORTABLE_TYPES and parameter.type is not Ty.REFERENCE:
                raise WasmUnsupportedType(
                    f"function '{function.name}' parameter r{parameter.register} has unsupported type {parameter.type.value}"
                )
        for register, type_name in function.all_register_types.items():
            if type_name not in _NON_MAIN_PORTABLE_TYPES and type_name is not Ty.REFERENCE:
                raise WasmUnsupportedType(
                    f"function '{function.name}' register r{register} has unsupported type {type_name.value}"
                )
        _validate_slice_uses(function, pairs)
        addr_taken_mems: set[int] = set()
        addr_taken_regs: set[int] = set()
        agg_tables: list[tuple[str, int, int]] = []
        for block in function.blocks:
            if not block.instructions:
                raise WasmUnsupportedControlFlow(
                    f"function '{function.name}' block '{block.label}' is empty"
                )
            for ins_idx, instruction in enumerate(block.instructions):
                if instruction.opcode not in _SUPPORTED_OPS:
                    raise WasmUnsupportedOpcode(
                        f"function '{function.name}', block '{block.label}': unsupported opcode {instruction.opcode.value}"
                    )
                if instruction.opcode is Op.TADDR:
                    if instruction.memory is not None:
                        addr_taken_mems.add(instruction.memory)
                    elif len(instruction.registers) == 2:
                        addr_taken_regs.add(instruction.registers[1])
                elif instruction.opcode is Op.TAGGADDR:
                    addr_taken_regs.update(instruction.registers[1:])
                    agg_tables.append((block.label, ins_idx, max(1, len(instruction.registers) - 1)))
                    if instruction.reference_aggregate:
                        for f_idx, path in enumerate(instruction.aggregate_field_paths):
                            aggregate_field_indices[(instruction.reference_aggregate, path)] = f_idx
        addr_taken_regs_by_fn[function.name] = addr_taken_regs
        agg_tables_by_fn[function.name] = agg_tables
        constants = _memory_index_constants(function)
        memory_by_index = {item.index: item for item in function.memory_objects}
        index_zero: dict[int, bool] = {item.index: True for item in function.memory_objects}
        for block in function.blocks:
            for instruction in block.instructions:
                if instruction.opcode in {Op.TLOAD, Op.TSTORE}:
                    assert instruction.memory is not None
                    memory = memory_by_index.get(instruction.memory)
                    if memory is None:
                        raise WasmUnsupportedType(
                            f"function '{function.name}' references unknown memory m{instruction.memory}"
                        )
                    index_register = instruction.registers[1] if instruction.opcode is Op.TLOAD else instruction.registers[0]
                    if constants.get(index_register) != 0:
                        index_zero[memory.index] = False

        candidates: list[tuple[AssemblyMemoryObject, bool, int, int]] = []
        logical_trits = 0
        for memory in sorted(function.memory_objects, key=lambda item: item.index):
            if memory.length <= 0 or memory.length > 365:
                raise WasmUnsupportedType(
                    f"function '{function.name}' memory m{memory.index} length "
                    f"{memory.length} is outside the fixed-array limit [1, 365]"
                )
            if memory.element_type not in _MEMORY_ELEMENT_TYPES and not (
                memory.element_type in _EIGHT_BYTE_TYPES
                and (memory.length == 1 or allow_i64_arrays)
            ):
                raise WasmUnsupportedType(
                    f"function '{function.name}' memory m{memory.index} has unsupported "
                    f"element type {memory.element_type.value}; fixed arrays support trit and tryte"
                )
            logical_cost = memory.length * (1 if memory.element_type is Ty.TRIT else 6)
            logical_trits += logical_cost
            element_bytes = {
                Ty.TRIT: 1,
                Ty.TRYTE: 2,
                Ty.I64: 8,
                Ty.F64: 8,
            }[memory.element_type]
            promoted = (
                memory.length == 1
                and memory.element_type in _SCALAR_TYPES
                and index_zero[memory.index]
                and memory.index not in addr_taken_mems
            )
            if memory.element_type in _EIGHT_BYTE_TYPES and not promoted and not allow_i64_arrays:
                raise WasmUnsupportedType(
                    f"function '{function.name}' memory m{memory.index} uses i64 "
                    "outside the promoted one-cell scalar subset"
                )
            candidates.append((memory, promoted, logical_cost, element_bytes))
        if logical_trits > DEFAULT_MAX_MEMORY_TRITS:
            raise WasmUnsupportedType(
                f"function '{function.name}' requires {logical_trits} logical "
                f"trits of frame memory; limit is {DEFAULT_MAX_MEMORY_TRITS}"
            )
        memory_candidates[function.name] = tuple(candidates)

    # Validate that every direct call resolves to an in-module implementation.
    # Cycles are permitted: the activation arena and explicit depth guard below
    # bound them independently of the host's stack-overflow behavior.
    for function in program.functions:
        for instruction in function.instructions:
            if instruction.opcode is Op.TCALL:
                callee = instruction.callee
                if callee not in functions and callee not in _BITWISE_INTRINSICS:
                    raise WasmUnsupportedOpcode(
                        f"function '{function.name}' calls unsupported external '{callee}'"
                    )
    # Memory offsets are relative to one activation. The bounded arena holds
    # one such frame per active Wasm call; recursive invocations therefore
    # receive disjoint storage, while nonrecursive functions retain compact
    # frame layouts. Wasm's own call stack supplies activation-local registers.
    planned: dict[str, tuple[_MemoryStorage, ...]] = {}
    reg_mem_offsets_by_fn: dict[str, dict[int, int]] = {}
    agg_table_offsets_by_fn: dict[str, dict[tuple[str, int], int]] = {}
    frame_sizes: dict[str, int] = {}
    maximum_frame_bytes = 0
    for function in program.functions:
        objects: list[_MemoryStorage] = []
        offset = 0
        for memory, promoted, logical_cost, element_bytes in memory_candidates[function.name]:
            if promoted:
                objects.append(
                    _MemoryStorage(memory, True, logical_cost, element_bytes)
                )
                continue
            alignment = min(element_bytes, 8)
            offset = (offset + alignment - 1) // alignment * alignment
            data_offset = offset
            offset += memory.length * element_bytes
            initialization_offset = offset
            offset += memory.length
            objects.append(
                _MemoryStorage(
                    memory,
                    False,
                    logical_cost,
                    element_bytes,
                    data_offset,
                    initialization_offset,
                )
            )
        reg_offsets: dict[int, int] = {}
        for reg in sorted(addr_taken_regs_by_fn[function.name]):
            offset = (offset + 7) // 8 * 8
            reg_offsets[reg] = offset
            offset += 8
        agg_offsets: dict[tuple[str, int], int] = {}
        for blk_lbl, ins_idx, field_count in agg_tables_by_fn[function.name]:
            offset = (offset + 7) // 8 * 8
            agg_offsets[(blk_lbl, ins_idx)] = offset
            offset += field_count * 8
        planned[function.name] = tuple(objects)
        reg_mem_offsets_by_fn[function.name] = reg_offsets
        agg_table_offsets_by_fn[function.name] = agg_offsets
        frame_sizes[function.name] = offset
        maximum_frame_bytes = max(maximum_frame_bytes, offset)

    activation_arena_bytes = maximum_frame_bytes * maximum_activation_frames
    if activation_arena_bytes > MAX_ACTIVATION_ARENA_BYTES:
        raise WasmUnsupportedType(
            f"private Wasm activation arena requires {activation_arena_bytes} bytes, "
            f"exceeding the {MAX_ACTIVATION_ARENA_BYTES}-byte non-wrapping limit"
        )
    pages = (activation_arena_bytes + _WASM_PAGE_SIZE - 1) // _WASM_PAGE_SIZE
    physical_bytes = pages * _WASM_PAGE_SIZE
    if pages > _WASM32_MAX_PAGES:
        raise WasmUnsupportedType(
            f"private Wasm activation arena requires {pages} pages, exceeding wasm32"
        )
    return _ProgramMemoryLayout(
        planned,
        pages,
        physical_bytes,
        maximum_frame_bytes,
        maximum_activation_frames,
        activation_arena_bytes,
        reg_mem_offsets_by_fn,
        agg_table_offsets_by_fn,
        frame_sizes,
        aggregate_field_indices,
    )


def _postdominators(region: frozenset[str], stop: str, cfg: ControlFlowGraph) -> dict[str, set[str]]:
    if stop not in region:
        raise WasmUnsupportedControlFlow("conditional region is missing its stop block")
    result: dict[str, set[str]] = {stop: {stop}}
    active: set[str] = set()

    def compute(node: str) -> set[str]:
        if node in result:
            return result[node]
        if node in active:
            raise WasmUnsupportedControlFlow("conditional region contains an unstructured cycle")
        active.add(node)
        successors = [item for item in cfg.nodes[node].successors if item in region]
        if not successors:
            raise WasmUnsupportedControlFlow(
                f"conditional path from '{node}' does not reach '{stop}'"
            )
        common = set(compute(successors[0]))
        for successor in successors[1:]:
            common.intersection_update(compute(successor))
        active.remove(node)
        result[node] = {node} | common
        return result[node]

    for node in sorted(region):
        compute(node)
    return result


def _structured_return_tree(function: AssemblyFunction, cfg: ControlFlowGraph) -> bool:
    reachable = cfg.reachable_nodes()
    if not reachable:
        return False
    blocks = {block.label: block for block in function.blocks}
    seen: set[str] = set()
    active: set[str] = set()

    def visit(label: str) -> bool:
        if label in active or label in seen:
            return False
        active.add(label)
        seen.add(label)
        block = blocks[label]
        term = block.instructions[-1]
        if term.opcode is Op.TRET:
            pass
        elif term.opcode is Op.TJMP:
            if not visit(term.labels[0]):
                return False
        elif term.opcode is Op.TBR3:
            if len(set(term.labels)) != 3:
                return False
            if not all(visit(target) for target in term.labels):
                return False
        else:
            return False
        active.remove(label)
        return True

    return visit(cfg.entry_name) and seen == reachable


def _insn_read_write_regs(
    instruction: AssemblyInstruction,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    op = instruction.opcode
    if op is Op.TCALL:
        return instruction.argument_registers, instruction.result_registers
    if op in {Op.TSTORE, Op.TSSTORE, Op.TREFSTORE, Op.TRET, Op.TBR3}:
        return instruction.registers, ()
    if op is Op.TJMP or not instruction.registers:
        return (), ()
    return instruction.registers[1:], (instruction.registers[0],)


def _proven_initialized_reads(
    function: AssemblyFunction,
    cfg: ControlFlowGraph,
    reachable: set[str],
    promoted_memories: tuple[AssemblyMemoryObject, ...],
) -> tuple[
    frozenset[tuple[str, int, int]],
    frozenset[tuple[str, int, int]],
    frozenset[int],
    frozenset[int],
]:
    """Forward dataflow over reachable blocks to prove definitely-initialized reads."""
    blocks = {block.label: block for block in function.blocks}
    entry = cfg.entry_name
    promoted_ids = {m.index for m in promoted_memories}
    immutable_promoted = {m.index for m in promoted_memories if not m.mutable}
    param_regs = frozenset(p.register for p in function.parameters)
    ordered = [b.label for b in function.blocks if b.label in reachable]

    in_regs: dict[str, frozenset[int] | None] = {lbl: None for lbl in ordered}
    out_regs: dict[str, frozenset[int] | None] = {lbl: None for lbl in ordered}
    in_mems: dict[str, frozenset[int] | None] = {lbl: None for lbl in ordered}
    out_mems: dict[str, frozenset[int] | None] = {lbl: None for lbl in ordered}

    def _transfer(
        lbl: str,
        init_r: frozenset[int],
        init_m: frozenset[int],
    ) -> tuple[frozenset[int], frozenset[int]]:
        cur_r = set(init_r)
        cur_m = set(init_m)
        for ins in blocks[lbl].instructions:
            _, writes = _insn_read_write_regs(ins)
            cur_r.update(writes)
            if ins.opcode is Op.TSTORE and ins.memory in promoted_ids:
                cur_m.add(ins.memory)
        return frozenset(cur_r), frozenset(cur_m)

    in_regs[entry] = param_regs
    in_mems[entry] = frozenset()
    changed = True
    while changed:
        changed = False
        for lbl in ordered:
            if lbl != entry:
                preds = [p for p in cfg.nodes[lbl].predecessors if p in reachable and out_regs[p] is not None]
                if not preds:
                    continue
                new_in_r = out_regs[preds[0]]
                new_in_m = out_mems[preds[0]]
                assert new_in_r is not None and new_in_m is not None
                for p in preds[1:]:
                    pr = out_regs[p]
                    pm = out_mems[p]
                    assert pr is not None and pm is not None
                    new_in_r = new_in_r & pr
                    new_in_m = new_in_m & pm
                if new_in_r != in_regs[lbl] or new_in_m != in_mems[lbl]:
                    in_regs[lbl] = new_in_r
                    in_mems[lbl] = new_in_m
                    changed = True
            cur_in_r = in_regs[lbl]
            cur_in_m = in_mems[lbl]
            if cur_in_r is None or cur_in_m is None:
                continue
            new_out_r, new_out_m = _transfer(lbl, cur_in_r, cur_in_m)
            if new_out_r != out_regs[lbl] or new_out_m != out_mems[lbl]:
                out_regs[lbl] = new_out_r
                out_mems[lbl] = new_out_m
                changed = True

    safe_reg_reads: set[tuple[str, int, int]] = set()
    safe_mem_reads: set[tuple[str, int, int]] = set()
    regs_needing_flags: set[int] = set()
    mems_needing_flags: set[int] = set(immutable_promoted)

    for lbl in ordered:
        cur_r = set(in_regs[lbl] or ())
        cur_m = set(in_mems[lbl] or ())
        for idx, ins in enumerate(blocks[lbl].instructions):
            reads, writes = _insn_read_write_regs(ins)
            for r in reads:
                if r in cur_r:
                    safe_reg_reads.add((lbl, idx, r))
                else:
                    regs_needing_flags.add(r)
            if ins.opcode is Op.TLOAD and ins.memory in promoted_ids:
                if ins.memory in cur_m:
                    safe_mem_reads.add((lbl, idx, ins.memory))
                else:
                    mems_needing_flags.add(ins.memory)
            cur_r.update(writes)
            if ins.opcode is Op.TSTORE and ins.memory in promoted_ids:
                cur_m.add(ins.memory)

    return (
        frozenset(safe_reg_reads),
        frozenset(safe_mem_reads),
        frozenset(regs_needing_flags),
        frozenset(mems_needing_flags),
    )


def _plan_nested_loops(
    function: AssemblyFunction,
    cfg: ControlFlowGraph,
    dominators: DominatorTree,
    loops: tuple[tuple[str, str, frozenset[str]], ...],
    reachable: set[str],
    *,
    min_loops: int = 2,
) -> _NestedLoopPlan | None:
    """Plan a structured reducible loop tree when a function has >= min_loops natural loops."""
    if len(loops) < min_loops:
        return None
    blocks = {b.label: b for b in function.blocks}
    by_header: dict[str, set[str]] = {}
    for header, _latch, members in loops:
        by_header.setdefault(header, set()).update(members)

    headers = list(by_header.keys())
    # Verify single entry per loop and strict nesting tree.
    for h in headers:
        mem = by_header[h]
        for node in mem:
            if node == h:
                continue
            for pred in cfg.nodes[node].predecessors:
                if pred in reachable and pred not in mem:
                    return None
    for i, ha in enumerate(headers):
        ma = by_header[ha]
        for hb in headers[i + 1 :]:
            mb = by_header[hb]
            if not ma.isdisjoint(mb) and not (ma < mb or mb < ma):
                return None

    # Compute immediate parent for each loop header.
    parent_map: dict[str, str | None] = {}
    for h in headers:
        mh = by_header[h]
        enclosing = [p for p in headers if p != h and mh < by_header[p]]
        parent_map[h] = min(enclosing, key=lambda p: len(by_header[p])) if enclosing else None

    nodes: dict[str, _NestedLoopNode] = {}
    all_trampolines: set[str] = set()
    for h in headers:
        mem = frozenset(by_header[h])
        trampolines: set[str] = set()
        destinations: set[str] = set()
        for u in mem:
            for v in cfg.nodes[u].successors:
                if v in mem:
                    continue
                v_blk = blocks[v]
                if len(v_blk.instructions) == 1 and v_blk.instructions[0].opcode is Op.TJMP:
                    dest = v_blk.instructions[0].labels[0]
                    trampolines.add(v)
                    destinations.add(dest)
                else:
                    destinations.add(v)
        if len(destinations) != 1:
            return None
        exit_join = next(iter(destinations))
        if exit_join in mem:
            return None
        parent_h = parent_map[h]
        if parent_h is not None and exit_join not in by_header[parent_h]:
            return None
        # Ensure trampolines are not entered from anywhere else except loop members.
        for t in trampolines:
            if any(p in reachable and p not in mem for p in cfg.nodes[t].predecessors):
                return None
        nodes[h] = _NestedLoopNode(
            header=h,
            members=mem,
            exit_join=exit_join,
            exit_trampolines=frozenset(trampolines),
            parent=parent_h,
        )
        all_trampolines.update(trampolines)

    plan = _NestedLoopPlan(nodes, frozenset(all_trampolines))
    # Dry-run the structured region walker to prove the entire CFG lowers cleanly.
    visited: set[str] = set()
    if not _verify_structured_region(
        cfg.entry_name, None, None, plan, blocks, cfg, reachable, visited, set()
    ):
        return None
    if visited | plan.all_exit_trampolines != reachable:
        return None
    return plan


def _level_postdominators(
    start_nodes: Iterable[str],
    stop: str | None,
    active_loop: _NestedLoopNode | None,
    plan: _NestedLoopPlan,
    cfg: ControlFlowGraph,
    reachable: set[str],
) -> dict[str, set[str]]:
    """Compute postdominators inside one loop nesting level (treating child loops as super-nodes)."""
    scope = active_loop.members if active_loop is not None else reachable
    # Build reduced successor map inside this loop level.
    succs: dict[str, set[str]] = {}
    level_nodes: set[str] = set()
    stack = list(start_nodes)
    while stack:
        u = stack.pop()
        if u in level_nodes or u not in scope:
            continue
        if stop is not None and u == stop:
            level_nodes.add(u)
            succs[u] = set()
            continue
        level_nodes.add(u)
        child = plan.loops_by_header.get(u)
        if child is not None and (active_loop is None or child.header != active_loop.header):
            # Child loop reduces to single edge u -> child.exit_join
            ej = child.exit_join
            if ej in scope:
                succs[u] = {ej}
                stack.append(ej)
            else:
                succs[u] = set()
            continue
        out: set[str] = set()
        for v in cfg.nodes[u].successors:
            if active_loop is not None and (
                v == active_loop.header
                or v == active_loop.exit_join
                or v in active_loop.exit_trampolines
            ):
                continue
            if v in scope:
                out.add(v)
                stack.append(v)
        succs[u] = out

    all_n = set(level_nodes)
    pdom: dict[str, set[str]] = {n: set(all_n) for n in level_nodes}
    for n in level_nodes:
        if not succs[n]:
            pdom[n] = {n}
    changed = True
    while changed:
        changed = False
        for n in level_nodes:
            s = succs[n]
            if not s:
                continue
            inter: set[str] | None = None
            for v in s:
                inter = set(pdom[v]) if inter is None else (inter & pdom[v])
            upd = {n} | (inter or set())
            if upd != pdom[n]:
                pdom[n] = upd
                changed = True
    return pdom


def _classify_structured_target(
    target: str,
    stop: str | None,
    active_loop: _NestedLoopNode | None,
) -> tuple[str, int]:
    """Return (kind, trampoline_cost) where kind in {'continue', 'break', 'stop', 'inner'}."""
    if active_loop is not None:
        if target == active_loop.header:
            return "continue", 0
        if target == active_loop.exit_join:
            return "break", 0
        if target in active_loop.exit_trampolines:
            return "break", 1
    if stop is not None and target == stop:
        return "stop", 0
    return "inner", 0


def _verify_structured_region(
    start: str,
    stop: str | None,
    active_loop: _NestedLoopNode | None,
    plan: _NestedLoopPlan,
    blocks: dict[str, AssemblyBlock],
    cfg: ControlFlowGraph,
    reachable: set[str],
    visited: set[str],
    active_path: set[str],
) -> bool:
    cur = start
    path = set(active_path)
    while cur is not None and cur != stop:
        if cur in path:
            return False
        child = plan.loops_by_header.get(cur)
        if child is not None and (active_loop is None or child.header != active_loop.header):
            # Walk child loop body starting at child.header
            if not _verify_structured_region(
                child.header, None, child, plan, blocks, cfg, reachable, visited, set()
            ):
                return False
            cur = child.exit_join
            continue
        path.add(cur)
        visited.add(cur)
        term = blocks[cur].instructions[-1]
        if term.opcode is Op.TRET:
            return True
        if term.opcode is Op.TJMP:
            target = term.labels[0]
            kind, _ = _classify_structured_target(target, stop, active_loop)
            if kind in {"continue", "break", "stop"}:
                return True
            cur = target
            continue
        if term.opcode is Op.TBR3:
            arms = term.labels
            classified = [_classify_structured_target(t, stop, active_loop) for t in arms]
            inner_targets = [t for (k, _), t in zip(classified, arms) if k == "inner"]
            unique_inner = list(dict.fromkeys(inner_targets))
            if not unique_inner:
                return True
            if len(unique_inner) == 1:
                # Single continuing inner arm (e.g. while header or guard with early exit)
                cur = unique_inner[0]
                continue
            pdom = _level_postdominators(unique_inner, stop, active_loop, plan, cfg, reachable)
            common = set(pdom.get(unique_inner[0], set()))
            for t in unique_inner[1:]:
                common &= pdom.get(t, set())
            common.discard(cur)
            if not common:
                return False
            join = max(common, key=lambda n: len(pdom.get(n, set())))
            for t in unique_inner:
                if not _verify_structured_region(
                    t, join, active_loop, plan, blocks, cfg, reachable, visited, path
                ):
                    return False
            if join == stop:
                return True
            cur = join
            continue
        return False
    return True


def _plan_function(
    function: AssemblyFunction,
    memories: tuple[_MemoryStorage, ...],
    *,
    activation_arena_bytes: int,
    maximum_activation_frames: int,
    allow_packed_slices: bool = False,
    enable_simd: bool = False,
    reg_mem_offsets: dict[int, int] | None = None,
    agg_table_offsets: dict[tuple[str, int], int] | None = None,
    frame_size_override: int | None = None,
    aggregate_field_indices: dict[tuple[str, tuple[str, ...]], int] | None = None,
) -> _FunctionContext:
    cfg = _to_cfg(function)
    dominators = DominatorTree.build(cfg)
    reachable = cfg.reachable_nodes()
    loops = _natural_loops(cfg, dominators)
    loop_plan = _single_natural_loop_plan(function, cfg, dominators, loops)
    nested_plan: _NestedLoopPlan | None = None
    if (
        enable_simd
        and any(p.reference_is_slice for p in function.parameters)
        and len(loops) >= 1
    ):
        nested_plan = _plan_nested_loops(
            function, cfg, dominators, loops, reachable, min_loops=1
        )
    if nested_plan is not None:
        loop_plan = None
        lowering = "nested-natural-loops"
    elif loop_plan is not None:
        lowering = "native-natural-loop"
    elif len(loops) >= 1:
        nested_plan = _plan_nested_loops(function, cfg, dominators, loops, reachable)
        lowering = "nested-natural-loops" if nested_plan is not None else "dispatcher"
    elif not loops and _is_linear_cfg(function, cfg):
        lowering = "linear"
    elif not loops and _structured_return_tree(function, cfg):
        lowering = "structured-conditional"
    else:
        lowering = "dispatcher"

    labels = {block.label: index for index, block in enumerate(function.blocks)}
    parameter_registers = {item.register for item in function.parameters}
    promoted_memories = tuple(item.memory for item in memories if item.promoted)
    safe_reg_reads, safe_mem_reads, regs_needing_flags, mems_needing_flags = _proven_initialized_reads(
        function, cfg, reachable, promoted_memories
    )
    reg_mem_map = dict(reg_mem_offsets or {})
    if reg_mem_map:
        regs_needing_flags = regs_needing_flags | frozenset(reg_mem_map)
        safe_reg_reads = frozenset(
            site for site in safe_reg_reads if site[2] not in reg_mem_map
        )
    local_types: list[int] = []
    registers: dict[int, int] = {}
    register_flags: dict[int, int] = {}
    index = len(function.parameters)
    for register in sorted(function.all_register_types):
        if register in parameter_registers:
            continue
        registers[register] = index
        local_types.append(_VAL_I64)
        index += 1
    for parameter in function.parameters:
        registers[parameter.register] = next(
            i for i, item in enumerate(function.parameters) if item.register == parameter.register
        )
    for register in sorted(function.all_register_types):
        if register in regs_needing_flags:
            register_flags[register] = index
            local_types.append(_VAL_I32)
            index += 1
    memory_values: dict[int, int] = {}
    memory_flags: dict[int, int] = {}
    memory_storage = {item.memory.index: item for item in memories}
    for memory in promoted_memories:
        memory_values[memory.index] = index
        local_types.append(_VAL_I64)
        index += 1
    for memory in promoted_memories:
        if memory.index in mems_needing_flags:
            memory_flags[memory.index] = index
            local_types.append(_VAL_I32)
            index += 1
    pc_local = index
    local_types.append(_VAL_I32)
    index += 1
    scratch_local = index
    local_types.append(_VAL_I64)
    index += 1
    memory_value_local = index
    local_types.append(_VAL_I64)
    index += 1
    memory_index_i32_local = index
    local_types.append(_VAL_I32)
    index += 1
    frame_base_local = index
    local_types.append(_VAL_I32)
    index += 1
    fuel_local = index
    local_types.append(_VAL_I64)
    index += 1
    fast_i32_base = index
    fast_i64_base = index
    simd_v128_base = index
    if nested_plan is not None:
        # 10 i32 locals (pointers/strides/rem_rows) + 5 i64 locals (fuel/acc/sum_x/aux) + 14 v128 locals
        local_types.extend((_VAL_I32,) * 10)
        index += 10
        fast_i64_base = index
        local_types.extend((_VAL_I64,) * 5)
        index += 5
        if enable_simd:
            simd_v128_base = index
            local_types.extend((_VAL_V128,) * 14)
            index += 14
    frame_size = (
        frame_size_override
        if frame_size_override is not None
        else max(
            (
                item.initialization_offset + item.memory.length
                for item in memories
                if not item.promoted and item.initialization_offset is not None
            ),
            default=0,
        )
    )
    promoted = tuple(
        f"m{memory.index}:{memory.element_type.value}[1]"
        for memory in promoted_memories
    )
    return _FunctionContext(
        function,
        cfg,
        dominators,
        labels,
        registers,
        register_flags,
        memory_values,
        memory_flags,
        memory_storage,
        pc_local,
        scratch_local,
        memory_value_local,
        memory_index_i32_local,
        tuple(local_types),
        promoted,
        loop_plan,
        lowering,
        reachable,
        frame_base_local,
        frame_size,
        activation_arena_bytes,
        maximum_activation_frames,
        fuel_local,
        fast_i32_base,
        fast_i64_base,
        nested_plan,
        safe_reg_reads,
        safe_mem_reads,
        regs_needing_flags,
        mems_needing_flags,
        allow_packed_slices,
        enable_simd,
        simd_v128_base,
        reg_mem_map,
        dict(agg_table_offsets or {}),
        dict(aggregate_field_indices or {}),
        _local_slice_registers(function),
    )


def _is_linear_cfg(function: AssemblyFunction, cfg: ControlFlowGraph) -> bool:
    visited: set[str] = set()
    current = cfg.entry_name
    while current not in visited:
        visited.add(current)
        block = next(item for item in function.blocks if item.label == current)
        term = block.instructions[-1]
        if term.opcode is Op.TRET:
            return visited == cfg.reachable_nodes()
        if term.opcode is not Op.TJMP:
            return False
        current = term.labels[0]
    return False


def _type_limits(type_name: Ty) -> tuple[int, int] | None:
    if type_name is Ty.TRIT:
        return -1, 1
    if type_name is Ty.TRYTE:
        return -364, 364
    return None


class _FunctionEmitter:
    def __init__(
        self,
        context: _FunctionContext,
        function_indices: dict[str, int],
        functions: dict[str, AssemblyFunction],
        *,
        tryte_minmax_fn_index: int | None = None,
    ) -> None:
        self.ctx = context
        self.function = context.function
        self.function_indices = function_indices
        self.functions = functions
        self.tryte_minmax_fn_index = tryte_minmax_fn_index
        self.code = _Code()
        self.blocks = {block.label: block for block in self.function.blocks}
        self._cur_block_label: str = ""
        self._cur_insn_index: int = -1
        self._slice_targets: dict[int, Ty] = {
            p.register: p.reference_target
            for p in self.function.parameters
            if p.type is Ty.REFERENCE and p.reference_is_slice and p.reference_target is not None
        }
        for reg, (target, _mut) in self.ctx.local_slices.items():
            self._slice_targets[reg] = target

    def emit(self) -> bytes:
        self._enter_activation()
        self.code.global_get(0)
        self.code.local_set(self.ctx.fuel_local)
        for storage in self.ctx.memory_storage.values():
            if storage.promoted:
                continue
            assert storage.initialization_offset is not None
            for element in range(storage.memory.length):
                self._emit_frame_address(storage.initialization_offset + element)
                self.code.op(0x41)
                self.code.i32(0)
                self.code.op(0x3A)  # i32.store8
                self.code.u32(0)  # alignment
                self.code.u32(0)  # offset
        for parameter in self.function.parameters:
            if parameter.register in self.ctx.register_flags:
                self.code.op(0x41)
                self.code.i32(1)
                self.code.local_set(self.ctx.register_flags[parameter.register])
            self._validate_value(parameter.register, parameter.type)
            if parameter.register in self.ctx.reg_mem_offsets:
                self._store_address_taken_register(parameter.register)
        for reference, length in _slice_pairs(
            self.function, allow_packed_slices=self.ctx.allow_packed_slices
        ).items():
            self._validate_slice_parameter(reference, length)

        if self.ctx.lowering == "native-natural-loop":
            assert self.ctx.loop is not None
            self._emit_native_loop(self.ctx.loop)
        elif self.ctx.lowering == "nested-natural-loops":
            assert self.ctx.nested_loops is not None
            self._emit_nested_loops(self.ctx.nested_loops)
        elif self.ctx.lowering == "structured-conditional":
            self._emit_return_tree(self.ctx.cfg.entry_name, set())
        elif self.ctx.lowering == "linear":
            self._emit_linear(self.ctx.cfg.entry_name, set())
        else:
            self._emit_dispatcher(self.ctx.reachable, self.ctx.cfg.entry_name)
        # Verified Assembly functions terminate on every reachable path.  Keep
        # the module fail-closed if a future lowering violates that invariant.
        self.code.op(0x00)
        self.code.op(0x0B)
        return bytes(self.code.data)

    def _enter_activation(self) -> None:
        frame_error_global = 4

        def exhaust() -> None:
            self.code.op(0x41)
            self.code.i32(1)
            self.code.global_set(frame_error_global)
            self.code.op(0x00)

        self.code.global_get(3)
        self.code.op(0x41)
        self.code.i32(self.ctx.maximum_activation_frames)
        self.code.op(0x4F)  # i32.ge_u
        self.code.if_else(exhaust, lambda: None)
        remaining_capacity = self.ctx.activation_arena_bytes - self.ctx.frame_size
        if remaining_capacity < 0:
            raise WasmUnsupportedType("activation frame is larger than its bounded arena")
        self.code.global_get(2)
        self.code.op(0x41)
        self.code.i32(remaining_capacity)
        self.code.op(0x4B)  # i32.gt_u, before adding to avoid pointer wraparound
        self.code.if_else(exhaust, lambda: None)
        self.code.global_get(2)
        self.code.local_set(self.ctx.frame_base_local)
        self.code.global_get(2)
        self.code.op(0x41)
        self.code.i32(self.ctx.frame_size)
        self.code.op(0x6A)  # i32.add; prechecked against the exact arena limit
        self.code.global_set(2)
        self.code.global_get(3)
        self.code.op(0x41)
        self.code.i32(1)
        self.code.op(0x6A)
        self.code.global_set(3)

    def _leave_activation(self) -> None:
        self.code.local_get(self.ctx.frame_base_local)
        self.code.global_set(2)
        self.code.global_get(3)
        self.code.op(0x41)
        self.code.i32(1)
        self.code.op(0x6B)  # i32.sub
        self.code.global_set(3)

    def _flush_fuel(self) -> None:
        self.code.local_get(self.ctx.fuel_local)
        self.code.global_set(0)

    def _emit_fuel_cost(self, cost: int) -> None:
        if cost <= 0:
            return
        self.code.local_get(self.ctx.fuel_local)
        if cost == 1:
            self.code.op(0x50)  # i64.eqz
        else:
            self.code.op(0x42)
            self.code.i64(cost)
            self.code.op(0x54)  # i64.lt_u

        def exhausted() -> None:
            self._flush_fuel()
            self.code.op(0x41)
            self.code.data.extend(_sleb(1))
            self.code.global_set(1)
            self.code.op(0x00)  # unreachable

        self.code.if_else(exhausted, lambda: None)
        self.code.local_get(self.ctx.fuel_local)
        self.code.op(0x42)
        self.code.i64(cost)
        self.code.op(0x7D)  # i64.sub
        self.code.local_set(self.ctx.fuel_local)

    def _emit_dynamic_fuel_cost(self) -> None:
        """Consume an i64 fuel cost on top of the stack (stored via scratch_local)."""
        self.code.local_set(self.ctx.scratch_local)
        self.code.local_get(self.ctx.fuel_local)
        self.code.local_get(self.ctx.scratch_local)
        self.code.op(0x54)  # i64.lt_u

        def exhausted() -> None:
            self._flush_fuel()
            self.code.op(0x41)
            self.code.data.extend(_sleb(1))
            self.code.global_set(1)
            self.code.op(0x00)

        self.code.if_else(exhausted, lambda: None)
        self.code.local_get(self.ctx.fuel_local)
        self.code.local_get(self.ctx.scratch_local)
        self.code.op(0x7D)  # i64.sub
        self.code.local_set(self.ctx.fuel_local)

    def _fuel(self) -> None:
        self._emit_fuel_cost(1)

    def _emit_block_nonterminators(
        self,
        block: AssemblyBlock,
        *,
        include_terminator_fuel: bool = True,
    ) -> None:
        """Emit all non-terminators of ``block`` using segment-batched fuel checks."""
        nonterms = block.instructions[:-1]
        self._cur_block_label = block.label
        start = 0
        n = len(nonterms)
        while start < n:
            end = start
            while end < n:
                ins = nonterms[end]
                if ins.opcode is Op.TCALL and ins.callee not in _BITWISE_INTRINSICS:
                    end += 1
                    break
                end += 1
            is_last_seg = end == n
            seg_weight = (end - start) + (1 if (is_last_seg and include_terminator_fuel) else 0)
            self._emit_fuel_cost(seg_weight)
            for idx in range(start, end):
                self._cur_insn_index = idx
                self._emit_nonterminator(nonterms[idx], charge_fuel=False)
            start = end
        if n == 0 and include_terminator_fuel:
            self._emit_fuel_cost(1)
        self._cur_insn_index = len(block.instructions) - 1

    def _store_address_taken_register(self, register: int) -> None:
        offset = self.ctx.reg_mem_offsets[register]
        reg_type = self.function.type_of(register)
        self._emit_frame_address(offset)
        self.code.local_get(self.ctx.registers[register])
        if reg_type is Ty.TRIT:
            self.code.op(0x3C)  # i64.store8
            self.code.u32(0)
        elif reg_type is Ty.TRYTE:
            self.code.op(0x3D)  # i64.store16
            self.code.u32(1)
        else:
            self.code.op(0x37)  # i64.store
            self.code.u32(3)
        self.code.u32(0)

    def _read_register(self, register: int) -> None:
        if (self._cur_block_label, self._cur_insn_index, register) not in self.ctx.safe_reg_reads:
            flag = self.ctx.register_flags.get(register)
            if flag is not None:
                self.code.local_get(flag)
                self.code.op(0x45)  # i32.eqz
                self.code.if_else(lambda: self.code.op(0x00), lambda: None)
        if register in self.ctx.reg_mem_offsets:
            offset = self.ctx.reg_mem_offsets[register]
            reg_type = self.function.type_of(register)
            self._emit_frame_address(offset)
            if reg_type is Ty.TRIT:
                self.code.op(0x30)  # i64.load8_s
                self.code.u32(0)
            elif reg_type is Ty.TRYTE:
                self.code.op(0x32)  # i64.load16_s
                self.code.u32(1)
            else:
                self.code.op(0x29)  # i64.load
                self.code.u32(3)
            self.code.u32(0)
            return
        self.code.local_get(self.ctx.registers[register])

    def _write_register(self, register: int, *, stack_value: bool = True) -> None:
        if stack_value:
            self.code.local_set(self.ctx.registers[register])
        self._validate_value(register, self.function.type_of(register))
        if register in self.ctx.reg_mem_offsets:
            self._store_address_taken_register(register)
        flag = self.ctx.register_flags.get(register)
        if flag is not None:
            self.code.op(0x41)
            self.code.i32(1)
            self.code.local_set(flag)

    def _validate_value(self, register: int, type_name: Ty | None) -> None:
        if type_name is None:
            raise WasmUnsupportedType(f"register r{register} has no declared type")
        limits = _type_limits(type_name)
        if limits is None:
            return
        lower, upper = limits
        local = self.ctx.registers[register]
        self.code.local_get(local)
        self.code.op(0x42)
        self.code.i64(lower)
        self.code.op(0x53)  # i64.lt_s
        self.code.if_else(lambda: self.code.op(0x00), lambda: None)
        self.code.local_get(local)
        self.code.op(0x42)
        self.code.i64(upper)
        self.code.op(0x55)  # i64.gt_s
        self.code.if_else(lambda: self.code.op(0x00), lambda: None)

    def _validate_slot(self, local: int, type_name: Ty) -> None:
        limits = _type_limits(type_name)
        if limits is None:
            return
        lower, upper = limits
        self.code.local_get(local)
        self.code.op(0x42)
        self.code.i64(lower)
        self.code.op(0x53)
        self.code.if_else(lambda: self.code.op(0x00), lambda: None)
        self.code.local_get(local)
        self.code.op(0x42)
        self.code.i64(upper)
        self.code.op(0x55)
        self.code.if_else(lambda: self.code.op(0x00), lambda: None)

    def _trap_if(self) -> None:
        """Consume an i32 condition and trap when it is non-zero (flushing fuel on cold path)."""

        self.code.if_else(lambda: (self._flush_fuel(), self.code.op(0x00)), lambda: None)

    def _validate_slice_parameter(self, reference: int, length: int) -> None:
        """Check one host slice against the heap window before any access."""

        pointer_local = self.ctx.registers[reference]
        length_local = self.ctx.registers[length]
        elem_bytes = _slice_element_bytes(self._slice_targets.get(reference))
        shift = elem_bytes.bit_length() - 1
        max_len = (1 << 32) // elem_bytes if elem_bytes < 8 else (1 << 29)
        self.code.local_get(length_local)
        self.code.op(0x42)
        self.code.i64(0)
        self.code.op(0x53)  # i64.lt_s
        self._trap_if()
        self.code.local_get(length_local)
        self.code.op(0x42)
        self.code.i64(max_len)
        self.code.op(0x55)  # i64.gt_s
        self._trap_if()
        # Element-aligned.
        if elem_bytes > 1:
            self.code.local_get(pointer_local)
            self.code.op(0x42)
            self.code.i64(elem_bytes - 1)
            self.code.op(0x83)  # i64.and
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x52)  # i64.ne
            self._trap_if()
        # Pointer fits in wasm32 linear memory (host boundary checks >= heap_base in export wrapper).
        self.code.local_get(pointer_local)
        self.code.op(0x42)
        self.code.i64(1 << 32)
        self.code.op(0x56)  # i64.gt_u
        self._trap_if()
        # The whole slice fits in the current linear memory.
        self.code.local_get(pointer_local)
        self.code.local_get(length_local)
        if shift > 0:
            self.code.op(0x42)
            self.code.i64(shift)
            self.code.op(0x86)  # i64.shl
        self.code.op(0x7C)  # i64.add
        self.code.op(0x3F)  # memory.size
        self.code.u32(0)
        self.code.op(0xAD)  # i64.extend_i32_u
        self.code.op(0x42)
        self.code.i64(16)
        self.code.op(0x86)  # i64.shl: pages -> bytes
        self.code.op(0x56)  # i64.gt_u
        self._trap_if()

    def _emit_slice_address(self, reference: int, length: int, index: int) -> Ty:
        """Push the i32 address of ``reference[index]`` using a single unsigned bounds check."""

        target = self._slice_targets.get(reference, Ty.I64)
        elem_bytes = _slice_element_bytes(target)
        shift = elem_bytes.bit_length() - 1
        self._read_register(index)
        self.code.local_set(self.ctx.scratch_local)
        self.code.local_get(self.ctx.scratch_local)
        self._read_register(length)
        # Since 0 <= length was validated at entry, index < 0 || index >= length <=> index >=_u length.
        self.code.op(0x5A)  # i64.ge_u
        self._trap_if()
        self._read_register(reference)
        self.code.local_get(self.ctx.scratch_local)
        if shift > 0:
            self.code.op(0x42)
            self.code.i64(shift)
            self.code.op(0x86)  # i64.shl
        self.code.op(0x7C)  # i64.add
        self.code.op(0xA7)  # i32.wrap_i64; validated against the heap window at entry
        return target

    def _read_f64(self, register: int) -> None:
        self._read_register(register)
        self.code.op(0xBF)  # f64.reinterpret_i64

    def _emit_f64_binary(self, destination: int, left: int, right: int, opcode: int) -> None:
        self._read_f64(left)
        self._read_f64(right)
        self.code.op(opcode)
        self.code.op(0xBD)  # i64.reinterpret_f64
        self._write_register(destination)

    def _emit_conversion(self, destination: int, source: int) -> None:
        target = self.function.type_of(destination)
        origin = self.function.type_of(source)
        integral = {Ty.TRIT, Ty.TRYTE, Ty.I64}
        if target is Ty.F64 and origin is Ty.F64:
            self._read_register(source)
        elif target is Ty.F64 and origin in integral:
            self._read_register(source)
            self.code.op(0xB9)  # f64.convert_i64_s (round to nearest, like float(int))
            self.code.op(0xBD)
        elif target is Ty.I64 and origin is Ty.F64:
            # Traps on NaN, infinities and values outside i64, where the
            # reference emulator raises; otherwise truncates toward zero.
            self._read_f64(source)
            self.code.op(0xB0)  # i64.trunc_f64_s
        elif target is Ty.I64 and origin in integral:
            self._read_register(source)
        elif target is Ty.TRYTE and origin is Ty.I64:
            self._read_register(source)  # range is enforced by the write below
        else:
            raise WasmUnsupportedOpcode(
                f"unsupported conversion {origin.value if origin else '?'} -> {target.value if target else '?'}"
            )
        self._write_register(destination)

    def _emit_nonterminator(
        self,
        instruction: AssemblyInstruction,
        *,
        charge_fuel: bool = True,
    ) -> None:
        if charge_fuel:
            self._fuel()
        op = instruction.opcode
        if op is Op.TCONST:
            destination = instruction.registers[0]
            immediate = instruction.immediate
            if self.function.type_of(destination) is Ty.F64:
                if isinstance(immediate, bool) or not isinstance(immediate, (int, float)):
                    raise WasmUnsupportedType("f64 TCONST requires a numeric immediate")
                self.code.op(0x42)
                self.code.i64(_f64_bits(immediate))
                self._write_register(destination)
                return
            if isinstance(immediate, bool) or not isinstance(immediate, int):
                raise WasmUnsupportedType("TCONST requires an integer immediate")
            self.code.op(0x42)
            self.code.i64(immediate)
            self._write_register(destination)
        elif op is Op.TINV and self.function.type_of(instruction.registers[1]) is Ty.F64:
            destination, source = instruction.registers
            self._read_f64(source)
            self.code.op(0x9A)  # f64.neg
            self.code.op(0xBD)
            self._write_register(destination)
        elif (
            op in {Op.TADD, Op.TNDIFF, Op.TMUL, Op.TDIV}
            and self.function.type_of(instruction.registers[0]) is Ty.F64
        ):
            destination, left, right = instruction.registers
            opcode = {Op.TADD: 0xA0, Op.TNDIFF: 0xA1, Op.TMUL: 0xA2, Op.TDIV: 0xA3}[op]
            self._emit_f64_binary(destination, left, right, opcode)
        elif op is Op.TCMP and self.function.type_of(instruction.registers[1]) is Ty.F64:
            destination, left, right = instruction.registers

            def not_less() -> None:
                self._read_f64(left)
                self._read_f64(right)
                self.code.op(0x64)  # f64.gt
                self.code.if_else(
                    lambda: (self.code.op(0x42), self.code.i64(1)),
                    lambda: (self.code.op(0x42), self.code.i64(0)),
                    result_type=_VAL_I64,
                )

            # NaN is neither less nor greater, so it compares as 0 like the emulator.
            self._read_f64(left)
            self._read_f64(right)
            self.code.op(0x63)  # f64.lt
            self.code.if_else(
                lambda: (self.code.op(0x42), self.code.i64(-1)),
                not_less,
                result_type=_VAL_I64,
            )
            self._write_register(destination)
        elif op is Op.TREL and self.function.type_of(instruction.registers[1]) is Ty.F64:
            destination, left, right = instruction.registers
            compare_opcode = {0: 0x61, 1: 0x62, 2: 0x63, 3: 0x65, 4: 0x64, 5: 0x66}.get(
                instruction.immediate
            )
            if compare_opcode is None:
                raise WasmUnsupportedOpcode(f"invalid TREL predicate {instruction.immediate!r}")
            self._read_f64(left)
            self._read_f64(right)
            self.code.op(compare_opcode)
            self.code.if_else(
                lambda: (self.code.op(0x42), self.code.i64(-1)),
                lambda: (self.code.op(0x42), self.code.i64(0)),
                result_type=_VAL_I64,
            )
            self._write_register(destination)
        elif op is Op.TCVT:
            destination, source = instruction.registers
            self._emit_conversion(destination, source)
        elif op is Op.TSLEN:
            destination, _reference, length = instruction.registers
            self._read_register(length)
            self._write_register(destination)
        elif op is Op.TSLOAD:
            destination, reference, length, index = instruction.registers
            target = self._emit_slice_address(reference, length, index)
            if target is Ty.TRIT:
                self.code.op(0x30)  # i64.load8_s
                self.code.u32(0)
            elif target is Ty.TRYTE:
                self.code.op(0x32)  # i64.load16_s
                self.code.u32(1)
            else:
                self.code.op(0x29)  # i64.load: raw bits for i64 and f64 alike
                self.code.u32(3)
            self.code.u32(0)
            self._write_register(destination)
        elif op is Op.TSSTORE:
            reference, length, index, source = instruction.registers
            target = self._emit_slice_address(reference, length, index)
            self._read_register(source)
            if target is Ty.TRIT:
                self._validate_slot(self.ctx.registers[source], Ty.TRIT)
                self.code.op(0x3C)  # i64.store8
                self.code.u32(0)
            elif target is Ty.TRYTE:
                self._validate_slot(self.ctx.registers[source], Ty.TRYTE)
                self.code.op(0x3D)  # i64.store16
                self.code.u32(1)
            else:
                self.code.op(0x37)  # i64.store
                self.code.u32(3)
            self.code.u32(0)
        elif op is Op.TMOV:
            source, destination = instruction.registers[1], instruction.registers[0]
            self._read_register(source)
            self._write_register(destination)
        elif op is Op.TINV:
            destination, source = instruction.registers
            self._read_register(source)
            self.code.local_set(self.ctx.scratch_local)
            self.code.local_get(self.ctx.scratch_local)
            self.code.op(0x42)
            self.code.i64(-(1 << 63))
            self.code.op(0x51)  # i64.eq
            self.code.if_else(lambda: self.code.op(0x00), lambda: None)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.local_get(self.ctx.scratch_local)
            self.code.op(0x7D)
            self._write_register(destination)
        elif op in {Op.TADD, Op.TNDIFF}:
            destination, left, right = instruction.registers
            self._emit_checked_binary(destination, left, right, subtract=op is Op.TNDIFF)
        elif op is Op.TMUL:
            destination, left, right = instruction.registers
            self._emit_checked_mul(destination, left, right)
        elif op is Op.TDIV:
            destination, left, right = instruction.registers
            self._emit_checked_div(destination, left, right)
        elif op is Op.TCMP:
            destination, left, right = instruction.registers
            # Branchless select(-1, select(1, 0, left > right), left < right)
            self.code.op(0x42)
            self.code.i64(-1)
            self.code.op(0x42)
            self.code.i64(1)
            self.code.op(0x42)
            self.code.i64(0)
            self._read_register(left)
            self._read_register(right)
            self.code.op(0x55)  # i64.gt_s
            self.code.op(0x1B)  # select
            self._read_register(left)
            self._read_register(right)
            self.code.op(0x53)  # i64.lt_s
            self.code.op(0x1B)  # select
            self._write_register(destination)
        elif op is Op.TREL:
            destination, left, right = instruction.registers
            compare_opcode = {0: 0x51, 1: 0x52, 2: 0x53, 3: 0x57, 4: 0x55, 5: 0x59}.get(instruction.immediate)
            if compare_opcode is None:
                raise WasmUnsupportedOpcode(f"invalid TREL predicate {instruction.immediate!r}")
            # Branchless select(-1, 0, cmp)
            self.code.op(0x42)
            self.code.i64(-1)
            self.code.op(0x42)
            self.code.i64(0)
            self._read_register(left)
            self._read_register(right)
            self.code.op(compare_opcode)
            self.code.op(0x1B)  # select
            self._write_register(destination)
        elif op is Op.TCONST_STR:
            destination = instruction.registers[0]
            sid = instruction.static_string
            if sid is None or not sid.startswith("s") or not sid[1:].isdigit():
                raise WasmUnsupportedType(f"invalid static string id {sid!r}")
            self.code.op(0x42)
            self.code.i64(int(sid[1:]))
            self._write_register(destination)
        elif op in {Op.TMIN, Op.TMAX}:
            destination, left, right = instruction.registers
            target_type = self.function.type_of(destination)
            if target_type is Ty.TRIT:
                self._read_register(left)
                self._read_register(right)
                self._read_register(left)
                self._read_register(right)
                self.code.op(0x55 if op is Op.TMAX else 0x53)  # i64.gt_s / i64.lt_s
                self.code.op(0x1B)  # select
                self._write_register(destination)
            elif target_type is Ty.TRYTE:
                assert self.tryte_minmax_fn_index is not None
                self._read_register(left)
                self._read_register(right)
                self.code.op(0x41)
                self.code.i32(1 if op is Op.TMAX else 0)
                self.code.op(0x10)  # call __s3_tryte_minmax
                self.code.u32(self.tryte_minmax_fn_index)
                self._write_register(destination)
            else:
                raise WasmUnsupportedType(f"{op.value} requires trit or tryte")
        elif op is Op.TADDR:
            destination = instruction.registers[0]
            if instruction.memory is not None:
                storage = self.ctx.memory_storage[instruction.memory]
                assert storage.data_offset is not None
                if len(instruction.registers) > 1:
                    self._read_register(instruction.registers[1])
                    self.code.local_set(self.ctx.scratch_local)
                    self._check_memory_index(storage)
                    self._emit_memory_address(storage)
                else:
                    self._emit_frame_address(storage.data_offset)
                self.code.op(0xAD)  # i64.extend_i32_u
            else:
                source = instruction.registers[1]
                if source in self.ctx.register_flags:
                    self.code.local_get(self.ctx.register_flags[source])
                    self.code.op(0x45)
                    self.code.if_else(lambda: self.code.op(0x00), lambda: None)
                self._emit_frame_address(self.ctx.reg_mem_offsets[source])
                self.code.op(0xAD)  # i64.extend_i32_u
            self._write_register(destination)
        elif op is Op.TREFLOAD:
            destination, reference = instruction.registers
            target = instruction.reference_target
            self._read_register(reference)
            self.code.op(0xA7)  # i32.wrap_i64
            if target is Ty.TRIT:
                self.code.op(0x30)  # i64.load8_s
                self.code.u32(0)
            elif target is Ty.TRYTE:
                self.code.op(0x32)  # i64.load16_s
                self.code.u32(1)
            else:
                self.code.op(0x29)  # i64.load
                self.code.u32(3)
            self.code.u32(0)
            self._write_register(destination)
        elif op is Op.TREFSTORE:
            reference, source = instruction.registers
            target = instruction.reference_target
            self._read_register(reference)
            self.code.op(0xA7)  # i32.wrap_i64
            self._read_register(source)
            self.code.local_set(self.ctx.memory_value_local)
            if target is not None:
                self._validate_slot(self.ctx.memory_value_local, target)
            self.code.local_get(self.ctx.memory_value_local)
            if target is Ty.TRIT:
                self.code.op(0x3C)  # i64.store8
                self.code.u32(0)
            elif target is Ty.TRYTE:
                self.code.op(0x3D)  # i64.store16
                self.code.u32(1)
            else:
                self.code.op(0x37)  # i64.store
                self.code.u32(3)
            self.code.u32(0)
        elif op is Op.TAGGADDR:
            destination = instruction.registers[0]
            table_off = self.ctx.agg_table_offsets[(self._cur_block_label, self._cur_insn_index)]
            for field_idx, field_reg in enumerate(instruction.registers[1:]):
                if field_reg in self.ctx.register_flags:
                    self.code.local_get(self.ctx.register_flags[field_reg])
                    self.code.op(0x45)
                    self.code.if_else(lambda: self.code.op(0x00), lambda: None)
                self._emit_frame_address(table_off + field_idx * 8)
                self._emit_frame_address(self.ctx.reg_mem_offsets[field_reg])
                self.code.op(0xAD)  # i64.extend_i32_u
                self.code.op(0x37)  # i64.store
                self.code.u32(3)
                self.code.u32(0)
            self._emit_frame_address(table_off)
            self.code.op(0xAD)  # i64.extend_i32_u
            self._write_register(destination)
        elif op is Op.TAGGLOAD:
            destination, reference = instruction.registers
            field_idx = self.ctx.aggregate_field_indices.get(
                (instruction.reference_aggregate or "", instruction.aggregate_field_path)
            )
            if field_idx is None:
                raise WasmUnsupportedType(
                    f"TAGGLOAD could not resolve field '{'.'.join(instruction.aggregate_field_path)}' of '{instruction.reference_aggregate}'"
                )
            self._read_register(reference)
            self.code.op(0xA7)  # i32.wrap_i64
            self.code.op(0x29)  # i64.load field pointer
            self.code.u32(3)
            self.code.u32(field_idx * 8)
            self.code.op(0xA7)  # i32.wrap_i64
            dst_type = self.function.type_of(destination)
            if dst_type is Ty.TRIT:
                self.code.op(0x30)
                self.code.u32(0)
            elif dst_type is Ty.TRYTE:
                self.code.op(0x32)
                self.code.u32(1)
            else:
                self.code.op(0x29)
                self.code.u32(3)
            self.code.u32(0)
            self._write_register(destination)
        elif op is Op.TAGGFIELDADDR:
            destination, reference = instruction.registers
            field_idx = self.ctx.aggregate_field_indices.get(
                (instruction.reference_aggregate or "", instruction.aggregate_field_path)
            )
            if field_idx is None:
                raise WasmUnsupportedType(
                    f"TAGGFIELDADDR could not resolve field '{'.'.join(instruction.aggregate_field_path)}' of '{instruction.reference_aggregate}'"
                )
            self._read_register(reference)
            self.code.op(0xA7)  # i32.wrap_i64
            self.code.op(0x29)  # i64.load field pointer
            self.code.u32(3)
            self.code.u32(field_idx * 8)
            self._write_register(destination)
        elif op is Op.TSLICE_NO_ALIAS:
            destination, ref_a, len_a, ref_b, len_b = instruction.registers
            shift_a = _slice_element_bytes(self._slice_targets.get(ref_a, Ty.I64)).bit_length() - 1
            shift_b = _slice_element_bytes(self._slice_targets.get(ref_b, Ty.I64)).bit_length() - 1
            self.code.op(0x42)
            self.code.i64(-1)
            self.code.op(0x42)
            self.code.i64(0)
            self._read_register(len_a)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x57)  # i64.le_s
            self._read_register(len_b)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x57)  # i64.le_s
            self.code.op(0x72)  # i32.or
            self._read_register(ref_a)
            self._read_register(len_a)
            if shift_a:
                self.code.op(0x42)
                self.code.i64(shift_a)
                self.code.op(0x86)  # i64.shl
            self.code.op(0x7C)  # i64.add
            self._read_register(ref_b)
            self.code.op(0x58)  # i64.le_u
            self.code.op(0x72)  # i32.or
            self._read_register(ref_b)
            self._read_register(len_b)
            if shift_b:
                self.code.op(0x42)
                self.code.i64(shift_b)
                self.code.op(0x86)  # i64.shl
            self.code.op(0x7C)  # i64.add
            self._read_register(ref_a)
            self.code.op(0x58)  # i64.le_u
            self.code.op(0x72)  # i32.or
            self.code.op(0x1B)  # select(-1, 0, disjoint)
            self._write_register(destination)
        elif op is Op.TCALL:
            self._emit_call(instruction)
        elif op in {Op.TLOAD, Op.TSTORE}:
            self._emit_memory(instruction)
        else:
            raise WasmUnsupportedOpcode(f"unsupported non-terminating opcode {op.value}")

    def _emit_compare_positive(self, left: int, right: int) -> None:
        self._read_register(left)
        self._read_register(right)
        self.code.op(0x55)  # i64.gt_s
        self.code.if_else(
            lambda: (self.code.op(0x42), self.code.i64(1)),
            lambda: (self.code.op(0x42), self.code.i64(0)),
            result_type=_VAL_I64,
        )

    def _emit_checked_binary(
        self,
        destination: int,
        left: int,
        right: int,
        *,
        subtract: bool,
    ) -> None:
        self._read_register(left)
        self._read_register(right)
        self.code.op(0x7D if subtract else 0x7C)  # i64.sub/add
        self.code.local_set(self.ctx.scratch_local)
        type_name = self.function.type_of(destination)
        if type_name is Ty.I64:
            # Signed overflow: ((a ^ result) & (b ^ result)) has sign bit set
            # for addition.  Subtraction uses ((a ^ b) & (a ^ result)).
            if subtract:
                self._read_register(left)
                self._read_register(right)
                self.code.op(0x85)  # i64.xor
                self._read_register(left)
                self.code.local_get(self.ctx.scratch_local)
                self.code.op(0x85)
            else:
                self._read_register(left)
                self.code.local_get(self.ctx.scratch_local)
                self.code.op(0x85)
                self._read_register(right)
                self.code.local_get(self.ctx.scratch_local)
                self.code.op(0x85)
            self.code.op(0x83)  # i64.and
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)  # i64.lt_s
            self.code.if_else(lambda: self.code.op(0x00), lambda: None)
        self.code.local_get(self.ctx.scratch_local)
        self._write_register(destination)

    def _emit_checked_mul(self, destination: int, left: int, right: int) -> None:
        for reg in (destination, left, right):
            if self.function.type_of(reg) is not Ty.I64:
                raise WasmUnsupportedType(
                    f"TMUL requires i64 operands and destination, got {self.function.type_of(reg).value}"
                )
        self._read_register(left)
        self._read_register(right)
        self.code.op(0x7E)  # i64.mul
        self.code.local_set(self.ctx.scratch_local)
        # Exact 32-bit signed-range fast path: if -2^31 <= left, right <= 2^31 - 1,
        # |left * right| <= 2^62 < 2^63 - 1, so overflow is impossible without i64.div_s.
        self._read_register(left)
        self.code.op(0x42)
        self.code.i64(0x80000000)
        self.code.op(0x7C)  # i64.add
        self._read_register(right)
        self.code.op(0x42)
        self.code.i64(0x80000000)
        self.code.op(0x7C)  # i64.add
        self.code.op(0x84)  # i64.or
        self.code.op(0x42)
        self.code.i64(32)
        self.code.op(0x88)  # i64.shr_u
        self.code.op(0x42)
        self.code.i64(0)
        self.code.op(0x52)  # i64.ne (slow path only when outside 32-bit signed range)

        def slow_check() -> None:
            self._read_register(right)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x52)  # i64.ne
            self.code.if_else(
                lambda: self._emit_mul_overflow_check(left, right),
                lambda: None,
            )

        self.code.if_else(slow_check, lambda: None)
        self.code.local_get(self.ctx.scratch_local)
        self._write_register(destination)

    def _emit_mul_overflow_check(self, left: int, right: int) -> None:
        self.code.local_get(self.ctx.scratch_local)
        self._read_register(right)
        self.code.op(0x7F)  # i64.div_s (also traps on INT64_MIN / -1)
        self._read_register(left)
        self.code.op(0x52)  # i64.ne
        self.code.if_else(lambda: self.code.op(0x00), lambda: None)

    def _emit_checked_div(self, destination: int, left: int, right: int) -> None:
        for reg in (destination, left, right):
            if self.function.type_of(reg) is not Ty.I64:
                raise WasmUnsupportedType(
                    f"TDIV requires i64 operands and destination, got {self.function.type_of(reg).value}"
                )
        self._read_register(left)
        self._read_register(right)
        self.code.op(0x7F)  # i64.div_s (traps on / 0 and INT64_MIN / -1)
        self._write_register(destination)

    def _emit_call(self, instruction: AssemblyInstruction) -> None:
        callee = instruction.callee
        if callee in _BITWISE_INTRINSICS:
            dests = instruction.result_registers
            args = instruction.argument_registers
            if callee == "i64_and":
                self._read_register(args[0])
                self._read_register(args[1])
                self.code.op(0x83)  # i64.and
            elif callee == "i64_or":
                self._read_register(args[0])
                self._read_register(args[1])
                self.code.op(0x84)  # i64.or
            elif callee == "i64_xor":
                self._read_register(args[0])
                self._read_register(args[1])
                self.code.op(0x85)  # i64.xor
            elif callee == "i64_not":
                self._read_register(args[0])
                self.code.op(0x42)
                self.code.i64(-1)
                self.code.op(0x85)  # i64.xor
            elif callee == "i64_ctz":
                self._read_register(args[0])
                self.code.op(0x7A)  # i64.ctz
            elif callee == "sqrt":
                self._read_f64(args[0])
                self.code.op(0x9F)  # f64.sqrt (IEEE-754)
                self.code.op(0xBD)  # i64.reinterpret_f64
            elif callee == "f64_trunc_i64":
                self._read_f64(args[0])
                self.code.op(0xB0)  # i64.trunc_f64_s (checked; traps on NaN/Inf/overflow)
            elif callee == "f64_abs":
                self._read_f64(args[0])
                self.code.op(0x99)  # f64.abs
                self.code.op(0xBD)  # i64.reinterpret_f64
            elif callee == "f64_min":
                self._read_f64(args[0])
                self._read_f64(args[1])
                self.code.op(0xA4)  # f64.min
                self.code.op(0xBD)  # i64.reinterpret_f64
            elif callee == "f64_max":
                self._read_f64(args[0])
                self._read_f64(args[1])
                self.code.op(0xA5)  # f64.max
                self.code.op(0xBD)  # i64.reinterpret_f64
            elif callee == "f64_copysign":
                self._read_f64(args[0])
                self._read_f64(args[1])
                self.code.op(0xA6)  # f64.copysign
                self.code.op(0xBD)  # i64.reinterpret_f64
            elif callee in {"i64_shl", "i64_shr"}:
                # S3 defines shift < 0 or shift >= 64 -> 0; select(0, val <<|>> shift, shift >=_u 64).
                self.code.op(0x42)
                self.code.i64(0)
                self._read_register(args[0])
                self._read_register(args[1])
                self.code.op(0x86 if callee == "i64_shl" else 0x88)  # i64.shl / i64.shr_u
                self._read_register(args[1])
                self.code.op(0x42)
                self.code.i64(64)
                self.code.op(0x5A)  # i64.ge_u
                self.code.op(0x1B)  # select
            if dests:
                self._write_register(dests[0])
            else:
                self.code.op(0x1A)
            return
        if callee is None or callee not in self.function_indices:
            raise WasmUnsupportedOpcode(f"unsupported call target {callee!r}")
        callee_function = self.functions[callee]
        destinations = instruction.result_registers
        arguments = instruction.argument_registers
        if instruction.result_width not in {0, callee_function.result_width}:
            raise WasmUnsupportedType(
                f"TCALL to '{callee}' must capture the complete result group or discard it"
            )
        if len(destinations) != instruction.result_width:
            raise WasmUnsupportedType(
                f"TCALL to '{callee}' has an incomplete result destination group"
            )
        if len(arguments) != len(callee_function.parameters):
            raise WasmUnsupportedType(
                f"TCALL to '{callee}' has an incomplete argument group"
            )
        for register, parameter in zip(arguments, callee_function.parameters, strict=True):
            if self.function.type_of(register) is not parameter.type:
                raise WasmUnsupportedType(
                    f"TCALL argument r{register} does not match '{callee}' parameter type"
                )
        callee_pairs = _slice_pairs(
            callee_function, allow_packed_slices=self.ctx.allow_packed_slices
        )
        caller_pairs = _slice_pairs(
            self.function, allow_packed_slices=self.ctx.allow_packed_slices
        )
        caller_parameters = {item.register: item for item in self.function.parameters}
        for position, parameter in enumerate(callee_function.parameters):
            if parameter.register not in callee_pairs:
                continue
            register = arguments[position]
            if register in caller_pairs:
                if caller_pairs.get(register) != arguments[position + 1]:
                    raise WasmUnsupportedType(
                        f"TCALL to '{callee}' must pass a slice parameter together with its own length"
                    )
                origin = caller_parameters[register]
                origin_target = origin.reference_target
                origin_mutable = origin.reference_mutable
            elif register in self.ctx.local_slices:
                origin_target, origin_mutable = self.ctx.local_slices[register]
            else:
                raise WasmUnsupportedType(
                    f"TCALL to '{callee}' must pass a slice parameter together with its own length"
                )
            if origin_target is not parameter.reference_target or (
                parameter.reference_mutable and not origin_mutable
            ):
                raise WasmUnsupportedType(
                    f"TCALL to '{callee}' passes slice r{register} with an incompatible element type or mutability"
                )
        if destinations:
            for register, result_type in zip(
                destinations, callee_function.result_types, strict=True
            ):
                if self.function.type_of(register) is not result_type:
                    raise WasmUnsupportedType(
                        f"TCALL destination r{register} does not match '{callee}' result type"
                    )
        for argument in instruction.argument_registers:
            self._read_register(argument)
        self._flush_fuel()
        self.code.op(0x10)
        self.code.u32(self.function_indices[callee])
        self.code.global_get(0)
        self.code.local_set(self.ctx.fuel_local)
        if not destinations:
            for _ in callee_function.result_types:
                self.code.op(0x1A)  # drop each value in the discarded result group
            return
        # Multi-value call results are placed on the Wasm stack in signature
        # order, with the final result on top. Pop them into their matching S3
        # destination registers in reverse order.
        for register in reversed(destinations):
            self._write_register(register)

    def _emit_memory(self, instruction: AssemblyInstruction) -> None:
        assert instruction.memory is not None
        storage = self.ctx.memory_storage[instruction.memory]
        if instruction.opcode is Op.TLOAD:
            destination, index_register = instruction.registers
            if storage.promoted:
                self._read_register(index_register)
                self.code.op(0x1A)  # the validated static index is zero
                if (self._cur_block_label, self._cur_insn_index, instruction.memory) not in self.ctx.safe_mem_reads:
                    flag = self.ctx.memory_flags.get(instruction.memory)
                    if flag is not None:
                        self.code.local_get(flag)
                        self.code.op(0x45)
                        self.code.if_else(lambda: self.code.op(0x00), lambda: None)
                self.code.local_get(self.ctx.memory_values[instruction.memory])
                self._write_register(destination)
                return

            self._read_register(index_register)
            self.code.local_set(self.ctx.scratch_local)
            self._check_memory_index(storage)
            self._emit_memory_address(storage, initialization=True)
            self.code.op(0x2D)  # i32.load8_u
            self.code.u32(0)
            self.code.u32(0)
            self.code.op(0x45)  # i32.eqz
            self.code.if_else(lambda: self.code.op(0x00), lambda: None)
            self._emit_memory_address(storage)
            if storage.memory.element_type in _EIGHT_BYTE_TYPES:
                self.code.op(0x29)  # i64.load
                self.code.u32(3)
            else:
                self.code.op(0x2C if storage.element_bytes == 1 else 0x2E)
                self.code.u32(0 if storage.element_bytes == 1 else 1)
            self.code.u32(0)
            if storage.memory.element_type not in _EIGHT_BYTE_TYPES:
                self.code.op(0xAC)  # i64.extend_i32_s
            self._write_register(destination)
            return

        index_register, source_register = instruction.registers
        self._read_register(index_register)
        memory = next(item for item in self.function.memory_objects if item.index == instruction.memory)
        if storage.promoted:
            self._read_register(source_register)
            self.code.op(0x1A)  # the validated static index is zero
            self.code.op(0x1A)  # source value was read and validated already
            self._validate_slot(self.ctx.registers[source_register], memory.element_type)
            if not memory.mutable:
                self.code.local_get(self.ctx.memory_flags[instruction.memory])
                self.code.if_else(lambda: self.code.op(0x00), lambda: None)
            self.code.local_get(self.ctx.registers[source_register])
            self.code.local_set(self.ctx.memory_values[instruction.memory])
            mflag = self.ctx.memory_flags.get(instruction.memory)
            if mflag is not None:
                self.code.op(0x41)
                self.code.i32(1)
                self.code.local_set(mflag)
            return

        self.code.local_set(self.ctx.scratch_local)
        self._read_register(source_register)
        self.code.local_set(self.ctx.memory_value_local)
        self._check_memory_index(storage)
        self._validate_slot(self.ctx.memory_value_local, memory.element_type)
        if not memory.mutable:
            self._emit_memory_address(storage, initialization=True)
            self.code.op(0x2D)  # i32.load8_u
            self.code.u32(0)
            self.code.u32(0)
            self.code.if_else(lambda: self.code.op(0x00), lambda: None)
        self._emit_memory_address(storage)
        self.code.local_get(self.ctx.memory_value_local)
        if memory.element_type in _EIGHT_BYTE_TYPES:
            self.code.op(0x37)  # i64.store
            self.code.u32(3)
        else:
            self.code.op(0xA7)  # i32.wrap_i64
            self.code.op(0x3A if storage.element_bytes == 1 else 0x3B)
            self.code.u32(0 if storage.element_bytes == 1 else 1)
        self.code.u32(0)
        self._emit_memory_address(storage, initialization=True)
        self.code.op(0x41)
        self.code.i32(1)
        self.code.op(0x3A)  # i32.store8
        self.code.u32(0)
        self.code.u32(0)

    def _check_memory_index(self, storage: _MemoryStorage) -> None:
        index = self.ctx.scratch_local
        self.code.local_get(index)
        self.code.op(0x42)
        self.code.i64(0)
        self.code.op(0x53)  # i64.lt_s
        self.code.if_else(lambda: self.code.op(0x00), lambda: None)
        self.code.local_get(index)
        self.code.op(0x42)
        self.code.i64(storage.memory.length)
        self.code.op(0x5A)  # i64.ge_s
        self.code.if_else(lambda: self.code.op(0x00), lambda: None)
        self.code.local_get(index)
        self.code.op(0xA7)  # i32.wrap_i64, safe after bounds validation
        self.code.local_set(self.ctx.memory_index_i32_local)

    def _emit_memory_address(
        self,
        storage: _MemoryStorage,
        *,
        initialization: bool = False,
    ) -> None:
        offset = (
            storage.initialization_offset if initialization else storage.data_offset
        )
        assert offset is not None
        self._emit_frame_address(offset)
        if not initialization:
            self.code.local_get(self.ctx.memory_index_i32_local)
            shift = storage.element_bytes.bit_length() - 1
            if shift:
                self.code.op(0x41)
                self.code.i32(shift)
                self.code.op(0x74)  # i32.shl
            self.code.op(0x6A)  # i32.add
        else:
            self.code.local_get(self.ctx.memory_index_i32_local)
            self.code.op(0x6A)  # i32.add

    def _emit_frame_address(self, offset: int) -> None:
        self.code.local_get(self.ctx.frame_base_local)
        self.code.op(0x41)
        self.code.i32(offset)
        self.code.op(0x6A)  # i32.add

    def _emit_terminator(self, block: AssemblyBlock, *, charge_fuel: bool = True) -> None:
        self._cur_block_label = block.label
        self._cur_insn_index = len(block.instructions) - 1
        instruction = block.instructions[-1]
        if charge_fuel:
            self._fuel()
        if instruction.opcode is Op.TRET:
            self._emit_return_group(instruction)
        elif instruction.opcode is Op.TJMP:
            raise WasmUnsupportedControlFlow(
                "a TJMP requires a structured region or dispatcher plan"
            )
        elif instruction.opcode is Op.TBR3:
            raise WasmUnsupportedControlFlow(
                "a TBR3 requires a structured region or dispatcher plan"
            )
        else:
            raise WasmUnsupportedOpcode(f"unsupported terminator {instruction.opcode.value}")

    def _emit_return_group(self, instruction: AssemblyInstruction) -> None:
        if len(instruction.registers) != self.function.result_width:
            raise WasmUnsupportedType(
                f"TRET in '{self.function.name}' must return all "
                f"{self.function.result_width} result cells"
            )
        for register, result_type in zip(
            instruction.registers, self.function.result_types, strict=True
        ):
            if self.function.type_of(register) is not result_type:
                raise WasmUnsupportedType(
                    f"TRET register r{register} has an incompatible result type"
                )
            self._read_register(register)
        self._flush_fuel()
        self._leave_activation()
        self.code.op(0x0F)

    def _emit_if3(
        self,
        register: int,
        negative: Callable[[], None],
        neutral: Callable[[], None],
        positive: Callable[[], None],
    ) -> None:
        self._read_register(register)
        self.code.op(0x42)
        self.code.i64(0)
        self.code.op(0x53)
        self.code.if_else(
            negative,
            lambda: self._emit_if_zero(register, neutral, positive),
        )

    def _emit_if_zero(
        self,
        register: int,
        neutral: Callable[[], None],
        positive: Callable[[], None],
    ) -> None:
        self._read_register(register)
        self.code.op(0x42)
        self.code.i64(0)
        self.code.op(0x51)
        self.code.if_else(neutral, positive)

    def _emit_linear(self, start: str, visited: set[str]) -> None:
        current = start
        while True:
            if current in visited:
                raise WasmUnsupportedControlFlow("linear lowering encountered a cycle")
            visited.add(current)
            block = self.blocks[current]
            self._emit_block_nonterminators(block, include_terminator_fuel=True)
            term = block.instructions[-1]
            if term.opcode is Op.TRET:
                self._emit_terminator(block, charge_fuel=False)
                return
            current = term.labels[0]

    def _emit_return_tree(self, label: str, visited: set[str]) -> None:
        if label in visited:
            raise WasmUnsupportedControlFlow("structured branch tree contains a shared block")
        visited.add(label)
        block = self.blocks[label]
        self._emit_block_nonterminators(block, include_terminator_fuel=True)
        term = block.instructions[-1]
        if term.opcode is Op.TRET:
            self._emit_terminator(block, charge_fuel=False)
        elif term.opcode is Op.TJMP:
            self._emit_return_tree(term.labels[0], visited)
        elif term.opcode is Op.TBR3:
            neg, zero, pos = term.labels
            self._emit_if3(
                term.registers[0],
                lambda: self._emit_return_tree(neg, visited),
                lambda: self._emit_return_tree(zero, visited),
                lambda: self._emit_return_tree(pos, visited),
            )
        else:
            raise WasmUnsupportedControlFlow("structured branch has no terminating return")

    def _emit_native_loop(self, plan: _LoopPlan) -> None:
        # Emit the unique preheader chain and count each Assembly jump even
        # though its target becomes the following Wasm structured region.
        prefix_seen: set[str] = set()
        current = self.ctx.cfg.entry_name
        while current != plan.header:
            if current in prefix_seen or current in plan.condition_blocks or current in plan.body_blocks:
                raise WasmUnsupportedControlFlow("native loop has no unique linear preheader")
            prefix_seen.add(current)
            block = self.blocks[current]
            self._emit_block_nonterminators(block, include_terminator_fuel=True)
            terminator = block.instructions[-1]
            if terminator.opcode is not Op.TJMP or len(terminator.labels) != 1:
                raise WasmUnsupportedControlFlow("native loop preheader is not linear")
            current = terminator.labels[0]

        def emit_loop_contents() -> None:
            def emit_body() -> None:
                self._emit_condition_path(plan.header, plan.test_block, plan, set())
                test_block = self.blocks[plan.test_block]
                self._emit_block_nonterminators(test_block, include_terminator_fuel=True)
                test_term = test_block.instructions[-1]
                if test_term.opcode is not Op.TBR3:
                    raise WasmUnsupportedControlFlow("native loop test does not end in TBR3")
                routes = {target: (join, cost) for target, join, cost in plan.exit_routes}
                labels = test_term.labels

                def route_target(target: str) -> Callable[[], None]:
                    def route() -> None:
                        if target == plan.body_entry:
                            self.code.branch("$loop_body")
                            return
                        route_info = routes.get(target)
                        if route_info is None:
                            raise WasmUnsupportedControlFlow(
                                f"native loop branch target '{target}' has no verified route"
                            )
                        route_block, _ = route_info
                        if route_block != target:
                            # The skipped exit trampoline contains exactly one
                            # source TJMP, so account for it before leaving.
                            self._fuel()
                        self.code.branch("$loop_exit")
                    return route

                # Collapse identical zero/positive exit routes into a single branch.
                r1 = routes.get(labels[1])
                r2 = routes.get(labels[2])
                if (
                    labels[0] == plan.body_entry
                    and r1 is not None
                    and r2 is not None
                    and (r1[0] != labels[1]) == (r2[0] != labels[2])
                ):
                    self._read_register(test_term.registers[0])
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.op(0x53)  # i64.lt_s
                    self.code.if_else(route_target(labels[0]), route_target(labels[1]))
                else:
                    self._emit_if3(
                        test_term.registers[0],
                        route_target(labels[0]),
                        route_target(labels[1]),
                        route_target(labels[2]),
                    )

            def emit_body_after_test() -> None:
                self.code.block("block", "$loop_body", emit_body)
                for name in plan.body_blocks:
                    block = self.blocks[name]
                    self._emit_block_nonterminators(block, include_terminator_fuel=True)
                self.code.branch("$loop_header")

            self.code.block("block", "$loop_exit", lambda: self.code.block("loop", "$loop_header", emit_body_after_test))

        emit_loop_contents()
        suffix_reachable = self._reachable_from(plan.exit_join) - set(plan.condition_blocks) - set(plan.body_blocks)
        exit_wrappers = {target for target, join, _ in plan.exit_routes if target != join}
        suffix_reachable.difference_update(exit_wrappers)
        if plan.exit_join not in suffix_reachable:
            raise WasmUnsupportedControlFlow("native loop continuation is unreachable")
        self._emit_dispatcher(suffix_reachable, plan.exit_join)

    def _emit_nested_loops(self, plan: _NestedLoopPlan) -> None:
        self._emit_structured_region(self.ctx.cfg.entry_name, None, None, plan)

    def _emit_structured_region(
        self,
        start: str,
        stop: str | None,
        active_loop: _NestedLoopNode | None,
        plan: _NestedLoopPlan,
    ) -> None:
        cur: str | None = start
        while cur is not None and cur != stop:
            child = plan.loops_by_header.get(cur)
            if child is not None and (active_loop is None or child.header != active_loop.header):
                exit_lbl = f"$nexit:{child.header}"
                hdr_lbl = f"$nhdr:{child.header}"
                bitnet_mv_spec = (
                    self._match_fast_wasm_bitnet2b_matvec(child, plan)
                    if self.ctx.enable_simd
                    else None
                )
                fast_spec = (
                    self._match_fast_wasm_dot_loop(child, plan)
                    if bitnet_mv_spec is None
                    else None
                )
                bitnet_spec = (
                    self._match_fast_wasm_bitnet2b_loop(child, plan)
                    if bitnet_mv_spec is None and fast_spec is None and self.ctx.enable_simd
                    else None
                )
                f64_dot_spec = (
                    self._match_fast_wasm_f64_dot_loop(child, plan)
                    if bitnet_mv_spec is None and fast_spec is None and bitnet_spec is None and self.ctx.enable_simd
                    else None
                )
                f64_axpy_spec = (
                    self._match_fast_wasm_f64_axpy_loop(child, plan)
                    if bitnet_mv_spec is None and fast_spec is None and bitnet_spec is None and f64_dot_spec is None and self.ctx.enable_simd
                    else None
                )
                v170_match: tuple[object, dict[str, object]] | None = None
                if (
                    bitnet_mv_spec is None
                    and fast_spec is None
                    and bitnet_spec is None
                    and f64_dot_spec is None
                    and f64_axpy_spec is None
                    and self.ctx.enable_simd
                ):
                    from . import simd_v170 as _sv170
                    for _mfn, _efn in (
                        (_sv170.match_wasm_f64_matvec, _sv170.emit_wasm_f64_matvec),
                        (_sv170.match_wasm_f64_absmax, _sv170.emit_wasm_f64_absmax),
                        (_sv170.match_wasm_f64_quant_tryte, _sv170.emit_wasm_f64_quant_tryte),
                        (_sv170.match_wasm_f64_scale_mul, _sv170.emit_wasm_f64_scale_mul),
                        (_sv170.match_wasm_i64_scale_linear, _sv170.emit_wasm_i64_scale_linear),
                        (_sv170.match_wasm_i64_relu2_gate, _sv170.emit_wasm_i64_relu2_gate),
                    ):
                        _mspec = _mfn(self, child, plan)
                        if _mspec is not None:
                            v170_match = (_efn, _mspec)
                            break
                if bitnet_mv_spec is not None:
                    self.code.block(
                        "block",
                        exit_lbl,
                        lambda c=child, hl=hdr_lbl, el=exit_lbl, bms=bitnet_mv_spec: (
                            self._emit_fast_wasm_bitnet2b_matvec(bms, el),
                            self.code.block(
                                "loop",
                                hl,
                                lambda: self._emit_structured_region(c.header, None, c, plan),
                            ),
                        ),
                    )
                elif fast_spec is not None:
                    self.code.block(
                        "block",
                        exit_lbl,
                        lambda c=child, hl=hdr_lbl, el=exit_lbl, fs=fast_spec: (
                            self._emit_fast_wasm_dot_loop(fs, el),
                            self.code.block(
                                "loop",
                                hl,
                                lambda: self._emit_structured_region(c.header, None, c, plan),
                            ),
                        ),
                    )
                elif bitnet_spec is not None:
                    self.code.block(
                        "block",
                        exit_lbl,
                        lambda c=child, hl=hdr_lbl, el=exit_lbl, bs=bitnet_spec: (
                            self._emit_fast_wasm_bitnet2b_loop(bs, el),
                            self.code.block(
                                "loop",
                                hl,
                                lambda: self._emit_structured_region(c.header, None, c, plan),
                            ),
                        ),
                    )
                elif f64_dot_spec is not None:
                    self.code.block(
                        "block",
                        exit_lbl,
                        lambda c=child, hl=hdr_lbl, el=exit_lbl, fds=f64_dot_spec: (
                            self._emit_fast_wasm_f64_dot_loop(fds, el),
                            self.code.block(
                                "loop",
                                hl,
                                lambda: self._emit_structured_region(c.header, None, c, plan),
                            ),
                        ),
                    )
                elif f64_axpy_spec is not None:
                    self.code.block(
                        "block",
                        exit_lbl,
                        lambda c=child, hl=hdr_lbl, el=exit_lbl, fas=f64_axpy_spec: (
                            self._emit_fast_wasm_f64_axpy_loop(fas, el),
                            self.code.block(
                                "loop",
                                hl,
                                lambda: self._emit_structured_region(c.header, None, c, plan),
                            ),
                        ),
                    )
                elif v170_match is not None:
                    _efn, _mspec = v170_match
                    self.code.block(
                        "block",
                        exit_lbl,
                        lambda c=child, hl=hdr_lbl, el=exit_lbl, efn=_efn, ms=_mspec: (
                            efn(self, ms, el),
                            self.code.block(
                                "loop",
                                hl,
                                lambda: self._emit_structured_region(c.header, None, c, plan),
                            ),
                        ),
                    )
                else:
                    self.code.block(
                        "block",
                        exit_lbl,
                        lambda c=child, hl=hdr_lbl: self.code.block(
                            "loop",
                            hl,
                            lambda: self._emit_structured_region(c.header, None, c, plan),
                        ),
                    )
                cur = child.exit_join
                continue

            block = self.blocks[cur]
            self._emit_block_nonterminators(block, include_terminator_fuel=True)
            term = block.instructions[-1]
            if term.opcode is Op.TRET:
                self._emit_terminator(block, charge_fuel=False)
                return
            if term.opcode is Op.TJMP:
                target = term.labels[0]
                kind, cost = _classify_structured_target(target, stop, active_loop)
                if kind == "continue":
                    assert active_loop is not None
                    self.code.branch(f"$nhdr:{active_loop.header}")
                    return
                if kind == "break":
                    assert active_loop is not None
                    if cost:
                        self._emit_fuel_cost(cost)
                    self.code.branch(f"$nexit:{active_loop.header}")
                    return
                if kind == "stop":
                    return
                cur = target
                continue
            if term.opcode is Op.TBR3:
                arms = term.labels
                reg = term.registers[0]
                classified = [_classify_structured_target(t, stop, active_loop) for t in arms]
                inner_targets = [t for (k, _), t in zip(classified, arms) if k == "inner"]
                unique_inner = list(dict.fromkeys(inner_targets))

                def _emit_non_inner(kind: str, cost: int) -> None:
                    if kind == "continue":
                        assert active_loop is not None
                        self.code.branch(f"$nhdr:{active_loop.header}")
                    elif kind == "break":
                        assert active_loop is not None
                        if cost:
                            self._emit_fuel_cost(cost)
                        self.code.branch(f"$nexit:{active_loop.header}")

                # Fast-path for canonical while header: neg -> body, zero & pos -> same loop exit!
                if (
                    classified[0][0] == "inner"
                    and classified[1][0] == "break"
                    and classified[2][0] == "break"
                    and classified[1][1] == classified[2][1]
                ):
                    assert active_loop is not None
                    # Check if block just computed TREL(reg, lhs, rhs, pred) with integer operands
                    # so we can branch directly on the comparison instead of materializing -1/0.
                    self._read_register(reg)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.op(0x59)  # i64.ge_s (>= 0 means condition false -> exit loop)
                    if classified[1][1]:
                        self.code.if_else(
                            lambda c=classified[1][1], h=active_loop.header: (
                                self._emit_fuel_cost(c),
                                self.code.branch(f"$nexit:{h}"),
                            ),
                            lambda: None,
                        )
                    else:
                        self.code.branch_if(f"$nexit:{active_loop.header}")
                    cur = arms[0]
                    continue

                if not unique_inner:
                    if classified[1] == classified[2]:
                        self._read_register(reg)
                        self.code.op(0x42)
                        self.code.i64(0)
                        self.code.op(0x53)
                        self.code.if_else(
                            lambda k=classified[0][0], c=classified[0][1]: _emit_non_inner(k, c),
                            lambda k=classified[1][0], c=classified[1][1]: _emit_non_inner(k, c),
                        )
                    else:
                        self._emit_if3(
                            reg,
                            lambda k=classified[0][0], c=classified[0][1]: _emit_non_inner(k, c),
                            lambda k=classified[1][0], c=classified[1][1]: _emit_non_inner(k, c),
                            lambda k=classified[2][0], c=classified[2][1]: _emit_non_inner(k, c),
                        )
                    return

                if len(unique_inner) == 1:
                    inner_t = unique_inner[0]

                    def _arm_single(idx: int) -> Callable[[], None]:
                        k, c = classified[idx]
                        if k == "inner":
                            return lambda: None
                        return lambda: _emit_non_inner(k, c)

                    if classified[1] == classified[2]:
                        self._read_register(reg)
                        self.code.op(0x42)
                        self.code.i64(0)
                        self.code.op(0x53)
                        self.code.if_else(_arm_single(0), _arm_single(1))
                    else:
                        self._emit_if3(reg, _arm_single(0), _arm_single(1), _arm_single(2))
                    cur = inner_t
                    continue

                # Multiple inner arms (e.g., if/else or 3-way match diamond): find convergence join.
                pdom = _level_postdominators(
                    unique_inner, stop, active_loop, plan, self.ctx.cfg, self.ctx.reachable
                )
                common = set(pdom.get(unique_inner[0], set()))
                for t in unique_inner[1:]:
                    common &= pdom.get(t, set())
                common.discard(cur)
                if not common:
                    raise WasmUnsupportedControlFlow(
                        f"structured TBR3 in '{cur}' has no verified convergence point"
                    )
                join = max(common, key=lambda n: len(pdom.get(n, set())))

                if (
                    all(k == "inner" for k, _ in classified)
                    and len(set(arms)) == 3
                    and self._try_emit_branchless_ternary_diamond(reg, arms, join)
                ):
                    if join == stop:
                        return
                    cur = join
                    continue

                def _arm_diamond(idx: int) -> Callable[[], None]:
                    k, c = classified[idx]
                    t = arms[idx]
                    if k == "inner":
                        return lambda tgt=t, jn=join: self._emit_structured_region(
                            tgt, jn, active_loop, plan
                        )
                    return lambda kk=k, cc=c: _emit_non_inner(kk, cc)

                if classified[1] == classified[2] and arms[1] == arms[2]:
                    self._read_register(reg)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.op(0x53)
                    self.code.if_else(_arm_diamond(0), _arm_diamond(1))
                else:
                    self._emit_if3(reg, _arm_diamond(0), _arm_diamond(1), _arm_diamond(2))
                if join == stop:
                    return
                cur = join
                continue
            raise WasmUnsupportedControlFlow(f"unsupported terminator in '{cur}'")

    def _try_emit_branchless_ternary_diamond(
        self,
        cmp_reg: int,
        arms: tuple[str, ...],
        join: str,
    ) -> bool:
        """Lower 3-way ternary acc -=/+ x[j] diamond to branchless Wasm `select`."""
        neg_blk = self.blocks[arms[0]]
        zero_blk = self.blocks[arms[1]]
        pos_blk = self.blocks[arms[2]]
        for blk in (neg_blk, zero_blk, pos_blk):
            if not blk.instructions or blk.instructions[-1].opcode is not Op.TJMP or blk.instructions[-1].labels[0] != join:
                return False
        if len(neg_blk.instructions) != len(pos_blk.instructions):
            return False

        def _parse_acc_arm(blk: AssemblyBlock, expected_op: Op):
            insns = blk.instructions[:-1]
            # Allowed: TCONST(0), TLOAD(m_acc), TLOAD(m_j), TSLOAD(x), optional TCVT(->i64),
            # TNDIFF/TADD(acc, x), TSTORE(m_acc)
            tload_mems: dict[int, int] = {}
            tcvt_src: dict[int, int] = {}
            x_load: AssemblyInstruction | None = None
            arith: AssemblyInstruction | None = None
            acc_store: AssemblyInstruction | None = None
            for ins in insns:
                op = ins.opcode
                if op is Op.TCONST:
                    continue
                if op is Op.TLOAD and ins.memory is not None:
                    tload_mems[ins.registers[0]] = ins.memory
                elif op is Op.TSLOAD:
                    if x_load is not None:
                        return None
                    x_load = ins
                elif op is Op.TCVT and self.function.type_of(ins.registers[0]) is Ty.I64:
                    tcvt_src[ins.registers[0]] = ins.registers[1]
                elif op is expected_op:
                    if arith is not None:
                        return None
                    arith = ins
                elif op is Op.TSTORE and ins.memory is not None:
                    if acc_store is not None:
                        return None
                    acc_store = ins
                else:
                    return None
            if x_load is None or arith is None or acc_store is None:
                return None
            m_acc = acc_store.memory
            if m_acc not in self.ctx.memory_values or m_acc in self.ctx.memory_flags:
                return None
            if acc_store.registers[1] != arith.registers[0]:
                return None
            if tload_mems.get(arith.registers[1]) != m_acc:
                return None
            x_op = tcvt_src.get(arith.registers[2], arith.registers[2])
            if x_op != x_load.registers[0]:
                return None
            x_ref, x_len, j_reg = x_load.registers[1], x_load.registers[2], x_load.registers[3]
            m_j = tload_mems.get(j_reg)
            if m_j is None or m_j not in self.ctx.memory_values or m_j in self.ctx.memory_flags:
                return None
            # Ensure no written register is read outside this arm (temp registers only)
            return m_acc, m_j, x_ref, x_len

        neg_info = _parse_acc_arm(neg_blk, Op.TNDIFF)
        pos_info = _parse_acc_arm(pos_blk, Op.TADD)
        if neg_info is None or pos_info is None or neg_info != pos_info:
            return False
        m_acc, m_j, x_ref, x_len = neg_info

        # Verify neutral arm only preserves m_acc (empty or TLOAD m_acc + TSTORE m_acc)
        zero_insns = zero_blk.instructions[:-1]
        z_loads: dict[int, int] = {}
        for ins in zero_insns:
            if ins.opcode is Op.TCONST:
                continue
            if ins.opcode is Op.TLOAD and ins.memory == m_acc:
                z_loads[ins.registers[0]] = m_acc
            elif ins.opcode is Op.TSTORE and ins.memory == m_acc and z_loads.get(ins.registers[1]) == m_acc:
                continue
            else:
                return False

        # Verify no temporary registers defined in neg/zero/pos are read outside those 3 blocks
        arm_labels = set(arms)
        arm_defs: set[int] = set()
        for blk in (neg_blk, zero_blk, pos_blk):
            for ins in blk.instructions[:-1]:
                _, writes = _insn_read_write_regs(ins)
                arm_defs.update(writes)
        for blk in self.function.blocks:
            if blk.label in arm_labels:
                continue
            for ins in blk.instructions:
                reads, _ = _insn_read_write_regs(ins)
                if arm_defs.intersection(reads):
                    return False

        # Emit exact dynamic fuel cost: select(w_arm, w_zero, cmp != 0)
        w_arm = len(neg_blk.instructions)
        w_zero = len(zero_blk.instructions)
        if w_arm == w_zero:
            self._emit_fuel_cost(w_arm)
        else:
            self.code.op(0x42)
            self.code.i64(w_arm)
            self.code.op(0x42)
            self.code.i64(w_zero)
            self.code.local_get(self.ctx.registers[cmp_reg])
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x52)  # i64.ne
            self.code.op(0x1B)  # select
            self._emit_dynamic_fuel_cost()

        acc_loc = self.ctx.memory_values[m_acc]
        j_loc = self.ctx.memory_values[m_j]
        ref_loc = self.ctx.registers[x_ref]
        len_loc = self.ctx.registers[x_len]
        cmp_loc = self.ctx.registers[cmp_reg]
        x_val_loc = self.ctx.memory_value_local
        delta_loc = self.ctx.scratch_local
        target = self._slice_targets.get(x_ref, Ty.I64)
        elem_bytes = _slice_element_bytes(target)
        shift = elem_bytes.bit_length() - 1

        def _fast_in_bounds() -> None:
            # Load x[j] -> x_val_loc
            self.code.local_get(ref_loc)
            self.code.local_get(j_loc)
            if shift > 0:
                self.code.op(0x42)
                self.code.i64(shift)
                self.code.op(0x86)  # i64.shl
            self.code.op(0x7C)  # i64.add
            self.code.op(0xA7)  # i32.wrap_i64
            if target is Ty.TRIT:
                self.code.op(0x30)  # i64.load8_s
                self.code.u32(0)
            elif target is Ty.TRYTE:
                self.code.op(0x32)  # i64.load16_s
                self.code.u32(1)
            else:
                self.code.op(0x29)  # i64.load
                self.code.u32(3)
            self.code.u32(0)
            self.code.local_set(x_val_loc)

            def _exact_int64_min_path() -> None:
                # Rare edge case x_val == INT64_MIN: handle cmp < 0 (sub) and cmp > 0 (add) exactly
                self.code.local_get(cmp_loc)
                self.code.op(0x42)
                self.code.i64(0)
                self.code.op(0x53)  # i64.lt_s
                def _sub_min() -> None:
                    # acc - INT64_MIN overflows iff acc >= 0
                    self.code.local_get(acc_loc)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.op(0x59)  # i64.ge_s
                    self._trap_if()
                    self.code.local_get(acc_loc)
                    self.code.local_get(x_val_loc)
                    self.code.op(0x7D)  # i64.sub
                    self.code.local_set(acc_loc)
                def _pos_min() -> None:
                    self.code.local_get(cmp_loc)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.op(0x55)  # i64.gt_s
                    def _add_min() -> None:
                        # acc + INT64_MIN overflows iff acc < 0
                        self.code.local_get(acc_loc)
                        self.code.op(0x42)
                        self.code.i64(0)
                        self.code.op(0x53)
                        self._trap_if()
                        self.code.local_get(acc_loc)
                        self.code.local_get(x_val_loc)
                        self.code.op(0x7C)
                        self.code.local_set(acc_loc)
                    self.code.if_else(_add_min, lambda: None)
                self.code.if_else(_sub_min, _pos_min)

            def _branchless_normal_path() -> None:
                # delta = select(+x, select(-x, 0, cmp < 0), cmp > 0)
                self.code.local_get(x_val_loc)
                self.code.op(0x42)
                self.code.i64(0)
                self.code.local_get(x_val_loc)
                self.code.op(0x7D)  # 0 - x
                self.code.op(0x42)
                self.code.i64(0)
                self.code.local_get(cmp_loc)
                self.code.op(0x42)
                self.code.i64(0)
                self.code.op(0x53)  # cmp < 0
                self.code.op(0x1B)  # select(-x, 0, cmp < 0)
                self.code.local_get(cmp_loc)
                self.code.op(0x42)
                self.code.i64(0)
                self.code.op(0x55)  # cmp > 0
                self.code.op(0x1B)  # select(+x, ..., cmp > 0)
                self.code.local_set(delta_loc)
                # Checked acc = acc + delta
                self.code.local_get(acc_loc)
                self.code.local_get(delta_loc)
                self.code.op(0x7C)  # new_acc
                self.code.local_set(x_val_loc)  # reuse x_val_loc for new_acc
                # Overflow check: ((acc ^ new_acc) & (delta ^ new_acc)) < 0
                self.code.local_get(acc_loc)
                self.code.local_get(x_val_loc)
                self.code.op(0x85)
                self.code.local_get(delta_loc)
                self.code.local_get(x_val_loc)
                self.code.op(0x85)
                self.code.op(0x83)
                self.code.op(0x42)
                self.code.i64(0)
                self.code.op(0x53)
                self._trap_if()
                self.code.local_get(x_val_loc)
                self.code.local_set(acc_loc)

            if target is Ty.I64:
                self.code.local_get(x_val_loc)
                self.code.op(0x42)
                self.code.i64(-(1 << 63))
                self.code.op(0x51)  # i64.eq
                self.code.if_else(_exact_int64_min_path, _branchless_normal_path)
            else:
                _branchless_normal_path()

        def _oob_slow_path() -> None:
            # Only traps if cmp != 0 (matching original semantics where neutral arm doesn't read x[j]).
            self.code.local_get(cmp_loc)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x52)  # i64.ne
            self._trap_if()

        self.code.local_get(j_loc)
        self.code.local_get(len_loc)
        self.code.op(0x54)  # i64.lt_u
        self.code.if_else(_fast_in_bounds, _oob_slow_path)
        return True

    def _match_fast_wasm_dot_loop(
        self,
        child: _NestedLoopNode,
        plan: _NestedLoopPlan,
    ) -> dict[str, object] | None:
        """Recognize an innermost slice dot-product or 3-way ternary match loop for hoisted Wasm emission."""
        # Must be a leaf loop (no nested child loops inside child.members)
        if any(h != child.header and h in child.members for h in plan.loops_by_header):
            return None
        hdr = self.blocks[child.header]
        if not hdr.instructions or hdr.instructions[-1].opcode is not Op.TBR3:
            return None
        hdr_br = hdr.instructions[-1]
        body_lbl = hdr_br.labels[0]
        if body_lbl not in child.members:
            return None
        exit1 = _classify_structured_target(hdr_br.labels[1], None, child)
        exit2 = _classify_structured_target(hdr_br.labels[2], None, child)
        if exit1[0] != "break" or exit2[0] != "break" or exit1[1] != exit2[1]:
            return None
        exit_tramp_cost = exit1[1]

        # Parse header: TLOAD(m_j) < bound_reg (via TREL pred=2)
        hdr_loads: dict[int, int] = {}
        trel: AssemblyInstruction | None = None
        for ins in hdr.instructions[:-1]:
            if ins.opcode is Op.TLOAD and ins.memory is not None:
                hdr_loads[ins.registers[0]] = ins.memory
            elif ins.opcode is Op.TREL and ins.registers[0] == hdr_br.registers[0] and ins.immediate == 2:
                trel = ins
        if trel is None or len(trel.registers) != 3:
            return None
        j_r, bound_reg = trel.registers[1], trel.registers[2]
        m_j = hdr_loads.get(j_r)
        if m_j is None or m_j not in self.ctx.memory_values or m_j in self.ctx.memory_flags:
            return None
        if bound_reg not in self.ctx.registers or bound_reg in self.ctx.register_flags:
            return None
        # bound_reg must not be written inside the loop
        for lbl in child.members:
            for ins in self.blocks[lbl].instructions:
                _, writes = _insn_read_write_regs(ins)
                if bound_reg in writes:
                    return None

        # Verify no temporary registers defined inside child.members escape outside
        loop_defs: set[int] = set()
        for lbl in child.members:
            for ins in self.blocks[lbl].instructions:
                _, writes = _insn_read_write_regs(ins)
                loop_defs.update(writes)
        for blk in self.function.blocks:
            if blk.label in child.members:
                continue
            for ins in blk.instructions:
                reads, _ = _insn_read_write_regs(ins)
                if loop_defs.intersection(reads):
                    return None

        # Helper to verify `m_j = m_j + 1` in a block
        def _has_j_inc_by_1(blk: AssemblyBlock) -> bool:
            consts: dict[int, int] = {}
            loads: dict[int, int] = {}
            inc_reg: int | None = None
            stored = False
            for ins in blk.instructions[:-1]:
                if ins.opcode is Op.TCONST and isinstance(ins.immediate, int):
                    consts[ins.registers[0]] = ins.immediate
                elif ins.opcode is Op.TLOAD and ins.memory == m_j:
                    loads[ins.registers[0]] = m_j
                elif ins.opcode is Op.TADD and len(ins.registers) == 3:
                    d, a, b = ins.registers
                    if (a in loads and consts.get(b) == 1) or (b in loads and consts.get(a) == 1):
                        inc_reg = d
                elif ins.opcode is Op.TSTORE and ins.memory == m_j and ins.registers[1] == inc_reg:
                    stored = True
            return stored

        # Case 1: 2-block mul loop (header + body)
        if len(child.members) == 2:
            body = self.blocks[body_lbl]
            if body.instructions[-1].opcode is not Op.TJMP or body.instructions[-1].labels[0] != child.header:
                return None
            if not _has_j_inc_by_1(body):
                return None
            # Parse body: base + j, TSLOAD w, TSLOAD x, optional TCVT, TMUL, TADD m_acc, TSTORE m_acc
            b_loads: dict[int, int] = {}
            b_tadd: dict[int, tuple[int, int]] = {}
            b_tcvt: dict[int, int] = {}
            tsloads: list[AssemblyInstruction] = []
            tmul: AssemblyInstruction | None = None
            acc_add: AssemblyInstruction | None = None
            acc_store: AssemblyInstruction | None = None
            for ins in body.instructions[:-1]:
                op = ins.opcode
                if op is Op.TCONST:
                    continue
                if op is Op.TLOAD and ins.memory is not None:
                    b_loads[ins.registers[0]] = ins.memory
                elif op is Op.TADD and len(ins.registers) == 3:
                    b_tadd[ins.registers[0]] = (ins.registers[1], ins.registers[2])
                    if tmul is not None and tmul.registers[0] in ins.registers[1:]:
                        acc_add = ins
                elif op is Op.TSLOAD:
                    tsloads.append(ins)
                elif op is Op.TCVT and self.function.type_of(ins.registers[0]) is Ty.I64:
                    b_tcvt[ins.registers[0]] = ins.registers[1]
                elif op is Op.TMUL:
                    if tmul is not None:
                        return None
                    tmul = ins
                elif op is Op.TSTORE and ins.memory is not None:
                    if ins.memory != m_j:
                        if acc_store is not None:
                            return None
                        acc_store = ins
                else:
                    return None
            if len(tsloads) != 2 or tmul is None or acc_add is None or acc_store is None:
                return None
            m_acc = acc_store.memory
            if m_acc is None or m_acc == m_j or m_acc not in self.ctx.memory_values or m_acc in self.ctx.memory_flags:
                return None
            if acc_store.registers[1] != acc_add.registers[0]:
                return None
            other_acc = acc_add.registers[2] if acc_add.registers[1] == tmul.registers[0] else acc_add.registers[1]
            if b_loads.get(other_acc) != m_acc:
                return None
            # Identify w (affine base + j) and x (direct j)
            w_ld, x_ld = None, None
            w_base_reg: int | None = None
            w_base_mem: int | None = None
            mul_ops = {b_tcvt.get(tmul.registers[1], tmul.registers[1]), b_tcvt.get(tmul.registers[2], tmul.registers[2])}
            if {tsloads[0].registers[0], tsloads[1].registers[0]} != mul_ops:
                return None
            for ld in tsloads:
                idx_r = ld.registers[3]
                if b_loads.get(idx_r) == m_j:
                    if x_ld is None:
                        x_ld = ld
                    else:
                        w_ld = ld
                elif idx_r in b_tadd:
                    a, b = b_tadd[idx_r]
                    if b_loads.get(a) == m_j:
                        base_candidate = b
                    elif b_loads.get(b) == m_j:
                        base_candidate = a
                    else:
                        return None
                    if base_candidate in b_loads:
                        w_base_mem = b_loads[base_candidate]
                        if w_base_mem not in self.ctx.memory_values or w_base_mem in self.ctx.memory_flags:
                            return None
                    elif base_candidate not in loop_defs and base_candidate not in self.ctx.register_flags:
                        w_base_reg = base_candidate
                    else:
                        return None
                    w_ld = ld
                else:
                    return None
            if w_ld is None or x_ld is None:
                return None
            wt = self._slice_targets.get(w_ld.registers[1], Ty.I64)
            xt = self._slice_targets.get(x_ld.registers[1], Ty.I64)
            if (wt, xt) not in {(Ty.I64, Ty.I64), (Ty.TRIT, Ty.TRYTE)}:
                return None
            return {
                "kind": "i64_mul" if wt is Ty.I64 else "trit_tryte_mul",
                "m_j": m_j,
                "m_acc": m_acc,
                "bound_reg": bound_reg,
                "w_ref": w_ld.registers[1],
                "w_len": w_ld.registers[2],
                "w_base_reg": w_base_reg,
                "w_base_mem": w_base_mem,
                "x_ref": x_ld.registers[1],
                "x_len": x_ld.registers[2],
                "w_cond": len(hdr.instructions),
                "w_iter": len(hdr.instructions) + len(body.instructions),
                "w_zero_slack": 0,
                "exit_tramp_cost": exit_tramp_cost,
            }

        # Case 2: 6-block ternary match loop (header, body, neg, zero, pos, latch)
        if len(child.members) == 6:
            body = self.blocks[body_lbl]
            if not body.instructions or body.instructions[-1].opcode is not Op.TBR3:
                return None
            arms = body.instructions[-1].labels
            if len(set(arms)) != 3 or not all(a in child.members for a in arms):
                return None
            neg_blk, zero_blk, pos_blk = (self.blocks[a] for a in arms)
            latches = {blk.instructions[-1].labels[0] for blk in (neg_blk, zero_blk, pos_blk) if blk.instructions and blk.instructions[-1].opcode is Op.TJMP}
            if len(latches) != 1:
                return None
            latch_lbl = next(iter(latches))
            if latch_lbl not in child.members:
                return None
            latch_blk = self.blocks[latch_lbl]
            if latch_blk.instructions[-1].opcode is not Op.TJMP or latch_blk.instructions[-1].labels[0] != child.header:
                return None
            if not _has_j_inc_by_1(latch_blk):
                return None
            if len(neg_blk.instructions) != len(pos_blk.instructions):
                return None
            # Parse body: base + j, TSLOAD w, TCONST 0, TCMP(w, 0)
            b_loads = {}
            b_tadd = {}
            b_consts: dict[int, int] = {}
            w_ld = None
            tcmp = None
            for ins in body.instructions[:-1]:
                op = ins.opcode
                if op is Op.TCONST and isinstance(ins.immediate, int):
                    b_consts[ins.registers[0]] = ins.immediate
                elif op is Op.TLOAD and ins.memory is not None:
                    b_loads[ins.registers[0]] = ins.memory
                elif op is Op.TADD and len(ins.registers) == 3:
                    b_tadd[ins.registers[0]] = (ins.registers[1], ins.registers[2])
                elif op is Op.TSLOAD:
                    if w_ld is not None:
                        return None
                    w_ld = ins
                elif op is Op.TCMP and ins.registers[0] == body.instructions[-1].registers[0]:
                    tcmp = ins
                else:
                    return None
            if w_ld is None or tcmp is None or tcmp.registers[1] != w_ld.registers[0] or b_consts.get(tcmp.registers[2]) != 0:
                return None
            idx_r = w_ld.registers[3]
            w_base_reg = None
            w_base_mem = None
            if b_loads.get(idx_r) == m_j:
                pass
            elif idx_r in b_tadd:
                a, b = b_tadd[idx_r]
                base_cand = b if b_loads.get(a) == m_j else (a if b_loads.get(b) == m_j else None)
                if base_cand is None:
                    return None
                if base_cand in b_loads:
                    w_base_mem = b_loads[base_cand]
                    if w_base_mem not in self.ctx.memory_values or w_base_mem in self.ctx.memory_flags:
                        return None
                elif base_cand not in loop_defs and base_cand not in self.ctx.register_flags:
                    w_base_reg = base_cand
                else:
                    return None
            else:
                return None

            # Parse neg/pos arms (acc -= x[j], acc += x[j]) & zero arm
            def _parse_arm(blk: AssemblyBlock, exp_op: Op):
                lm, cvt = {}, {}
                xld, ar, st = None, None, None
                for ins in blk.instructions[:-1]:
                    op = ins.opcode
                    if op is Op.TCONST:
                        continue
                    if op is Op.TLOAD and ins.memory is not None:
                        lm[ins.registers[0]] = ins.memory
                    elif op is Op.TSLOAD:
                        if xld is not None:
                            return None
                        xld = ins
                    elif op is Op.TCVT and self.function.type_of(ins.registers[0]) is Ty.I64:
                        cvt[ins.registers[0]] = ins.registers[1]
                    elif op is exp_op:
                        if ar is not None:
                            return None
                        ar = ins
                    elif op is Op.TSTORE and ins.memory is not None:
                        if st is not None:
                            return None
                        st = ins
                    else:
                        return None
                if xld is None or ar is None or st is None:
                    return None
                m_acc_a = st.memory
                if m_acc_a is None or m_acc_a == m_j or m_acc_a not in self.ctx.memory_values or m_acc_a in self.ctx.memory_flags:
                    return None
                if st.registers[1] != ar.registers[0] or lm.get(ar.registers[1]) != m_acc_a:
                    return None
                if cvt.get(ar.registers[2], ar.registers[2]) != xld.registers[0]:
                    return None
                if lm.get(xld.registers[3]) != m_j:
                    return None
                return m_acc_a, xld.registers[1], xld.registers[2]

            ni = _parse_arm(neg_blk, Op.TNDIFF)
            pi = _parse_arm(pos_blk, Op.TADD)
            if ni is None or pi is None or ni != pi:
                return None
            m_acc, x_ref, x_len = ni
            zl: dict[int, int] = {}
            for ins in zero_blk.instructions[:-1]:
                if ins.opcode is Op.TCONST:
                    continue
                if ins.opcode is Op.TLOAD and ins.memory == m_acc:
                    zl[ins.registers[0]] = m_acc
                elif ins.opcode is Op.TSTORE and ins.memory == m_acc and zl.get(ins.registers[1]) == m_acc:
                    continue
                else:
                    return None
            wt = self._slice_targets.get(w_ld.registers[1], Ty.I64)
            xt = self._slice_targets.get(x_ref, Ty.I64)
            if (wt, xt) not in {(Ty.I64, Ty.I64), (Ty.TRIT, Ty.TRYTE)}:
                return None
            w_arm = len(neg_blk.instructions)
            w_zero = len(zero_blk.instructions)
            return {
                "kind": "i64_match" if wt is Ty.I64 else "trit_tryte_match",
                "m_j": m_j,
                "m_acc": m_acc,
                "bound_reg": bound_reg,
                "w_ref": w_ld.registers[1],
                "w_len": w_ld.registers[2],
                "w_base_reg": w_base_reg,
                "w_base_mem": w_base_mem,
                "x_ref": x_ref,
                "x_len": x_len,
                "w_cond": len(hdr.instructions),
                "w_iter": len(hdr.instructions) + len(body.instructions) + max(w_arm, w_zero) + len(latch_blk.instructions),
                "w_zero_slack": max(0, w_arm - w_zero),
                "exit_tramp_cost": exit_tramp_cost,
            }
        return None

    def _emit_fast_wasm_dot_loop(self, spec: dict[str, object], exit_lbl: str) -> None:
        """Emit a pre-checked, pointer-bumped inner dot-product / ternary loop with exact fallback."""
        kind = str(spec["kind"])
        j_loc = self.ctx.memory_values[int(spec["m_j"])]
        acc_loc = self.ctx.memory_values[int(spec["m_acc"])]
        bnd_loc = self.ctx.registers[int(spec["bound_reg"])]
        wref_loc = self.ctx.registers[int(spec["w_ref"])]
        wlen_loc = self.ctx.registers[int(spec["w_len"])]
        xref_loc = self.ctx.registers[int(spec["x_ref"])]
        xlen_loc = self.ctx.registers[int(spec["x_len"])]
        w_base_reg = spec["w_base_reg"]
        w_base_mem = spec["w_base_mem"]
        w_cond = int(spec["w_cond"])
        w_iter = int(spec["w_iter"])
        w_zero_slack = int(spec["w_zero_slack"])
        exit_tramp_cost = int(spec["exit_tramp_cost"])

        w_ptr = self.ctx.fast_i32_base
        x_ptr = self.ctx.fast_i32_base + 1
        end_ptr = self.ctx.fast_i32_base + 2
        saved_cost = self.ctx.fast_i64_base
        saved_acc = self.ctx.fast_i64_base + 1
        aux_i64 = self.ctx.fast_i64_base + 2
        tmp_i64 = self.ctx.scratch_local
        val_i64 = self.ctx.memory_value_local

        is_packed = kind.startswith("trit_tryte_")
        is_match = kind.endswith("_match")
        w_shift = 0 if is_packed else 3
        x_shift = 1 if is_packed else 3
        w_step = 1 if is_packed else 8
        x_step = 2 if is_packed else 8

        def _get_base() -> None:
            if w_base_reg is not None:
                self.code.local_get(self.ctx.registers[int(w_base_reg)])
            elif w_base_mem is not None:
                self.code.local_get(self.ctx.memory_values[int(w_base_mem)])
            else:
                self.code.op(0x42)
                self.code.i64(0)

        # Wrapper block $fskip: any failed guard branches to $fskip -> falls through to generic loop!
        skip_lbl = f"$fskip:{exit_lbl}"
        loop_lbl = f"$floop:{exit_lbl}"

        def _emit_guarded_body() -> None:
            # 1. Check 0 <= j < bound <= x_len
            self.code.local_get(j_loc)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)  # j < 0
            self.code.branch_if(skip_lbl)
            self.code.local_get(j_loc)
            self.code.local_get(bnd_loc)
            self.code.op(0x59)  # j >= bound
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.local_get(xlen_loc)
            self.code.op(0x55)  # bound > x_len
            self.code.branch_if(skip_lbl)
            # 2. Check 0 <= base <= w_len and bound <= w_len - base
            _get_base()
            self.code.local_set(aux_i64)
            self.code.local_get(aux_i64)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)  # base < 0
            self.code.branch_if(skip_lbl)
            self.code.local_get(aux_i64)
            self.code.local_get(wlen_loc)
            self.code.op(0x55)  # base > w_len
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.local_get(wlen_loc)
            self.code.local_get(aux_i64)
            self.code.op(0x7D)  # w_len - base (overflow-free)
            self.code.op(0x55)  # bound > w_len - base
            self.code.branch_if(skip_lbl)
            # 3. Compute n = bound - j (> 0); require n <= 2^30 (keeps fuel_cost overflow-free and trit*tryte overflow-free)
            self.code.local_get(bnd_loc)
            self.code.local_get(j_loc)
            self.code.op(0x7D)
            self.code.local_set(tmp_i64)  # tmp_i64 = n
            self.code.local_get(tmp_i64)
            self.code.op(0x42)
            self.code.i64(1 << 30)
            self.code.op(0x56)  # n >_u 2^30
            self.code.branch_if(skip_lbl)
            if is_packed:
                # Require |acc| <= 2^60 so acc + sum(trit*tryte) is provably overflow-free!
                self.code.local_get(acc_loc)
                self.code.op(0x42)
                self.code.i64(60)
                self.code.op(0x87)  # i64.shr_s
                self.code.op(0x42)
                self.code.i64(1)
                self.code.op(0x7C)  # +1 -> in {0, 1} iff -2^60 <= acc < 2^60
                self.code.op(0x42)
                self.code.i64(1)
                self.code.op(0x56)  # >_u 1
                self.code.branch_if(skip_lbl)
            # 4. Exact worst-case fuel check: cost = n * w_iter + w_cond + exit_tramp_cost
            self.code.local_get(tmp_i64)
            self.code.op(0x42)
            self.code.i64(w_iter)
            self.code.op(0x7E)
            self.code.op(0x42)
            self.code.i64(w_cond + exit_tramp_cost)
            self.code.op(0x7C)
            self.code.local_set(saved_cost)
            self.code.local_get(self.ctx.fuel_local)
            self.code.local_get(saved_cost)
            self.code.op(0x54)  # fuel <u cost -> let generic loop handle exact exhaustion!
            self.code.branch_if(skip_lbl)
            # Deduct worst-case fuel and save original acc (for exact overflow fallback on i64)
            self.code.local_get(self.ctx.fuel_local)
            self.code.local_get(saved_cost)
            self.code.op(0x7D)
            self.code.local_set(self.ctx.fuel_local)
            self.code.local_get(acc_loc)
            self.code.local_set(saved_acc)

            # 5. Compute linear-memory i32 pointers once: w_ptr, x_ptr, end_ptr
            self.code.local_get(wref_loc)
            self.code.local_get(aux_i64)
            self.code.local_get(j_loc)
            self.code.op(0x7C)
            if w_shift > 0:
                self.code.op(0x42)
                self.code.i64(w_shift)
                self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)  # i32.wrap_i64
            self.code.local_set(w_ptr)

            self.code.local_get(xref_loc)
            self.code.local_get(j_loc)
            if x_shift > 0:
                self.code.op(0x42)
                self.code.i64(x_shift)
                self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)
            self.code.local_set(x_ptr)

            self.code.local_get(xref_loc)
            self.code.local_get(bnd_loc)
            if x_shift > 0:
                self.code.op(0x42)
                self.code.i64(x_shift)
                self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)
            self.code.local_set(end_ptr)

            # aux_i64 tracks zero_count when w_zero_slack > 0 (for 100% exact remaining fuel!)
            if w_zero_slack > 0:
                self.code.op(0x42)
                self.code.i64(0)
                self.code.local_set(aux_i64)

            ovf_lbl = f"$fovf:{exit_lbl}"

            def _emit_inner_body() -> None:
                if is_packed:
                    # trit (i8) x tryte (i16) -> provably overflow-free! Zero checks in hot loop!
                    # Load w (i32.load8_s) and x (i32.load16_s), compute i32 product, extend to i64!
                    self.code.local_get(w_ptr)
                    self.code.op(0x2C)  # i32.load8_s
                    self.code.u32(0)
                    self.code.u32(0)
                    if is_match:
                        # Clamp sign to {-1, 0, +1} via select (exact for any int8)
                        self.code.local_set(self.ctx.memory_index_i32_local)
                        if w_zero_slack > 0:
                            self.code.local_get(aux_i64)
                            self.code.local_get(self.ctx.memory_index_i32_local)
                            self.code.op(0x45)  # i32.eqz
                            self.code.op(0xAD)  # i64.extend_i32_u
                            self.code.op(0x7C)
                            self.code.local_set(aux_i64)
                        # delta_i32 = select(x, select(-x, 0, w < 0), w > 0)
                        self.code.local_get(x_ptr)
                        self.code.op(0x2E)  # i32.load16_s
                        self.code.u32(1)
                        self.code.u32(0)
                        self.code.local_set(self.ctx.pc_local)  # reuse pc_local (unused in nested-natural-loops!)
                        self.code.local_get(self.ctx.pc_local)
                        self.code.op(0x41)
                        self.code.i32(0)
                        self.code.local_get(self.ctx.pc_local)
                        self.code.op(0x6B)  # 0 - x
                        self.code.op(0x41)
                        self.code.i32(0)
                        self.code.local_get(self.ctx.memory_index_i32_local)
                        self.code.op(0x41)
                        self.code.i32(0)
                        self.code.op(0x48)  # i32.lt_s
                        self.code.op(0x1B)  # select
                        self.code.local_get(self.ctx.memory_index_i32_local)
                        self.code.op(0x41)
                        self.code.i32(0)
                        self.code.op(0x4A)  # i32.gt_s
                        self.code.op(0x1B)  # select
                        self.code.op(0xAC)  # i64.extend_i32_s
                        self.code.local_get(acc_loc)
                        self.code.op(0x7C)
                        self.code.local_set(acc_loc)
                    else:
                        self.code.local_get(x_ptr)
                        self.code.op(0x2E)  # i32.load16_s
                        self.code.u32(1)
                        self.code.u32(0)
                        self.code.op(0x6C)  # i32.mul (max 128*32768 = 4M << 2^31)
                        self.code.op(0xAC)  # i64.extend_i32_s
                        self.code.local_get(acc_loc)
                        self.code.op(0x7C)
                        self.code.local_set(acc_loc)
                elif not is_match:
                    # i64 x i64 mul with fast 32-bit overflow check; overflow jumps to ovf_lbl -> exact slow loop!
                    self.code.local_get(w_ptr)
                    self.code.op(0x29)
                    self.code.u32(3)
                    self.code.u32(0)
                    self.code.local_set(val_i64)  # w
                    self.code.local_get(x_ptr)
                    self.code.op(0x29)
                    self.code.u32(3)
                    self.code.u32(0)
                    self.code.local_set(tmp_i64)  # x
                    # Check 32-bit range: if outside 32-bit, fall back to exact generic loop
                    self.code.local_get(val_i64)
                    self.code.op(0x42)
                    self.code.i64(0x80000000)
                    self.code.op(0x7C)
                    self.code.local_get(tmp_i64)
                    self.code.op(0x42)
                    self.code.i64(0x80000000)
                    self.code.op(0x7C)
                    self.code.op(0x84)
                    self.code.op(0x42)
                    self.code.i64(32)
                    self.code.op(0x88)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.op(0x52)
                    self.code.branch_if(ovf_lbl)
                    # prod = w * x (guaranteed overflow-free!)
                    self.code.local_get(val_i64)
                    self.code.local_get(tmp_i64)
                    self.code.op(0x7E)
                    self.code.local_set(val_i64)  # prod
                    # new_acc = acc + prod
                    self.code.local_get(acc_loc)
                    self.code.local_get(val_i64)
                    self.code.op(0x7C)
                    self.code.local_set(tmp_i64)  # new_acc
                    # Checked overflow: ((acc ^ new_acc) & (prod ^ new_acc)) < 0 -> ovf_lbl
                    self.code.local_get(acc_loc)
                    self.code.local_get(tmp_i64)
                    self.code.op(0x85)
                    self.code.local_get(val_i64)
                    self.code.local_get(tmp_i64)
                    self.code.op(0x85)
                    self.code.op(0x83)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.op(0x53)
                    self.code.branch_if(ovf_lbl)
                    self.code.local_get(tmp_i64)
                    self.code.local_set(acc_loc)
                else:
                    # i64 x i64 branchless match with exact overflow & INT64_MIN fallback!
                    self.code.local_get(w_ptr)
                    self.code.op(0x29)
                    self.code.u32(3)
                    self.code.u32(0)
                    self.code.local_set(val_i64)  # w
                    if w_zero_slack > 0:
                        self.code.local_get(aux_i64)
                        self.code.local_get(val_i64)
                        self.code.op(0x50)  # i64.eqz
                        self.code.op(0xAD)  # i64.extend_i32_u
                        self.code.op(0x7C)
                        self.code.local_set(aux_i64)
                    self.code.local_get(x_ptr)
                    self.code.op(0x29)
                    self.code.u32(3)
                    self.code.u32(0)
                    self.code.local_set(tmp_i64)  # x
                    self.code.local_get(tmp_i64)
                    self.code.op(0x42)
                    self.code.i64(-(1 << 63))
                    self.code.op(0x51)
                    self.code.branch_if(ovf_lbl)
                    # delta = select(+x, select(-x, 0, w < 0), w > 0)
                    self.code.local_get(tmp_i64)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.local_get(tmp_i64)
                    self.code.op(0x7D)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.local_get(val_i64)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.op(0x53)
                    self.code.op(0x1B)
                    self.code.local_get(val_i64)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.op(0x55)
                    self.code.op(0x1B)
                    self.code.local_set(val_i64)  # delta
                    # new_acc = acc + delta
                    self.code.local_get(acc_loc)
                    self.code.local_get(val_i64)
                    self.code.op(0x7C)
                    self.code.local_set(tmp_i64)  # new_acc
                    self.code.local_get(acc_loc)
                    self.code.local_get(tmp_i64)
                    self.code.op(0x85)
                    self.code.local_get(val_i64)
                    self.code.local_get(tmp_i64)
                    self.code.op(0x85)
                    self.code.op(0x83)
                    self.code.op(0x42)
                    self.code.i64(0)
                    self.code.op(0x53)
                    self.code.branch_if(ovf_lbl)
                    self.code.local_get(tmp_i64)
                    self.code.local_set(acc_loc)

                # Bump pointers and loop while x_ptr <u end_ptr
                self.code.local_get(w_ptr)
                self.code.op(0x41)
                self.code.i32(w_step)
                self.code.op(0x6A)
                self.code.local_set(w_ptr)
                self.code.local_get(x_ptr)
                self.code.op(0x41)
                self.code.i32(x_step)
                self.code.op(0x6A)
                self.code.local_set(x_ptr)
                self.code.local_get(x_ptr)
                self.code.local_get(end_ptr)
                self.code.op(0x49)  # i32.lt_u
                self.code.branch_if(loop_lbl)

            if is_packed:
                if self.ctx.enable_simd:
                    self._emit_packed_simd_body(
                        w_ptr,
                        x_ptr,
                        end_ptr,
                        acc_loc,
                        aux_i64,
                        is_match=is_match,
                        w_zero_slack=w_zero_slack,
                        exit_lbl=exit_lbl,
                    )
                    # Scalar tail for remaining 0..15 elements
                    self.code.local_get(x_ptr)
                    self.code.local_get(end_ptr)
                    self.code.op(0x49)  # x_ptr <u end_ptr
                    self.code.if_else(
                        lambda: self.code.block("loop", loop_lbl, _emit_inner_body),
                        lambda: None,
                    )
                else:
                    self.code.block("loop", loop_lbl, _emit_inner_body)
                if w_zero_slack > 0:
                    # Refund exact slack fuel for neutral arms
                    self.code.local_get(self.ctx.fuel_local)
                    self.code.local_get(aux_i64)
                    self.code.op(0x42)
                    self.code.i64(w_zero_slack)
                    self.code.op(0x7E)
                    self.code.op(0x7C)
                    self.code.local_set(self.ctx.fuel_local)
                self.code.local_get(bnd_loc)
                self.code.local_set(j_loc)
                self.code.branch(exit_lbl)
            else:
                def _run_and_commit() -> None:
                    self.code.block("loop", loop_lbl, _emit_inner_body)
                    if w_zero_slack > 0:
                        self.code.local_get(self.ctx.fuel_local)
                        self.code.local_get(aux_i64)
                        self.code.op(0x42)
                        self.code.i64(w_zero_slack)
                        self.code.op(0x7E)
                        self.code.op(0x7C)
                        self.code.local_set(self.ctx.fuel_local)
                    self.code.local_get(bnd_loc)
                    self.code.local_set(j_loc)
                    self.code.branch(exit_lbl)

                self.code.block("block", ovf_lbl, _run_and_commit)
                # Overflow / >32-bit fallback: restore exact pre-loop fuel and acc, fall through to generic loop!
                self.code.local_get(self.ctx.fuel_local)
                self.code.local_get(saved_cost)
                self.code.op(0x7C)
                self.code.local_set(self.ctx.fuel_local)
                self.code.local_get(saved_acc)
                self.code.local_set(acc_loc)

        self.code.block("block", skip_lbl, _emit_guarded_body)

    def _emit_v128_i32x4_hsum_add_i64(self, v_loc: int, target_i64_loc: int) -> None:
        """Add the 4 signed i32 lanes of v_loc into target_i64_loc."""
        self.code.local_get(target_i64_loc)
        for lane in range(4):
            self.code.local_get(v_loc)
            self.code.i32x4_extract_lane(lane)
            self.code.op(0xAC)  # i64.extend_i32_s
            self.code.op(0x7C)  # i64.add
        self.code.local_set(target_i64_loc)

    def _emit_packed_simd_body(
        self,
        w_ptr: int,
        x_ptr: int,
        end_ptr: int,
        acc_loc: int,
        aux_i64: int,
        *,
        is_match: bool,
        w_zero_slack: int,
        exit_lbl: str,
    ) -> None:
        """Emit chunked 16-wide W3C WASM SIMD v128 dot-product loop for &[trit] x &[tryte]."""
        chunk_end = self.ctx.fast_i32_base + 3
        rem_i32 = self.ctx.memory_index_i32_local
        v_acc0 = self.ctx.simd_v128_base + 0
        v_acc1 = self.ctx.simd_v128_base + 1
        v_zcnt = self.ctx.simd_v128_base + 2
        v_neg1 = self.ctx.simd_v128_base + 3
        v_pos1 = self.ctx.simd_v128_base + 4
        v_zero = self.ctx.simd_v128_base + 5
        v_tmp = self.ctx.simd_v128_base + 6
        count_zeros = is_match and w_zero_slack > 0

        if is_match:
            self.code.op(0x41)
            self.code.i32(-1)
            self.code.i16x8_splat()
            self.code.local_set(v_neg1)
            self.code.op(0x41)
            self.code.i32(1)
            self.code.i16x8_splat()
            self.code.local_set(v_pos1)
            if count_zeros:
                self.code.op(0x41)
                self.code.i32(0)
                self.code.i16x8_splat()
                self.code.local_set(v_zero)

        chunk_lbl = f"$vchunk:{exit_lbl}"
        vloop_lbl = f"$vloop:{exit_lbl}"

        def _emit_half(w_off: int, x_off: int, acc_v: int) -> None:
            self.code.local_get(w_ptr)
            self.code.v128_load8x8_s(0, w_off)
            if is_match:
                self.code.local_get(v_neg1)
                self.code.i16x8_max_s()
                self.code.local_get(v_pos1)
                self.code.i16x8_min_s()
                if count_zeros:
                    self.code.local_tee(v_tmp)
                    self.code.local_get(v_zcnt)
                    self.code.local_get(v_tmp)
                    self.code.local_get(v_zero)
                    self.code.i16x8_eq()
                    self.code.i16x8_sub()
                    self.code.local_set(v_zcnt)
            self.code.local_get(x_ptr)
            self.code.v128_load(1, x_off)
            self.code.i32x4_dot_i16x8_s()
            self.code.local_get(acc_v)
            self.code.i32x4_add()
            self.code.local_set(acc_v)

        def _emit_vec_inner() -> None:
            _emit_half(0, 0, v_acc0)
            _emit_half(8, 16, v_acc1)
            self.code.local_get(w_ptr)
            self.code.op(0x41)
            self.code.i32(16)
            self.code.op(0x6A)
            self.code.local_set(w_ptr)
            self.code.local_get(x_ptr)
            self.code.op(0x41)
            self.code.i32(32)
            self.code.op(0x6A)
            self.code.local_tee(x_ptr)
            self.code.local_get(chunk_end)
            self.code.op(0x49)  # i32.lt_u
            self.code.branch_if(vloop_lbl)

        def _emit_chunk_loop() -> None:
            # vec_rem = (end_ptr - x_ptr) & ~31; step = min_u(2048, vec_rem) (<= 1024 trytes, overflow-free!)
            self.code.local_get(end_ptr)
            self.code.local_get(x_ptr)
            self.code.op(0x6B)  # i32.sub
            self.code.op(0x41)
            self.code.i32(-32)
            self.code.op(0x71)  # i32.and
            self.code.local_set(rem_i32)
            self.code.op(0x41)
            self.code.i32(2048)
            self.code.local_get(rem_i32)
            self.code.local_get(rem_i32)
            self.code.op(0x41)
            self.code.i32(2048)
            self.code.op(0x4B)  # i32.gt_u
            self.code.op(0x1B)  # select(2048, rem, rem > 2048)
            self.code.local_get(x_ptr)
            self.code.op(0x6A)
            self.code.local_set(chunk_end)

            self.code.op(0x41)
            self.code.i32(0)
            self.code.i32x4_splat()
            self.code.local_tee(v_acc0)
            self.code.local_set(v_acc1)
            if count_zeros:
                self.code.local_get(v_zero)
                self.code.local_set(v_zcnt)

            self.code.block("loop", vloop_lbl, _emit_vec_inner)

            self.code.local_get(v_acc0)
            self.code.local_get(v_acc1)
            self.code.i32x4_add()
            self.code.local_set(v_acc0)
            self._emit_v128_i32x4_hsum_add_i64(v_acc0, acc_loc)

            if count_zeros:
                self.code.local_get(v_zcnt)
                self.code.local_get(v_pos1)
                self.code.i32x4_dot_i16x8_s()
                self.code.local_set(v_zcnt)
                self._emit_v128_i32x4_hsum_add_i64(v_zcnt, aux_i64)

            self.code.local_get(end_ptr)
            self.code.local_get(x_ptr)
            self.code.op(0x6B)
            self.code.op(0x41)
            self.code.i32(32)
            self.code.op(0x4F)  # i32.ge_u
            self.code.branch_if(chunk_lbl)

        # Only enter vector chunk loop when at least 16 elements (32 bytes of x) remain
        self.code.local_get(end_ptr)
        self.code.local_get(x_ptr)
        self.code.op(0x6B)
        self.code.op(0x41)
        self.code.i32(32)
        self.code.op(0x4F)
        self.code.if_else(
            lambda: self.code.block("loop", chunk_lbl, _emit_chunk_loop),
            lambda: None,
        )

    def _match_fast_wasm_bitnet2b_loop(
        self,
        child: _NestedLoopNode,
        plan: _NestedLoopPlan,
    ) -> dict[str, object] | None:
        """Recognize 2-bit packed BitNet k-loop (32 trits/i64 word) for WASM SIMD v128."""
        sub_headers = [h for h in plan.loops_by_header if h != child.header and h in child.members]
        if len(sub_headers) != 1:
            return None
        inner = plan.loops_by_header[sub_headers[0]]
        if len(inner.members) != 2:
            return None
        if any(h != inner.header and h in inner.members for h in plan.loops_by_header):
            return None

        hdr_k = self.blocks[child.header]
        if not hdr_k.instructions or hdr_k.instructions[-1].opcode is not Op.TBR3:
            return None
        hdr_k_br = hdr_k.instructions[-1]
        body_k_lbl = hdr_k_br.labels[0]
        if body_k_lbl not in child.members or body_k_lbl in inner.members:
            return None
        ek1 = _classify_structured_target(hdr_k_br.labels[1], None, child)
        ek2 = _classify_structured_target(hdr_k_br.labels[2], None, child)
        if ek1[0] != "break" or ek2[0] != "break" or ek1[1] != ek2[1]:
            return None
        exit_k_tramp_cost = ek1[1]

        # Parse hdr_k: TLOAD(m_k) < bound_reg
        hk_loads: dict[int, int] = {}
        trel_k: AssemblyInstruction | None = None
        for ins in hdr_k.instructions[:-1]:
            if ins.opcode is Op.TLOAD and ins.memory is not None:
                hk_loads[ins.registers[0]] = ins.memory
            elif ins.opcode is Op.TREL and ins.registers[0] == hdr_k_br.registers[0] and ins.immediate == 2:
                trel_k = ins
        if trel_k is None or len(trel_k.registers) != 3:
            return None
        m_k = hk_loads.get(trel_k.registers[1])
        bound_reg = trel_k.registers[2]
        if m_k is None or m_k not in self.ctx.memory_values or m_k in self.ctx.memory_flags:
            return None
        if bound_reg not in self.ctx.registers or bound_reg in self.ctx.register_flags:
            return None

        # Verify no loop-defined register escapes and bound_reg is invariant
        loop_defs: set[int] = set()
        for lbl in child.members:
            for ins in self.blocks[lbl].instructions:
                _, writes = _insn_read_write_regs(ins)
                if bound_reg in writes:
                    return None
                loop_defs.update(writes)
        for blk in self.function.blocks:
            if blk.label in child.members:
                continue
            for ins in blk.instructions:
                reads, _ = _insn_read_write_regs(ins)
                if loop_defs.intersection(reads):
                    return None

        # Parse body_k: word = w[wbase + k]; xbase = k * 32; b = 0; jmp inner.header
        body_k = self.blocks[body_k_lbl]
        if not body_k.instructions or body_k.instructions[-1].opcode is not Op.TJMP:
            return None
        if body_k.instructions[-1].labels[0] != inner.header:
            return None
        bk_consts: dict[int, int] = {}
        bk_loads: dict[int, int] = {}
        bk_tadd: dict[int, tuple[int, int]] = {}
        bk_tmul: dict[int, tuple[int, int]] = {}
        bk_mov: dict[int, int] = {}
        w_ld: AssemblyInstruction | None = None
        m_word: int | None = None
        m_b: int | None = None
        xbase_regs: set[int] = set()
        for ins in body_k.instructions[:-1]:
            op = ins.opcode
            if op is Op.TCONST and isinstance(ins.immediate, int):
                bk_consts[ins.registers[0]] = ins.immediate
            elif op is Op.TLOAD and ins.memory is not None:
                bk_loads[ins.registers[0]] = ins.memory
            elif op is Op.TADD and len(ins.registers) == 3:
                bk_tadd[ins.registers[0]] = (ins.registers[1], ins.registers[2])
            elif op is Op.TMUL and len(ins.registers) == 3:
                d, a, b = ins.registers
                bk_tmul[d] = (a, b)
                if (bk_loads.get(a) == m_k and bk_consts.get(b) == 32) or (
                    bk_loads.get(b) == m_k and bk_consts.get(a) == 32
                ):
                    xbase_regs.add(d)
            elif op is Op.TMOV and len(ins.registers) == 2:
                d, s = ins.registers
                bk_mov[d] = s
                if s in xbase_regs:
                    xbase_regs.add(d)
            elif op is Op.TSLOAD:
                if w_ld is not None:
                    return None
                w_ld = ins
            elif op is Op.TSTORE and ins.memory is not None:
                val_r = ins.registers[1]
                if w_ld is not None and val_r == w_ld.registers[0] and m_word is None:
                    m_word = ins.memory
                elif bk_consts.get(val_r) == 0 and m_b is None:
                    m_b = ins.memory
                else:
                    return None
            else:
                return None
        if w_ld is None or m_word is None or m_b is None or not xbase_regs:
            return None
        if m_word not in self.ctx.memory_values or m_b not in self.ctx.memory_values:
            return None
        if len({m_k, m_word, m_b}) != 3:
            return None
        if self._slice_targets.get(w_ld.registers[1], Ty.I64) is not Ty.I64:
            return None

        # Extract w_base (optional) from w_ld index
        idx_r = w_ld.registers[3]
        w_base_reg: int | None = None
        w_base_mem: int | None = None
        if bk_loads.get(idx_r) == m_k:
            pass
        elif idx_r in bk_tadd:
            a, b = bk_tadd[idx_r]
            base_cand = b if bk_loads.get(a) == m_k else (a if bk_loads.get(b) == m_k else None)
            if base_cand is None:
                return None
            if base_cand in bk_loads:
                w_base_mem = bk_loads[base_cand]
                if w_base_mem not in self.ctx.memory_values or w_base_mem in self.ctx.memory_flags:
                    return None
            elif base_cand not in loop_defs and base_cand not in self.ctx.register_flags:
                w_base_reg = base_cand
            else:
                return None
        else:
            return None

        # Parse inner header (hdr_b): TLOAD(m_b) < 32
        hdr_b = self.blocks[inner.header]
        if not hdr_b.instructions or hdr_b.instructions[-1].opcode is not Op.TBR3:
            return None
        hdr_b_br = hdr_b.instructions[-1]
        body_b_lbl = hdr_b_br.labels[0]
        if body_b_lbl not in inner.members or body_b_lbl == inner.header:
            return None
        eb1 = _classify_structured_target(hdr_b_br.labels[1], None, inner)
        eb2 = _classify_structured_target(hdr_b_br.labels[2], None, inner)
        if eb1[0] != "break" or eb2[0] != "break" or eb1[1] != eb2[1]:
            return None
        exit_b_tramp_cost = eb1[1]
        hb_consts: dict[int, int] = {}
        hb_loads: dict[int, int] = {}
        trel_b: AssemblyInstruction | None = None
        for ins in hdr_b.instructions[:-1]:
            if ins.opcode is Op.TCONST and isinstance(ins.immediate, int):
                hb_consts[ins.registers[0]] = ins.immediate
            elif ins.opcode is Op.TLOAD and ins.memory is not None:
                hb_loads[ins.registers[0]] = ins.memory
            elif ins.opcode is Op.TREL and ins.registers[0] == hdr_b_br.registers[0] and ins.immediate == 2:
                trel_b = ins
            else:
                return None
        if trel_b is None or hb_loads.get(trel_b.registers[1]) != m_b or hb_consts.get(trel_b.registers[2]) != 32:
            return None

        # Parse inner body (body_b)
        body_b = self.blocks[body_b_lbl]
        if not body_b.instructions or body_b.instructions[-1].opcode is not Op.TJMP:
            return None
        if body_b.instructions[-1].labels[0] != inner.header:
            return None
        bb_consts: dict[int, int] = {}
        bb_loads: dict[int, int] = {}
        bb_tadd: dict[int, tuple[int, int]] = {}
        bb_cvt: dict[int, int] = {}
        code_regs: set[int] = set()
        and_regs: set[int] = set()
        shr_reg: int | None = None
        x_ld: AssemblyInstruction | None = None
        tmul: AssemblyInstruction | None = None
        acc_add: AssemblyInstruction | None = None
        m_acc: int | None = None
        stored_word = False
        stored_b = False
        b_inc_reg: int | None = None
        for ins in body_b.instructions[:-1]:
            op = ins.opcode
            if op is Op.TCONST and isinstance(ins.immediate, int):
                bb_consts[ins.registers[0]] = ins.immediate
            elif op is Op.TLOAD and ins.memory is not None:
                bb_loads[ins.registers[0]] = ins.memory
            elif op is Op.TCALL and ins.callee == "i64_and" and len(ins.registers) == 3:
                d, a, b = ins.registers
                if (bb_loads.get(a) == m_word and bb_consts.get(b) == 3) or (
                    bb_loads.get(b) == m_word and bb_consts.get(a) == 3
                ):
                    and_regs.add(d)
                else:
                    return None
            elif op is Op.TCALL and ins.callee == "i64_shr" and len(ins.registers) == 3:
                d, a, b = ins.registers
                if bb_loads.get(a) == m_word and bb_consts.get(b) == 2 and shr_reg is None:
                    shr_reg = d
                else:
                    return None
            elif op is Op.TNDIFF and len(ins.registers) == 3:
                d, a, b = ins.registers
                if a in and_regs and bb_consts.get(b) == 1:
                    code_regs.add(d)
                else:
                    return None
            elif op is Op.TMOV and len(ins.registers) == 2:
                d, s = ins.registers
                if s in code_regs:
                    code_regs.add(d)
                else:
                    return None
            elif op is Op.TADD and len(ins.registers) == 3:
                d, a, b = ins.registers
                bb_tadd[d] = (a, b)
                if tmul is not None and tmul.registers[0] in (a, b):
                    acc_add = ins
                elif (bb_loads.get(a) == m_b and bb_consts.get(b) == 1) or (
                    bb_loads.get(b) == m_b and bb_consts.get(a) == 1
                ):
                    b_inc_reg = d
            elif op is Op.TSLOAD:
                if x_ld is not None:
                    return None
                x_ld = ins
            elif op is Op.TCVT and self.function.type_of(ins.registers[0]) is Ty.I64:
                bb_cvt[ins.registers[0]] = ins.registers[1]
            elif op is Op.TMUL and len(ins.registers) == 3:
                if tmul is not None:
                    return None
                tmul = ins
            elif op is Op.TSTORE and ins.memory is not None:
                mem = ins.memory
                val_r = ins.registers[1]
                if mem == m_word and val_r == shr_reg:
                    stored_word = True
                elif mem == m_b and val_r == b_inc_reg:
                    stored_b = True
                elif acc_add is not None and val_r == acc_add.registers[0] and m_acc is None:
                    m_acc = mem
                else:
                    return None
            else:
                return None

        if (
            x_ld is None
            or tmul is None
            or acc_add is None
            or m_acc is None
            or not stored_word
            or not stored_b
        ):
            return None
        if m_acc in {m_k, m_word, m_b} or m_acc not in self.ctx.memory_values or m_acc in self.ctx.memory_flags:
            return None
        if self._slice_targets.get(x_ld.registers[1], Ty.I64) is not Ty.TRYTE:
            return None
        # Verify x index is xbase + b
        x_idx_pair = bb_tadd.get(x_ld.registers[3])
        if x_idx_pair is None:
            return None
        xa, xb = x_idx_pair
        if not ((xa in xbase_regs and bb_loads.get(xb) == m_b) or (xb in xbase_regs and bb_loads.get(xa) == m_b)):
            return None
        # Verify tmul multiplies code_reg and (optionally converted) x_ld
        m1, m2 = tmul.registers[1], tmul.registers[2]
        m1_raw = bb_cvt.get(m1, m1)
        m2_raw = bb_cvt.get(m2, m2)
        if not ((m1 in code_regs and m2_raw == x_ld.registers[0]) or (m2 in code_regs and m1_raw == x_ld.registers[0])):
            return None
        other_acc = acc_add.registers[2] if acc_add.registers[1] == tmul.registers[0] else acc_add.registers[1]
        if bb_loads.get(other_acc) != m_acc:
            return None

        # Verify latch_k == inner.exit_join increments m_k by 1 and jumps back to child.header
        latch_lbl = inner.exit_join
        if latch_lbl not in child.members:
            return None
        latch_k = self.blocks[latch_lbl]
        if not latch_k.instructions or latch_k.instructions[-1].opcode is not Op.TJMP:
            return None
        if latch_k.instructions[-1].labels[0] != child.header:
            return None
        lk_consts: dict[int, int] = {}
        lk_loads: dict[int, int] = {}
        k_inc_reg: int | None = None
        k_stored = False
        for ins in latch_k.instructions[:-1]:
            if ins.opcode is Op.TCONST and isinstance(ins.immediate, int):
                lk_consts[ins.registers[0]] = ins.immediate
            elif ins.opcode is Op.TLOAD and ins.memory == m_k:
                lk_loads[ins.registers[0]] = m_k
            elif ins.opcode is Op.TADD and len(ins.registers) == 3:
                d, a, b = ins.registers
                if (a in lk_loads and lk_consts.get(b) == 1) or (b in lk_loads and lk_consts.get(a) == 1):
                    k_inc_reg = d
                else:
                    return None
            elif ins.opcode is Op.TSTORE and ins.memory == m_k and ins.registers[1] == k_inc_reg:
                k_stored = True
            else:
                return None
        if not k_stored:
            return None

        # Ensure child.members contains ONLY the verified blocks
        allowed_members = {child.header, body_k_lbl, inner.header, body_b_lbl, latch_lbl} | set(inner.exit_trampolines)
        if not child.members.issubset(allowed_members):
            return None

        w_iter = (
            len(hdr_k.instructions)
            + len(body_k.instructions)
            + 32 * (len(hdr_b.instructions) + len(body_b.instructions))
            + len(hdr_b.instructions)
            + exit_b_tramp_cost
            + len(latch_k.instructions)
        )
        w_exit = len(hdr_k.instructions) + exit_k_tramp_cost
        return {
            "m_k": m_k,
            "m_acc": m_acc,
            "m_word": m_word,
            "m_b": m_b,
            "bound_reg": bound_reg,
            "w_ref": w_ld.registers[1],
            "w_len": w_ld.registers[2],
            "w_base_reg": w_base_reg,
            "w_base_mem": w_base_mem,
            "x_ref": x_ld.registers[1],
            "x_len": x_ld.registers[2],
            "w_iter": w_iter,
            "w_exit": w_exit,
        }

    def _emit_fast_wasm_bitnet2b_loop(self, spec: dict[str, object], exit_lbl: str) -> None:
        """Emit 32-trits/word W3C WASM SIMD v128 kernel for 2-bit packed BitNet with exact fallback."""
        k_loc = self.ctx.memory_values[int(spec["m_k"])]
        acc_loc = self.ctx.memory_values[int(spec["m_acc"])]
        m_word = int(spec["m_word"])
        m_b = int(spec["m_b"])
        word_loc = self.ctx.memory_values[m_word]
        b_loc = self.ctx.memory_values[m_b]
        bnd_loc = self.ctx.registers[int(spec["bound_reg"])]
        wref_loc = self.ctx.registers[int(spec["w_ref"])]
        wlen_loc = self.ctx.registers[int(spec["w_len"])]
        xref_loc = self.ctx.registers[int(spec["x_ref"])]
        xlen_loc = self.ctx.registers[int(spec["x_len"])]
        w_base_reg = spec["w_base_reg"]
        w_base_mem = spec["w_base_mem"]
        w_iter = int(spec["w_iter"])
        w_exit = int(spec["w_exit"])

        w_ptr = self.ctx.fast_i32_base + 0
        x_ptr = self.ctx.fast_i32_base + 1
        end_ptr = self.ctx.fast_i32_base + 2
        chunk_end = self.ctx.fast_i32_base + 3
        rem_i32 = self.ctx.memory_index_i32_local
        saved_cost = self.ctx.fast_i64_base + 0
        aux_i64 = self.ctx.fast_i64_base + 2
        tmp_i64 = self.ctx.scratch_local

        v_acc0 = self.ctx.simd_v128_base + 0
        v_acc1 = self.ctx.simd_v128_base + 1
        v_tmp = self.ctx.simd_v128_base + 2
        v_shuf = self.ctx.simd_v128_base + 3
        v_mul = self.ctx.simd_v128_base + 4
        v_c3 = self.ctx.simd_v128_base + 5
        v_c1 = self.ctx.simd_v128_base + 6

        skip_lbl = f"$b2skip:{exit_lbl}"
        chunk_lbl = f"$b2chunk:{exit_lbl}"
        loop_lbl = f"$b2loop:{exit_lbl}"

        def _get_base() -> None:
            if w_base_reg is not None:
                self.code.local_get(self.ctx.registers[int(w_base_reg)])
            elif w_base_mem is not None:
                self.code.local_get(self.ctx.memory_values[int(w_base_mem)])
            else:
                self.code.op(0x42)
                self.code.i64(0)

        def _emit_unpack_dot(extend_high: bool, x_off: int, acc_v: int) -> None:
            self.code.local_get(v_tmp)
            if extend_high:
                self.code.i16x8_extend_high_i8x16_u()
            else:
                self.code.i16x8_extend_low_i8x16_u()
            self.code.local_get(v_mul)
            self.code.i16x8_mul()
            self.code.op(0x41)
            self.code.i32(6)
            self.code.i16x8_shr_u()
            self.code.local_get(v_c3)
            self.code.v128_and()
            self.code.local_get(v_c1)
            self.code.i16x8_sub()
            self.code.local_get(x_ptr)
            self.code.v128_load(1, x_off)
            self.code.i32x4_dot_i16x8_s()
            self.code.local_get(acc_v)
            self.code.i32x4_add()
            self.code.local_set(acc_v)

        def _emit_guarded_body() -> None:
            # 1. Check 0 <= k < bound_k <= 2^25 and bound_k * 32 <= x_len
            self.code.local_get(k_loc)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)  # k < 0
            self.code.branch_if(skip_lbl)
            self.code.local_get(k_loc)
            self.code.local_get(bnd_loc)
            self.code.op(0x59)  # k >= bound_k
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.op(0x42)
            self.code.i64(1 << 25)
            self.code.op(0x56)  # bound_k >_u 2^25
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.op(0x42)
            self.code.i64(5)
            self.code.op(0x86)  # bound_k << 5 == bound_k * 32
            self.code.local_get(xlen_loc)
            self.code.op(0x55)  # bound_k * 32 > x_len
            self.code.branch_if(skip_lbl)
            # 2. Check 0 <= wbase <= w_len and bound_k <= w_len - wbase
            _get_base()
            self.code.local_set(aux_i64)
            self.code.local_get(aux_i64)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)
            self.code.branch_if(skip_lbl)
            self.code.local_get(aux_i64)
            self.code.local_get(wlen_loc)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.local_get(wlen_loc)
            self.code.local_get(aux_i64)
            self.code.op(0x7D)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)
            # 3. Require |acc| <= 2^60 so accumulation is provably overflow-free
            self.code.local_get(acc_loc)
            self.code.op(0x42)
            self.code.i64(60)
            self.code.op(0x87)
            self.code.op(0x42)
            self.code.i64(1)
            self.code.op(0x7C)
            self.code.op(0x42)
            self.code.i64(1)
            self.code.op(0x56)
            self.code.branch_if(skip_lbl)
            # 4. Exact fuel check: cost = (bound_k - k) * w_iter + w_exit
            self.code.local_get(bnd_loc)
            self.code.local_get(k_loc)
            self.code.op(0x7D)
            self.code.local_set(tmp_i64)
            self.code.local_get(tmp_i64)
            self.code.op(0x42)
            self.code.i64(w_iter)
            self.code.op(0x7E)
            self.code.op(0x42)
            self.code.i64(w_exit)
            self.code.op(0x7C)
            self.code.local_set(saved_cost)
            self.code.local_get(self.ctx.fuel_local)
            self.code.local_get(saved_cost)
            self.code.op(0x54)  # fuel <u cost
            self.code.branch_if(skip_lbl)
            self.code.local_get(self.ctx.fuel_local)
            self.code.local_get(saved_cost)
            self.code.op(0x7D)
            self.code.local_set(self.ctx.fuel_local)

            # 5. Compute linear-memory i32 pointers once: w_ptr (+8/word), x_ptr (+64/word), end_ptr
            self.code.local_get(wref_loc)
            self.code.local_get(aux_i64)
            self.code.local_get(k_loc)
            self.code.op(0x7C)
            self.code.op(0x42)
            self.code.i64(3)
            self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)
            self.code.local_set(w_ptr)

            self.code.local_get(xref_loc)
            self.code.local_get(k_loc)
            self.code.op(0x42)
            self.code.i64(6)
            self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)
            self.code.local_set(x_ptr)

            self.code.local_get(xref_loc)
            self.code.local_get(bnd_loc)
            self.code.op(0x42)
            self.code.i64(6)
            self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)
            self.code.local_set(end_ptr)

            # Hoist SIMD constants once outside loops
            self.code.v128_const(_BITNET2B_SHUF_CONST)
            self.code.local_set(v_shuf)
            self.code.v128_const(_BITNET2B_MUL_CONST)
            self.code.local_set(v_mul)
            self.code.op(0x41)
            self.code.i32(3)
            self.code.i16x8_splat()
            self.code.local_set(v_c3)
            self.code.op(0x41)
            self.code.i32(1)
            self.code.i16x8_splat()
            self.code.local_set(v_c1)

            def _emit_inner() -> None:
                # Low 4 bytes (trits 0..15)
                self.code.local_get(w_ptr)
                self.code.v128_load32_zero(2, 0)
                self.code.local_get(v_shuf)
                self.code.i8x16_swizzle()
                self.code.local_set(v_tmp)
                _emit_unpack_dot(False, 0, v_acc0)
                _emit_unpack_dot(True, 16, v_acc1)
                # High 4 bytes (trits 16..31)
                self.code.local_get(w_ptr)
                self.code.v128_load32_zero(2, 4)
                self.code.local_get(v_shuf)
                self.code.i8x16_swizzle()
                self.code.local_set(v_tmp)
                _emit_unpack_dot(False, 32, v_acc0)
                _emit_unpack_dot(True, 48, v_acc1)

                self.code.local_get(w_ptr)
                self.code.op(0x41)
                self.code.i32(8)
                self.code.op(0x6A)
                self.code.local_set(w_ptr)
                self.code.local_get(x_ptr)
                self.code.op(0x41)
                self.code.i32(64)
                self.code.op(0x6A)
                self.code.local_tee(x_ptr)
                self.code.local_get(chunk_end)
                self.code.op(0x49)
                self.code.branch_if(loop_lbl)

            def _emit_chunks() -> None:
                # Chunks of up to 4096 bytes of x (64 words = 2048 trits)
                self.code.local_get(end_ptr)
                self.code.local_get(x_ptr)
                self.code.op(0x6B)
                self.code.local_set(rem_i32)
                self.code.op(0x41)
                self.code.i32(4096)
                self.code.local_get(rem_i32)
                self.code.local_get(rem_i32)
                self.code.op(0x41)
                self.code.i32(4096)
                self.code.op(0x4B)
                self.code.op(0x1B)
                self.code.local_get(x_ptr)
                self.code.op(0x6A)
                self.code.local_set(chunk_end)

                self.code.op(0x41)
                self.code.i32(0)
                self.code.i32x4_splat()
                self.code.local_tee(v_acc0)
                self.code.local_set(v_acc1)

                self.code.block("loop", loop_lbl, _emit_inner)

                self.code.local_get(v_acc0)
                self.code.local_get(v_acc1)
                self.code.i32x4_add()
                self.code.local_set(v_acc0)
                self._emit_v128_i32x4_hsum_add_i64(v_acc0, acc_loc)

                self.code.local_get(x_ptr)
                self.code.local_get(end_ptr)
                self.code.op(0x49)
                self.code.branch_if(chunk_lbl)

            self.code.block("loop", chunk_lbl, _emit_chunks)

            # Commit exact post-loop state
            self.code.local_get(bnd_loc)
            self.code.local_set(k_loc)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.local_set(word_loc)
            if m_word in self.ctx.memory_flags:
                self.code.op(0x41)
                self.code.i32(1)
                self.code.local_set(self.ctx.memory_flags[m_word])
            self.code.op(0x42)
            self.code.i64(32)
            self.code.local_set(b_loc)
            if m_b in self.ctx.memory_flags:
                self.code.op(0x41)
                self.code.i32(1)
                self.code.local_set(self.ctx.memory_flags[m_b])
            self.code.branch(exit_lbl)

        self.code.block("block", skip_lbl, _emit_guarded_body)

    def _match_fast_wasm_bitnet2b_matvec(
        self,
        child: _NestedLoopNode,
        plan: _NestedLoopPlan,
    ) -> dict[str, object] | None:
        """Recognize 2D BitNet 2-bit MatVec (outer r-loop wrapping 1D k/b-loop) for WASM SIMD v128."""
        sub_headers = [h for h in plan.loops_by_header if h != child.header and h in child.members]
        if len(sub_headers) != 2:
            return None
        # Identify direct child k-loop (contains the other sub-loop)
        k_node: _NestedLoopNode | None = None
        for h in sub_headers:
            cand = plan.loops_by_header[h]
            others = [oh for oh in sub_headers if oh != h and oh in cand.members]
            if len(others) == 1:
                k_node = cand
                break
        if k_node is None:
            return None

        inner_spec = self._match_fast_wasm_bitnet2b_loop(k_node, plan)
        if inner_spec is None:
            return None
        w_base_reg = inner_spec["w_base_reg"]
        w_base_mem = inner_spec["w_base_mem"]
        if w_base_reg is None and w_base_mem is None:
            return None

        hdr_r = self.blocks[child.header]
        if not hdr_r.instructions or hdr_r.instructions[-1].opcode is not Op.TBR3:
            return None
        hdr_r_br = hdr_r.instructions[-1]
        body_r_lbl = hdr_r_br.labels[0]
        if body_r_lbl not in child.members or body_r_lbl in k_node.members:
            return None
        er1 = _classify_structured_target(hdr_r_br.labels[1], None, child)
        er2 = _classify_structured_target(hdr_r_br.labels[2], None, child)
        if er1[0] != "break" or er2[0] != "break" or er1[1] != er2[1]:
            return None
        exit_r_tramp_cost = er1[1]

        # Parse hdr_r: TLOAD(m_r) < rows_reg
        hr_loads: dict[int, int] = {}
        trel_r: AssemblyInstruction | None = None
        for ins in hdr_r.instructions[:-1]:
            if ins.opcode is Op.TLOAD and ins.memory is not None:
                hr_loads[ins.registers[0]] = ins.memory
            elif ins.opcode is Op.TREL and ins.registers[0] == hdr_r_br.registers[0] and ins.immediate == 2:
                trel_r = ins
        if trel_r is None or len(trel_r.registers) != 3:
            return None
        m_r = hr_loads.get(trel_r.registers[1])
        rows_reg = trel_r.registers[2]
        if m_r is None or m_r not in self.ctx.memory_values or m_r in self.ctx.memory_flags:
            return None
        if rows_reg not in self.ctx.registers or rows_reg in self.ctx.register_flags:
            return None

        # Parse body_r: acc = 0; wbase = [w_off +] r * words_reg; k = 0; jmp k_node.header
        body_r = self.blocks[body_r_lbl]
        if not body_r.instructions or body_r.instructions[-1].opcode is not Op.TJMP:
            return None
        if body_r.instructions[-1].labels[0] != k_node.header:
            return None

        m_acc = int(inner_spec["m_acc"])
        m_k = int(inner_spec["m_k"])
        m_word = int(inner_spec["m_word"])
        m_b = int(inner_spec["m_b"])
        words_reg = int(inner_spec["bound_reg"])

        br_consts: dict[int, int] = {}
        br_rvals: set[int] = set()
        br_rw: set[int] = set()
        br_wbase_src: dict[int, int | None] = {}  # reg -> optional w_off_reg
        saw_acc0 = False
        saw_k0 = False
        saw_wbase = False
        w_off_reg: int | None = None

        for ins in body_r.instructions[:-1]:
            op = ins.opcode
            if op is Op.TCONST and isinstance(ins.immediate, int):
                br_consts[ins.registers[0]] = ins.immediate
            elif op is Op.TLOAD and ins.memory == m_r:
                br_rvals.add(ins.registers[0])
            elif op is Op.TSTORE:
                val_r = ins.registers[1]
                if ins.memory == m_acc and br_consts.get(val_r) == 0:
                    saw_acc0 = True
                elif ins.memory == m_k and br_consts.get(val_r) == 0:
                    saw_k0 = True
                elif w_base_mem is not None and ins.memory == int(w_base_mem) and val_r in br_wbase_src:
                    w_off_reg = br_wbase_src[val_r]
                    saw_wbase = True
                else:
                    return None
            elif op is Op.TMUL and len(ins.registers) == 3:
                d, a, b = ins.registers
                if (a in br_rvals and b == words_reg) or (b in br_rvals and a == words_reg):
                    br_rw.add(d)
                    br_wbase_src[d] = None
                    if w_base_reg is not None and d == int(w_base_reg):
                        w_off_reg = None
                        saw_wbase = True
                else:
                    return None
            elif op is Op.TADD and len(ins.registers) == 3:
                d, a, b = ins.registers
                if a in br_rw:
                    br_wbase_src[d] = b
                elif b in br_rw:
                    br_wbase_src[d] = a
                else:
                    return None
                if w_base_reg is not None and d == int(w_base_reg):
                    w_off_reg = br_wbase_src[d]
                    saw_wbase = True
            elif op is Op.TMOV and len(ins.registers) == 2:
                d, s = ins.registers
                if s in br_wbase_src:
                    br_wbase_src[d] = br_wbase_src[s]
                    if w_base_reg is not None and d == int(w_base_reg):
                        w_off_reg = br_wbase_src[d]
                        saw_wbase = True
                else:
                    return None
            else:
                return None

        if not (saw_acc0 and saw_k0 and saw_wbase):
            return None
        if w_off_reg is not None and (w_off_reg not in self.ctx.registers or w_off_reg in self.ctx.register_flags):
            return None

        # Parse latch_r = k_node.exit_join: y[[y_off +] r] = acc; r = r + 1; jmp child.header
        latch_r_lbl = k_node.exit_join
        if latch_r_lbl not in child.members or latch_r_lbl in k_node.members:
            return None
        latch_r = self.blocks[latch_r_lbl]
        if not latch_r.instructions or latch_r.instructions[-1].opcode is not Op.TJMP:
            return None
        if latch_r.instructions[-1].labels[0] != child.header:
            return None

        lr_consts: dict[int, int] = {}
        lr_rvals: set[int] = set()
        lr_accvals: set[int] = set()
        lr_yidx: dict[int, int | None] = {}
        lr_rnext: set[int] = set()
        y_ref: int | None = None
        y_len: int | None = None
        y_off_reg: int | None = None
        saw_store = False
        saw_rinc = False

        for ins in latch_r.instructions[:-1]:
            op = ins.opcode
            if op is Op.TCONST and isinstance(ins.immediate, int):
                lr_consts[ins.registers[0]] = ins.immediate
            elif op is Op.TLOAD and ins.memory == m_r:
                lr_rvals.add(ins.registers[0])
            elif op is Op.TLOAD and ins.memory == m_acc:
                lr_accvals.add(ins.registers[0])
            elif op is Op.TADD and len(ins.registers) == 3:
                d, a, b = ins.registers
                if (a in lr_rvals and lr_consts.get(b) == 1) or (b in lr_rvals and lr_consts.get(a) == 1):
                    lr_rnext.add(d)
                elif a in lr_rvals:
                    lr_yidx[d] = b
                elif b in lr_rvals:
                    lr_yidx[d] = a
                else:
                    return None
            elif op is Op.TSSTORE and len(ins.registers) == 4 and not saw_store:
                s_ref, s_len, s_idx, s_val = ins.registers
                if s_val not in lr_accvals or ins.reference_target is not Ty.I64:
                    return None
                if s_ref not in self.ctx.registers or s_ref in self.ctx.register_flags:
                    return None
                if s_len not in self.ctx.registers or s_len in self.ctx.register_flags:
                    return None
                if s_idx in lr_rvals:
                    y_off_reg = None
                elif s_idx in lr_yidx:
                    y_off_reg = lr_yidx[s_idx]
                    if y_off_reg is not None and (y_off_reg not in self.ctx.registers or y_off_reg in self.ctx.register_flags):
                        return None
                else:
                    return None
                y_ref = s_ref
                y_len = s_len
                saw_store = True
            elif op is Op.TSTORE and ins.memory == m_r and ins.registers[1] in lr_rnext:
                saw_rinc = True
            else:
                return None

        if not (saw_store and saw_rinc and y_ref is not None and y_len is not None):
            return None

        # Verify child.members contains ONLY the verified blocks and no inner regs/mems escape
        allowed = {child.header, body_r_lbl, latch_r_lbl} | set(k_node.members) | set(k_node.exit_trampolines)
        if not child.members.issubset(allowed):
            return None

        loop_defs: set[int] = set()
        invariant_regs = {rows_reg, words_reg, y_ref, y_len, int(inner_spec["w_ref"]), int(inner_spec["w_len"]), int(inner_spec["x_ref"]), int(inner_spec["x_len"])}
        if w_off_reg is not None:
            invariant_regs.add(w_off_reg)
        if y_off_reg is not None:
            invariant_regs.add(y_off_reg)
        for lbl in child.members:
            for ins in self.blocks[lbl].instructions:
                _, writes = _insn_read_write_regs(ins)
                if invariant_regs.intersection(writes):
                    return None
                loop_defs.update(writes)

        inner_mems = {m_acc, m_k, m_word, m_b}
        if w_base_mem is not None:
            inner_mems.add(int(w_base_mem))
        for blk in self.function.blocks:
            if blk.label in child.members:
                continue
            for ins in blk.instructions:
                reads, _ = _insn_read_write_regs(ins)
                if loop_defs.intersection(reads):
                    return None
                if ins.opcode is Op.TLOAD and ins.memory in inner_mems:
                    return None

        fixed_row_cost = (
            len(hdr_r.instructions)
            + len(body_r.instructions)
            + int(inner_spec["w_exit"])
            + len(latch_r.instructions)
        )
        exit_cost = len(hdr_r.instructions) + exit_r_tramp_cost

        return {
            "inner": inner_spec,
            "m_r": m_r,
            "rows_reg": rows_reg,
            "w_off_reg": w_off_reg,
            "y_ref": y_ref,
            "y_len": y_len,
            "y_off_reg": y_off_reg,
            "fixed_row_cost": fixed_row_cost,
            "word_cost": int(inner_spec["w_iter"]),
            "exit_cost": exit_cost,
        }

    def _emit_fast_wasm_bitnet2b_matvec(self, spec: dict[str, object], exit_lbl: str) -> None:
        """Emit 2D 4-row register-blocked W3C WASM SIMD v128 MatVec for 2-bit packed BitNet.

        Hoists guards, exact fuel, constant vectors, and sum(x) out of the row loop; eliminates
        v128.and and i16x8.sub via mul[16384,4096,1024,256] >> 14 + (-sum_x); processes 4 rows
        per x load with 1-row tail and exact scalar fallback.
        """
        inner = spec["inner"]
        assert isinstance(inner, dict)
        r_loc = self.ctx.memory_values[int(spec["m_r"])]
        rows_loc = self.ctx.registers[int(spec["rows_reg"])]
        bnd_loc = self.ctx.registers[int(inner["bound_reg"])]
        wref_loc = self.ctx.registers[int(inner["w_ref"])]
        wlen_loc = self.ctx.registers[int(inner["w_len"])]
        xref_loc = self.ctx.registers[int(inner["x_ref"])]
        xlen_loc = self.ctx.registers[int(inner["x_len"])]
        yref_loc = self.ctx.registers[int(spec["y_ref"])]
        ylen_loc = self.ctx.registers[int(spec["y_len"])]
        w_off_reg = spec["w_off_reg"]
        y_off_reg = spec["y_off_reg"]
        fixed_row_cost = int(spec["fixed_row_cost"])
        word_cost = int(spec["word_cost"])
        exit_cost = int(spec["exit_cost"])

        r0_ptr = self.ctx.fast_i32_base + 0
        r1_ptr = self.ctx.fast_i32_base + 1
        r2_ptr = self.ctx.fast_i32_base + 2
        r3_ptr = self.ctx.fast_i32_base + 3
        x_base = self.ctx.fast_i32_base + 4
        x_ptr = self.ctx.fast_i32_base + 5
        x_end = self.ctx.fast_i32_base + 6
        y_ptr = self.ctx.fast_i32_base + 7
        stride_b = self.ctx.fast_i32_base + 8
        rem_rows = self.ctx.fast_i32_base + 9
        w_off_b = self.ctx.memory_index_i32_local

        saved_cost = self.ctx.fast_i64_base + 0
        sum_x_loc = self.ctx.fast_i64_base + 1
        woff_loc = self.ctx.fast_i64_base + 2
        yoff_loc = self.ctx.fast_i64_base + 3
        nrows_loc = self.ctx.fast_i64_base + 4
        tmp_i64 = self.ctx.scratch_local

        v_acc0 = self.ctx.simd_v128_base + 0
        v_acc1 = self.ctx.simd_v128_base + 1
        v_acc2 = self.ctx.simd_v128_base + 2
        v_acc3 = self.ctx.simd_v128_base + 3
        v_x0 = self.ctx.simd_v128_base + 4
        v_x1 = self.ctx.simd_v128_base + 5
        v_x2 = self.ctx.simd_v128_base + 6
        v_x3 = self.ctx.simd_v128_base + 7
        v_shuf = self.ctx.simd_v128_base + 8
        v_mul14 = self.ctx.simd_v128_base + 9
        v_tmp = self.ctx.simd_v128_base + 10

        skip_lbl = f"$b2mv_skip:{exit_lbl}"
        sumx_lbl = f"$b2mv_sumx:{exit_lbl}"
        row4_lbl = f"$b2mv_row4:{exit_lbl}"
        k4u_lbl = f"$b2mv_k4u:{exit_lbl}"
        k4_lbl = f"$b2mv_k4:{exit_lbl}"
        row1_lbl = f"$b2mv_row1:{exit_lbl}"
        k1_lbl = f"$b2mv_k1:{exit_lbl}"

        def _emit_row_half_dot(row_p: int, w_byte_off: int, vx_lo: int, vx_hi: int, vacc: int) -> None:
            self.code.local_get(row_p)
            self.code.local_get(w_off_b)
            self.code.op(0x6A)  # i32.add
            self.code.v128_load32_zero(0, w_byte_off)
            self.code.local_get(v_shuf)
            self.code.i8x16_swizzle()
            self.code.local_tee(v_tmp)
            self.code.i16x8_extend_low_i8x16_u()
            self.code.local_get(v_mul14)
            self.code.i16x8_mul()
            self.code.op(0x41)
            self.code.i32(14)
            self.code.i16x8_shr_u()
            self.code.local_get(vx_lo)
            self.code.i32x4_dot_i16x8_s()
            self.code.local_get(vacc)
            self.code.i32x4_add()
            self.code.local_set(vacc)

            self.code.local_get(v_tmp)
            self.code.i16x8_extend_high_i8x16_u()
            self.code.local_get(v_mul14)
            self.code.i16x8_mul()
            self.code.op(0x41)
            self.code.i32(14)
            self.code.i16x8_shr_u()
            self.code.local_get(vx_hi)
            self.code.i32x4_dot_i16x8_s()
            self.code.local_get(vacc)
            self.code.i32x4_add()
            self.code.local_set(vacc)

        def _emit_hsum_store_row(vacc: int, y_off_bytes: int) -> None:
            self.code.local_get(y_ptr)
            self.code.local_get(vacc)
            self.code.i32x4_extract_lane(0)
            self.code.local_get(vacc)
            self.code.i32x4_extract_lane(1)
            self.code.op(0x6A)  # i32.add
            self.code.local_get(vacc)
            self.code.i32x4_extract_lane(2)
            self.code.local_get(vacc)
            self.code.i32x4_extract_lane(3)
            self.code.op(0x6A)
            self.code.op(0x6A)
            self.code.op(0xAC)  # i64.extend_i32_s
            self.code.local_get(sum_x_loc)
            self.code.op(0x7D)  # i64.sub
            self.code.op(0x37)  # i64.store align=0 offset=y_off_bytes
            self.code.u32(0)
            self.code.u32(y_off_bytes)

        def _emit_guarded_body() -> None:
            # 1. Check 0 <= r < rows <= 2^20 and 1 <= W <= 32768 and W*32 <= x_len
            self.code.local_get(r_loc)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)  # r < 0
            self.code.branch_if(skip_lbl)
            self.code.local_get(r_loc)
            self.code.local_get(rows_loc)
            self.code.op(0x59)  # r >= rows
            self.code.branch_if(skip_lbl)
            self.code.local_get(rows_loc)
            self.code.op(0x42)
            self.code.i64(1 << 20)
            self.code.op(0x56)  # rows >_u 2^20
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x57)  # W <= 0
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.op(0x42)
            self.code.i64(32768)
            self.code.op(0x56)  # W >_u 32768
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.op(0x42)
            self.code.i64(5)
            self.code.op(0x86)  # W * 32
            self.code.local_get(xlen_loc)
            self.code.op(0x55)  # W * 32 > x_len
            self.code.branch_if(skip_lbl)

            # 2. Check w_off >= 0 and rows * W <= w_len - w_off
            if w_off_reg is not None:
                self.code.local_get(self.ctx.registers[int(w_off_reg)])
                self.code.local_tee(woff_loc)
                self.code.op(0x42)
                self.code.i64(0)
                self.code.op(0x53)
                self.code.branch_if(skip_lbl)
                self.code.local_get(woff_loc)
                self.code.local_get(wlen_loc)
                self.code.op(0x55)
                self.code.branch_if(skip_lbl)
            else:
                self.code.op(0x42)
                self.code.i64(0)
                self.code.local_set(woff_loc)
            self.code.local_get(rows_loc)
            self.code.local_get(bnd_loc)
            self.code.op(0x7E)  # rows * W (<= 2^35, overflow-free)
            self.code.local_get(wlen_loc)
            self.code.local_get(woff_loc)
            self.code.op(0x7D)  # w_len - w_off
            self.code.op(0x55)  # rows * W > w_len - w_off
            self.code.branch_if(skip_lbl)

            # 3. Check y_off >= 0 and rows <= y_len - y_off
            if y_off_reg is not None:
                self.code.local_get(self.ctx.registers[int(y_off_reg)])
                self.code.local_tee(yoff_loc)
                self.code.op(0x42)
                self.code.i64(0)
                self.code.op(0x53)
                self.code.branch_if(skip_lbl)
                self.code.local_get(yoff_loc)
                self.code.local_get(ylen_loc)
                self.code.op(0x55)
                self.code.branch_if(skip_lbl)
            else:
                self.code.op(0x42)
                self.code.i64(0)
                self.code.local_set(yoff_loc)
            self.code.local_get(rows_loc)
            self.code.local_get(ylen_loc)
            self.code.local_get(yoff_loc)
            self.code.op(0x7D)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)

            # 4. Exact fuel check: n_rows = rows - r; cost = n_rows * (W * word_cost + fixed_row_cost) + exit_cost
            self.code.local_get(rows_loc)
            self.code.local_get(r_loc)
            self.code.op(0x7D)
            self.code.local_tee(nrows_loc)
            self.code.local_get(bnd_loc)
            self.code.op(0x42)
            self.code.i64(word_cost)
            self.code.op(0x7E)
            self.code.op(0x42)
            self.code.i64(fixed_row_cost)
            self.code.op(0x7C)
            self.code.op(0x7E)
            self.code.op(0x42)
            self.code.i64(exit_cost)
            self.code.op(0x7C)
            self.code.local_tee(saved_cost)
            self.code.local_get(self.ctx.fuel_local)
            self.code.op(0x56)  # saved_cost >_u fuel
            self.code.branch_if(skip_lbl)

            # 5. Compute pointers & check no overlap between y and w/x
            # r0_ptr = wref + (w_off + r * W) * 8
            self.code.local_get(wref_loc)
            self.code.local_get(woff_loc)
            self.code.local_get(r_loc)
            self.code.local_get(bnd_loc)
            self.code.op(0x7E)
            self.code.op(0x7C)
            self.code.op(0x42)
            self.code.i64(3)
            self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)  # i32.wrap_i64
            self.code.local_set(r0_ptr)

            # x_base = xref, x_end = xref + W * 64
            self.code.local_get(xref_loc)
            self.code.op(0xA7)
            self.code.local_tee(x_base)
            self.code.local_get(bnd_loc)
            self.code.op(0xA7)
            self.code.op(0x41)
            self.code.i32(6)
            self.code.op(0x74)  # W * 64
            self.code.op(0x6A)
            self.code.local_set(x_end)

            # y_ptr = yref + (y_off + r) * 8
            self.code.local_get(yref_loc)
            self.code.local_get(yoff_loc)
            self.code.local_get(r_loc)
            self.code.op(0x7C)
            self.code.op(0x42)
            self.code.i64(3)
            self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)
            self.code.local_set(y_ptr)

            # Non-aliasing: reject if [y_ptr, y_end) overlaps [x_base, x_end) or [r0_ptr, w_end)
            # y_end -> r1_ptr temporarily, w_end -> r2_ptr temporarily
            self.code.local_get(y_ptr)
            self.code.local_get(nrows_loc)
            self.code.op(0xA7)
            self.code.op(0x41)
            self.code.i32(3)
            self.code.op(0x74)
            self.code.op(0x6A)
            self.code.local_set(r1_ptr)  # y_end

            # overlap(y, x) iff y_ptr <_u x_end && x_base <_u y_end
            self.code.local_get(y_ptr)
            self.code.local_get(x_end)
            self.code.op(0x49)  # i32.lt_u
            self.code.local_get(x_base)
            self.code.local_get(r1_ptr)
            self.code.op(0x49)
            self.code.op(0x71)  # i32.and
            self.code.branch_if(skip_lbl)

            # stride_b = W * 8; w_end = r0_ptr + n_rows * stride_b
            self.code.local_get(bnd_loc)
            self.code.op(0xA7)
            self.code.op(0x41)
            self.code.i32(3)
            self.code.op(0x74)
            self.code.local_tee(stride_b)
            self.code.local_get(nrows_loc)
            self.code.op(0xA7)
            self.code.op(0x6C)  # i32.mul
            self.code.local_get(r0_ptr)
            self.code.op(0x6A)
            self.code.local_set(r2_ptr)  # w_end

            self.code.local_get(y_ptr)
            self.code.local_get(r2_ptr)
            self.code.op(0x49)
            self.code.local_get(r0_ptr)
            self.code.local_get(r1_ptr)
            self.code.op(0x49)
            self.code.op(0x71)
            self.code.branch_if(skip_lbl)

            # All guards passed! Deduct exact fuel
            self.code.local_get(self.ctx.fuel_local)
            self.code.local_get(saved_cost)
            self.code.op(0x7D)
            self.code.local_set(self.ctx.fuel_local)

            # 6. Precompute sum_x = sum(x_q[0..32*W-1]) ONCE via i32x4.dot_i16x8_s with ones
            self.code.op(0x41)
            self.code.i32(0)
            self.code.i32x4_splat()
            self.code.local_set(v_acc0)
            self.code.op(0x41)
            self.code.i32(1)
            self.code.i16x8_splat()
            self.code.local_set(v_tmp)  # ones
            self.code.local_get(x_base)
            self.code.local_set(x_ptr)

            def _emit_sumx_loop() -> None:
                for x_off in (0, 16, 32, 48):
                    self.code.local_get(x_ptr)
                    self.code.v128_load(0, x_off)
                    self.code.local_get(v_tmp)
                    self.code.i32x4_dot_i16x8_s()
                    self.code.local_get(v_acc0)
                    self.code.i32x4_add()
                    self.code.local_set(v_acc0)
                self.code.local_get(x_ptr)
                self.code.op(0x41)
                self.code.i32(64)
                self.code.op(0x6A)
                self.code.local_tee(x_ptr)
                self.code.local_get(x_end)
                self.code.op(0x49)
                self.code.branch_if(sumx_lbl)

            self.code.block("loop", sumx_lbl, _emit_sumx_loop)
            self.code.local_get(v_acc0)
            self.code.i32x4_extract_lane(0)
            self.code.local_get(v_acc0)
            self.code.i32x4_extract_lane(1)
            self.code.op(0x6A)
            self.code.local_get(v_acc0)
            self.code.i32x4_extract_lane(2)
            self.code.local_get(v_acc0)
            self.code.i32x4_extract_lane(3)
            self.code.op(0x6A)
            self.code.op(0x6A)
            self.code.op(0xAC)  # i64.extend_i32_s
            self.code.local_set(sum_x_loc)

            # Hoist unpack constants ONCE for entire matrix (ZERO v128.and, ZERO i16x8.sub!)
            self.code.v128_const(_BITNET2B_SHUF_CONST)
            self.code.local_set(v_shuf)
            self.code.v128_const(_BITNET2B_MUL14_CONST)
            self.code.local_set(v_mul14)

            self.code.local_get(nrows_loc)
            self.code.op(0xA7)
            self.code.local_set(rem_rows)

            # 7. 4-row register-blocked loop
            def _emit_row4_body() -> None:
                self.code.local_get(r0_ptr)
                self.code.local_get(stride_b)
                self.code.op(0x6A)
                self.code.local_tee(r1_ptr)
                self.code.local_get(stride_b)
                self.code.op(0x6A)
                self.code.local_tee(r2_ptr)
                self.code.local_get(stride_b)
                self.code.op(0x6A)
                self.code.local_set(r3_ptr)

                self.code.op(0x41)
                self.code.i32(0)
                self.code.i32x4_splat()
                self.code.local_tee(v_acc0)
                self.code.local_tee(v_acc1)
                self.code.local_tee(v_acc2)
                self.code.local_set(v_acc3)

                self.code.local_get(x_base)
                self.code.local_set(x_ptr)
                self.code.op(0x41)
                self.code.i32(0)
                self.code.local_set(w_off_b)

                def _emit_k4_chunk() -> None:
                    # Load x[0..31] (4 x v128) ONCE for all 4 rows
                    self.code.local_get(x_ptr)
                    self.code.v128_load(0, 0)
                    self.code.local_set(v_x0)
                    self.code.local_get(x_ptr)
                    self.code.v128_load(0, 16)
                    self.code.local_set(v_x1)
                    self.code.local_get(x_ptr)
                    self.code.v128_load(0, 32)
                    self.code.local_set(v_x2)
                    self.code.local_get(x_ptr)
                    self.code.v128_load(0, 48)
                    self.code.local_set(v_x3)

                    for rp, va in ((r0_ptr, v_acc0), (r1_ptr, v_acc1), (r2_ptr, v_acc2), (r3_ptr, v_acc3)):
                        _emit_row_half_dot(rp, 0, v_x0, v_x1, va)
                        _emit_row_half_dot(rp, 4, v_x2, v_x3, va)

                    self.code.local_get(w_off_b)
                    self.code.op(0x41)
                    self.code.i32(8)
                    self.code.op(0x6A)
                    self.code.local_set(w_off_b)
                    self.code.local_get(x_ptr)
                    self.code.op(0x41)
                    self.code.i32(64)
                    self.code.op(0x6A)
                    self.code.local_set(x_ptr)

                def _emit_k4u_body() -> None:
                    _emit_k4_chunk()
                    _emit_k4_chunk()
                    self.code.local_get(x_ptr)
                    self.code.op(0x41)
                    self.code.i32(128)
                    self.code.op(0x6A)
                    self.code.local_get(x_end)
                    self.code.op(0x4D)  # x_ptr+128 <=_u x_end
                    self.code.branch_if(k4u_lbl)

                def _emit_k4_body() -> None:
                    _emit_k4_chunk()
                    self.code.local_get(x_ptr)
                    self.code.local_get(x_end)
                    self.code.op(0x49)
                    self.code.branch_if(k4_lbl)

                # v1.8.0: unroll two 32-trit chunks while at least 64 activations remain.
                self.code.local_get(x_ptr)
                self.code.op(0x41)
                self.code.i32(128)
                self.code.op(0x6A)
                self.code.local_get(x_end)
                self.code.op(0x4D)
                self.code.if_else(
                    lambda: self.code.block("loop", k4u_lbl, _emit_k4u_body),
                    lambda: None,
                )
                self.code.local_get(x_ptr)
                self.code.local_get(x_end)
                self.code.op(0x49)
                self.code.if_else(
                    lambda: self.code.block("loop", k4_lbl, _emit_k4_body),
                    lambda: None,
                )

                _emit_hsum_store_row(v_acc0, 0)
                _emit_hsum_store_row(v_acc1, 8)
                _emit_hsum_store_row(v_acc2, 16)
                _emit_hsum_store_row(v_acc3, 24)

                self.code.local_get(r3_ptr)
                self.code.local_get(stride_b)
                self.code.op(0x6A)
                self.code.local_set(r0_ptr)
                self.code.local_get(y_ptr)
                self.code.op(0x41)
                self.code.i32(32)
                self.code.op(0x6A)
                self.code.local_set(y_ptr)
                self.code.local_get(rem_rows)
                self.code.op(0x41)
                self.code.i32(4)
                self.code.op(0x6B)
                self.code.local_tee(rem_rows)
                self.code.op(0x41)
                self.code.i32(4)
                self.code.op(0x4F)  # rem_rows >=_u 4
                self.code.branch_if(row4_lbl)

            self.code.local_get(rem_rows)
            self.code.op(0x41)
            self.code.i32(4)
            self.code.op(0x4F)
            self.code.if_else(
                lambda: self.code.block("loop", row4_lbl, _emit_row4_body),
                lambda: None,
            )

            # 8. 1-row tail loop for remaining 0..3 rows
            def _emit_row1_body() -> None:
                self.code.op(0x41)
                self.code.i32(0)
                self.code.i32x4_splat()
                self.code.local_set(v_acc0)
                self.code.local_get(x_base)
                self.code.local_set(x_ptr)
                self.code.op(0x41)
                self.code.i32(0)
                self.code.local_set(w_off_b)

                def _emit_k1_body() -> None:
                    self.code.local_get(x_ptr)
                    self.code.v128_load(0, 0)
                    self.code.local_set(v_x0)
                    self.code.local_get(x_ptr)
                    self.code.v128_load(0, 16)
                    self.code.local_set(v_x1)
                    _emit_row_half_dot(r0_ptr, 0, v_x0, v_x1, v_acc0)
                    self.code.local_get(x_ptr)
                    self.code.v128_load(0, 32)
                    self.code.local_set(v_x2)
                    self.code.local_get(x_ptr)
                    self.code.v128_load(0, 48)
                    self.code.local_set(v_x3)
                    _emit_row_half_dot(r0_ptr, 4, v_x2, v_x3, v_acc0)

                    self.code.local_get(w_off_b)
                    self.code.op(0x41)
                    self.code.i32(8)
                    self.code.op(0x6A)
                    self.code.local_set(w_off_b)
                    self.code.local_get(x_ptr)
                    self.code.op(0x41)
                    self.code.i32(64)
                    self.code.op(0x6A)
                    self.code.local_tee(x_ptr)
                    self.code.local_get(x_end)
                    self.code.op(0x49)
                    self.code.branch_if(k1_lbl)

                self.code.block("loop", k1_lbl, _emit_k1_body)
                _emit_hsum_store_row(v_acc0, 0)

                self.code.local_get(r0_ptr)
                self.code.local_get(stride_b)
                self.code.op(0x6A)
                self.code.local_set(r0_ptr)
                self.code.local_get(y_ptr)
                self.code.op(0x41)
                self.code.i32(8)
                self.code.op(0x6A)
                self.code.local_set(y_ptr)
                self.code.local_get(rem_rows)
                self.code.op(0x41)
                self.code.i32(1)
                self.code.op(0x6B)
                self.code.local_tee(rem_rows)
                self.code.branch_if(row1_lbl)

            self.code.local_get(rem_rows)
            self.code.if_else(
                lambda: self.code.block("loop", row1_lbl, _emit_row1_body),
                lambda: None,
            )

            # Commit m_r = rows and jump to outer loop exit
            self.code.local_get(rows_loc)
            self.code.local_set(r_loc)
            self.code.branch(exit_lbl)

        self.code.block("block", skip_lbl, _emit_guarded_body)

    def _match_fast_wasm_f64_dot_loop(
        self,
        child: _NestedLoopNode,
        plan: _NestedLoopPlan,
    ) -> dict[str, object] | None:
        """Recognize 2-block inner f64 dot loop: acc += a[[ba+]i] * b[[bb+]i] (incl. v*v) for WASM f64x2."""
        if len(child.members) != 2:
            return None
        if any(h != child.header and h in child.members for h in plan.loops_by_header):
            return None
        hdr = self.blocks[child.header]
        if not hdr.instructions or hdr.instructions[-1].opcode is not Op.TBR3:
            return None
        br = hdr.instructions[-1]
        body_lbl = br.labels[0]
        if body_lbl not in child.members or body_lbl == child.header:
            return None
        e1 = _classify_structured_target(br.labels[1], None, child)
        e2 = _classify_structured_target(br.labels[2], None, child)
        if e1[0] != "break" or e2[0] != "break" or e1[1] != e2[1]:
            return None
        exit_tramp_cost = e1[1]

        # Parse hdr: TLOAD(m_i) < bound_reg
        h_loads: dict[int, int] = {}
        trel: AssemblyInstruction | None = None
        for ins in hdr.instructions[:-1]:
            if ins.opcode is Op.TLOAD and ins.memory is not None:
                h_loads[ins.registers[0]] = ins.memory
            elif ins.opcode is Op.TREL and ins.registers[0] == br.registers[0] and ins.immediate == 2:
                trel = ins
        if trel is None or len(trel.registers) != 3:
            return None
        m_i = h_loads.get(trel.registers[1])
        bound_reg = trel.registers[2]
        if m_i is None or m_i not in self.ctx.memory_values or m_i in self.ctx.memory_flags:
            return None
        if bound_reg not in self.ctx.registers or bound_reg in self.ctx.register_flags:
            return None
        if self.function.type_of(bound_reg) is not Ty.I64:
            return None

        body = self.blocks[body_lbl]
        if not body.instructions or body.instructions[-1].opcode is not Op.TJMP:
            return None
        if body.instructions[-1].labels[0] != child.header:
            return None

        # Verify no loop-defined register escapes & bound_reg is invariant
        loop_defs: set[int] = set()
        for lbl in child.members:
            for ins in self.blocks[lbl].instructions:
                _, writes = _insn_read_write_regs(ins)
                if bound_reg in writes:
                    return None
                loop_defs.update(writes)
        for blk in self.function.blocks:
            if blk.label in child.members:
                continue
            for ins in blk.instructions:
                reads, _ = _insn_read_write_regs(ins)
                if loop_defs.intersection(reads):
                    return None

        b_consts: dict[int, int] = {}
        b_loads: dict[int, int] = {}
        b_tadd: dict[int, tuple[int, int]] = {}
        b_mov: dict[int, int] = {}
        b_sloads: dict[int, AssemblyInstruction] = {}
        mul_ins: AssemblyInstruction | None = None
        acc_add: AssemblyInstruction | None = None
        m_acc: int | None = None
        i_inc_reg: int | None = None
        saw_acc_store = False
        saw_i_store = False

        for ins in body.instructions[:-1]:
            op = ins.opcode
            if op is Op.TCONST and isinstance(ins.immediate, int):
                b_consts[ins.registers[0]] = ins.immediate
            elif op is Op.TLOAD and ins.memory is not None:
                b_loads[ins.registers[0]] = ins.memory
            elif op is Op.TMOV and len(ins.registers) == 2:
                b_mov[ins.registers[0]] = ins.registers[1]
            elif op is Op.TSLOAD and len(ins.registers) == 4:
                if ins.reference_target is not Ty.F64:
                    return None
                b_sloads[ins.registers[0]] = ins
            elif op is Op.TMUL and len(ins.registers) == 3:
                if mul_ins is not None or self.function.type_of(ins.registers[0]) is not Ty.F64:
                    return None
                mul_ins = ins
            elif op is Op.TADD and len(ins.registers) == 3:
                d, a, b = ins.registers
                ty_d = self.function.type_of(d)
                if ty_d is Ty.F64:
                    if acc_add is not None:
                        return None
                    acc_add = ins
                elif ty_d is Ty.I64:
                    if (b_loads.get(a) == m_i and b_consts.get(b) == 1) or (b_loads.get(b) == m_i and b_consts.get(a) == 1):
                        i_inc_reg = d
                    else:
                        b_tadd[d] = (a, b)
                else:
                    return None
            elif op is Op.TSTORE and ins.memory is not None:
                val_r = ins.registers[1]
                if ins.memory == m_i and val_r == i_inc_reg:
                    saw_i_store = True
                elif acc_add is not None and val_r == acc_add.registers[0]:
                    if m_acc is not None and m_acc != ins.memory:
                        return None
                    m_acc = ins.memory
                    saw_acc_store = True
                else:
                    return None
            else:
                return None

        if not (mul_ins is not None and acc_add is not None and saw_acc_store and saw_i_store and m_acc is not None):
            return None
        if m_acc == m_i or m_acc not in self.ctx.memory_values or m_acc in self.ctx.memory_flags:
            return None

        aa, ab = acc_add.registers[1], acc_add.registers[2]
        mul_dst = mul_ins.registers[0]
        if not ((b_loads.get(aa) == m_acc and ab == mul_dst) or (b_loads.get(ab) == m_acc and aa == mul_dst)):
            return None

        def _unwrap_mov(r: int) -> int:
            while r in b_mov:
                r = b_mov[r]
            return r

        def _resolve_f64_load(r: int) -> tuple[int, int, int | None, int | None] | None:
            r = _unwrap_mov(r)
            ld = b_sloads.get(r)
            if ld is None:
                return None
            _, s_ref, s_len, s_idx = ld.registers
            if s_ref not in self.ctx.registers or s_ref in self.ctx.register_flags:
                return None
            if s_len not in self.ctx.registers or s_len in self.ctx.register_flags:
                return None
            if s_ref in loop_defs or s_len in loop_defs:
                return None
            if b_loads.get(s_idx) == m_i:
                return s_ref, s_len, None, None
            if s_idx in b_tadd:
                x1, x2 = b_tadd[s_idx]
                if b_loads.get(x1) == m_i:
                    other = x2
                elif b_loads.get(x2) == m_i:
                    other = x1
                else:
                    return None
                if other in b_loads:
                    bm = b_loads[other]
                    if bm == m_i or bm == m_acc or bm not in self.ctx.memory_values or bm in self.ctx.memory_flags:
                        return None
                    return s_ref, s_len, None, bm
                if other in self.ctx.registers and other not in self.ctx.register_flags and other not in loop_defs:
                    return s_ref, s_len, other, None
            return None

        res_a = _resolve_f64_load(mul_ins.registers[1])
        res_b = _resolve_f64_load(mul_ins.registers[2])
        if res_a is None or res_b is None:
            return None

        return {
            "m_i": m_i,
            "m_acc": m_acc,
            "bound_reg": bound_reg,
            "a_ref": res_a[0],
            "a_len": res_a[1],
            "a_base_reg": res_a[2],
            "a_base_mem": res_a[3],
            "b_ref": res_b[0],
            "b_len": res_b[1],
            "b_base_reg": res_b[2],
            "b_base_mem": res_b[3],
            "w_iter": len(hdr.instructions) + len(body.instructions),
            "w_exit": len(hdr.instructions) + exit_tramp_cost,
        }

    def _emit_fast_wasm_f64_dot_loop(self, spec: dict[str, object], exit_lbl: str) -> None:
        """Emit 4-wide unrolled WASM SIMD f64x2 dot-product kernel with exact fuel and scalar fallback."""
        i_loc = self.ctx.memory_values[int(spec["m_i"])]
        acc_loc = self.ctx.memory_values[int(spec["m_acc"])]
        bnd_loc = self.ctx.registers[int(spec["bound_reg"])]
        aref_loc = self.ctx.registers[int(spec["a_ref"])]
        alen_loc = self.ctx.registers[int(spec["a_len"])]
        bref_loc = self.ctx.registers[int(spec["b_ref"])]
        blen_loc = self.ctx.registers[int(spec["b_len"])]
        w_iter = int(spec["w_iter"])
        w_exit = int(spec["w_exit"])

        a_ptr = self.ctx.fast_i32_base + 0
        b_ptr = self.ctx.fast_i32_base + 1
        rem_i32 = self.ctx.fast_i32_base + 2
        saved_cost = self.ctx.fast_i64_base + 0
        ba_i64 = self.ctx.fast_i64_base + 1
        bb_i64 = self.ctx.fast_i64_base + 2
        n_i64 = self.ctx.fast_i64_base + 3

        v_acc0 = self.ctx.simd_v128_base + 0
        v_acc1 = self.ctx.simd_v128_base + 1

        skip_lbl = f"$f64dot_skip:{exit_lbl}"
        v4_lbl = f"$f64dot_v4:{exit_lbl}"
        tail_lbl = f"$f64dot_tail:{exit_lbl}"

        def _load_base(reg_k: str, mem_k: str, dst_loc: int) -> None:
            r = spec[reg_k]
            m = spec[mem_k]
            if r is not None:
                self.code.local_get(self.ctx.registers[int(r)])
            elif m is not None:
                self.code.local_get(self.ctx.memory_values[int(m)])
            else:
                self.code.op(0x42)
                self.code.i64(0)
            self.code.local_set(dst_loc)

        def _emit_guarded() -> None:
            self.code.local_get(i_loc)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)
            self.code.branch_if(skip_lbl)
            self.code.local_get(i_loc)
            self.code.local_get(bnd_loc)
            self.code.op(0x59)
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.op(0x42)
            self.code.i64(1 << 25)
            self.code.op(0x56)
            self.code.branch_if(skip_lbl)

            _load_base("a_base_reg", "a_base_mem", ba_i64)
            self.code.local_get(ba_i64)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)
            self.code.branch_if(skip_lbl)
            self.code.local_get(ba_i64)
            self.code.local_get(alen_loc)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.local_get(alen_loc)
            self.code.local_get(ba_i64)
            self.code.op(0x7D)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)

            _load_base("b_base_reg", "b_base_mem", bb_i64)
            self.code.local_get(bb_i64)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)
            self.code.branch_if(skip_lbl)
            self.code.local_get(bb_i64)
            self.code.local_get(blen_loc)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.local_get(blen_loc)
            self.code.local_get(bb_i64)
            self.code.op(0x7D)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)

            self.code.local_get(bnd_loc)
            self.code.local_get(i_loc)
            self.code.op(0x7D)
            self.code.local_tee(n_i64)
            self.code.op(0x42)
            self.code.i64(w_iter)
            self.code.op(0x7E)
            self.code.op(0x42)
            self.code.i64(w_exit)
            self.code.op(0x7C)
            self.code.local_tee(saved_cost)
            self.code.local_get(self.ctx.fuel_local)
            self.code.op(0x56)
            self.code.branch_if(skip_lbl)
            self.code.local_get(self.ctx.fuel_local)
            self.code.local_get(saved_cost)
            self.code.op(0x7D)
            self.code.local_set(self.ctx.fuel_local)

            self.code.local_get(aref_loc)
            self.code.local_get(ba_i64)
            self.code.local_get(i_loc)
            self.code.op(0x7C)
            self.code.op(0x42)
            self.code.i64(3)
            self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)
            self.code.local_set(a_ptr)

            self.code.local_get(bref_loc)
            self.code.local_get(bb_i64)
            self.code.local_get(i_loc)
            self.code.op(0x7C)
            self.code.op(0x42)
            self.code.i64(3)
            self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)
            self.code.local_set(b_ptr)

            self.code.local_get(n_i64)
            self.code.op(0xA7)
            self.code.local_set(rem_i32)

            self.code.v128_const(b"\x00" * 16)
            self.code.local_tee(v_acc0)
            self.code.local_set(v_acc1)

            def _emit_v4() -> None:
                self.code.local_get(a_ptr)
                self.code.v128_load(0, 0)
                self.code.local_get(b_ptr)
                self.code.v128_load(0, 0)
                self.code.f64x2_mul()
                self.code.local_get(v_acc0)
                self.code.f64x2_add()
                self.code.local_set(v_acc0)

                self.code.local_get(a_ptr)
                self.code.v128_load(0, 16)
                self.code.local_get(b_ptr)
                self.code.v128_load(0, 16)
                self.code.f64x2_mul()
                self.code.local_get(v_acc1)
                self.code.f64x2_add()
                self.code.local_set(v_acc1)

                self.code.local_get(a_ptr)
                self.code.op(0x41)
                self.code.i32(32)
                self.code.op(0x6A)
                self.code.local_set(a_ptr)
                self.code.local_get(b_ptr)
                self.code.op(0x41)
                self.code.i32(32)
                self.code.op(0x6A)
                self.code.local_set(b_ptr)
                self.code.local_get(rem_i32)
                self.code.op(0x41)
                self.code.i32(4)
                self.code.op(0x6B)
                self.code.local_tee(rem_i32)
                self.code.op(0x41)
                self.code.i32(4)
                self.code.op(0x4F)
                self.code.branch_if(v4_lbl)

            self.code.local_get(rem_i32)
            self.code.op(0x41)
            self.code.i32(4)
            self.code.op(0x4F)
            self.code.if_else(lambda: self.code.block("loop", v4_lbl, _emit_v4), lambda: None)

            def _emit_v2() -> None:
                self.code.local_get(a_ptr)
                self.code.v128_load(0, 0)
                self.code.local_get(b_ptr)
                self.code.v128_load(0, 0)
                self.code.f64x2_mul()
                self.code.local_get(v_acc0)
                self.code.f64x2_add()
                self.code.local_set(v_acc0)
                self.code.local_get(a_ptr)
                self.code.op(0x41)
                self.code.i32(16)
                self.code.op(0x6A)
                self.code.local_set(a_ptr)
                self.code.local_get(b_ptr)
                self.code.op(0x41)
                self.code.i32(16)
                self.code.op(0x6A)
                self.code.local_set(b_ptr)
                self.code.local_get(rem_i32)
                self.code.op(0x41)
                self.code.i32(2)
                self.code.op(0x6B)
                self.code.local_set(rem_i32)

            self.code.local_get(rem_i32)
            self.code.op(0x41)
            self.code.i32(2)
            self.code.op(0x4F)
            self.code.if_else(_emit_v2, lambda: None)

            self.code.local_get(v_acc0)
            self.code.local_get(v_acc1)
            self.code.f64x2_add()
            self.code.local_tee(v_acc0)
            self.code.f64x2_extract_lane(0)
            self.code.local_get(v_acc0)
            self.code.f64x2_extract_lane(1)
            self.code.op(0xA0)
            self.code.local_get(acc_loc)
            self.code.op(0xBF)
            self.code.op(0xA0)
            self.code.op(0xBD)
            self.code.local_set(acc_loc)

            def _emit_tail() -> None:
                self.code.local_get(acc_loc)
                self.code.op(0xBF)
                self.code.local_get(a_ptr)
                self.code.op(0x2B)
                self.code.u32(0)
                self.code.u32(0)
                self.code.local_get(b_ptr)
                self.code.op(0x2B)
                self.code.u32(0)
                self.code.u32(0)
                self.code.op(0xA2)
                self.code.op(0xA0)
                self.code.op(0xBD)
                self.code.local_set(acc_loc)
                self.code.local_get(a_ptr)
                self.code.op(0x41)
                self.code.i32(8)
                self.code.op(0x6A)
                self.code.local_set(a_ptr)
                self.code.local_get(b_ptr)
                self.code.op(0x41)
                self.code.i32(8)
                self.code.op(0x6A)
                self.code.local_set(b_ptr)
                self.code.local_get(rem_i32)
                self.code.op(0x41)
                self.code.i32(1)
                self.code.op(0x6B)
                self.code.local_tee(rem_i32)
                self.code.branch_if(tail_lbl)

            self.code.local_get(rem_i32)
            self.code.if_else(lambda: self.code.block("loop", tail_lbl, _emit_tail), lambda: None)

            self.code.local_get(bnd_loc)
            self.code.local_set(i_loc)
            self.code.branch(exit_lbl)

        self.code.block("block", skip_lbl, _emit_guarded)

    def _match_fast_wasm_f64_axpy_loop(
        self,
        child: _NestedLoopNode,
        plan: _NestedLoopPlan,
    ) -> dict[str, object] | None:
        """Recognize 2-block inner f64 AXPY loop: out[[bo+]i] = out[[bo+]i] + c * v[[bv+]i] for WASM f64x2."""
        if len(child.members) != 2:
            return None
        if any(h != child.header and h in child.members for h in plan.loops_by_header):
            return None
        hdr = self.blocks[child.header]
        if not hdr.instructions or hdr.instructions[-1].opcode is not Op.TBR3:
            return None
        br = hdr.instructions[-1]
        body_lbl = br.labels[0]
        if body_lbl not in child.members or body_lbl == child.header:
            return None
        e1 = _classify_structured_target(br.labels[1], None, child)
        e2 = _classify_structured_target(br.labels[2], None, child)
        if e1[0] != "break" or e2[0] != "break" or e1[1] != e2[1]:
            return None
        exit_tramp_cost = e1[1]

        h_loads: dict[int, int] = {}
        trel: AssemblyInstruction | None = None
        for ins in hdr.instructions[:-1]:
            if ins.opcode is Op.TLOAD and ins.memory is not None:
                h_loads[ins.registers[0]] = ins.memory
            elif ins.opcode is Op.TREL and ins.registers[0] == br.registers[0] and ins.immediate == 2:
                trel = ins
        if trel is None or len(trel.registers) != 3:
            return None
        m_i = h_loads.get(trel.registers[1])
        bound_reg = trel.registers[2]
        if m_i is None or m_i not in self.ctx.memory_values or m_i in self.ctx.memory_flags:
            return None
        if bound_reg not in self.ctx.registers or bound_reg in self.ctx.register_flags:
            return None
        if self.function.type_of(bound_reg) is not Ty.I64:
            return None

        body = self.blocks[body_lbl]
        if not body.instructions or body.instructions[-1].opcode is not Op.TJMP:
            return None
        if body.instructions[-1].labels[0] != child.header:
            return None

        loop_defs: set[int] = set()
        for lbl in child.members:
            for ins in self.blocks[lbl].instructions:
                _, writes = _insn_read_write_regs(ins)
                if bound_reg in writes:
                    return None
                loop_defs.update(writes)
        for blk in self.function.blocks:
            if blk.label in child.members:
                continue
            for ins in blk.instructions:
                reads, _ = _insn_read_write_regs(ins)
                if loop_defs.intersection(reads):
                    return None

        b_consts: dict[int, int] = {}
        b_loads: dict[int, int] = {}
        b_tadd: dict[int, tuple[int, int]] = {}
        b_mov: dict[int, int] = {}
        b_sloads: dict[int, AssemblyInstruction] = {}
        mul_ins: AssemblyInstruction | None = None
        add_ins: AssemblyInstruction | None = None
        st_ins: AssemblyInstruction | None = None
        i_inc_reg: int | None = None
        saw_i_store = False

        for ins in body.instructions[:-1]:
            op = ins.opcode
            if op is Op.TCONST and isinstance(ins.immediate, int):
                b_consts[ins.registers[0]] = ins.immediate
            elif op is Op.TLOAD and ins.memory is not None:
                b_loads[ins.registers[0]] = ins.memory
            elif op is Op.TMOV and len(ins.registers) == 2:
                b_mov[ins.registers[0]] = ins.registers[1]
            elif op is Op.TSLOAD and len(ins.registers) == 4:
                if ins.reference_target is not Ty.F64:
                    return None
                b_sloads[ins.registers[0]] = ins
            elif op is Op.TMUL and len(ins.registers) == 3:
                if mul_ins is not None or self.function.type_of(ins.registers[0]) is not Ty.F64:
                    return None
                mul_ins = ins
            elif op is Op.TADD and len(ins.registers) == 3:
                d, a, b = ins.registers
                ty_d = self.function.type_of(d)
                if ty_d is Ty.F64:
                    if add_ins is not None:
                        return None
                    add_ins = ins
                elif ty_d is Ty.I64:
                    if (b_loads.get(a) == m_i and b_consts.get(b) == 1) or (b_loads.get(b) == m_i and b_consts.get(a) == 1):
                        i_inc_reg = d
                    else:
                        b_tadd[d] = (a, b)
                else:
                    return None
            elif op is Op.TSSTORE and len(ins.registers) == 4:
                if st_ins is not None or ins.reference_target is not Ty.F64:
                    return None
                st_ins = ins
            elif op is Op.TSTORE and ins.memory == m_i and ins.registers[1] == i_inc_reg:
                saw_i_store = True
            else:
                return None

        if not (mul_ins is not None and add_ins is not None and st_ins is not None and saw_i_store):
            return None
        o_ref, o_len, o_idx_st, st_val = st_ins.registers
        if st_val != add_ins.registers[0]:
            return None

        def _unwrap_mov(r: int) -> int:
            while r in b_mov:
                r = b_mov[r]
            return r

        def _resolve_idx_base(idx_r: int) -> tuple[bool, int | None, int | None]:
            if b_loads.get(idx_r) == m_i:
                return True, None, None
            if idx_r in b_tadd:
                x1, x2 = b_tadd[idx_r]
                if b_loads.get(x1) == m_i:
                    other = x2
                elif b_loads.get(x2) == m_i:
                    other = x1
                else:
                    return False, None, None
                if other in b_loads:
                    bm = b_loads[other]
                    if bm == m_i or bm not in self.ctx.memory_values or bm in self.ctx.memory_flags:
                        return False, None, None
                    return True, None, bm
                if other in self.ctx.registers and other not in self.ctx.register_flags and other not in loop_defs:
                    return True, other, None
            return False, None, None

        a1, a2 = _unwrap_mov(add_ins.registers[1]), _unwrap_mov(add_ins.registers[2])
        mul_dst = mul_ins.registers[0]
        if a1 == mul_dst and a2 in b_sloads:
            o_ld = b_sloads[a2]
        elif a2 == mul_dst and a1 in b_sloads:
            o_ld = b_sloads[a1]
        else:
            return None
        if o_ld.registers[1] != o_ref or o_ld.registers[2] != o_len:
            return None
        ok_o1, ob_r1, ob_m1 = _resolve_idx_base(o_idx_st)
        ok_o2, ob_r2, ob_m2 = _resolve_idx_base(o_ld.registers[3])
        if not (ok_o1 and ok_o2 and ob_r1 == ob_r2 and ob_m1 == ob_m2):
            return None

        m1, m2 = _unwrap_mov(mul_ins.registers[1]), _unwrap_mov(mul_ins.registers[2])
        if m1 in b_sloads and m2 not in loop_defs:
            v_ld, c_reg = b_sloads[m1], m2
        elif m2 in b_sloads and m1 not in loop_defs:
            v_ld, c_reg = b_sloads[m2], m1
        else:
            return None
        if c_reg not in self.ctx.registers or c_reg in self.ctx.register_flags or self.function.type_of(c_reg) is not Ty.F64:
            return None

        _, v_ref, v_len, v_idx = v_ld.registers
        ok_v, vb_r, vb_m = _resolve_idx_base(v_idx)
        if not ok_v:
            return None
        for req in (o_ref, o_len, v_ref, v_len):
            if req not in self.ctx.registers or req in self.ctx.register_flags or req in loop_defs:
                return None

        return {
            "m_i": m_i,
            "bound_reg": bound_reg,
            "c_reg": c_reg,
            "o_ref": o_ref,
            "o_len": o_len,
            "o_base_reg": ob_r1,
            "o_base_mem": ob_m1,
            "v_ref": v_ref,
            "v_len": v_len,
            "v_base_reg": vb_r,
            "v_base_mem": vb_m,
            "w_iter": len(hdr.instructions) + len(body.instructions),
            "w_exit": len(hdr.instructions) + exit_tramp_cost,
        }

    def _emit_fast_wasm_f64_axpy_loop(self, spec: dict[str, object], exit_lbl: str) -> None:
        """Emit 4-wide unrolled WASM SIMD f64x2 AXPY kernel with exact fuel and scalar fallback."""
        i_loc = self.ctx.memory_values[int(spec["m_i"])]
        bnd_loc = self.ctx.registers[int(spec["bound_reg"])]
        c_loc = self.ctx.registers[int(spec["c_reg"])]
        oref_loc = self.ctx.registers[int(spec["o_ref"])]
        olen_loc = self.ctx.registers[int(spec["o_len"])]
        vref_loc = self.ctx.registers[int(spec["v_ref"])]
        vlen_loc = self.ctx.registers[int(spec["v_len"])]
        w_iter = int(spec["w_iter"])
        w_exit = int(spec["w_exit"])

        o_ptr = self.ctx.fast_i32_base + 0
        v_ptr = self.ctx.fast_i32_base + 1
        rem_i32 = self.ctx.fast_i32_base + 2
        o_end = self.ctx.fast_i32_base + 3
        v_end = self.ctx.fast_i32_base + 4
        saved_cost = self.ctx.fast_i64_base + 0
        bo_i64 = self.ctx.fast_i64_base + 1
        bv_i64 = self.ctx.fast_i64_base + 2
        n_i64 = self.ctx.fast_i64_base + 3

        v_c = self.ctx.simd_v128_base + 0

        skip_lbl = f"$f64axpy_skip:{exit_lbl}"
        v4_lbl = f"$f64axpy_v4:{exit_lbl}"
        tail_lbl = f"$f64axpy_tail:{exit_lbl}"

        def _load_base(reg_k: str, mem_k: str, dst_loc: int) -> None:
            r = spec[reg_k]
            m = spec[mem_k]
            if r is not None:
                self.code.local_get(self.ctx.registers[int(r)])
            elif m is not None:
                self.code.local_get(self.ctx.memory_values[int(m)])
            else:
                self.code.op(0x42)
                self.code.i64(0)
            self.code.local_set(dst_loc)

        def _emit_guarded() -> None:
            self.code.local_get(i_loc)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)
            self.code.branch_if(skip_lbl)
            self.code.local_get(i_loc)
            self.code.local_get(bnd_loc)
            self.code.op(0x59)
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.op(0x42)
            self.code.i64(1 << 25)
            self.code.op(0x56)
            self.code.branch_if(skip_lbl)

            _load_base("o_base_reg", "o_base_mem", bo_i64)
            self.code.local_get(bo_i64)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)
            self.code.branch_if(skip_lbl)
            self.code.local_get(bo_i64)
            self.code.local_get(olen_loc)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.local_get(olen_loc)
            self.code.local_get(bo_i64)
            self.code.op(0x7D)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)

            _load_base("v_base_reg", "v_base_mem", bv_i64)
            self.code.local_get(bv_i64)
            self.code.op(0x42)
            self.code.i64(0)
            self.code.op(0x53)
            self.code.branch_if(skip_lbl)
            self.code.local_get(bv_i64)
            self.code.local_get(vlen_loc)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)
            self.code.local_get(bnd_loc)
            self.code.local_get(vlen_loc)
            self.code.local_get(bv_i64)
            self.code.op(0x7D)
            self.code.op(0x55)
            self.code.branch_if(skip_lbl)

            self.code.local_get(bnd_loc)
            self.code.local_get(i_loc)
            self.code.op(0x7D)
            self.code.local_tee(n_i64)
            self.code.op(0x42)
            self.code.i64(w_iter)
            self.code.op(0x7E)
            self.code.op(0x42)
            self.code.i64(w_exit)
            self.code.op(0x7C)
            self.code.local_tee(saved_cost)
            self.code.local_get(self.ctx.fuel_local)
            self.code.op(0x56)
            self.code.branch_if(skip_lbl)

            self.code.local_get(oref_loc)
            self.code.local_get(bo_i64)
            self.code.local_get(i_loc)
            self.code.op(0x7C)
            self.code.op(0x42)
            self.code.i64(3)
            self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)
            self.code.local_set(o_ptr)

            self.code.local_get(vref_loc)
            self.code.local_get(bv_i64)
            self.code.local_get(i_loc)
            self.code.op(0x7C)
            self.code.op(0x42)
            self.code.i64(3)
            self.code.op(0x86)
            self.code.op(0x7C)
            self.code.op(0xA7)
            self.code.local_set(v_ptr)

            self.code.local_get(n_i64)
            self.code.op(0xA7)
            self.code.local_set(rem_i32)

            self.code.local_get(o_ptr)
            self.code.local_get(rem_i32)
            self.code.op(0x41)
            self.code.i32(3)
            self.code.op(0x74)
            self.code.op(0x6A)
            self.code.local_set(o_end)
            self.code.local_get(v_ptr)
            self.code.local_get(rem_i32)
            self.code.op(0x41)
            self.code.i32(3)
            self.code.op(0x74)
            self.code.op(0x6A)
            self.code.local_set(v_end)
            self.code.local_get(o_ptr)
            self.code.local_get(v_ptr)
            self.code.op(0x47)
            self.code.local_get(o_ptr)
            self.code.local_get(v_end)
            self.code.op(0x49)
            self.code.local_get(v_ptr)
            self.code.local_get(o_end)
            self.code.op(0x49)
            self.code.op(0x71)
            self.code.op(0x71)
            self.code.branch_if(skip_lbl)

            self.code.local_get(self.ctx.fuel_local)
            self.code.local_get(saved_cost)
            self.code.op(0x7D)
            self.code.local_set(self.ctx.fuel_local)

            self.code.local_get(c_loc)
            self.code.op(0xBF)
            self.code.f64x2_splat()
            self.code.local_set(v_c)

            def _emit_v4() -> None:
                for off in (0, 16):
                    self.code.local_get(o_ptr)
                    self.code.local_get(o_ptr)
                    self.code.v128_load(0, off)
                    self.code.local_get(v_ptr)
                    self.code.v128_load(0, off)
                    self.code.local_get(v_c)
                    self.code.f64x2_mul()
                    self.code.f64x2_add()
                    self.code.v128_store(0, off)
                self.code.local_get(o_ptr)
                self.code.op(0x41)
                self.code.i32(32)
                self.code.op(0x6A)
                self.code.local_set(o_ptr)
                self.code.local_get(v_ptr)
                self.code.op(0x41)
                self.code.i32(32)
                self.code.op(0x6A)
                self.code.local_set(v_ptr)
                self.code.local_get(rem_i32)
                self.code.op(0x41)
                self.code.i32(4)
                self.code.op(0x6B)
                self.code.local_tee(rem_i32)
                self.code.op(0x41)
                self.code.i32(4)
                self.code.op(0x4F)
                self.code.branch_if(v4_lbl)

            self.code.local_get(rem_i32)
            self.code.op(0x41)
            self.code.i32(4)
            self.code.op(0x4F)
            self.code.if_else(lambda: self.code.block("loop", v4_lbl, _emit_v4), lambda: None)

            def _emit_v2() -> None:
                self.code.local_get(o_ptr)
                self.code.local_get(o_ptr)
                self.code.v128_load(0, 0)
                self.code.local_get(v_ptr)
                self.code.v128_load(0, 0)
                self.code.local_get(v_c)
                self.code.f64x2_mul()
                self.code.f64x2_add()
                self.code.v128_store(0, 0)
                self.code.local_get(o_ptr)
                self.code.op(0x41)
                self.code.i32(16)
                self.code.op(0x6A)
                self.code.local_set(o_ptr)
                self.code.local_get(v_ptr)
                self.code.op(0x41)
                self.code.i32(16)
                self.code.op(0x6A)
                self.code.local_set(v_ptr)
                self.code.local_get(rem_i32)
                self.code.op(0x41)
                self.code.i32(2)
                self.code.op(0x6B)
                self.code.local_set(rem_i32)

            self.code.local_get(rem_i32)
            self.code.op(0x41)
            self.code.i32(2)
            self.code.op(0x4F)
            self.code.if_else(_emit_v2, lambda: None)

            def _emit_tail() -> None:
                self.code.local_get(o_ptr)
                self.code.local_get(o_ptr)
                self.code.op(0x2B)
                self.code.u32(0)
                self.code.u32(0)
                self.code.local_get(v_ptr)
                self.code.op(0x2B)
                self.code.u32(0)
                self.code.u32(0)
                self.code.local_get(c_loc)
                self.code.op(0xBF)
                self.code.op(0xA2)
                self.code.op(0xA0)
                self.code.op(0x39)
                self.code.u32(0)
                self.code.u32(0)
                self.code.local_get(o_ptr)
                self.code.op(0x41)
                self.code.i32(8)
                self.code.op(0x6A)
                self.code.local_set(o_ptr)
                self.code.local_get(v_ptr)
                self.code.op(0x41)
                self.code.i32(8)
                self.code.op(0x6A)
                self.code.local_set(v_ptr)
                self.code.local_get(rem_i32)
                self.code.op(0x41)
                self.code.i32(1)
                self.code.op(0x6B)
                self.code.local_tee(rem_i32)
                self.code.branch_if(tail_lbl)

            self.code.local_get(rem_i32)
            self.code.if_else(lambda: self.code.block("loop", tail_lbl, _emit_tail), lambda: None)

            self.code.local_get(bnd_loc)
            self.code.local_set(i_loc)
            self.code.branch(exit_lbl)

        self.code.block("block", skip_lbl, _emit_guarded)

    def _emit_condition_path(
        self,
        start: str,
        stop: str,
        plan: _LoopPlan,
        active: set[str],
    ) -> None:
        if start == stop:
            return
        if start in active:
            raise WasmUnsupportedControlFlow("condition path contains a cycle")
        active = set(active)
        active.add(start)
        if start not in plan.condition_blocks:
            raise WasmUnsupportedControlFlow(
                f"condition path enters unexpected block '{start}'"
            )
        block = self.blocks[start]
        self._emit_block_nonterminators(block, include_terminator_fuel=True)
        term = block.instructions[-1]
        if term.opcode is Op.TJMP:
            self._emit_condition_path(term.labels[0], stop, plan, active)
            return
        if term.opcode is Op.TBR3:
            region = plan.condition_blocks
            pdom = _postdominators(region, stop, self.ctx.cfg)
            arms = term.labels
            common = set(pdom[arms[0]])
            common.intersection_update(pdom[arms[1]])
            common.intersection_update(pdom[arms[2]])
            candidates = common - {start}
            if not candidates:
                raise WasmUnsupportedControlFlow(
                    f"TBR3 in '{start}' has no verified convergence point"
                )
            join = max(candidates, key=lambda item: len(pdom[item]))

            def arm(target: str) -> Callable[[], None]:
                return lambda: self._emit_condition_path(target, join, plan, active)

            self._emit_if3(term.registers[0], arm(arms[0]), arm(arms[1]), arm(arms[2]))
            if join != stop:
                self._emit_condition_path(join, stop, plan, active)
            return
        raise WasmUnsupportedControlFlow("conditional region contains a non-branch terminator")

    def _reachable_from(self, start: str) -> set[str]:
        visited: set[str] = set()
        pending = [start]
        while pending:
            item = pending.pop()
            if item in visited:
                continue
            visited.add(item)
            pending.extend(self.ctx.cfg.nodes[item].successors - visited)
        return visited

    def _emit_dispatcher(self, blocks: set[str], start: str) -> None:
        if start not in blocks:
            raise WasmUnsupportedControlFlow(f"dispatcher start block '{start}' is absent")
        ordered = [block.label for block in self.function.blocks if block.label in blocks]
        if not ordered:
            raise WasmUnsupportedControlFlow("dispatcher has no reachable blocks")
        for label in ordered:
            for target in _targets(self.blocks[label]):
                if target not in blocks:
                    raise WasmUnsupportedControlFlow(
                        f"dispatcher edge from '{label}' escapes its verified region to '{target}'"
                    )
        self.code.op(0x41)
        self.code.data.extend(_sleb(ordered.index(start)))
        self.code.local_set(self.ctx.pc_local)

        def dispatch_loop() -> None:
            def invalid_region() -> None:
                def nested_cases(index: int) -> None:
                    if index < 0:
                        self.code.local_get(self.ctx.pc_local)
                        names = [f"$case:{label}" for label in ordered]
                        self.code.branch_table(names, "$dispatch:invalid")
                        return
                    label = ordered[index]
                    self.code.block("block", f"$case:{label}", lambda: nested_cases(index - 1))
                    self._emit_dispatch_case(label, ordered)

                nested_cases(len(ordered) - 1)

            self.code.block("block", "$dispatch:invalid", invalid_region)
            self.code.op(0x00)  # invalid program counter

        self.code.block("loop", "$dispatch:loop", dispatch_loop)

    def _emit_dispatch_case(self, label: str, ordered: list[str]) -> None:
        block = self.blocks[label]
        self._emit_block_nonterminators(block, include_terminator_fuel=True)
        term = block.instructions[-1]
        if term.opcode is Op.TRET:
            self._emit_return_group(term)
            return
        if term.opcode is Op.TJMP:
            self._set_program_counter(term.labels[0], ordered)
            self.code.branch("$dispatch:loop")
            return
        if term.opcode is Op.TBR3:
            def set_target(target: str) -> Callable[[], None]:
                return lambda: self._set_program_counter(target, ordered)

            self._emit_if3(
                term.registers[0],
                set_target(term.labels[0]),
                set_target(term.labels[1]),
                set_target(term.labels[2]),
            )
            self.code.branch("$dispatch:loop")
            return
        raise WasmUnsupportedControlFlow(f"dispatcher block '{label}' has unsupported terminator")

    def _set_program_counter(self, target: str, ordered: list[str]) -> None:
        try:
            index = ordered.index(target)
        except ValueError as error:
            raise WasmUnsupportedControlFlow(
                f"dispatcher target '{target}' is outside its block set"
            ) from error
        self.code.op(0x41)
        self.code.data.extend(_sleb(index))
        self.code.local_set(self.ctx.pc_local)


def _emit_set_fuel() -> bytes:
    code = _Code()
    code.local_get(0)
    code.op(0x42)
    code.i64(0)
    code.op(0x53)  # i64.lt_s
    code.if_else(lambda: code.op(0x00), lambda: None)
    code.local_get(0)
    code.global_set(0)
    code.op(0x41)
    code.data.extend(_sleb(0))
    code.global_set(1)
    code.op(0x0B)
    return b"\x00" + bytes(code.data)  # local declaration vector is empty


def _emit_reset_fuel(instruction_limit: int) -> bytes:
    code = _Code()
    code.op(0x42)
    code.i64(instruction_limit)
    code.global_set(0)
    for global_index in (1, 2, 3, 4):
        code.op(0x41)
        code.i32(0)
        code.global_set(global_index)
    code.op(0x0B)
    return b"\x00" + bytes(code.data)


def _emit_global_getter(global_index: int) -> bytes:
    code = _Code()
    code.global_get(global_index)
    code.op(0x0B)
    return b"\x00" + bytes(code.data)


def _boundary_type(type_name: Ty) -> int:
    return _VAL_F64 if type_name is Ty.F64 else _VAL_I64


def _emit_export_wrapper(
    function_index: int,
    function: AssemblyFunction,
    *,
    heap_base: int | None = None,
    allow_packed_slices: bool = False,
) -> bytes:
    code = _Code()
    for global_index in (2, 3, 4):
        code.op(0x41)
        code.i32(0)
        code.global_set(global_index)
    if heap_base is not None:
        slice_params = _slice_pairs(function, allow_packed_slices=allow_packed_slices)
        for position, parameter in enumerate(function.parameters):
            if parameter.register in slice_params:
                code.local_get(position)
                code.global_get(_HEAP_BASE_GLOBAL)
                code.op(0xAD)  # i64.extend_i32_u
                code.op(0x54)  # i64.lt_u
                code.if_else(lambda: code.op(0x00), lambda: None)
    for position, parameter in enumerate(function.parameters):
        code.local_get(position)
        if parameter.type is Ty.F64:
            code.op(0xBD)  # i64.reinterpret_f64: host f64 -> internal bits
    code.op(0x10)
    code.u32(function_index)
    results = function.result_types
    if not any(item is Ty.F64 for item in results):
        code.op(0x0B)
        return b"\x00" + bytes(code.data)
    first_scratch = len(function.parameters)
    for offset in reversed(range(len(results))):
        code.local_set(first_scratch + offset)
    for offset, result_type in enumerate(results):
        code.local_get(first_scratch + offset)
        if result_type is Ty.F64:
            code.op(0xBF)  # f64.reinterpret_i64
    code.op(0x0B)
    return _vector((_uleb(len(results)) + bytes((_VAL_I64,)),)) + bytes(code.data)


def _emit_tryte_minmax_helper() -> bytes:
    """Private helper __s3_tryte_minmax(a: i64, b: i64, is_max: i32) -> i64."""
    code = _Code()
    code.op(0x42)
    code.i64(0)
    code.local_set(3)  # res = 0
    code.op(0x42)
    code.i64(1)
    code.local_set(4)  # p = 1
    code.op(0x41)
    code.i32(0)
    code.local_set(7)  # k = 0

    def _extract_balanced_trit(val_local: int, trit_local: int) -> None:
        code.local_get(val_local)
        code.op(0x42)
        code.i64(3)
        code.op(0x81)  # i64.rem_s
        code.local_set(trit_local)
        code.local_get(trit_local)
        code.op(0x42)
        code.i64(2)
        code.op(0x51)
        code.if_else(
            lambda: (code.op(0x42), code.i64(-1), code.local_set(trit_local)),
            lambda: (
                code.local_get(trit_local),
                code.op(0x42),
                code.i64(-2),
                code.op(0x51),
                code.if_else(
                    lambda: (code.op(0x42), code.i64(1), code.local_set(trit_local)),
                    lambda: None,
                ),
            ),
        )
        code.local_get(val_local)
        code.local_get(trit_local)
        code.op(0x7D)  # i64.sub
        code.op(0x42)
        code.i64(3)
        code.op(0x7F)  # i64.div_s
        code.local_set(val_local)

    def _loop_body() -> None:
        code.local_get(7)
        code.op(0x41)
        code.i32(6)
        code.op(0x4E)  # i32.ge_s
        code.branch_if("$tm_done")
        _extract_balanced_trit(0, 5)
        _extract_balanced_trit(1, 6)
        code.local_get(2)
        code.if_else(
            lambda: (
                code.local_get(5),
                code.local_get(6),
                code.local_get(5),
                code.local_get(6),
                code.op(0x55),  # i64.gt_s
                code.op(0x1B),
            ),
            lambda: (
                code.local_get(5),
                code.local_get(6),
                code.local_get(5),
                code.local_get(6),
                code.op(0x53),  # i64.lt_s
                code.op(0x1B),
            ),
            result_type=_VAL_I64,
        )
        code.local_get(4)
        code.op(0x7E)
        code.local_get(3)
        code.op(0x7C)
        code.local_set(3)
        code.local_get(4)
        code.op(0x42)
        code.i64(3)
        code.op(0x7E)
        code.local_set(4)
        code.local_get(7)
        code.op(0x41)
        code.i32(1)
        code.op(0x6A)
        code.local_set(7)
        code.branch("$tm_loop")

    code.block("block", "$tm_done", lambda: code.block("loop", "$tm_loop", _loop_body))
    code.local_get(3)
    code.op(0x0B)
    locals_payload = _vector((_uleb(4) + bytes((_VAL_I64,)), _uleb(1) + bytes((_VAL_I32,))))
    return locals_payload + bytes(code.data)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _resolve_buffer_function(
    program: AssemblyProgram,
    function_name: str | None,
    encoding: str,
    *,
    param_prefix: str,
    label: str,
) -> tuple[AssemblyFunction, int] | None:
    if encoding not in {"i32", "i64"}:
        raise ValueError(f"{param_prefix}_encoding must be 'i32' or 'i64'")
    if function_name is None:
        if encoding != "i64":
            raise ValueError(
                f"{param_prefix}_encoding is only meaningful with {param_prefix}_function"
            )
        return None
    if not isinstance(function_name, str):
        raise TypeError(f"{param_prefix}_function must be a function name or None")
    if not function_name:
        raise ValueError(f"{param_prefix}_function must not be empty")
    function = next(
        (item for item in program.functions if item.name == function_name), None
    )
    if function is None:
        raise WasmCoreError(f"{label} function '{function_name}' does not exist")
    if any(item.type not in {Ty.TRIT, Ty.TRYTE, Ty.I64} for item in function.parameters) or any(
        item not in {Ty.TRIT, Ty.TRYTE, Ty.I64} for item in function.result_types
    ):
        raise WasmUnsupportedType(
            f"{label} cells support trit, tryte and i64; use the direct export for f64 and slices"
        )
    if encoding == "i32" and (
        any(item.type is Ty.I64 for item in function.parameters)
        or any(item is Ty.I64 for item in function.result_types)
    ):
        raise WasmUnsupportedType(
            f"{label} i32 encoding supports only trit and tryte cells"
        )
    return function, (4 if encoding == "i32" else 8)


def _plan_buffer_region(
    start_offset: int,
    cell_bytes: int,
    input_bytes: int,
    output_bytes: int,
    label: str,
) -> tuple[int, int, int, int]:
    input_offset = _align_up(start_offset, cell_bytes)
    output_offset = _align_up(input_offset + input_bytes, cell_bytes)
    end_offset = output_offset + output_bytes
    if end_offset > (1 << 32):
        raise WasmUnsupportedType(
            f"{label} ABI regions exceed the wasm32 linear-memory address space"
        )
    required_pages = max(1, (end_offset + _WASM_PAGE_SIZE - 1) // _WASM_PAGE_SIZE)
    if required_pages > _WASM32_MAX_PAGES:
        raise WasmUnsupportedType(
            f"{label} ABI requires {required_pages} pages, exceeding wasm32"
        )
    if input_offset < start_offset:
        raise WasmCoreError(f"{label} input overlaps preceding memory")
    if input_offset + input_bytes > output_offset:
        raise WasmCoreError(f"{label} input and output regions overlap")
    return input_offset, output_offset, end_offset, required_pages


def _plan_fixed_buffer_abi(
    program: AssemblyProgram,
    memory_layout: _ProgramMemoryLayout,
    function_name: str | None,
    encoding: str,
    start_offset: int | None = None,
) -> _FixedBufferPlan | None:
    resolved = _resolve_buffer_function(
        program,
        function_name,
        encoding,
        param_prefix="fixed_buffer",
        label="fixed-buffer",
    )
    if resolved is None:
        return None
    function, cell_bytes = resolved
    export_name = f"s3_fixed_buffer_v1__{function.name}"
    collisions = {"memory", export_name}.intersection(item.name for item in program.functions)
    if collisions:
        raise WasmCoreError(
            f"function name '{sorted(collisions)[0]}' is reserved by the fixed-buffer ABI"
        )

    effective_start = (
        memory_layout.activation_arena_bytes if start_offset is None else start_offset
    )
    input_cells = len(function.parameters)
    output_cells = len(function.result_types)
    input_bytes = input_cells * cell_bytes
    output_bytes = output_cells * cell_bytes
    input_offset, output_offset, end_offset, required_pages = _plan_buffer_region(
        effective_start,
        cell_bytes,
        input_bytes,
        output_bytes,
        "fixed-buffer",
    )
    memory_pages = max(memory_layout.pages, required_pages)
    memory_bytes = memory_pages * _WASM_PAGE_SIZE
    if end_offset > memory_bytes:
        raise WasmCoreError("fixed-buffer regions exceed the fixed memory limit")

    abi = FixedBufferABI(
        identifier="s3-fixed-buffer",
        version=1,
        function=function.name,
        export_name=export_name,
        memory_export="memory",
        cell_bytes=cell_bytes,
        cell_encoding=f"signed-{encoding}-little-endian",
        input_offset=input_offset,
        input_cells=input_cells,
        input_bytes=input_bytes,
        input_types=tuple(item.type.value for item in function.parameters),
        output_offset=output_offset,
        output_cells=output_cells,
        output_bytes=output_bytes,
        output_types=tuple(item.value for item in function.result_types),
        activation_arena_bytes=memory_layout.activation_arena_bytes,
        memory_bytes=memory_bytes,
    )
    return _FixedBufferPlan(abi, function, memory_pages, end_offset)


def _plan_batch_buffer_abi(
    program: AssemblyProgram,
    memory_layout: _ProgramMemoryLayout,
    function_name: str | None,
    encoding: str,
    max_batch_size: int,
    start_offset: int,
    base_pages: int,
) -> _BatchBufferPlan | None:
    if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int):
        raise TypeError("max_batch_size must be an integer")
    if max_batch_size <= 0:
        raise ValueError("max_batch_size must be positive")
    resolved = _resolve_buffer_function(
        program,
        function_name,
        encoding,
        param_prefix="batch_buffer",
        label="batch-buffer",
    )
    if resolved is None:
        return None
    function, cell_bytes = resolved
    export_name = f"s3_batch_buffer_v1__{function.name}"
    collisions = {"memory", export_name}.intersection(item.name for item in program.functions)
    if collisions:
        raise WasmCoreError(
            f"function name '{sorted(collisions)[0]}' is reserved by the batch-buffer ABI"
        )

    input_stride_cells = len(function.parameters)
    output_stride_cells = len(function.result_types)
    input_stride_bytes = input_stride_cells * cell_bytes
    output_stride_bytes = output_stride_cells * cell_bytes
    input_offset, output_offset, end_offset, required_pages = _plan_buffer_region(
        start_offset,
        cell_bytes,
        input_stride_bytes * max_batch_size,
        output_stride_bytes * max_batch_size,
        "batch-buffer",
    )
    memory_pages = max(base_pages, required_pages)
    memory_bytes = memory_pages * _WASM_PAGE_SIZE
    if end_offset > memory_bytes:
        raise WasmCoreError("batch-buffer regions exceed the fixed memory limit")

    abi = BatchBufferABI(
        identifier="s3-batch-buffer",
        version=1,
        function=function.name,
        export_name=export_name,
        memory_export="memory",
        cell_bytes=cell_bytes,
        cell_encoding=f"signed-{encoding}-little-endian",
        max_batch_size=max_batch_size,
        input_offset=input_offset,
        input_stride_cells=input_stride_cells,
        input_stride_bytes=input_stride_bytes,
        input_types=tuple(item.type.value for item in function.parameters),
        output_offset=output_offset,
        output_stride_cells=output_stride_cells,
        output_stride_bytes=output_stride_bytes,
        output_types=tuple(item.value for item in function.result_types),
        activation_arena_bytes=memory_layout.activation_arena_bytes,
        memory_bytes=memory_bytes,
    )
    return _BatchBufferPlan(abi, function, memory_pages, end_offset)


def _fixed_buffer_range(type_name: Ty) -> tuple[int, int] | None:
    if type_name is Ty.TRIT:
        return TRIT_MIN, TRIT_MAX
    if type_name is Ty.TRYTE:
        return TRYTE_MIN, TRYTE_MAX
    return None


def _emit_buffer_cell_load(
    code: _Code,
    base_local: int | None,
    fixed_offset: int,
    item_offset: int,
    cell_bytes: int,
) -> None:
    if base_local is None:
        code.op(0x41)
        code.i32(fixed_offset)
        mem_offset = 0
    else:
        code.local_get(base_local)
        mem_offset = item_offset
    code.op(0x28 if cell_bytes == 4 else 0x29)
    code.u32(2 if cell_bytes == 4 else 3)
    code.u32(mem_offset)
    if cell_bytes == 4:
        code.op(0xAC)  # i64.extend_i32_s


def _emit_buffer_cell_store(
    code: _Code,
    base_local: int | None,
    fixed_offset: int,
    item_offset: int,
    local_index: int,
    cell_bytes: int,
) -> None:
    if base_local is None:
        code.op(0x41)
        code.i32(fixed_offset)
        mem_offset = 0
    else:
        code.local_get(base_local)
        mem_offset = item_offset
    code.local_get(local_index)
    if cell_bytes == 4:
        code.op(0xA7)  # i32.wrap_i64
        code.op(0x36)  # i32.store
        code.u32(2)
    else:
        code.op(0x37)  # i64.store
        code.u32(3)
    code.u32(mem_offset)


def _emit_buffer_status_return(code: _Code, status: int) -> None:
    code.op(0x41)
    code.i32(status)
    code.op(0x0F)


def _emit_buffer_range_guard(
    code: _Code,
    local_index: int,
    type_name: Ty,
    status: int,
) -> None:
    limits = _fixed_buffer_range(type_name)
    if limits is None:
        return
    minimum, maximum = limits
    code.local_get(local_index)
    code.op(0x42)
    code.i64(minimum)
    code.op(0x53)  # i64.lt_s
    code.local_get(local_index)
    code.op(0x42)
    code.i64(maximum)
    code.op(0x55)  # i64.gt_s
    code.op(0x72)  # i32.or
    code.if_else(
        lambda: _emit_buffer_status_return(code, status),
        lambda: None,
    )


def _emit_fixed_buffer_wrapper(
    function_index: int,
    function: AssemblyFunction,
    abi: FixedBufferABI,
) -> bytes:
    """Emit a bounded host adapter; source functions still receive scalar values."""

    code = _Code()
    input_locals = tuple(range(len(function.parameters)))
    output_base = len(input_locals)
    output_locals = tuple(
        output_base + index for index in range(len(function.result_types))
    )

    for index, parameter in enumerate(function.parameters):
        _emit_buffer_cell_load(
            code,
            None,
            abi.input_offset + index * abi.cell_bytes,
            0,
            abi.cell_bytes,
        )
        code.local_set(input_locals[index])
        _emit_buffer_range_guard(
            code, input_locals[index], parameter.type, abi.invalid_input_status
        )

    for local_index in input_locals:
        code.local_get(local_index)
    code.op(0x10)
    code.u32(function_index)

    # Wasm leaves multi-value results on the stack in declaration order. Store
    # them into locals in reverse order, then validate all before publishing any.
    for local_index in reversed(output_locals):
        code.local_set(local_index)
    for local_index, result_type in zip(
        output_locals, function.result_types, strict=True
    ):
        _emit_buffer_range_guard(
            code, local_index, result_type, abi.invalid_output_status
        )
    for index, local_index in enumerate(output_locals):
        _emit_buffer_cell_store(
            code,
            None,
            abi.output_offset + index * abi.cell_bytes,
            0,
            local_index,
            abi.cell_bytes,
        )

    code.op(0x41)
    code.i32(abi.success_status)
    code.op(0x0B)
    locals_count = len(input_locals) + len(output_locals)
    locals_payload = (
        b"\x00"
        if locals_count == 0
        else _vector((_uleb(locals_count) + bytes((_VAL_I64,)),))
    )
    return locals_payload + bytes(code.data)


def _emit_batch_buffer_wrapper(
    function_index: int,
    function: AssemblyFunction,
    abi: BatchBufferABI,
) -> bytes:
    """Emit an unmarshalled linear-memory batch execution loop (count: i32) -> i32."""

    code = _Code()
    count_local = 0
    index_local = 1
    in_addr_local = 2
    out_addr_local = 3
    output_locals = tuple(4 + idx for idx in range(len(function.result_types)))
    has_input_range_checks = any(
        _fixed_buffer_range(param.type) is not None for param in function.parameters
    )
    check_local = 4 + len(output_locals)

    def emit_advance_i32(local_idx: int, step: int) -> None:
        if step == 0:
            return
        code.local_get(local_idx)
        code.op(0x41)
        code.i32(step)
        code.op(0x6A)  # i32.add
        code.local_set(local_idx)

    # Reject out-of-range batch counts before reading or mutating buffers.
    code.local_get(count_local)
    code.op(0x41)
    code.i32(0)
    code.op(0x48)  # i32.lt_s
    code.local_get(count_local)
    code.op(0x41)
    code.i32(abi.max_batch_size)
    code.op(0x4A)  # i32.gt_s
    code.op(0x72)  # i32.or
    code.if_else(
        lambda: _emit_buffer_status_return(code, abi.invalid_count_status),
        lambda: None,
    )

    if has_input_range_checks:
        code.op(0x41)
        code.i32(0)
        code.local_set(index_local)
        code.op(0x41)
        code.i32(abi.input_offset)
        code.local_set(in_addr_local)

        def emit_validate_body() -> None:
            code.local_get(index_local)
            code.local_get(count_local)
            code.op(0x4E)  # i32.ge_s
            code.branch_if("$batch_val_done")
            for p_idx, param in enumerate(function.parameters):
                if _fixed_buffer_range(param.type) is None:
                    continue
                _emit_buffer_cell_load(
                    code,
                    in_addr_local,
                    0,
                    p_idx * abi.cell_bytes,
                    abi.cell_bytes,
                )
                code.local_set(check_local)
                _emit_buffer_range_guard(
                    code, check_local, param.type, abi.invalid_input_status
                )
            emit_advance_i32(in_addr_local, abi.input_stride_bytes)
            emit_advance_i32(index_local, 1)
            code.branch("$batch_val_loop")

        code.block(
            "block",
            "$batch_val_done",
            lambda: code.block("loop", "$batch_val_loop", emit_validate_body),
        )

    code.op(0x41)
    code.i32(0)
    code.local_set(index_local)
    code.op(0x41)
    code.i32(abi.input_offset)
    code.local_set(in_addr_local)
    code.op(0x41)
    code.i32(abi.output_offset)
    code.local_set(out_addr_local)

    def emit_exec_body() -> None:
        code.local_get(index_local)
        code.local_get(count_local)
        code.op(0x4E)  # i32.ge_s
        code.branch_if("$batch_exec_done")
        for p_idx, _ in enumerate(function.parameters):
            _emit_buffer_cell_load(
                code,
                in_addr_local,
                0,
                p_idx * abi.cell_bytes,
                abi.cell_bytes,
            )
        code.op(0x10)
        code.u32(function_index)
        for local_index in reversed(output_locals):
            code.local_set(local_index)
        for local_index, result_type in zip(
            output_locals, function.result_types, strict=True
        ):
            _emit_buffer_range_guard(
                code, local_index, result_type, abi.invalid_output_status
            )
        for r_idx, local_index in enumerate(output_locals):
            _emit_buffer_cell_store(
                code,
                out_addr_local,
                0,
                r_idx * abi.cell_bytes,
                local_index,
                abi.cell_bytes,
            )
        emit_advance_i32(in_addr_local, abi.input_stride_bytes)
        emit_advance_i32(out_addr_local, abi.output_stride_bytes)
        emit_advance_i32(index_local, 1)
        code.branch("$batch_exec_loop")

    code.block(
        "block",
        "$batch_exec_done",
        lambda: code.block("loop", "$batch_exec_loop", emit_exec_body),
    )

    code.op(0x41)
    code.i32(abi.success_status)
    code.op(0x0B)

    groups: list[tuple[int, int]] = [(3, _VAL_I32)]
    i64_count = len(output_locals) + (1 if has_input_range_checks else 0)
    if i64_count:
        groups.append((i64_count, _VAL_I64))
    locals_payload = _vector(
        _uleb(count) + bytes((type_code,)) for count, type_code in groups
    )
    return locals_payload + bytes(code.data)


def _encode_module(
    program: AssemblyProgram,
    contexts: tuple[_FunctionContext, ...],
    instruction_limit: int,
    memory_layout: _ProgramMemoryLayout,
    fixed_buffer_plans: tuple[_FixedBufferPlan, ...] = (),
    batch_buffer_plans: tuple[_BatchBufferPlan, ...] = (),
    heap_base: int | None = None,
) -> bytes:
    functions = tuple(program.functions)
    function_indices = {function.name: index for index, function in enumerate(functions)}
    functions_by_name = {function.name: function for function in functions}

    signatures: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    signature_index: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}

    def intern(params: tuple[int, ...], results: tuple[int, ...]) -> int:
        signature = (params, results)
        if signature not in signature_index:
            signature_index[signature] = len(signatures)
            signatures.append(signature)
        return signature_index[signature]

    type_indices: list[int] = []
    for function in functions:
        type_indices.append(
            intern(
                tuple(_VAL_I64 for _ in function.parameters),
                tuple(_VAL_I64 for _ in function.result_types),
            )
        )
    # Exported wrappers expose f64 as a real f64 to the host; inside the module
    # every value travels as i64 bits.
    wrapper_type_indices = [
        intern(
            tuple(_boundary_type(item.type) for item in function.parameters),
            tuple(_boundary_type(item) for item in function.result_types),
        )
        for function in functions
    ]
    setter_type = intern((_VAL_I64,), ())
    exhausted_type = intern((), (_VAL_I32,))
    remaining_type = intern((), (_VAL_I64,))
    reset_fuel_type = intern((), ())
    fixed_buffer_type = intern((), (_VAL_I32,)) if fixed_buffer_plans else None
    batch_buffer_type = (
        intern((_VAL_I32,), (_VAL_I32,)) if batch_buffer_plans else None
    )
    needs_tryte_minmax = any(
        ins.opcode in {Op.TMIN, Op.TMAX} and fn.type_of(ins.registers[0]) is Ty.TRYTE
        for fn in functions
        for blk in fn.blocks
        for ins in blk.instructions
    )
    tryte_minmax_type = (
        intern((_VAL_I64, _VAL_I64, _VAL_I32), (_VAL_I64,))
        if needs_tryte_minmax
        else None
    )

    type_payload = _vector(
        bytes((0x60,))
        + _vector(bytes((item,)) for item in params)
        + _vector(bytes((item,)) for item in results)
        for params, results in signatures
    )
    frame_status_type = exhausted_type
    base_function_types = (
        *type_indices,
        *wrapper_type_indices,
        setter_type,
        frame_status_type,
        exhausted_type,
        remaining_type,
        reset_fuel_type,
        *((fixed_buffer_type,) * len(fixed_buffer_plans) if fixed_buffer_type is not None else ()),
        *((batch_buffer_type,) * len(batch_buffer_plans) if batch_buffer_type is not None else ()),
    )
    tryte_minmax_fn_index = len(base_function_types) if tryte_minmax_type is not None else None
    function_types = (
        *base_function_types,
        *((tryte_minmax_type,) if tryte_minmax_type is not None else ()),
    )
    function_payload = _vector(
        _uleb(item)
        for item in function_types
    )

    global_entries = [
        bytes((_VAL_I64, 0x01, 0x42)) + _sleb(instruction_limit) + b"\x0b",
        bytes((_VAL_I32, 0x01, 0x41, 0x00, 0x0b)),
        bytes((_VAL_I32, 0x01, 0x41, 0x00, 0x0b)),
        bytes((_VAL_I32, 0x01, 0x41, 0x00, 0x0b)),
        bytes((_VAL_I32, 0x01, 0x41, 0x00, 0x0b)),
    ]
    if heap_base is not None:
        # Immutable, so the host cannot move the heap window into the arena.
        global_entries.append(bytes((_VAL_I32, 0x00, 0x41)) + _sleb(heap_base) + b"\x0b")
    globals_payload = _vector(global_entries)

    memory_pages = max(
        [memory_layout.pages]
        + [plan.memory_pages for plan in fixed_buffer_plans]
        + [plan.memory_pages for plan in batch_buffer_plans]
    )
    if heap_base is not None:
        # Host slices need room to grow: the host calls memory.grow and writes
        # its arrays at or above s3_heap_base.
        minimum_pages = max(memory_pages, 1)
        memory_payload = _vector(
            (
                _uleb(1)
                + _uleb(minimum_pages)
                + _uleb(max(minimum_pages, _SLICE_HEAP_MAX_PAGES)),
            )
        )
    else:
        memory_payload = (
            _vector(
                (
                    _uleb(1)  # fixed minimum and maximum limits
                    + _uleb(memory_pages)
                    + _uleb(memory_pages),
                )
            )
            if memory_pages
            else None
        )

    exports: list[bytes] = []
    for index, function in enumerate(functions):
        exports.append(
            _name(function.name) + b"\x00" + _uleb(len(functions) + index)
        )
    setter_index = len(functions) * 2
    exports.append(_name("s3_set_fuel") + b"\x00" + _uleb(setter_index))
    exports.append(_name("s3_frame_limit_exhausted") + b"\x00" + _uleb(setter_index + 1))
    exports.append(_name("s3_instruction_limit_exhausted") + b"\x00" + _uleb(setter_index + 2))
    exports.append(_name("s3_remaining_fuel") + b"\x00" + _uleb(setter_index + 3))
    exports.append(_name("s3_reset_fuel") + b"\x00" + _uleb(setter_index + 4))
    next_export_index = setter_index + 5
    if fixed_buffer_plans or batch_buffer_plans or heap_base is not None:
        memory_export = (
            fixed_buffer_plans[0].abi.memory_export
            if fixed_buffer_plans
            else batch_buffer_plans[0].abi.memory_export
            if batch_buffer_plans
            else "memory"
        )
        exports.append(_name(memory_export) + b"\x02" + _uleb(0))
    if heap_base is not None:
        exports.append(_name(_HEAP_BASE_EXPORT) + b"\x03" + _uleb(_HEAP_BASE_GLOBAL))
    for fixed_plan in fixed_buffer_plans:
        exports.append(
            _name(fixed_plan.abi.export_name)
            + b"\x00"
            + _uleb(next_export_index)
        )
        next_export_index += 1
    for batch_plan in batch_buffer_plans:
        exports.append(
            _name(batch_plan.abi.export_name)
            + b"\x00"
            + _uleb(next_export_index)
        )
        next_export_index += 1
    export_payload = _vector(exports)

    bodies: list[bytes] = []
    allow_packed_slices = contexts[0].allow_packed_slices if contexts else False
    for context in contexts:
        code = _FunctionEmitter(
            context,
            function_indices,
            functions_by_name,
            tryte_minmax_fn_index=tryte_minmax_fn_index,
        ).emit()
        groups: list[tuple[int, int]] = []
        for type_code in context.local_types:
            if groups and groups[-1][1] == type_code:
                count, prior_type = groups[-1]
                groups[-1] = (count + 1, prior_type)
            else:
                groups.append((1, type_code))
        locals_payload = _vector(
            _uleb(count) + bytes((type_code,)) for count, type_code in groups
        )
        body = locals_payload + code
        bodies.append(_uleb(len(body)) + body)
    for index, function in enumerate(functions):
        wrapper = _emit_export_wrapper(
            index,
            function,
            heap_base=heap_base,
            allow_packed_slices=allow_packed_slices,
        )
        bodies.append(_uleb(len(wrapper)) + wrapper)
    setter_body = _emit_set_fuel()
    bodies.append(_uleb(len(setter_body)) + setter_body)
    for getter_body in (
        _emit_global_getter(4),
        _emit_global_getter(1),
        _emit_global_getter(0),
    ):
        bodies.append(_uleb(len(getter_body)) + getter_body)
    reset_body = _emit_reset_fuel(instruction_limit)
    bodies.append(_uleb(len(reset_body)) + reset_body)
    for fixed_plan in fixed_buffer_plans:
        fixed_buffer_body = _emit_fixed_buffer_wrapper(
            len(functions) + function_indices[fixed_plan.function.name],
            fixed_plan.function,
            fixed_plan.abi,
        )
        bodies.append(_uleb(len(fixed_buffer_body)) + fixed_buffer_body)
    for batch_plan in batch_buffer_plans:
        batch_buffer_body = _emit_batch_buffer_wrapper(
            len(functions) + function_indices[batch_plan.function.name],
            batch_plan.function,
            batch_plan.abi,
        )
        bodies.append(_uleb(len(batch_buffer_body)) + batch_buffer_body)
    if tryte_minmax_fn_index is not None:
        helper_body = _emit_tryte_minmax_helper()
        bodies.append(_uleb(len(helper_body)) + helper_body)
    code_payload = _vector(bodies)

    return (
        b"\x00asm\x01\x00\x00\x00"
        + _section(1, type_payload)
        + _section(3, function_payload)
        + (b"" if memory_payload is None else _section(5, memory_payload))
        + _section(6, globals_payload)
        + _section(7, export_payload)
        + _section(10, code_payload)
    )


def pack_batch_cells(
    abi: FixedBufferABI | BatchBufferABI,
    values: Iterable[int],
) -> bytes:
    """Pack signed host integers directly into little-endian Wasm linear-memory cells."""

    items = list(values)
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError("batch cell values must be integers")
    fmt_char = "i" if abi.cell_bytes == 4 else "q"
    minimum = -(1 << 31) if abi.cell_bytes == 4 else -(1 << 63)
    maximum = (1 << 31) - 1 if abi.cell_bytes == 4 else (1 << 63) - 1
    for item in items:
        if item < minimum or item > maximum:
            raise ValueError(
                f"value {item} exceeds signed {abi.cell_bytes * 8}-bit range"
            )
    return struct.pack(f"<{len(items)}{fmt_char}", *items) if items else b""


def unpack_batch_cells(
    abi: FixedBufferABI | BatchBufferABI,
    buffer: bytes | bytearray | memoryview,
    count: int | None = None,
) -> tuple[int, ...]:
    """Unpack signed little-endian Wasm linear-memory output cells into integers."""

    raw = memoryview(buffer)
    cell_bytes = abi.cell_bytes
    if len(raw) % cell_bytes != 0:
        raise ValueError("buffer byte length must be a multiple of cell_bytes")
    total_cells = len(raw) // cell_bytes if count is None else count
    if total_cells < 0 or total_cells * cell_bytes > len(raw):
        raise ValueError("requested cell count exceeds buffer byte length")
    if total_cells == 0:
        return ()
    fmt_char = "i" if cell_bytes == 4 else "q"
    return struct.unpack_from(f"<{total_cells}{fmt_char}", raw)


def _collect_buffer_names(single: str | None, extra: Iterable[str]) -> list[str]:
    names: list[str] = []
    if single is not None:
        names.append(single)
    for item in extra:
        if not isinstance(item, str):
            raise TypeError("buffer function names must be strings")
        if not item:
            raise ValueError("buffer function name must not be empty")
        if item not in names:
            names.append(item)
    return names


def compile_assembly_to_wasm(
    program: AssemblyProgram,
    *,
    source_bytes: bytes = b"",
    ir_bytes: bytes = b"",
    instruction_limit: int = DEFAULT_WASM_INSTRUCTION_LIMIT,
    maximum_activation_frames: int = DEFAULT_MAX_ACTIVATION_FRAMES,
    fixed_buffer_function: str | None = None,
    fixed_buffer_functions: Iterable[str] = (),
    fixed_buffer_encoding: str = "i64",
    batch_buffer_function: str | None = None,
    batch_buffer_functions: Iterable[str] = (),
    batch_buffer_encoding: str = "i64",
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    allow_i64_arrays: bool = False,
    allow_packed_slices: bool = False,
    enable_simd: bool = False,
) -> ExperimentalWasmArtifact:
    """Compile verified S3 Assembly into deterministic experimental Wasm Core."""

    if isinstance(instruction_limit, bool) or not isinstance(instruction_limit, int):
        raise TypeError("instruction_limit must be an integer")
    if not 1 <= instruction_limit <= I64_MAX:
        raise ValueError("instruction_limit must be in [1, i64::MAX]")
    if isinstance(maximum_activation_frames, bool) or not isinstance(
        maximum_activation_frames, int
    ):
        raise TypeError("maximum_activation_frames must be an integer")
    if not 1 <= maximum_activation_frames <= MAX_ACTIVATION_FRAMES:
        raise ValueError(
            f"maximum_activation_frames must be in [1, {MAX_ACTIVATION_FRAMES}]"
        )
    AssemblyVerifier().validate(program)
    memory_layout = _validate_supported_subset(
        program,
        maximum_activation_frames=maximum_activation_frames,
        allow_i64_arrays=allow_i64_arrays,
        allow_packed_slices=allow_packed_slices,
    )
    fixed_names = _collect_buffer_names(fixed_buffer_function, fixed_buffer_functions)
    batch_names = _collect_buffer_names(batch_buffer_function, batch_buffer_functions)
    if fixed_buffer_function is not None and not fixed_buffer_function:
        raise ValueError("fixed_buffer_function must not be empty")
    if batch_buffer_function is not None and not batch_buffer_function:
        raise ValueError("batch_buffer_function must not be empty")
    if fixed_buffer_function is None and not fixed_names and fixed_buffer_encoding != "i64":
        raise ValueError(
            "fixed_buffer_encoding is only meaningful with fixed_buffer_function"
        )
    if batch_buffer_function is None and not batch_names and batch_buffer_encoding != "i64":
        raise ValueError(
            "batch_buffer_encoding is only meaningful with batch_buffer_function"
        )
    if fixed_buffer_function is not None and not isinstance(fixed_buffer_function, str):
        raise TypeError("fixed_buffer_function must be a function name or None")
    if batch_buffer_function is not None and not isinstance(batch_buffer_function, str):
        raise TypeError("batch_buffer_function must be a function name or None")

    fixed_buffer_plans: list[_FixedBufferPlan] = []
    cursor_offset = memory_layout.activation_arena_bytes
    base_pages = memory_layout.pages
    for fn_name in fixed_names:
        plan = _plan_fixed_buffer_abi(
            program, memory_layout, fn_name, fixed_buffer_encoding, cursor_offset
        )
        assert plan is not None
        fixed_buffer_plans.append(plan)
        cursor_offset = plan.end_offset
        base_pages = max(base_pages, plan.memory_pages)

    batch_buffer_plans: list[_BatchBufferPlan] = []
    if not batch_names:
        _plan_batch_buffer_abi(
            program,
            memory_layout,
            None,
            batch_buffer_encoding,
            max_batch_size,
            cursor_offset,
            base_pages,
        )
    for fn_name in batch_names:
        plan = _plan_batch_buffer_abi(
            program,
            memory_layout,
            fn_name,
            batch_buffer_encoding,
            max_batch_size,
            cursor_offset,
            base_pages,
        )
        assert plan is not None
        batch_buffer_plans.append(plan)
        cursor_offset = plan.end_offset
        base_pages = max(base_pages, plan.memory_pages)

    total_pages = max(
        [memory_layout.pages]
        + [plan.memory_pages for plan in fixed_buffer_plans]
        + [plan.memory_pages for plan in batch_buffer_plans]
    )
    total_memory_bytes = total_pages * _WASM_PAGE_SIZE
    fixed_plans_tuple = tuple(
        _FixedBufferPlan(
            replace(plan.abi, memory_bytes=total_memory_bytes),
            plan.function,
            total_pages,
            plan.end_offset,
        )
        for plan in fixed_buffer_plans
    )
    batch_plans_tuple = tuple(
        _BatchBufferPlan(
            replace(plan.abi, memory_bytes=total_memory_bytes),
            plan.function,
            total_pages,
            plan.end_offset,
        )
        for plan in batch_buffer_plans
    )
    contexts = tuple(
        _plan_function(
            function,
            memory_layout.by_function[function.name],
            activation_arena_bytes=memory_layout.activation_arena_bytes,
            maximum_activation_frames=memory_layout.maximum_activation_frames,
            allow_packed_slices=allow_packed_slices,
            enable_simd=enable_simd,
            reg_mem_offsets=memory_layout.reg_mem_offsets.get(function.name),
            agg_table_offsets=memory_layout.agg_table_offsets.get(function.name),
            frame_size_override=memory_layout.frame_sizes.get(function.name),
            aggregate_field_indices=memory_layout.aggregate_field_indices,
        )
        for function in program.functions
    )
    reserved_exports = {
        "s3_frame_limit_exhausted",
        "s3_set_fuel",
        "s3_reset_fuel",
        "s3_instruction_limit_exhausted",
        "s3_remaining_fuel",
    }
    heap_base: int | None = None
    if any(
        _slice_pairs(function, allow_packed_slices=allow_packed_slices)
        for function in program.functions
    ):
        heap_base = _align_up(max(cursor_offset, memory_layout.activation_arena_bytes), 8)
        if heap_base > MAX_ACTIVATION_ARENA_BYTES:
            raise WasmUnsupportedType("slice heap base exceeds the signed i32 range")
        reserved_exports.update({"memory", _HEAP_BASE_EXPORT})
    if fixed_plans_tuple or batch_plans_tuple:
        reserved_exports.add("memory")
    for plan in fixed_plans_tuple:
        reserved_exports.add(plan.abi.export_name)
    for plan in batch_plans_tuple:
        reserved_exports.add(plan.abi.export_name)
    collisions = reserved_exports.intersection(
        function.name for function in program.functions
    )
    if collisions:
        raise WasmCoreError(
            f"function name '{sorted(collisions)[0]}' is reserved by the experimental runtime ABI"
        )
    module_bytes = _encode_module(
        program,
        contexts,
        instruction_limit,
        memory_layout,
        fixed_plans_tuple,
        batch_plans_tuple,
        heap_base,
    )
    module_hash = hashlib.sha256(module_bytes).hexdigest()
    assembly_bytes = json.dumps(
        _canonical_value(program), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    analyses = tuple(
        FunctionAnalysis(
            name=context.function.name,
            block_count=len(context.function.blocks),
            reachable_block_count=len(context.reachable),
            edge_count=sum(
                len(context.cfg.nodes[label].successors)
                for label in context.reachable
            ),
            natural_loop_headers=tuple(
                sorted(
                    {
                        header
                        for header, _, _ in _natural_loops(
                            context.cfg, context.dominators
                        )
                    }
                )
            ),
            lowering=context.lowering,
            promoted_memory_cells=context.promoted_cells,
            logical_memory_trits=sum(
                item.logical_trits for item in context.memory_storage.values()
            ),
            memory_layout=tuple(
                MemoryObjectAnalysis(
                    function=context.function.name,
                    index=item.memory.index,
                    element_type=item.memory.element_type.value,
                    length=item.memory.length,
                    mutable=item.memory.mutable,
                    logical_trits=item.logical_trits,
                    storage=("promoted-local" if item.promoted else "linear-memory"),
                    physical_data_offset=item.data_offset,
                    initialization_offset=item.initialization_offset,
                    physical_element_bytes=(
                        None if item.promoted else item.element_bytes
                    ),
                    initialization_tracking=(
                        "wasm-local-zero-per-invocation"
                        if item.promoted
                        else "activation-arena-init-byte-reset-per-entry"
                    ),
                    lifetime="function-activation",
                    promotion_eligible=item.promoted,
                )
                for item in context.memory_storage.values()
            ),
        )
        for context in contexts
    )
    return ExperimentalWasmArtifact(
        EXPERIMENTAL_WASM_CORE_TARGET,
        module_bytes,
        module_hash,
        hashlib.sha256(source_bytes).hexdigest(),
        hashlib.sha256(ir_bytes).hexdigest(),
        hashlib.sha256(assembly_bytes).hexdigest(),
        _compiler_fingerprint(),
        instruction_limit,
        analyses,
        tuple(sorted(op.value for op in _SUPPORTED_OPS)),
        tuple(sorted(item.value for item in _SCALAR_TYPES)),
        total_pages,
        total_memory_bytes,
        tuple(sorted(item.value for item in _MEMORY_ELEMENT_TYPES)),
        365,
        memory_layout.maximum_activation_frames,
        memory_layout.maximum_frame_bytes,
        memory_layout.activation_arena_bytes,
        None if not fixed_plans_tuple else fixed_plans_tuple[0].abi,
        None if not batch_plans_tuple else batch_plans_tuple[0].abi,
        tuple(plan.abi for plan in fixed_plans_tuple),
        tuple(plan.abi for plan in batch_plans_tuple),
        heap_base,
    )


def compile_source_to_wasm(
    source: str,
    optimization: OptimizationLevel | str = OptimizationLevel.O0,
    *,
    mode: SyntaxMode = SyntaxMode.V0_6,
    instruction_limit: int = DEFAULT_WASM_INSTRUCTION_LIMIT,
    maximum_activation_frames: int = DEFAULT_MAX_ACTIVATION_FRAMES,
    fixed_buffer_function: str | None = None,
    fixed_buffer_functions: Iterable[str] = (),
    fixed_buffer_encoding: str = "i64",
    batch_buffer_function: str | None = None,
    batch_buffer_functions: Iterable[str] = (),
    batch_buffer_encoding: str = "i64",
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    allow_i64_arrays: bool = False,
    allow_packed_slices: bool = False,
    enable_simd: bool = False,
) -> ExperimentalWasmArtifact:
    """Run the official source → verified IR → Assembly → Wasm pipeline."""

    result = compile_source(source, optimization, mode=mode, enable_auto_vectorize=False)
    return compile_result_to_wasm(
        result,
        source,
        instruction_limit=instruction_limit,
        maximum_activation_frames=maximum_activation_frames,
        fixed_buffer_function=fixed_buffer_function,
        fixed_buffer_functions=fixed_buffer_functions,
        fixed_buffer_encoding=fixed_buffer_encoding,
        batch_buffer_function=batch_buffer_function,
        batch_buffer_functions=batch_buffer_functions,
        batch_buffer_encoding=batch_buffer_encoding,
        max_batch_size=max_batch_size,
        allow_i64_arrays=allow_i64_arrays,
        allow_packed_slices=allow_packed_slices,
        enable_simd=enable_simd,
    )


def compile_result_to_wasm(
    result: object,
    source: str,
    *,
    instruction_limit: int = DEFAULT_WASM_INSTRUCTION_LIMIT,
    maximum_activation_frames: int = DEFAULT_MAX_ACTIVATION_FRAMES,
    fixed_buffer_function: str | None = None,
    fixed_buffer_functions: Iterable[str] = (),
    fixed_buffer_encoding: str = "i64",
    batch_buffer_function: str | None = None,
    batch_buffer_functions: Iterable[str] = (),
    batch_buffer_encoding: str = "i64",
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    allow_i64_arrays: bool = False,
    allow_packed_slices: bool = False,
    enable_simd: bool = False,
) -> ExperimentalWasmArtifact:
    """Lower an existing ``compile_source`` result, so callers compile once."""

    async_ir = getattr(result, "async_ir", None)
    if bool(getattr(async_ir, "functions", ())) or any(
        getattr(fn, "is_async", False)
        for fn in getattr(getattr(result, "ast", None), "functions", ())
    ):
        raise WasmHostExtensionError(
            "async/await is a Host Extension outside the S3 2.0 Portable Core "
            "(WASM linear-memory runtime deferred to v2.1)"
        )
    if result.ir is None or result.assembly is None:
        raise WasmUnsupportedControlFlow(
            "source compilation did not produce ordinary IR and Assembly artifacts"
        )
    if source and any(
        reg_ty in {Ty.F64X2, Ty.F64X4}
        for fn in result.assembly.functions
        for reg_ty in fn.all_register_types.values()
    ):
        result = compile_source(
            source,
            OptimizationLevel.O1,
            enable_auto_vectorize=False,
        )
    if not allow_i64_arrays:
        _reject_unsupported_i64_array_declarations(result.ast)
    verify_ir(result.ir)
    ir_bytes = json.dumps(
        _canonical_value(result.ir.to_dict()),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return compile_assembly_to_wasm(
        result.assembly,
        source_bytes=source.encode("utf-8"),
        ir_bytes=ir_bytes,
        instruction_limit=instruction_limit,
        maximum_activation_frames=maximum_activation_frames,
        fixed_buffer_function=fixed_buffer_function,
        fixed_buffer_functions=fixed_buffer_functions,
        fixed_buffer_encoding=fixed_buffer_encoding,
        batch_buffer_function=batch_buffer_function,
        batch_buffer_functions=batch_buffer_functions,
        batch_buffer_encoding=batch_buffer_encoding,
        max_batch_size=max_batch_size,
        allow_i64_arrays=allow_i64_arrays,
        allow_packed_slices=allow_packed_slices,
        enable_simd=enable_simd,
    )


def wasm_build_manifest(
    artifact: ExperimentalWasmArtifact,
    program: AssemblyProgram,
    *,
    allow_packed_slices: bool = False,
) -> dict[str, object]:
    """Describe a built module for hosts: exports, host types and slice ABI."""

    functions: list[dict[str, object]] = []
    for function in program.functions:
        pairs = _slice_pairs(function, allow_packed_slices=allow_packed_slices)
        lengths = set(pairs.values())
        parameters: list[dict[str, object]] = []
        for parameter in function.parameters:
            if parameter.register in pairs:
                target = parameter.reference_target
                assert target is not None
                parameters.append(
                    {
                        "kind": "slice",
                        "element": target.value,
                        "mutable": parameter.reference_mutable,
                        "host_type": "i64 pointer",
                    }
                )
            elif parameter.register in lengths:
                parameters.append({"kind": "slice-length", "host_type": "i64"})
            else:
                parameters.append(
                    {
                        "kind": "scalar",
                        "type": parameter.type.value,
                        "host_type": "f64" if parameter.type is Ty.F64 else "i64",
                    }
                )
        functions.append(
            {
                "name": function.name,
                "parameters": parameters,
                "results": [
                    {"type": item.value, "host_type": "f64" if item is Ty.F64 else "i64"}
                    for item in function.result_types
                ],
            }
        )
    return {
        "schema_version": "s3.wasm-build-manifest.v1",
        "target": artifact.target,
        "experimental": True,
        "module_bytes": len(artifact.module_bytes),
        "module_sha256": artifact.module_sha256,
        "source_sha256": artifact.source_sha256,
        "ir_sha256": artifact.ir_sha256,
        "assembly_sha256": artifact.assembly_sha256,
        "instruction_limit": artifact.wasm_instruction_limit,
        "memory_export": (
            "memory"
            if artifact.slice_heap_base is not None
            or artifact.fixed_buffer_abis
            or artifact.batch_buffer_abis
            else None
        ),
        "slice_abi": (
            None
            if artifact.slice_heap_base is None
            else {
                "heap_base_export": _HEAP_BASE_EXPORT,
                "heap_base": artifact.slice_heap_base,
                "element_bytes": 8,
                "alignment": 8,
                "max_memory_pages": _SLICE_HEAP_MAX_PAGES,
                "traps": [
                    "pointer below heap base, misaligned or beyond memory",
                    "negative length or length above 2**29",
                    "index outside [0, length)",
                ],
            }
        ),
        "functions": functions,
    }
