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
import struct
from dataclasses import dataclass, fields, is_dataclass, replace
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
from bootstrap.s3.ir import IRBasicBlock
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
_MEMORY_ELEMENT_TYPES = {Ty.TRIT, Ty.TRYTE}
# Eight-byte cells. f64 registers and cells carry the IEEE-754 binary64 bit
# pattern inside the same i64 storage used for i64, so loads, stores, moves and
# calls are bit-exact; only arithmetic reinterprets the bits as f64.
_EIGHT_BYTE_TYPES = {Ty.I64, Ty.F64}
# Host-provided slices (`&[T]` / `&mut [T]` parameters) live in linear memory
# above the private activation arena, starting at the exported heap base.
_SLICE_ELEMENT_TYPES = {Ty.I64, Ty.F64}
_SLICE_HEAP_MAX_PAGES = 16_384  # 1 GiB ceiling for host slice data
_HEAP_BASE_GLOBAL = 5
_HEAP_BASE_EXPORT = "s3_heap_base"
_WASM_PAGE_SIZE = 65_536
_WASM32_MAX_PAGES = 65_536
_SUPPORTED_OPS = {
    Op.TCONST,
    Op.TMOV,
    Op.TINV,
    Op.TADD,
    Op.TNDIFF,
    Op.TMUL,
    Op.TDIV,
    Op.TREL,
    Op.TCMP,
    Op.TCALL,
    Op.TLOAD,
    Op.TSTORE,
    Op.TRET,
    Op.TJMP,
    Op.TBR3,
    Op.TCVT,
    Op.TSLEN,
    Op.TSLOAD,
    Op.TSSTORE,
}
_VAL_I32 = 0x7F
_VAL_I64 = 0x7E
_VAL_F64 = 0x7C


def _f64_bits(value: float | int) -> int:
    """Return the signed i64 holding the binary64 bit pattern of ``value``."""

    return struct.unpack("<q", struct.pack("<d", float(value)))[0]


def _slice_pairs(function: AssemblyFunction) -> dict[int, int]:
    """Map each slice-reference parameter register to its length register.

    The S3 C-ABI lowers ``&[T]`` to a reference register immediately followed
    by an i64 length parameter; the pair is the only form accepted here.
    """

    pairs: dict[int, int] = {}
    parameters = function.parameters
    for position, parameter in enumerate(parameters):
        if parameter.type is not Ty.REFERENCE:
            continue
        if not parameter.reference_is_slice:
            raise WasmUnsupportedType(
                f"function '{function.name}' parameter r{parameter.register} is a "
                "scalar reference; only slice references are supported"
            )
        if parameter.reference_target not in _SLICE_ELEMENT_TYPES:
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


_DEFINING_OPS = {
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
}


def _validate_slice_uses(function: AssemblyFunction, pairs: dict[int, int]) -> None:
    """Fail closed unless every slice access uses an intact parameter pair.

    Slice references and their lengths are never redefined, so the bounds a
    function checks at entry stay the bounds of every later access.
    """

    parameters = {item.register: item for item in function.parameters}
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
                if pairs.get(reference) != length:
                    raise WasmUnsupportedType(
                        f"function '{function.name}': {op.value} must use a slice parameter and its own length"
                    )
                parameter = parameters[reference]
                if op is Op.TSLOAD:
                    value_register = instruction.registers[0]
                elif op is Op.TSSTORE:
                    value_register = instruction.registers[3]
                    if not parameter.reference_mutable:
                        raise WasmUnsupportedType(
                            f"function '{function.name}' stores into shared slice r{reference}"
                        )
                else:
                    continue
                if function.type_of(value_register) is not parameter.reference_target:
                    raise WasmUnsupportedType(
                        f"function '{function.name}': {op.value} value r{value_register} does not match the slice element type"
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
) -> _ProgramMemoryLayout:
    functions = {function.name: function for function in program.functions}
    if len(functions) != len(program.functions):
        raise WasmCoreError("duplicate Assembly function name")
    memory_candidates: dict[
        str, tuple[tuple[AssemblyMemoryObject, bool, int, int], ...]
    ] = {}
    for function in program.functions:
        if function.external:
            raise WasmUnsupportedOpcode(
                f"external function '{function.name}' is outside the no-import experimental subset"
            )
        if not function.result_types or any(
            result_type not in _SCALAR_TYPES
            for result_type in function.result_types
        ):
            raise WasmUnsupportedType(
                f"function '{function.name}' has an empty or unsupported result group"
            )
        if function.name == "main" and function.result_width != 1:
            raise WasmUnsupportedType(
                "experimental WebAssembly entry function 'main' must return one scalar"
            )
        pairs = _slice_pairs(function)
        for parameter in function.parameters:
            if parameter.type not in _SCALAR_TYPES and parameter.register not in pairs:
                raise WasmUnsupportedType(
                    f"function '{function.name}' parameter r{parameter.register} has unsupported type {parameter.type.value}"
                )
        for register, type_name in function.all_register_types.items():
            if type_name not in _SCALAR_TYPES and register not in pairs:
                raise WasmUnsupportedType(
                    f"function '{function.name}' register r{register} has unsupported type {type_name.value}"
                )
        _validate_slice_uses(function, pairs)
        for block in function.blocks:
            if not block.instructions:
                raise WasmUnsupportedControlFlow(
                    f"function '{function.name}' block '{block.label}' is empty"
                )
            for instruction in block.instructions:
                if instruction.opcode not in _SUPPORTED_OPS:
                    raise WasmUnsupportedOpcode(
                        f"function '{function.name}', block '{block.label}': unsupported opcode {instruction.opcode.value}"
                    )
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
                if callee not in functions:
                    raise WasmUnsupportedOpcode(
                        f"function '{function.name}' calls unsupported external '{callee}'"
                    )
    # Memory offsets are relative to one activation. The bounded arena holds
    # one such frame per active Wasm call; recursive invocations therefore
    # receive disjoint storage, while nonrecursive functions retain compact
    # frame layouts. Wasm's own call stack supplies activation-local registers.
    planned: dict[str, tuple[_MemoryStorage, ...]] = {}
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
        planned[function.name] = tuple(objects)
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


def _plan_function(
    function: AssemblyFunction,
    memories: tuple[_MemoryStorage, ...],
    *,
    activation_arena_bytes: int,
    maximum_activation_frames: int,
) -> _FunctionContext:
    cfg = _to_cfg(function)
    dominators = DominatorTree.build(cfg)
    reachable = cfg.reachable_nodes()
    loops = _natural_loops(cfg, dominators)
    loop_plan = _single_natural_loop_plan(function, cfg, dominators, loops)
    if loop_plan is not None:
        lowering = "native-natural-loop"
    elif not loops and _is_linear_cfg(function, cfg):
        lowering = "linear"
    elif not loops and _structured_return_tree(function, cfg):
        lowering = "structured-conditional"
    else:
        lowering = "dispatcher"

    labels = {block.label: index for index, block in enumerate(function.blocks)}
    parameter_registers = {item.register for item in function.parameters}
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
        register_flags[register] = index
        local_types.append(_VAL_I32)
        index += 1
    memory_values: dict[int, int] = {}
    memory_flags: dict[int, int] = {}
    memory_storage = {item.memory.index: item for item in memories}
    promoted_memories = tuple(item.memory for item in memories if item.promoted)
    for memory in promoted_memories:
        memory_values[memory.index] = index
        local_types.append(_VAL_I64)
        index += 1
    for memory in promoted_memories:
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
    frame_size = max(
        (
            item.initialization_offset + item.memory.length
            for item in memories
            if not item.promoted and item.initialization_offset is not None
        ),
        default=0,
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
    ) -> None:
        self.ctx = context
        self.function = context.function
        self.function_indices = function_indices
        self.functions = functions
        self.code = _Code()
        self.blocks = {block.label: block for block in self.function.blocks}

    def emit(self) -> bytes:
        self._enter_activation()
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
            self.code.op(0x41)
            self.code.i32(1)
            self.code.local_set(self.ctx.register_flags[parameter.register])
            self._validate_value(parameter.register, parameter.type)
        for reference, length in _slice_pairs(self.function).items():
            self._validate_slice_parameter(reference, length)

        if self.ctx.lowering == "native-natural-loop":
            assert self.ctx.loop is not None
            self._emit_native_loop(self.ctx.loop)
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

    def _fuel(self) -> None:
        self.code.global_get(0)
        self.code.op(0x50)  # i64.eqz

        def exhausted() -> None:
            self.code.op(0x41)
            self.code.data.extend(_sleb(1))
            self.code.global_set(1)
            self.code.op(0x00)  # unreachable

        self.code.if_else(exhausted, lambda: None)
        self.code.global_get(0)
        self.code.op(0x42)
        self.code.i64(1)
        self.code.op(0x7D)  # i64.sub
        self.code.global_set(0)

    def _read_register(self, register: int) -> None:
        flag = self.ctx.register_flags[register]
        self.code.local_get(flag)
        self.code.op(0x45)  # i32.eqz
        self.code.if_else(lambda: self.code.op(0x00), lambda: None)
        self.code.local_get(self.ctx.registers[register])

    def _write_register(self, register: int, *, stack_value: bool = True) -> None:
        if stack_value:
            self.code.local_set(self.ctx.registers[register])
        self._validate_value(register, self.function.type_of(register))
        self.code.op(0x41)
        self.code.i32(1)
        self.code.local_set(self.ctx.register_flags[register])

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
        """Consume an i32 condition and trap when it is non-zero."""

        self.code.if_else(lambda: self.code.op(0x00), lambda: None)

    def _validate_slice_parameter(self, reference: int, length: int) -> None:
        """Check one host slice against the heap window before any access."""

        pointer_local = self.ctx.registers[reference]
        length_local = self.ctx.registers[length]
        # 0 <= length <= 2**29 keeps length * 8 inside the 32-bit address space.
        self.code.local_get(length_local)
        self.code.op(0x42)
        self.code.i64(0)
        self.code.op(0x53)  # i64.lt_s
        self._trap_if()
        self.code.local_get(length_local)
        self.code.op(0x42)
        self.code.i64(1 << 29)
        self.code.op(0x55)  # i64.gt_s
        self._trap_if()
        # Eight-byte aligned.
        self.code.local_get(pointer_local)
        self.code.op(0x42)
        self.code.i64(7)
        self.code.op(0x83)  # i64.and
        self.code.op(0x42)
        self.code.i64(0)
        self.code.op(0x52)  # i64.ne
        self._trap_if()
        # Never inside the private activation arena or buffer ABI regions.
        self.code.local_get(pointer_local)
        self.code.global_get(_HEAP_BASE_GLOBAL)
        self.code.op(0xAD)  # i64.extend_i32_u
        self.code.op(0x54)  # i64.lt_u
        self._trap_if()
        self.code.local_get(pointer_local)
        self.code.op(0x42)
        self.code.i64(1 << 32)
        self.code.op(0x56)  # i64.gt_u
        self._trap_if()
        # The whole slice fits in the current linear memory.
        self.code.local_get(pointer_local)
        self.code.local_get(length_local)
        self.code.op(0x42)
        self.code.i64(3)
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

    def _emit_slice_address(self, reference: int, length: int, index: int) -> None:
        """Push the i32 address of ``reference[index]`` after a bounds check."""

        self._read_register(index)
        self.code.local_set(self.ctx.scratch_local)
        self.code.local_get(self.ctx.scratch_local)
        self._read_register(length)
        self.code.op(0x5A)  # i64.ge_s
        self._trap_if()
        self.code.local_get(self.ctx.scratch_local)
        self.code.op(0x42)
        self.code.i64(0)
        self.code.op(0x53)  # i64.lt_s
        self._trap_if()
        self._read_register(reference)
        self.code.local_get(self.ctx.scratch_local)
        self.code.op(0x42)
        self.code.i64(3)
        self.code.op(0x86)  # i64.shl
        self.code.op(0x7C)  # i64.add
        self.code.op(0xA7)  # i32.wrap_i64; validated against the heap window at entry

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

    def _emit_nonterminator(self, instruction: AssemblyInstruction) -> None:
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
            self._emit_slice_address(reference, length, index)
            self.code.op(0x29)  # i64.load: raw bits for i64 and f64 alike
            self.code.u32(3)
            self.code.u32(0)
            self._write_register(destination)
        elif op is Op.TSSTORE:
            reference, length, index, source = instruction.registers
            self._emit_slice_address(reference, length, index)
            self._read_register(source)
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
            self._read_register(left)
            self._read_register(right)
            self.code.op(0x53)  # i64.lt_s
            self.code.if_else(
                lambda: (self.code.op(0x42), self.code.i64(-1)),
                lambda: self._emit_compare_positive(left, right),
                result_type=_VAL_I64,
            )
            self._write_register(destination)
        elif op is Op.TREL:
            destination, left, right = instruction.registers
            self._read_register(left)
            self._read_register(right)
            compare_opcode = {0: 0x51, 1: 0x52, 2: 0x53, 3: 0x57, 4: 0x55, 5: 0x59}.get(instruction.immediate)
            if compare_opcode is None:
                raise WasmUnsupportedOpcode(f"invalid TREL predicate {instruction.immediate!r}")
            self.code.op(compare_opcode)
            self.code.if_else(
                lambda: (self.code.op(0x42), self.code.i64(-1)),
                lambda: (self.code.op(0x42), self.code.i64(0)),
                result_type=_VAL_I64,
            )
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
        self._read_register(right)
        self.code.op(0x42)
        self.code.i64(0)
        self.code.op(0x52)  # i64.ne
        self.code.if_else(
            lambda: self._emit_mul_overflow_check(left, right),
            lambda: None,
        )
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
        callee_pairs = _slice_pairs(callee_function)
        caller_pairs = _slice_pairs(self.function)
        caller_parameters = {item.register: item for item in self.function.parameters}
        for position, parameter in enumerate(callee_function.parameters):
            if parameter.register not in callee_pairs:
                continue
            register = arguments[position]
            if caller_pairs.get(register) != arguments[position + 1]:
                raise WasmUnsupportedType(
                    f"TCALL to '{callee}' must pass a slice parameter together with its own length"
                )
            origin = caller_parameters[register]
            if origin.reference_target is not parameter.reference_target or (
                parameter.reference_mutable and not origin.reference_mutable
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
        self.code.op(0x10)
        self.code.u32(self.function_indices[callee])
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
                flag = self.ctx.memory_flags[instruction.memory]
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
            self.code.op(0x41)
            self.code.i32(1)
            self.code.local_set(self.ctx.memory_flags[instruction.memory])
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

    def _emit_terminator(self, block: AssemblyBlock) -> None:
        instruction = block.instructions[-1]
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
            for instruction in block.instructions[:-1]:
                self._emit_nonterminator(instruction)
            term = block.instructions[-1]
            if term.opcode is Op.TRET:
                self._emit_terminator(block)
                return
            self._fuel()
            current = term.labels[0]

    def _emit_return_tree(self, label: str, visited: set[str]) -> None:
        if label in visited:
            raise WasmUnsupportedControlFlow("structured branch tree contains a shared block")
        visited.add(label)
        block = self.blocks[label]
        for instruction in block.instructions[:-1]:
            self._emit_nonterminator(instruction)
        term = block.instructions[-1]
        if term.opcode is Op.TRET:
            self._emit_terminator(block)
        elif term.opcode is Op.TJMP:
            self._fuel()
            self._emit_return_tree(term.labels[0], visited)
        elif term.opcode is Op.TBR3:
            self._fuel()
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
            for instruction in block.instructions[:-1]:
                self._emit_nonterminator(instruction)
            terminator = block.instructions[-1]
            if terminator.opcode is not Op.TJMP or len(terminator.labels) != 1:
                raise WasmUnsupportedControlFlow("native loop preheader is not linear")
            self._fuel()
            current = terminator.labels[0]

        def emit_loop_contents() -> None:
            def emit_body() -> None:
                self._emit_condition_path(plan.header, plan.test_block, plan, set())
                test_block = self.blocks[plan.test_block]
                for instruction in test_block.instructions[:-1]:
                    self._emit_nonterminator(instruction)
                test_term = test_block.instructions[-1]
                if test_term.opcode is not Op.TBR3:
                    raise WasmUnsupportedControlFlow("native loop test does not end in TBR3")
                self._fuel()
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
                    for instruction in block.instructions[:-1]:
                        self._emit_nonterminator(instruction)
                    self._fuel()  # the body's TJMP to the natural-loop header
                self.code.branch("$loop_header")

            self.code.block("block", "$loop_exit", lambda: self.code.block("loop", "$loop_header", emit_body_after_test))

        emit_loop_contents()
        suffix_reachable = self._reachable_from(plan.exit_join) - set(plan.condition_blocks) - set(plan.body_blocks)
        exit_wrappers = {target for target, join, _ in plan.exit_routes if target != join}
        suffix_reachable.difference_update(exit_wrappers)
        if plan.exit_join not in suffix_reachable:
            raise WasmUnsupportedControlFlow("native loop continuation is unreachable")
        self._emit_dispatcher(suffix_reachable, plan.exit_join)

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
        for instruction in block.instructions[:-1]:
            self._emit_nonterminator(instruction)
        term = block.instructions[-1]
        if term.opcode is Op.TJMP:
            self._fuel()
            self._emit_condition_path(term.labels[0], stop, plan, active)
            return
        if term.opcode is not Op.TBR3:
            raise WasmUnsupportedControlFlow("conditional region contains a non-branch terminator")
        self._fuel()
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
        for instruction in block.instructions[:-1]:
            self._emit_nonterminator(instruction)
        term = block.instructions[-1]
        self._fuel()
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


def _emit_export_wrapper(function_index: int, function: AssemblyFunction) -> bytes:
    code = _Code()
    for global_index in (2, 3, 4):
        code.op(0x41)
        code.i32(0)
        code.global_set(global_index)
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
    # Pop the result group into scratch locals, then push it back with every
    # f64 reinterpreted for the host.
    first_scratch = len(function.parameters)
    for offset in reversed(range(len(results))):
        code.local_set(first_scratch + offset)
    for offset, result_type in enumerate(results):
        code.local_get(first_scratch + offset)
        if result_type is Ty.F64:
            code.op(0xBF)  # f64.reinterpret_i64
    code.op(0x0B)
    return _vector((_uleb(len(results)) + bytes((_VAL_I64,)),)) + bytes(code.data)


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

    type_payload = _vector(
        bytes((0x60,))
        + _vector(bytes((item,)) for item in params)
        + _vector(bytes((item,)) for item in results)
        for params, results in signatures
    )
    frame_status_type = exhausted_type
    function_types = (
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
    for context in contexts:
        code = _FunctionEmitter(context, function_indices, functions_by_name).emit()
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
        wrapper = _emit_export_wrapper(index, function)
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
    if any(_slice_pairs(function) for function in program.functions):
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
) -> ExperimentalWasmArtifact:
    """Run the official source → verified IR → Assembly → Wasm pipeline."""

    result = compile_source(source, optimization, mode=mode)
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
) -> ExperimentalWasmArtifact:
    """Lower an existing ``compile_source`` result, so callers compile once."""

    if result.ir is None or result.assembly is None:
        raise WasmUnsupportedControlFlow(
            "source compilation did not produce ordinary IR and Assembly artifacts"
        )
    if not allow_i64_arrays:
        _reject_unsupported_i64_array_declarations(result.ast)
    verify_ir(result.ir)
    ir_bytes = json.dumps(
        result.ir.to_dict(), sort_keys=True, separators=(",", ":")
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
    )


def wasm_build_manifest(
    artifact: ExperimentalWasmArtifact,
    program: AssemblyProgram,
) -> dict[str, object]:
    """Describe a built module for hosts: exports, host types and slice ABI."""

    functions: list[dict[str, object]] = []
    for function in program.functions:
        pairs = _slice_pairs(function)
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
