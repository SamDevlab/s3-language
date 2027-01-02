"""Deterministic lowering from validated S3 Assembly to GNU x86-64."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping

from ...assembly import (
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyOpcode,
    AssemblyProgram,
    AssemblyType,
)
from .diagnostics import NativeBackendError
from .layout import FrameLayout, MemorySlot, StackRegion, layout_frame
from .registers import (
    CALLER_SAVED_ALLOCATABLE_REGISTERS,
    CALLEE_SAVED_ALLOCATABLE_REGISTERS,
    SYSV_INTEGER_ARGUMENT_REGISTERS,
)
from ...numeric_abi import SYSV_FLOAT_ARGUMENT_REGISTERS
from ...ir import (
    BITWISE_INTRINSIC_SIGNATURES,
    DYNAMIC_BUILTIN_SIGNATURES,
    IRType,
    composite_vector_runtime_cell_types,
    composite_vector_runtime_signature,
)
from .runtime import extract_runtime_symbol_references, render_runtime
from .ternary_simd import (
    emit_bitnet2b_kernel,
    emit_bitnet2b_matvec_kernel,
    emit_dot_kernel,
    emit_f64_axpy_kernel,
    emit_f64_dot_kernel,
    match_bitnet2b_matvec_loop,
    match_bitnet2b_nested_loop,
    match_hoisted_ternary_match_loop,
    match_rotated_dot_loop,
    match_rotated_f64_axpy_loop,
    match_rotated_f64_dot_loop,
    render_ternary_simd_rodata,
)
from .vector_kernels_v170 import (
    emit_f64_absmax_kernel,
    emit_f64_matvec_kernel,
    emit_f64_quant_tryte_kernel,
    emit_f64_scale_mul_kernel,
    emit_i64_relu2_gate_kernel,
    emit_i64_scale_linear_kernel,
    match_f64_matvec_loop,
    match_rotated_f64_absmax_loop,
    match_rotated_f64_quant_tryte_loop,
    match_rotated_f64_scale_mul_loop,
    match_rotated_i64_relu2_gate_loop,
    match_rotated_i64_scale_linear_loop,
)
from .allocation import AllocationPlan, analyze_allocation
from .liveness import analyze_liveness, instruction_use_def
from .residence import analyze_cross_block_residence
from .register_init_safety import analyze_register_initialization
from .instruction_budget import (
    MIN_FAST_SEGMENT_WEIGHT,
    InstructionBudgetMode,
    natural_loop_block_labels,
    parse_instruction_budget_mode,
    plan_budget_segments,
)


_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ARGUMENT_REGISTERS = SYSV_INTEGER_ARGUMENT_REGISTERS

_COMPOSITE_CELL_SIZES = {
    IRType.TRIT: 2,
    IRType.TRYTE: 2,
    IRType.I64: 8,
    IRType.F64: 8,
    IRType.STRING: 8,
    IRType.BYTES: 8,
    IRType.TEXT: 8,
    IRType.VECTOR: 8,
}
_COMPOSITE_METADATA_KINDS = {
    IRType.TRIT: 0,
    IRType.TRYTE: 1,
    IRType.I64: 2,
    IRType.F64: 2,
    IRType.STRING: 2,
    IRType.BYTES: 4,
    IRType.TEXT: 3,
    IRType.VECTOR: 2,
}


def _f64_bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", value))[0]


@lru_cache(maxsize=256)
def _signed_magic_div_i64(divisor: int) -> tuple[int, int, str]:
    """Compute signed 64-bit multiplicative inverse (magic_s64, shift, fixup)."""
    assert divisor not in (0, 1, -1) and -(1 << 63) <= divisor <= (1 << 63) - 1
    two63 = 1 << 63
    two64 = 1 << 64
    ad = -divisor if divisor < 0 else divisor
    t = two63 + (1 if divisor < 0 else 0)
    anc = t - 1 - (t % ad)
    p = 63
    q1 = two63 // anc
    r1 = two63 - q1 * anc
    q2 = two63 // ad
    r2 = two63 - q2 * ad
    while True:
        p += 1
        q1 *= 2
        r1 *= 2
        if r1 >= anc:
            q1 += 1
            r1 -= anc
        q2 *= 2
        r2 *= 2
        if r2 >= ad:
            q2 += 1
            r2 -= ad
        delta = ad - r2
        if not (q1 < delta or (q1 == delta and r1 == 0)):
            break
    magic = q2 + 1
    if divisor < 0:
        magic = two64 - magic
    magic_s64 = magic - two64 if magic >= two63 else magic
    if divisor > 0 and magic_s64 < 0:
        fixup = "add"
    elif divisor < 0 and magic_s64 > 0:
        fixup = "sub"
    else:
        fixup = "none"
    return magic_s64, p - 64, fixup


@dataclass(frozen=True, slots=True)
class FailureSite:
    index: int
    prefix: str
    suffix: str | None = None
    value_register: str | None = None
    category: str | None = None
    function_name: str | None = None
    header: str | None = None
    source_loc: str | None = None
    block: str | None = None
    op_tag: str | None = None
    detail: str | None = None

    @property
    def label(self) -> str:
        return f".L__s3_failure_site_{self.index}"

    @property
    def prefix_label(self) -> str:
        return f".L__s3_failure_prefix_{self.index}"

    @property
    def suffix_label(self) -> str:
        return f".L__s3_failure_suffix_{self.index}"


_GPR64_TO_32: dict[str, str] = {
    "rax": "eax",
    "rbx": "ebx",
    "rcx": "ecx",
    "rdx": "edx",
    "rsi": "esi",
    "rdi": "edi",
    "r8": "r8d",
    "r9": "r9d",
    "r10": "r10d",
    "r11": "r11d",
    "r12": "r12d",
    "r13": "r13d",
    "r14": "r14d",
    "r15": "r15d",
}

_INT_LITERAL_RE = re.compile(r"^-?[0-9]+$")
_FAILURE_SITE_REF_RE = re.compile(r"\.L__s3_failure_site_([0-9]+)\b")


def _emit_gpr_imm_load(phys: str, value: int) -> str:
    """Emit the shortest 64-bit GPR immediate load using 32-bit zero-extension when safe."""
    r32 = _GPR64_TO_32.get(phys)
    if value == 0 and r32 is not None:
        return f"    xor {r32}, {r32}"
    if 0 < value <= 0xFFFFFFFF and r32 is not None:
        return f"    mov {r32}, {value}"
    if -0x80000000 <= value <= 0x7FFFFFFF:
        return f"    mov {phys}, {value}"
    return f"    movabs {phys}, {value}"


def _emit_parallel_reg_moves(
    moves: list[tuple[str, str]],
    *,
    scratch: str,
    move_fn,
) -> list[str]:
    """Emit parallel register-to-register copies (dst, src) without clobbering live sources."""
    pending = [(dst, src) for dst, src in moves if dst != src]
    emitted: list[str] = []
    while pending:
        sources = {src for _, src in pending}
        progress = False
        remaining: list[tuple[str, str]] = []
        for dst, src in pending:
            if dst not in sources:
                emitted.append(move_fn(dst, src))
                progress = True
            else:
                remaining.append((dst, src))
        if progress:
            pending = remaining
            continue
        # Break one permutation cycle using the reserved scratch register.
        cycle_dst, cycle_src = pending[0]
        emitted.append(move_fn(scratch, cycle_src))
        pending = [
            (dst, scratch if src == cycle_src else src)
            for dst, src in pending
        ]
    return emitted


def mangle_function(name: str) -> str:
    if _IDENTIFIER.fullmatch(name) is None:
        raise NativeBackendError(f"unsafe function identifier {name!r}")
    return f"s3_{name}"


def function_symbol(function: AssemblyFunction) -> str:
    """Return the stable ABI symbol for exported and foreign functions."""

    if function.exported or function.external:
        if _IDENTIFIER.fullmatch(function.name) is None:
            raise NativeBackendError(f"unsafe function identifier {function.name!r}")
        return function.name
    return mangle_function(function.name)


def mangle_block(function_name: str, block_name: str) -> str:
    if (
        _IDENTIFIER.fullmatch(function_name) is None
        or _IDENTIFIER.fullmatch(block_name) is None
    ):
        raise NativeBackendError("unsafe function or block identifier")
    return (
        f".L_s3_f{len(function_name)}_{function_name}"
        f"_b{len(block_name)}_{block_name}"
    )


def mangle_static_string(static_string: str) -> str:
    if re.fullmatch(r"s[0-9]+", static_string) is None:
        raise NativeBackendError(f"unsafe static string identifier {static_string!r}")
    return f".L{static_string}"


def _address(
    region: StackRegion,
    *,
    index: str | None = None,
    scale: int = 1,
    disp_offset: int = 0,
) -> str:
    parts = ["rbp"]
    if index is not None:
        parts.append(f" + {index}" if scale == 1 else f" + {index}*{scale}")
    total_offset = region.offset + disp_offset
    if total_offset < 0:
        parts.append(f" - {-total_offset}")
    elif total_offset > 0:
        parts.append(f" + {total_offset}")
    return f"[{''.join(parts)}]"


_GPR_SUBREG_16: dict[str, str] = {
    "rax": "ax", "rbx": "bx", "rcx": "cx", "rdx": "dx",
    "rsi": "si", "rdi": "di", "r8": "r8w", "r9": "r9w",
    "r10": "r10w", "r11": "r11w", "r12": "r12w", "r13": "r13w",
    "r14": "r14w", "r15": "r15w",
}
_GPR_SUBREG_8: dict[str, str] = {
    "rax": "al", "rbx": "bl", "rcx": "cl", "rdx": "dl",
    "rsi": "sil", "rdi": "dil", "r8": "r8b", "r9": "r9b",
    "r10": "r10b", "r11": "r11b", "r12": "r12b", "r13": "r13b",
    "r14": "r14b", "r15": "r15b",
}


class X8664Emitter:
    def __init__(
        self,
        program: AssemblyProgram,
        *,
        max_frames: int,
        max_instructions: int,
        register_allocation: bool = False,
        compact_ea_by_function: Mapping[str, bool] | None = None,
        instruction_budget_mode: InstructionBudgetMode | str | None = None,
        include_standalone_entry: bool = True,
        recoverable_error_handler: str | None = None,
        hp10_by_function: Mapping[str, bool] | None = None,
        trusted_auto_guard_blocks: Mapping[str, frozenset[str]] | None = None,
        prune_unused_runtime: bool = True,
    ):
        self.program = program
        self.prune_unused_runtime = prune_unused_runtime
        self.max_frames = max_frames
        self.max_instructions = max_instructions
        self.register_allocation = register_allocation
        self.compact_ea_by_function = dict(compact_ea_by_function or {})
        self.hp10_by_function = dict(hp10_by_function or {})
        # Only blocks generated by the active V18 backend invocation
        # are permitted to be neutral for the source logical budget.
        self._trusted_auto_guard_blocks = dict(trusted_auto_guard_blocks or {})
        self.instruction_budget_mode = parse_instruction_budget_mode(
            instruction_budget_mode
        )
        self.include_standalone_entry = include_standalone_entry
        if recoverable_error_handler is not None and not _IDENTIFIER.fullmatch(
            recoverable_error_handler
        ):
            raise NativeBackendError("unsafe recoverable error handler symbol")
        self.recoverable_error_handler = recoverable_error_handler
        has_natural_loops = any(
            natural_loop_block_labels(function) for function in program.functions
        )
        self._budget_register_enabled = (
            self.register_allocation
            and self.max_instructions <= (1 << 63) - 1
            and (
                self.instruction_budget_mode is InstructionBudgetMode.PER_INSTRUCTION
                or (
                    self.instruction_budget_mode is InstructionBudgetMode.LOOP_HYBRID
                    and has_natural_loops
                )
            )
        )
        self._budget_segment_counter = 0
        self._idiv_safe_label_seq = 0
        self._vec_cpu_cache_symbols: set[str] = set()
        self._ternary_simd_rodata_flags: set[str] = set()
        self.failure_sites: list[FailureSite] = []
        self._failure_site_indexes: dict[
            tuple[str, str | None, str | None], int
        ] = {}
        self.current_function: AssemblyFunction | None = None
        self.current_block: str | None = None
        self.current_instruction: AssemblyInstruction | None = None
        self.functions = {function.name: function for function in program.functions}
        self._aggregate_field_indices: dict[tuple[str, tuple[str, ...]], int] = {}
        for fn in program.functions:
            for blk in fn.blocks:
                for ins in blk.instructions:
                    if ins.opcode is AssemblyOpcode.TAGGADDR and ins.reference_aggregate:
                        for field_idx, path in enumerate(ins.aggregate_field_paths):
                            self._aggregate_field_indices[(ins.reference_aggregate, path)] = field_idx
        self.current_plan: AllocationPlan | None = None
        self._physical_residence_active = False
        self._entry_live_registers: frozenset[int] = frozenset()
        self._safe_register_reads: frozenset[tuple[str, int, int]] = frozenset()
        self._block_safe_reads: frozenset[tuple[str, int, int]] = frozenset()
        self._initialization_tracking_registers: frozenset[int] = frozenset()
        self._const_int_registers: dict[int, tuple[str, int, int]] = {}
        self._folded_const_only_registers: frozenset[int] = frozenset()
        self._entry_block_label: str | None = None
        self._current_instruction_sites: dict[int, tuple[str, int]] = {}
        self._compact_ea_active = False
        self._compact_codegen = (
            self.instruction_budget_mode is InstructionBudgetMode.LOOP_HYBRID
        )
        self._leaf_no_frame = False
        self._leaf_callee_saved: tuple[str, ...] = ()
        self._direct_param_moves = False
        self._collect_origin_spans = False
        self._origin_spans: list[dict[str, object]] = []
        self._function_line_base = 0
        self._composite_builtins = tuple(
            sorted(
                {
                    instruction.callee
                    for function in program.functions
                    for block in function.blocks
                    for instruction in block.instructions
                    if instruction.callee is not None
                    and composite_vector_runtime_signature(instruction.callee) is not None
                }
            )
        )
        self._composite_metadata_labels = {
            name: f".L__s3_composite_meta_{index}"
            for index, name in enumerate(self._composite_builtins)
        }
        self._composite_wrapper_labels = {
            name: f"__s3_builtin_composite_{index}"
            for index, name in enumerate(self._composite_builtins)
        }

    def emit(self) -> str:
        self._origin_spans.clear()
        lines = [
            ".intel_syntax noprefix",
            "# Generated deterministically by the S3 Linux x86-64 backend.",
            ".section .text",
        ]
        for function in self.program.functions:
            self._function_line_base = len(lines)
            lines.extend(self._emit_function(function))
            lines.append("")
        lines.extend(self._render_composite_vector_wrappers())
        referenced_failure_indexes = (
            self._collect_referenced_failure_sites(lines)
            if self._compact_codegen
            else frozenset(site.index for site in self.failure_sites)
        )
        failure_handlers, failure_data = self._render_failure_sections(
            referenced_failure_indexes
        )
        lines.extend(failure_handlers)
        lines.extend(self._render_static_string_data())
        lines.extend(failure_data)
        lines.extend(self._render_composite_vector_metadata())
        if self._budget_register_enabled:
            lines.extend(self._render_budget_state())
        if self._ternary_simd_rodata_flags:
            lines.extend(render_ternary_simd_rodata(self._ternary_simd_rodata_flags))
        if self._vec_cpu_cache_symbols:
            lines.append(".section .bss")
            for cap_sym in sorted(self._vec_cpu_cache_symbols):
                lines.extend((f".local {cap_sym}", f"{cap_sym}:", "    .zero 1"))
            lines.append("")
        referenced_runtime_symbols = (
            extract_runtime_symbol_references(lines)
            if self.prune_unused_runtime
            else None
        )
        main_fn = next(
            (fn for fn in self.program.functions if fn.name == "main"),
            None,
        )
        main_return_f64 = (
            main_fn is not None and main_fn.return_type is AssemblyType.F64
        )
        lines.append(
            render_runtime(
                include_standalone_entry=self.include_standalone_entry,
                recoverable_error_handler=self.recoverable_error_handler,
                referenced_symbols=referenced_runtime_symbols,
                main_return_f64=main_return_f64,
                max_instructions=self.max_instructions,
                uses_remaining_budget=self._budget_register_enabled,
            ).rstrip()
        )
        return "\n".join(lines) + "\n"

    def emit_with_origins(self) -> tuple[str, tuple[dict[str, object], ...]]:
        """Emit unchanged native text plus an opt-in Assembly-to-text line map."""

        self._collect_origin_spans = True
        try:
            text = self.emit()
            return text, tuple(self._origin_spans)
        finally:
            self._collect_origin_spans = False

    def _append_instruction_emission(
        self,
        lines: list[str],
        emitted: list[str],
        function: AssemblyFunction,
        block: str,
        instruction_indexes: tuple[int, ...],
        instructions: tuple[AssemblyInstruction, ...],
    ) -> None:
        first_local_line = len(lines) + 1
        lines.extend(emitted)
        if not self._collect_origin_spans:
            return
        last_local_line = len(lines)
        self._origin_spans.append(
            {
                "function": function.name,
                "block": block,
                "assembly_instruction_indexes": list(instruction_indexes),
                "assembly_opcodes": [instruction.opcode.value for instruction in instructions],
                "source_locations": [
                    instruction.source.to_dict()
                    for instruction in instructions
                    if instruction.source is not None
                ],
                "native_assembly_line_range": (
                    [
                        self._function_line_base + first_local_line,
                        self._function_line_base + last_local_line,
                    ]
                    if last_local_line >= first_local_line
                    else None
                ),
                "mapping_status": "MAPPED" if last_local_line >= first_local_line else "NO_EMITTED_LINES",
                "fused_assembly_operations": len(instruction_indexes) > 1,
            }
        )

    def _emit_function(self, function: AssemblyFunction) -> list[str]:
        if function.external:
            return []
        self._compact_ea_active = self.compact_ea_by_function.get(function.name, False)
        initialization = analyze_register_initialization(
            function,
            allow_slice_only_refs=self.register_allocation,
            allow_calls=self.register_allocation,
        )
        self._safe_register_reads = initialization.safe_reads
        self._initialization_tracking_registers = initialization.tracked_registers
        self._block_safe_reads = self._analyze_local_safe_reads(function)
        self._entry_block_label = function.blocks[0].label if function.blocks else None
        self._const_int_registers = self._analyze_const_int_registers(function)
        (
            self._entry_fully_initialized_memories,
            self._entry_memory_last_store_idx,
            self._entry_unique_immutable_stores,
            self._unobserved_init_memories,
        ) = self._analyze_entry_memory_init(function)
        self._proven_in_range_registers = self._analyze_proven_in_range_registers(
            function
        )
        self._proven_fixed_array_bounds = self._analyze_proven_fixed_array_bounds(
            function
        )
        self._current_instruction_sites = {
            id(instruction): (block.label, index)
            for block in function.blocks
            for index, instruction in enumerate(block.instructions)
        }
        ignore_proven_lengths = (
            self.register_allocation and not self._compact_ea_active
        )
        prefetched_liveness = (
            analyze_liveness(
                function,
                ignore_proven_slice_lengths=ignore_proven_lengths,
            )
            if function.blocks
            else None
        )
        self._entry_live_registers = (
            prefetched_liveness.blocks[function.blocks[0].label].live_in
            if prefetched_liveness is not None
            else frozenset()
        )
        self._folded_const_only_registers = self._analyze_folded_const_only_registers(
            function
        )
        if self.register_allocation:
            plan = analyze_allocation(
                function,
                reserved_registers=(
                    frozenset({"r15"}) if self._budget_register_enabled else frozenset()
                ),
                ignore_proven_slice_lengths=ignore_proven_lengths,
                liveness=prefetched_liveness,
                ignored_registers=self._folded_const_only_registers,
            )
            self.current_plan = plan
            physical_registers = plan.used_physical_registers
            if self._budget_register_enabled:
                physical_registers = (*physical_registers, "r15")
            if self._compact_codegen:
                has_calls_or_helpers = any(
                    ins.opcode in {AssemblyOpcode.TCALL, AssemblyOpcode.TMIN, AssemblyOpcode.TMAX}
                    or ins.opcode.name.startswith("TVEC_")
                    for blk in function.blocks
                    for ins in blk.instructions
                )
                call_arg_regs: set[int] = set()
                vec_regs: set[int] = set()
                referenced_regs: set[int] = set(self._entry_live_registers)
                referenced_mems: set[int] = set()
                has_agg_addr = False
                for blk in function.blocks:
                    for ins in blk.instructions:
                        referenced_regs.update(ins.registers)
                        if ins.memory is not None:
                            referenced_mems.add(ins.memory)
                        if ins.opcode is AssemblyOpcode.TCALL:
                            call_arg_regs.update(ins.registers[ins.result_width:])
                        elif ins.opcode is AssemblyOpcode.TAGGADDR:
                            has_agg_addr = True
                        elif ins.opcode.name.startswith("TVEC_"):
                            vec_regs.update(ins.registers)
                param_regs = {p.register for p in function.parameters}
                has_f64_param = any(
                    p.type is AssemblyType.F64 for p in function.parameters
                )
                extra_sret = 1 if function.result_width > 1 else 0
                if has_f64_param:
                    int_arg_count = sum(1 for p in function.parameters if p.type is not AssemblyType.F64) + extra_sret
                    flt_arg_count = sum(1 for p in function.parameters if p.type is AssemblyType.F64)
                    has_stack_params = (
                        int_arg_count > len(_ARGUMENT_REGISTERS)
                        or flt_arg_count > len(SYSV_FLOAT_ARGUMENT_REGISTERS)
                    )
                else:
                    has_stack_params = (len(function.parameters) + extra_sret) > len(_ARGUMENT_REGISTERS)
                need_stack_slot: set[int] = set()
                for reg_idx, reg_type in function.all_register_types.items():
                    if reg_idx in self._folded_const_only_registers or reg_idx not in referenced_regs:
                        continue
                    if (
                        plan.physical_register(reg_idx) is None
                        or reg_idx in self._initialization_tracking_registers
                        or reg_type in {AssemblyType.F64X2, AssemblyType.F64X4}
                        or reg_idx in call_arg_regs
                        or reg_idx in vec_regs
                    ):
                        need_stack_slot.add(reg_idx)
                has_param_class_mismatch = any(
                    p.register in self._entry_live_registers
                    and (
                        plan.physical_register(p.register) is None
                        or (
                            (p.type is AssemblyType.F64)
                            != plan.physical_register(p.register).startswith("xmm")
                        )
                    )
                    for p in function.parameters
                )
                can_direct_params = (
                    function.result_width == 1
                    and not has_stack_params
                    and not (param_regs & need_stack_slot)
                    and not has_param_class_mismatch
                )
                if not can_direct_params:
                    need_stack_slot.update(param_regs)
                self._direct_param_moves = can_direct_params
                no_stack_slot_registers = frozenset(
                    reg_idx
                    for reg_idx in function.all_register_types
                    if reg_idx not in need_stack_slot
                    and reg_idx not in self._folded_const_only_registers
                )
                leaf_no_frame = (
                    self.recoverable_error_handler is None
                    and function.result_width == 1
                    and not has_calls_or_helpers
                    and not has_stack_params
                    and not referenced_mems
                    and not has_agg_addr
                    and not need_stack_slot
                )
                self._leaf_no_frame = leaf_no_frame
                self._leaf_callee_saved = (
                    tuple(
                        r
                        for r in CALLEE_SAVED_ALLOCATABLE_REGISTERS
                        if r in physical_registers
                    )
                    if leaf_no_frame
                    else ()
                )
                layout = layout_frame(
                    function,
                    physical_registers,
                    ignored_registers=self._folded_const_only_registers,
                    no_stack_slot_registers=no_stack_slot_registers,
                    used_memories=frozenset(referenced_mems),
                    omit_callee_saved_slots=leaf_no_frame,
                    omit_caller_saved_spill_slots=not has_calls_or_helpers,
                )
            else:
                self._leaf_no_frame = False
                self._leaf_callee_saved = ()
                self._direct_param_moves = False
                layout = layout_frame(
                    function,
                    physical_registers,
                    ignored_registers=self._folded_const_only_registers,
                )
        else:
            plan = analyze_cross_block_residence(function)
            self.current_plan = plan if plan.has_any_allocations else None
            self._leaf_no_frame = False
            self._leaf_callee_saved = ()
            self._direct_param_moves = False
            layout = layout_frame(function, plan.used_physical_registers)
        self._physical_residence_active = self.current_plan is not None
        symbol = function_symbol(function)
        if self._compact_codegen:
            frame_failure = self._new_failure_site(
                category="frame limit",
                function=function.name,
                block="entry",
                opcode="ENTER",
                instruction=None,
                detail=f"depth {self.max_frames + 1} exceeds limit {self.max_frames}\n",
            )
        else:
            frame_failure = self._new_failure_site(
                category="frame limit",
                function=function.name,
                block="entry",
                opcode="ENTER",
                instruction=None,
                detail_prefix="depth ",
                detail_suffix=f" exceeds limit {self.max_frames}\n",
                value_register="qword ptr [rip + __s3_frame_count]",
            )
        lines = [
            f".globl {symbol}",
            f".type {symbol}, @function",
            f"{symbol}:",
            "    inc qword ptr [rip + __s3_frame_count]",
            (
                "    cmp qword ptr [rip + __s3_frame_count], "
                f"{self.max_frames}"
            ),
            f"    jg {frame_failure}",
        ]
        # The instruction budget belongs to the process, not to one
        # invocation of an exported FFI function. Resetting it here would
        # allow repeated calls through ctypes to bypass the limit.
        if self._leaf_no_frame:
            for phys in self._leaf_callee_saved:
                lines.append(f"    push {phys}")
        else:
            lines.extend(
                [
                    "    push rbp",
                    "    mov rbp, rsp",
                ]
            )
            if layout.frame_size:
                lines.append(f"    sub rsp, {layout.frame_size}")
            if self._physical_residence_active and self.current_plan:
                for phys in CALLEE_SAVED_ALLOCATABLE_REGISTERS:
                    if phys not in self.current_plan.used_physical_registers:
                        continue
                    slot = layout.callee_saved_slot(phys)
                    lines.append(f"    mov qword ptr {_address(slot.region)}, {phys}")
            if self._budget_register_enabled:
                budget_slot = layout.callee_saved_slot("r15")
                lines.append(
                    f"    mov qword ptr {_address(budget_slot.region)}, r15"
                )
        lines.extend(self._save_parameters(function, layout))
        lines.extend(self._initialize_metadata(function, layout))
        if self._budget_register_enabled:
            lines.extend(self._load_budget_remaining())
        if not (self._compact_codegen and function.blocks and function.blocks[0].label == "entry"):
            lines.append(f"    jmp {mangle_block(function.name, 'entry')}")
        function_liveness = (
            prefetched_liveness
            if prefetched_liveness is not None and not ignore_proven_lengths
            else analyze_liveness(function)
        )
        if self.instruction_budget_mode in {
            InstructionBudgetMode.EXACT_SEGMENT,
            InstructionBudgetMode.LOOP_HYBRID,
        }:
            lines.extend(
                self._emit_exact_segment_blocks(
                    function,
                    layout,
                    function_liveness,
                )
            )
        else:
            for block in function.blocks:
                lines.append(f"{mangle_block(function.name, block.label)}:")
                instruction_index = 0
                while instruction_index < len(block.instructions):
                    if self._can_fuse_tcmp_tbr3(
                        block,
                        instruction_index,
                        function_liveness,
                    ):
                        self._append_instruction_emission(
                            lines,
                            self._emit_tcmp_tbr3(
                                function,
                                block.label,
                                layout,
                                block.instructions[instruction_index],
                                block.instructions[instruction_index + 1],
                            ),
                            function,
                            block.label,
                            (instruction_index, instruction_index + 1),
                            (block.instructions[instruction_index], block.instructions[instruction_index + 1]),
                        )
                        instruction_index += 2
                        continue
                    self._append_instruction_emission(
                        lines,
                        self._emit_instruction(
                            function,
                            block.label,
                            layout,
                            block.instructions[instruction_index],
                        ),
                        function,
                        block.label,
                        (instruction_index,),
                        (block.instructions[instruction_index],),
                    )
                    instruction_index += 1
        lines.append(f".size {symbol}, .-{symbol}")
        return lines

    def _emit_exact_segment_blocks(
        self,
        function: AssemblyFunction,
        layout: FrameLayout,
        function_liveness,
    ) -> list[str]:
        plan = plan_budget_segments(function)
        loop_blocks = (
            natural_loop_block_labels(function)
            if self.instruction_budget_mode is InstructionBudgetMode.LOOP_HYBRID
            else None
        )
        by_block: dict[str, list] = {}
        for segment in plan.segments:
            by_block.setdefault(segment.block, []).append(segment)

        # Compute emitted-CFG reachability (fused TREL+TBR3 only jumps to neg/zero, never pos).
        block_by_label = {b.label: b for b in function.blocks}
        emitted_succs: dict[str, tuple[str, ...]] = {}
        for b in function.blocks:
            if not b.instructions:
                emitted_succs[b.label] = ()
                continue
            term = b.instructions[-1]
            if term.opcode is AssemblyOpcode.TJMP:
                emitted_succs[b.label] = (term.labels[0],) if term.labels else ()
            elif term.opcode is AssemblyOpcode.TBR3:
                if (
                    len(b.instructions) >= 2
                    and b.instructions[-2].opcode is AssemblyOpcode.TREL
                    and self._can_fuse_tcmp_tbr3(b, len(b.instructions) - 2, function_liveness)
                ):
                    emitted_succs[b.label] = (term.labels[0], term.labels[1])
                else:
                    emitted_succs[b.label] = tuple(term.labels)
            else:
                emitted_succs[b.label] = ()
        reachable_labels: set[str] = set()
        if function.blocks:
            work = [function.blocks[0].label]
            while work:
                cur_lbl = work.pop()
                if cur_lbl in reachable_labels or cur_lbl not in block_by_label:
                    continue
                reachable_labels.add(cur_lbl)
                for nxt_lbl in emitted_succs.get(cur_lbl, ()):
                    if nxt_lbl not in reachable_labels:
                        work.append(nxt_lbl)
        reachable_blocks = [b for b in function.blocks if b.label in reachable_labels]

        # Identify single-entry 2-way integer counting loops (cond -> body -> cond),
        # acyclic multi-block loops eligible for telescoping-slack single-check
        # budgeting, and general multi-block single-latch loops suitable for
        # bottom-tested rotation in LOOP_HYBRID register-budget mode.
        rotated_pairs: dict[str, AssemblyBlock] = {}
        rotated_bodies: set[str] = set()
        rotated_multiblock_headers: dict[str, tuple[str, int]] = {}  # cond_lbl -> (body_lbl, w_cond)
        rotated_multiblock_latches: dict[str, tuple[AssemblyBlock, AssemblyInstruction, AssemblyInstruction, int]] = {}
        hoisted_loops: dict[str, dict[str, object]] = {}
        hoisted_member_blocks: set[str] = set()
        nat_loops_by_hdr: dict[str, set[str]] = {}
        if (
            self.instruction_budget_mode is InstructionBudgetMode.LOOP_HYBRID
            and self._budget_register_enabled
            and loop_blocks
            and reachable_blocks
        ):
            from .loop_bounds import _find_natural_loops

            entry_label = reachable_blocks[0].label
            preds: dict[str, set[str]] = {b.label: set() for b in reachable_blocks}
            for b in reachable_blocks:
                for tgt in emitted_succs.get(b.label, ()):
                    if tgt in preds:
                        preds[tgt].add(b.label)
            nat_loops_by_hdr = {
                hdr: (lblocks & reachable_labels)
                for hdr, lblocks in _find_natural_loops(function)
                if hdr in reachable_labels
            }
            for b in reachable_blocks:
                if (
                    b.label not in loop_blocks
                    or len(b.instructions) != 2
                    or len(by_block.get(b.label, ())) != 1
                    or not self._can_fuse_tcmp_tbr3(b, 0, function_liveness)
                ):
                    continue
                cmp_ins, br_ins = b.instructions
                if cmp_ins.opcode is not AssemblyOpcode.TREL:
                    continue
                if self._reg_type(function, cmp_ins.registers[1]) is AssemblyType.F64:
                    continue
                body_lbl, zero_lbl, _pos_lbl = br_ins.labels
                if (
                    body_lbl == b.label
                    or body_lbl == entry_label
                    or body_lbl == zero_lbl
                    or body_lbl in rotated_bodies
                    or body_lbl in hoisted_member_blocks
                    or body_lbl not in loop_blocks
                    or body_lbl not in reachable_labels
                    or preds.get(body_lbl) != {b.label}
                ):
                    continue
                body_blk = block_by_label.get(body_lbl)
                body_segs = by_block.get(body_lbl, ())
                w_cond = by_block[b.label][0].logical_weight
                if (
                    body_blk is not None
                    and len(body_blk.instructions) >= 2
                    and len(body_segs) == 1
                    and body_blk.instructions[-1].opcode is AssemblyOpcode.TJMP
                    and body_blk.instructions[-1].labels[0] == b.label
                    and w_cond >= MIN_FAST_SEGMENT_WEIGHT
                    and body_segs[0].logical_weight >= MIN_FAST_SEGMENT_WEIGHT
                    and w_cond + body_segs[0].logical_weight <= self.max_instructions
                ):
                    rotated_pairs[b.label] = body_blk
                    rotated_bodies.add(body_lbl)
                    continue

                # Multi-block loop with a single backedge latch jumping to header
                lblocks = nat_loops_by_hdr.get(b.label)
                if not lblocks or w_cond < MIN_FAST_SEGMENT_WEIGHT:
                    continue
                backedge_preds = [p for p in preds.get(b.label, ()) if p in lblocks and p != b.label]
                if len(backedge_preds) != 1:
                    continue
                latch_lbl = backedge_preds[0]
                if (
                    latch_lbl in rotated_bodies
                    or latch_lbl in rotated_multiblock_latches
                    or latch_lbl in hoisted_member_blocks
                ):
                    continue
                latch_blk = block_by_label.get(latch_lbl)
                latch_segs = by_block.get(latch_lbl, ())
                if (
                    latch_blk is None
                    or len(latch_blk.instructions) < 2
                    or len(latch_segs) != 1
                    or latch_blk.instructions[-1].opcode is not AssemblyOpcode.TJMP
                    or latch_blk.instructions[-1].labels[0] != b.label
                    or latch_segs[0].logical_weight < MIN_FAST_SEGMENT_WEIGHT
                    or w_cond + latch_segs[0].logical_weight > self.max_instructions
                ):
                    continue

                # Check if the multi-block body is a clean acyclic DAG eligible for
                # telescoping-slack whole-iteration budget hoisting.
                body_set = lblocks - {b.label}
                can_hoist = (
                    2 <= len(body_set) <= 16
                    and not (body_set & rotated_bodies)
                    and not (body_set & hoisted_member_blocks)
                    and all(len(by_block.get(lbl, ())) == 1 for lbl in body_set)
                    and all(
                        (preds.get(lbl, set()) - body_set) == ({b.label} if lbl == body_lbl else set())
                        for lbl in body_set
                    )
                )
                if can_hoist:
                    dag_succs: dict[str, list[str]] = {}
                    dag_preds: dict[str, list[str]] = {lbl: [] for lbl in body_set}
                    for lbl in body_set:
                        if lbl == latch_lbl:
                            dag_succs[lbl] = []
                            continue
                        succs = [s for s in emitted_succs.get(lbl, ()) if s != b.label]
                        if not succs or any(s not in body_set for s in succs):
                            can_hoist = False
                            break
                        dag_succs[lbl] = list(dict.fromkeys(succs))
                        for s in dag_succs[lbl]:
                            dag_preds[s].append(lbl)
                if can_hoist:
                    indeg = {lbl: len(dag_preds[lbl]) for lbl in body_set}
                    ready = [lbl for lbl in (body_lbl,) if indeg.get(lbl, 1) == 0]
                    topo: list[str] = []
                    while ready:
                        u = ready.pop()
                        topo.append(u)
                        for s in reversed(dag_succs[u]):
                            indeg[s] -= 1
                            if indeg[s] == 0:
                                ready.append(s)
                    if len(topo) == len(body_set) and topo[0] == body_lbl and topo[-1] == latch_lbl:
                        weights = {lbl: by_block[lbl][0].logical_weight for lbl in body_set}
                        max_rem: dict[str, int] = {latch_lbl: weights[latch_lbl] + w_cond}
                        for lbl in reversed(topo[:-1]):
                            max_rem[lbl] = weights[lbl] + max(max_rem[s] for s in dag_succs[lbl])
                        w_max = max_rem[body_lbl]
                        slack_credit: dict[str, int] = {}
                        slack_ok = (
                            MIN_FAST_SEGMENT_WEIGHT <= w_max <= 0x7FFFFFFF
                            and w_max <= self.max_instructions
                        )
                        if slack_ok:
                            for v in topo[1:]:
                                incoming_slacks = {
                                    (max_rem[u] - weights[u]) - max_rem[v]
                                    for u in dag_preds[v]
                                }
                                if len(incoming_slacks) != 1:
                                    slack_ok = False
                                    break
                                sc = next(iter(incoming_slacks))
                                if sc < 0:
                                    slack_ok = False
                                    break
                                if sc > 0:
                                    slack_credit[v] = sc
                        if slack_ok:
                            latch_preds = dag_preds[latch_lbl]
                            inline_latch = (
                                len(latch_blk.instructions) <= 3
                                and 1 <= len(latch_preds) <= 4
                                and all(
                                    block_by_label[p].instructions[-1].opcode is AssemblyOpcode.TJMP
                                    and block_by_label[p].instructions[-1].labels[0] == latch_lbl
                                    for p in latch_preds
                                )
                            )
                            hoisted_loops[b.label] = {
                                "cond_blk": b,
                                "cmp_ins": cmp_ins,
                                "br_ins": br_ins,
                                "w_cond": w_cond,
                                "w_max": w_max,
                                "body_lbl": body_lbl,
                                "latch_lbl": latch_lbl,
                                "topo": topo,
                                "slack_credit": slack_credit,
                                "inline_latch": inline_latch,
                                "body_set": body_set,
                            }
                            hoisted_member_blocks.update(body_set)
                            continue

                rotated_multiblock_headers[b.label] = (body_lbl, w_cond)
                rotated_multiblock_latches[latch_lbl] = (b, cmp_ins, br_ins, w_cond)

        skip_top_level = rotated_bodies | hoisted_member_blocks
        if (
            self.instruction_budget_mode is InstructionBudgetMode.LOOP_HYBRID
            and nat_loops_by_hdr
        ):
            ordered_blocks: list[AssemblyBlock] = []
            placed: set[str] = set()
            for b in reachable_blocks:
                if b.label in placed or b.label in skip_top_level:
                    continue
                ordered_blocks.append(b)
                placed.add(b.label)
                if b.label in nat_loops_by_hdr and b.label not in hoisted_loops and b.label not in rotated_pairs:
                    lset = nat_loops_by_hdr[b.label]
                    for lb in reachable_blocks:
                        if lb.label in lset and lb.label not in placed and lb.label not in skip_top_level:
                            ordered_blocks.append(lb)
                            placed.add(lb.label)
        else:
            ordered_blocks = [b for b in reachable_blocks if b.label not in skip_top_level]

        ordered_emit_labels = [b.label for b in ordered_blocks]
        next_emit_map = {
            lbl: (ordered_emit_labels[idx + 1] if idx + 1 < len(ordered_emit_labels) else None)
            for idx, lbl in enumerate(ordered_emit_labels)
        }
        lines: list[str] = []
        deferred_cold: list[str] = []
        for block in ordered_blocks:
            if block.label in self._trusted_auto_guard_blocks.get(function.name,()):
                lines.append(f"{mangle_block(function.name, block.label)}:")
                lines.extend(self._emit_instruction_sequence(
                    function,block,layout,function_liveness,0,
                    len(block.instructions)-1,include_budget=False,
                    next_emit_label=next_emit_map.get(block.label),
                ))
                continue
            if block.label in rotated_pairs:
                body_blk = rotated_pairs[block.label]
                seg_c = by_block[block.label][0]
                seg_b = by_block[body_blk.label][0]
                cond_mangled = mangle_block(function.name, block.label)
                body_mangled = mangle_block(function.name, body_blk.label)
                cmp_ins, br_ins = block.instructions
                exit_lbl = br_ins.labels[1]

                # Entry guard: deduct W_c, exit if false, else fall through to loop body.
                w_c = seg_c.logical_weight
                w_bc = seg_b.logical_weight + w_c
                trip_hoist = self._analyze_trip_budget_hoist(
                    function,
                    cmp_ins,
                    (body_blk,),
                    body_blk,
                    w_bc,
                )
                lines.append(f"{cond_mangled}:")
                slow_cond_id = self._budget_segment_counter
                self._budget_segment_counter += 1
                slow_cond_lbl = f".L__s3_budget_{slow_cond_id}_slow"
                slow_loop_id = self._budget_segment_counter
                self._budget_segment_counter += 1
                slow_loop_lbl = f".L__s3_budget_{slow_loop_id}_slow"
                if w_c <= 0x7FFFFFFF:
                    lines.extend((f"    sub r15, {w_c}", f"    js {slow_cond_lbl}"))
                else:
                    lines.extend((f"    movabs r11, {w_c}", "    cmp r15, r11", f"    jl {slow_cond_lbl}", "    sub r15, r11"))
                self._append_instruction_emission(
                    lines,
                    self._emit_tcmp_tbr3(
                        function,
                        block.label,
                        layout,
                        cmp_ins,
                        br_ins,
                        include_budget=False,
                        branch_mode="fallthrough_true",
                    ),
                    function,
                    block.label,
                    (0, 1),
                    (cmp_ins, br_ins),
                )
                if trip_hoist is not None:
                    lines.extend(
                        self._emit_trip_budget_check(
                            trip_hoist,
                            w_bc,
                            slow_loop_lbl,
                        )
                    )
                    if trip_hoist[2] == 2 and trip_hoist[3] == 1:
                        dot_spec = match_rotated_dot_loop(self, function, cmp_ins, body_blk)
                        if dot_spec is not None:
                            lines.extend(
                                emit_dot_kernel(
                                    self,
                                    layout,
                                    dot_spec,
                                    exit_mangled=mangle_block(function.name, exit_lbl),
                                    scalar_fallback_mangled=body_mangled,
                                    slow_budget_mangled=slow_loop_lbl,
                                )
                            )
                        else:
                            f64_dot_spec = match_rotated_f64_dot_loop(self, function, cmp_ins, body_blk)
                            if f64_dot_spec is not None:
                                lines.extend(
                                    emit_f64_dot_kernel(
                                        self,
                                        layout,
                                        f64_dot_spec,
                                        exit_mangled=mangle_block(function.name, exit_lbl),
                                        scalar_fallback_mangled=body_mangled,
                                    )
                                )
                            else:
                                f64_axpy_spec = match_rotated_f64_axpy_loop(self, function, cmp_ins, body_blk)
                                if f64_axpy_spec is not None:
                                    lines.extend(
                                        emit_f64_axpy_kernel(
                                            self,
                                            layout,
                                            f64_axpy_spec,
                                            exit_mangled=mangle_block(function.name, exit_lbl),
                                            scalar_fallback_mangled=body_mangled,
                                        )
                                    )
                                else:
                                    for _matcher, _emitter in (
                                        (match_rotated_f64_absmax_loop, emit_f64_absmax_kernel),
                                        (match_rotated_f64_quant_tryte_loop, emit_f64_quant_tryte_kernel),
                                        (match_rotated_f64_scale_mul_loop, emit_f64_scale_mul_kernel),
                                        (match_rotated_i64_scale_linear_loop, emit_i64_scale_linear_kernel),
                                        (match_rotated_i64_relu2_gate_loop, emit_i64_relu2_gate_kernel),
                                    ):
                                        _v170_spec = _matcher(self, function, cmp_ins, body_blk)
                                        if _v170_spec is not None:
                                            lines.extend(
                                                _emitter(
                                                    self,
                                                    layout,
                                                    _v170_spec,
                                                    exit_mangled=mangle_block(function.name, exit_lbl),
                                                    scalar_fallback_mangled=body_mangled,
                                                )
                                            )
                                            break
                deferred_cold.append(f"{slow_cond_lbl}:")
                if w_c <= 0x7FFFFFFF:
                    deferred_cold.append(f"    add r15, {w_c}")
                slow_cond_emitted = self._emit_tcmp_tbr3(
                    function,
                    block.label,
                    layout,
                    cmp_ins,
                    br_ins,
                    include_budget=True,
                )
                if trip_hoist is not None:
                    slow_cond_emitted = [
                        sline.replace(body_mangled, slow_loop_lbl)
                        if body_mangled in sline
                        else sline
                        for sline in slow_cond_emitted
                    ]
                self._append_instruction_emission(
                    deferred_cold,
                    slow_cond_emitted,
                    function,
                    block.label,
                    (0, 1),
                    (cmp_ins, br_ins),
                )

                # Rotated bottom-tested loop: deduct W_b + W_c once per iter (or pre-deducted for all trips).
                lines.append(f"{body_mangled}:")
                if trip_hoist is None:
                    if w_bc <= 0x7FFFFFFF:
                        lines.extend((f"    sub r15, {w_bc}", f"    js {slow_loop_lbl}"))
                    else:
                        lines.extend((f"    movabs r11, {w_bc}", "    cmp r15, r11", f"    jl {slow_loop_lbl}", "    sub r15, r11"))
                lines.extend(
                    self._emit_instruction_sequence(
                        function,
                        body_blk,
                        layout,
                        function_liveness,
                        0,
                        len(body_blk.instructions) - 2,
                        include_budget=False,
                    )
                )
                self._append_instruction_emission(
                    lines,
                    self._emit_tcmp_tbr3(
                        function,
                        block.label,
                        layout,
                        cmp_ins,
                        br_ins,
                        include_budget=False,
                        branch_mode="loop_backedge",
                        fallthrough_exit=(exit_lbl == next_emit_map.get(block.label)),
                    ),
                    function,
                    block.label,
                    (0, 1),
                    (cmp_ins, br_ins),
                )
                deferred_cold.append(f"{slow_loop_lbl}:")
                if trip_hoist is None and w_bc <= 0x7FFFFFFF:
                    deferred_cold.append(f"    add r15, {w_bc}")
                deferred_cold.extend(
                    self._emit_instruction_sequence(
                        function,
                        body_blk,
                        layout,
                        function_liveness,
                        0,
                        len(body_blk.instructions) - 1,
                        include_budget=True,
                    )
                )
                continue

            if block.label in hoisted_loops:
                hinfo = hoisted_loops[block.label]
                cmp_ins = hinfo["cmp_ins"]
                br_ins = hinfo["br_ins"]
                w_cond = hinfo["w_cond"]
                w_max = hinfo["w_max"]
                body_lbl = hinfo["body_lbl"]
                latch_lbl = hinfo["latch_lbl"]
                topo = hinfo["topo"]
                slack_credit = hinfo["slack_credit"]
                inline_latch = hinfo["inline_latch"]
                exit_lbl = br_ins.labels[1]
                after_loop_lbl = next_emit_map.get(block.label)
                latch_blk = block_by_label[latch_lbl]
                trip_hoist = self._analyze_trip_budget_hoist(
                    function,
                    cmp_ins,
                    tuple(block_by_label[lbl] for lbl in topo),
                    latch_blk,
                    w_max,
                )

                # Entry guard
                lines.append(f"{mangle_block(function.name, block.label)}:")
                slow_cond_id = self._budget_segment_counter
                self._budget_segment_counter += 1
                slow_cond_lbl = f".L__s3_budget_{slow_cond_id}_slow"
                slow_loop_id = self._budget_segment_counter
                self._budget_segment_counter += 1
                slow_loop_lbl = f".L__s3_budget_{slow_loop_id}_slow"
                if w_cond <= 0x7FFFFFFF:
                    lines.extend((f"    sub r15, {w_cond}", f"    js {slow_cond_lbl}"))
                else:
                    lines.extend((f"    movabs r11, {w_cond}", "    cmp r15, r11", f"    jl {slow_cond_lbl}", "    sub r15, r11"))
                self._append_instruction_emission(
                    lines,
                    self._emit_tcmp_tbr3(
                        function,
                        block.label,
                        layout,
                        cmp_ins,
                        br_ins,
                        include_budget=False,
                        branch_mode="fallthrough_true",
                    ),
                    function,
                    block.label,
                    (0, 1),
                    (cmp_ins, br_ins),
                )
                if trip_hoist is not None:
                    lines.extend(
                        self._emit_trip_budget_check(
                            trip_hoist,
                            w_max,
                            slow_loop_lbl,
                        )
                    )
                    if trip_hoist[2] == 2 and trip_hoist[3] == 1:
                        match_spec = match_hoisted_ternary_match_loop(
                            self,
                            function,
                            cmp_ins,
                            body_lbl,
                            topo,
                            latch_blk,
                            block_by_label,
                        )
                        if match_spec is not None:
                            lines.extend(
                                emit_dot_kernel(
                                    self,
                                    layout,
                                    match_spec,
                                    exit_mangled=mangle_block(function.name, exit_lbl),
                                    scalar_fallback_mangled=mangle_block(function.name, body_lbl),
                                    slow_budget_mangled=slow_loop_lbl,
                                )
                            )
                deferred_cold.append(f"{slow_cond_lbl}:")
                if w_cond <= 0x7FFFFFFF:
                    deferred_cold.append(f"    add r15, {w_cond}")
                slow_cond_emitted = self._emit_tcmp_tbr3(
                    function,
                    block.label,
                    layout,
                    cmp_ins,
                    br_ins,
                    include_budget=True,
                )
                if trip_hoist is not None:
                    body_mangled_h = mangle_block(function.name, body_lbl)
                    slow_cond_emitted = [
                        sline.replace(body_mangled_h, slow_loop_lbl)
                        if body_mangled_h in sline
                        else sline
                        for sline in slow_cond_emitted
                    ]
                self._append_instruction_emission(
                    deferred_cold,
                    slow_cond_emitted,
                    function,
                    block.label,
                    (0, 1),
                    (cmp_ins, br_ins),
                )

                # Fast-path loop body with pre-entry or per-iteration budget check + telescoping slack credits
                fast_order = [lbl for lbl in topo if not (inline_latch and lbl == latch_lbl)]
                for f_idx, member_lbl in enumerate(fast_order):
                    member_blk = block_by_label[member_lbl]
                    member_next = (
                        fast_order[f_idx + 1]
                        if f_idx + 1 < len(fast_order)
                        else after_loop_lbl
                    )
                    if member_lbl == body_lbl and trip_hoist is not None:
                        lines.append("    .p2align 5, 0x90")
                    lines.append(f"{mangle_block(function.name, member_lbl)}:")
                    if member_lbl == body_lbl and trip_hoist is None:
                        lines.extend((f"    sub r15, {w_max}", f"    js {slow_loop_lbl}"))
                    sc = slack_credit.get(member_lbl, 0)
                    if sc > 0:
                        lines.append(f"    add r15, {sc}")
                    if (
                        inline_latch
                        and member_blk.instructions[-1].opcode is AssemblyOpcode.TJMP
                        and member_blk.instructions[-1].labels[0] == latch_lbl
                    ):
                        if len(member_blk.instructions) >= 2:
                            lines.extend(
                                self._emit_instruction_sequence(
                                    function,
                                    member_blk,
                                    layout,
                                    function_liveness,
                                    0,
                                    len(member_blk.instructions) - 2,
                                    include_budget=False,
                                )
                            )
                        if len(latch_blk.instructions) >= 2:
                            lines.extend(
                                self._emit_instruction_sequence(
                                    function,
                                    latch_blk,
                                    layout,
                                    function_liveness,
                                    0,
                                    len(latch_blk.instructions) - 2,
                                    include_budget=False,
                                )
                            )
                        self._append_instruction_emission(
                            lines,
                            self._emit_tcmp_tbr3(
                                function,
                                block.label,
                                layout,
                                cmp_ins,
                                br_ins,
                                include_budget=False,
                                branch_mode="loop_backedge",
                                fallthrough_exit=(exit_lbl == member_next),
                            ),
                            function,
                            block.label,
                            (0, 1),
                            (cmp_ins, br_ins),
                        )
                    elif member_lbl == latch_lbl:
                        if len(member_blk.instructions) >= 2:
                            lines.extend(
                                self._emit_instruction_sequence(
                                    function,
                                    member_blk,
                                    layout,
                                    function_liveness,
                                    0,
                                    len(member_blk.instructions) - 2,
                                    include_budget=False,
                                )
                            )
                        self._append_instruction_emission(
                            lines,
                            self._emit_tcmp_tbr3(
                                function,
                                block.label,
                                layout,
                                cmp_ins,
                                br_ins,
                                include_budget=False,
                                branch_mode="loop_backedge",
                                fallthrough_exit=(exit_lbl == member_next),
                            ),
                            function,
                            block.label,
                            (0, 1),
                            (cmp_ins, br_ins),
                        )
                    else:
                        lines.extend(
                            self._emit_instruction_sequence(
                                function,
                                member_blk,
                                layout,
                                function_liveness,
                                0,
                                len(member_blk.instructions) - 1,
                                include_budget=False,
                                next_emit_label=member_next,
                            )
                        )

                # Shared cold per-instruction slow path for exact budget boundary parity
                slow_label_map = {
                    mangle_block(function.name, lbl): f".L__s3_slow_{slow_loop_id}_{idx}"
                    for idx, lbl in enumerate(topo)
                }
                deferred_cold.append(f"{slow_loop_lbl}:")
                if trip_hoist is None:
                    deferred_cold.append(f"    add r15, {w_max}")
                for idx, member_lbl in enumerate(topo):
                    member_blk = block_by_label[member_lbl]
                    if idx > 0:
                        deferred_cold.append(f"{slow_label_map[mangle_block(function.name, member_lbl)]}:")
                    slow_next = topo[idx + 1] if idx + 1 < len(topo) else None
                    raw_slow = self._emit_instruction_sequence(
                        function,
                        member_blk,
                        layout,
                        function_liveness,
                        0,
                        len(member_blk.instructions) - 1,
                        include_budget=True,
                        next_emit_label=slow_next,
                    )
                    for sline in raw_slow:
                        if ".L_s3_" in sline:
                            for orig_m, slow_m in slow_label_map.items():
                                if orig_m in sline:
                                    sline = sline.replace(orig_m, slow_m)
                        deferred_cold.append(sline)
                continue

            bitnet2b_header_emitted = False
            if self._compact_codegen and block.label in nat_loops_by_hdr:
                bn2b_mv_spec = match_bitnet2b_matvec_loop(
                    self,
                    function,
                    block,
                    block_by_label,
                    by_block,
                )
                if bn2b_mv_spec is not None:
                    cond_mangled = mangle_block(function.name, block.label)
                    lines.append(f"{cond_mangled}:")
                    lines.extend(
                        emit_bitnet2b_matvec_kernel(
                            self,
                            layout,
                            bn2b_mv_spec,
                            exit_mangled=mangle_block(function.name, bn2b_mv_spec.exit_label),
                        )
                    )
                    bitnet2b_header_emitted = True
                else:
                    bn2b_spec = match_bitnet2b_nested_loop(
                        self,
                        function,
                        block,
                        block_by_label,
                        by_block,
                    )
                    if bn2b_spec is not None:
                        cond_mangled = mangle_block(function.name, block.label)
                        lines.append(f"{cond_mangled}:")
                        lines.extend(
                            emit_bitnet2b_kernel(
                                self,
                                layout,
                                bn2b_spec,
                                exit_mangled=mangle_block(function.name, bn2b_spec.exit_label),
                                scalar_header_mangled=cond_mangled,
                            )
                        )
                        bitnet2b_header_emitted = True

                    elif self.program.allow_fp_reassociation:
                        f64_mv_spec = match_f64_matvec_loop(
                            self,
                            function,
                            block,
                            block_by_label,
                            by_block,
                        )
                        if f64_mv_spec is not None:
                            cond_mangled = mangle_block(function.name, block.label)
                            lines.append(f"{cond_mangled}:")
                            lines.extend(
                                emit_f64_matvec_kernel(
                                    self,
                                    layout,
                                    f64_mv_spec,
                                    exit_mangled=mangle_block(function.name, f64_mv_spec.exit_label),
                                )
                            )
                            bitnet2b_header_emitted = True

            if block.label in rotated_multiblock_headers:
                body_lbl, w_c = rotated_multiblock_headers[block.label]
                cmp_ins, br_ins = block.instructions
                cond_mangled = mangle_block(function.name, block.label)
                if not bitnet2b_header_emitted:
                    lines.append(f"{cond_mangled}:")
                slow_cond_id = self._budget_segment_counter
                self._budget_segment_counter += 1
                slow_cond_lbl = f".L__s3_budget_{slow_cond_id}_slow"
                if w_c <= 0x7FFFFFFF:
                    lines.extend((f"    sub r15, {w_c}", f"    js {slow_cond_lbl}"))
                else:
                    lines.extend((f"    movabs r11, {w_c}", "    cmp r15, r11", f"    jl {slow_cond_lbl}", "    sub r15, r11"))
                next_lbl = next_emit_map.get(block.label)
                self._append_instruction_emission(
                    lines,
                    self._emit_tcmp_tbr3(
                        function,
                        block.label,
                        layout,
                        cmp_ins,
                        br_ins,
                        include_budget=False,
                        branch_mode="fallthrough_true" if body_lbl == next_lbl else "standard",
                        next_emit_label=next_lbl,
                    ),
                    function,
                    block.label,
                    (0, 1),
                    (cmp_ins, br_ins),
                )
                deferred_cold.append(f"{slow_cond_lbl}:")
                if w_c <= 0x7FFFFFFF:
                    deferred_cold.append(f"    add r15, {w_c}")
                self._append_instruction_emission(
                    deferred_cold,
                    self._emit_tcmp_tbr3(
                        function,
                        block.label,
                        layout,
                        cmp_ins,
                        br_ins,
                        include_budget=True,
                    ),
                    function,
                    block.label,
                    (0, 1),
                    (cmp_ins, br_ins),
                )
                continue

            if block.label in rotated_multiblock_latches:
                cond_blk, cmp_ins, br_ins, w_c = rotated_multiblock_latches[block.label]
                seg_l = by_block[block.label][0]
                exit_lbl = br_ins.labels[1]
                lines.append(f"{mangle_block(function.name, block.label)}:")
                slow_latch_id = self._budget_segment_counter
                self._budget_segment_counter += 1
                slow_latch_lbl = f".L__s3_budget_{slow_latch_id}_slow"
                w_lc = seg_l.logical_weight + w_c
                if w_lc <= 0x7FFFFFFF:
                    lines.extend((f"    sub r15, {w_lc}", f"    js {slow_latch_lbl}"))
                else:
                    lines.extend((f"    movabs r11, {w_lc}", "    cmp r15, r11", f"    jl {slow_latch_lbl}", "    sub r15, r11"))
                lines.extend(
                    self._emit_instruction_sequence(
                        function,
                        block,
                        layout,
                        function_liveness,
                        0,
                        len(block.instructions) - 2,
                        include_budget=False,
                    )
                )
                self._append_instruction_emission(
                    lines,
                    self._emit_tcmp_tbr3(
                        function,
                        cond_blk.label,
                        layout,
                        cmp_ins,
                        br_ins,
                        include_budget=False,
                        branch_mode="loop_backedge",
                        fallthrough_exit=(exit_lbl == next_emit_map.get(block.label)),
                    ),
                    function,
                    cond_blk.label,
                    (0, 1),
                    (cmp_ins, br_ins),
                )
                deferred_cold.append(f"{slow_latch_lbl}:")
                if w_lc <= 0x7FFFFFFF:
                    deferred_cold.append(f"    add r15, {w_lc}")
                deferred_cold.extend(
                    self._emit_instruction_sequence(
                        function,
                        block,
                        layout,
                        function_liveness,
                        0,
                        len(block.instructions) - 1,
                        include_budget=True,
                    )
                )
                continue

            if not bitnet2b_header_emitted:
                lines.append(f"{mangle_block(function.name, block.label)}:")
            next_lbl = next_emit_map.get(block.label)
            for segment in by_block.get(block.label, ()):
                if (
                    segment.logical_weight >= MIN_FAST_SEGMENT_WEIGHT
                    and segment.logical_weight <= self.max_instructions
                    and (loop_blocks is None or segment.block in loop_blocks)
                ):
                    fast_lines, cold_lines = self._emit_budgeted_segment_split(
                        function,
                        block,
                        layout,
                        function_liveness,
                        segment.logical_weight,
                        segment.first_instruction_index,
                        segment.last_instruction_index,
                        next_emit_label=next_lbl if segment.last_instruction_index == len(block.instructions) - 1 else None,
                    )
                    lines.extend(fast_lines)
                    deferred_cold.extend(cold_lines)
                else:
                    lines.extend(
                        self._emit_instruction_sequence(
                            function,
                            block,
                            layout,
                            function_liveness,
                            segment.first_instruction_index,
                            segment.last_instruction_index,
                            include_budget=True,
                            next_emit_label=next_lbl if segment.last_instruction_index == len(block.instructions) - 1 else None,
                        )
                    )
        lines.extend(deferred_cold)
        return lines

    def _analyze_trip_budget_hoist(
        self,
        function: AssemblyFunction,
        cmp_ins: AssemblyInstruction,
        body_blocks: tuple[AssemblyBlock, ...],
        latch_blk: AssemblyBlock,
        w_iter: int,
    ) -> tuple[str, tuple[str, str | int], int, int] | None:
        """Identify counted constant-step (1, 2, 4) loops safe for pre-entry exact trip-count budget hoisting."""
        if (
            not self._compact_codegen
            or not self._budget_register_enabled
            or not self._physical_residence_active
            or self.current_plan is None
            or self.recoverable_error_handler is not None
            or w_iter < 1
            or w_iter > 0x7FFFFFFF
            or cmp_ins.opcode is not AssemblyOpcode.TREL
            or cmp_ins.immediate not in (2, 3)
            or len(cmp_ins.registers) != 3
        ):
            return None
        iv_reg, bound_reg = cmp_ins.registers[1], cmp_ins.registers[2]
        if iv_reg == bound_reg:
            return None
        int_types = {AssemblyType.I64, AssemblyType.TRYTE, AssemblyType.TRIT}
        if (
            self._reg_type(function, iv_reg) not in int_types
            or self._reg_type(function, bound_reg) not in int_types
        ):
            return None
        if (
            iv_reg in self._initialization_tracking_registers
            or bound_reg in self._initialization_tracking_registers
        ):
            return None
        phys_iv = self.current_plan.physical_register(iv_reg)
        if (
            phys_iv is None
            or phys_iv.startswith("xmm")
            or phys_iv in {"r11", "rsp", "rbp"}
        ):
            return None
        const_bound = self._proven_const_int_register(bound_reg)
        if const_bound is not None:
            bound_src: tuple[str, str | int] = ("imm", const_bound)
        else:
            phys_bound = self.current_plan.physical_register(bound_reg)
            if (
                phys_bound is None
                or phys_bound.startswith("xmm")
                or phys_bound in {"r11", "rsp", "rbp"}
                or phys_bound == phys_iv
            ):
                return None
            bound_src = ("reg", phys_bound)

        iv_inc_count = 0
        iv_step: int | None = None
        for blk in body_blocks:
            is_latch = blk.label == latch_blk.label
            ins_limit = len(blk.instructions) - 1 if is_latch else len(blk.instructions)
            for ins in blk.instructions[:ins_limit]:
                if (
                    ins.opcode is AssemblyOpcode.TCALL
                    and ins.callee not in BITWISE_INTRINSIC_SIGNATURES
                    and ins.callee != "sqrt"
                ):
                    return None
                _uses, defs = instruction_use_def(ins)
                if bound_reg in defs:
                    return None
                if iv_reg in defs:
                    if not is_latch:
                        return None
                    if ins.opcode is not AssemblyOpcode.TADD or len(ins.registers) != 3:
                        return None
                    dst, lhs, rhs = ins.registers
                    if dst != iv_reg:
                        return None
                    step_val: int | None = None
                    if lhs == iv_reg:
                        step_val = self._proven_const_int_register(rhs)
                    elif rhs == iv_reg:
                        step_val = self._proven_const_int_register(lhs)
                    if step_val in (1, 2, 4):
                        iv_inc_count += 1
                        iv_step = step_val
                    else:
                        return None
        if iv_inc_count != 1 or iv_step is None:
            return None
        return (phys_iv, bound_src, int(cmp_ins.immediate), iv_step)

    @staticmethod
    def _emit_trip_budget_check(
        trip_hoist: tuple[str, tuple[str, str | int], int, int],
        w_iter: int,
        fallback_lbl: str,
    ) -> list[str]:
        """Emit an exact, overflow-checked pre-entry budget reservation for all loop trips."""
        phys_iv, (b_kind, b_val), rel_code, step = trip_hoist
        lines: list[str] = []
        if b_kind == "imm":
            assert isinstance(b_val, int)
            lines.append(_emit_gpr_imm_load("r11", b_val))
        else:
            lines.append(f"    mov r11, {b_val}")
        lines.extend(
            (
                f"    sub r11, {phys_iv}",
                f"    jo {fallback_lbl}",
            )
        )
        bias = (step - 1) if rel_code == 2 else step
        if bias > 0:
            lines.extend((f"    add r11, {bias}", f"    jo {fallback_lbl}"))
        shift = {1: 0, 2: 1, 4: 2}[step]
        if shift > 0:
            lines.append(f"    shr r11, {shift}")
        if w_iter > 1:
            lines.extend(
                (
                    f"    imul r11, r11, {w_iter}",
                    f"    jo {fallback_lbl}",
                )
            )
        lines.extend(
            (
                "    cmp r15, r11",
                f"    jl {fallback_lbl}",
                "    sub r15, r11",
            )
        )
        return lines

    def _emit_add_imm(self, reg: str, imm: int) -> str:
        if self._compact_codegen:
            if imm == 1:
                return f"    inc {reg}"
            if imm == -1:
                return f"    dec {reg}"
        return f"    add {reg}, {imm}"

    def _emit_sub_imm(self, reg: str, imm: int) -> str:
        if self._compact_codegen:
            if imm == 1:
                return f"    dec {reg}"
            if imm == -1:
                return f"    inc {reg}"
        return f"    sub {reg}, {imm}"

    def _emit_budgeted_segment(
        self,
        function: AssemblyFunction,
        block: AssemblyBlock,
        layout: FrameLayout,
        function_liveness,
        logical_weight: int,
        first_instruction_index: int,
        last_instruction_index: int,
    ) -> list[str]:
        fast_lines, cold_lines = self._emit_budgeted_segment_split(
            function,
            block,
            layout,
            function_liveness,
            logical_weight,
            first_instruction_index,
            last_instruction_index,
        )
        return fast_lines + cold_lines

    def _emit_budgeted_segment_split(
        self,
        function: AssemblyFunction,
        block: AssemblyBlock,
        layout: FrameLayout,
        function_liveness,
        logical_weight: int,
        first_instruction_index: int,
        last_instruction_index: int,
        *,
        next_emit_label: str | None = None,
    ) -> tuple[list[str], list[str]]:
        segment_id = self._budget_segment_counter
        self._budget_segment_counter += 1
        slow_label = f".L__s3_budget_{segment_id}_slow"
        done_label = f".L__s3_budget_{segment_id}_done"
        remaining = self.max_instructions - logical_weight
        if remaining < 0:
            raise NativeBackendError("ineligible segment reached fast-path emitter")

        lines: list[str] = []
        fused_budget_sub = False
        if self._budget_register_enabled:
            if logical_weight <= 0x7FFFFFFF:
                fused_budget_sub = True
                lines.extend(
                    (
                        f"    sub r15, {logical_weight}",
                        f"    js {slow_label}",
                    )
                )
            else:
                lines.extend(
                    (
                        f"    movabs r11, {logical_weight}",
                        "    cmp r15, r11",
                        f"    jl {slow_label}",
                        "    sub r15, r11",
                    )
                )
        else:
            if remaining <= 0x7FFFFFFF:
                lines.append(
                    f"    cmp qword ptr [rip + __s3_instruction_count], {remaining}"
                )
            else:
                lines.extend(
                    (
                        f"    movabs r11, {remaining}",
                        "    cmp qword ptr [rip + __s3_instruction_count], r11",
                    )
                )
            lines.append(f"    ja {slow_label}")
            if logical_weight <= 0x7FFFFFFF:
                lines.append(
                    "    add qword ptr [rip + __s3_instruction_count], "
                    f"{logical_weight}"
                )
            else:
                lines.extend(
                    (
                        f"    movabs r11, {logical_weight}",
                        "    add qword ptr [rip + __s3_instruction_count], r11",
                    )
                )
        lines.extend(
            self._emit_instruction_sequence(
                function,
                block,
                layout,
                function_liveness,
                first_instruction_index,
                last_instruction_index,
                include_budget=False,
                next_emit_label=next_emit_label,
            )
        )

        ends_control = block.instructions[last_instruction_index].is_terminator
        cold_lines = [f"{slow_label}:"]
        if fused_budget_sub:
            cold_lines.append(f"    add r15, {logical_weight}")
        cold_lines.extend(
            self._emit_instruction_sequence(
                function,
                block,
                layout,
                function_liveness,
                first_instruction_index,
                last_instruction_index,
                include_budget=True,
            )
        )
        if not ends_control:
            lines.append(f"{done_label}:")
            cold_lines.append(f"    jmp {done_label}")
        return lines, cold_lines

    def _emit_instruction_sequence(
        self,
        function: AssemblyFunction,
        block: AssemblyBlock,
        layout: FrameLayout,
        function_liveness,
        first_instruction_index: int,
        last_instruction_index: int,
        *,
        include_budget: bool,
        next_emit_label: str | None = None,
    ) -> list[str]:
        lines: list[str] = []
        instruction_index = first_instruction_index
        while instruction_index <= last_instruction_index:
            if instruction_index + 2 <= last_instruction_index:
                c_ins = block.instructions[instruction_index]
                if (
                    c_ins.opcode is AssemblyOpcode.TCONST
                    and isinstance(c_ins.immediate, int)
                    and not isinstance(c_ins.immediate, bool)
                    and -2147483648 <= c_ins.immediate <= 2147483647
                    and c_ins.registers
                    and self._reg_type(function, c_ins.registers[0]) is not AssemblyType.F64
                    and self._can_fuse_tcmp_tbr3(block, instruction_index + 1, function_liveness)
                ):
                    compare_ins = block.instructions[instruction_index + 1]
                    branch_ins = block.instructions[instruction_index + 2]
                    c_reg = c_ins.registers[0]
                    if (
                        compare_ins.opcode is AssemblyOpcode.TREL
                        and c_reg in compare_ins.registers[1:]
                        and c_reg not in function_liveness.for_instruction(branch_ins).live_after
                    ):
                        seq_lines: list[str] = []
                        if include_budget:
                            seq_lines.extend(
                                self._instruction_instrumentation(function, block.label, c_ins)
                            )
                        seq_lines.extend(
                            self._emit_tcmp_tbr3(
                                function,
                                block.label,
                                layout,
                                compare_ins,
                                branch_ins,
                                include_budget=include_budget,
                                const_override=(c_reg, c_ins.immediate),
                                next_emit_label=next_emit_label if instruction_index + 2 == last_instruction_index else None,
                            )
                        )
                        self._append_instruction_emission(
                            lines,
                            seq_lines,
                            function,
                            block.label,
                            (instruction_index, instruction_index + 1, instruction_index + 2),
                            (c_ins, compare_ins, branch_ins),
                        )
                        instruction_index += 3
                        continue
            if (
                instruction_index + 1 <= last_instruction_index
                and self._can_fuse_tcmp_tbr3(
                    block,
                    instruction_index,
                    function_liveness,
                )
            ):
                self._append_instruction_emission(
                    lines,
                    self._emit_tcmp_tbr3(
                        function,
                        block.label,
                        layout,
                        block.instructions[instruction_index],
                        block.instructions[instruction_index + 1],
                        include_budget=include_budget,
                        next_emit_label=next_emit_label if instruction_index + 1 == last_instruction_index else None,
                    ),
                    function,
                    block.label,
                    (instruction_index, instruction_index + 1),
                    (block.instructions[instruction_index], block.instructions[instruction_index + 1]),
                )
                instruction_index += 2
                continue
            self._append_instruction_emission(
                lines,
                self._emit_instruction(
                    function,
                    block.label,
                    layout,
                    block.instructions[instruction_index],
                    include_budget=include_budget,
                    next_emit_label=(
                        next_emit_label
                        if instruction_index == last_instruction_index
                        else None
                    ),
                ),
                function,
                block.label,
                (instruction_index,),
                (block.instructions[instruction_index],),
            )
            instruction_index += 1
        return lines

    def _physical_operand_if_safe(
        self,
        layout: FrameLayout,
        register: int,
    ) -> str | None:
        if not (self.register_allocation and self._physical_residence_active and self.current_plan):
            return None
        if self._check_register_initialized(layout, register):
            return None
        return self.current_plan.physical_register(register)

    @staticmethod
    def _can_fuse_tcmp_tbr3(
        block: AssemblyBlock,
        instruction_index: int,
        function_liveness,
    ) -> bool:
        if instruction_index + 1 >= len(block.instructions):
            return False
        compare = block.instructions[instruction_index]
        branch = block.instructions[instruction_index + 1]
        if compare.opcode not in {AssemblyOpcode.TCMP, AssemblyOpcode.TREL}:
            return False
        if branch.opcode is not AssemblyOpcode.TBR3:
            return False
        if not branch.registers or compare.registers[0] != branch.registers[0]:
            return False
        # The materialized comparison result is not needed after the branch.
        # Liveness across the CFG is the explicit proof that no successor
        # observes the result or depends on its initialized marker.
        return compare.registers[0] not in function_liveness.for_instruction(
            branch
        ).live_after

    def _instruction_instrumentation(
        self,
        function: AssemblyFunction,
        block_name: str,
        instruction: AssemblyInstruction,
    ) -> list[str]:
        if block_name in self._trusted_auto_guard_blocks.get(function.name,()):
            return []  # Compiler-generated guard, not a user S3 instruction.
        self.current_function = function
        self.current_block = block_name
        self.current_instruction = instruction
        limit_failure = self._instruction_failure(
            "instruction limit",
            detail=f"instruction limit {self.max_instructions} exceeded\n",
        )
        if self._budget_register_enabled:
            return ["    dec r15", f"    js {limit_failure}"]
        if 0 <= self.max_instructions <= 0x7FFFFFFF:
            instrumentation = [
                f"    cmp qword ptr [rip + __s3_instruction_count], "
                f"{self.max_instructions}"
            ]
        else:
            instrumentation = [
                f"    movabs r11, {self.max_instructions}",
                "    cmp qword ptr [rip + __s3_instruction_count], r11",
            ]
        instrumentation.extend(
            [
                f"    jae {limit_failure}",
                "    inc qword ptr [rip + __s3_instruction_count]",
            ]
        )
        return instrumentation

    def _reg_type(self, function: AssemblyFunction, register: int) -> AssemblyType | None:
        cache = getattr(self, "_reg_types_cache", None)
        if cache is None or cache[0] is not function:
            reg_types = function.all_register_types
            self._reg_types_cache = (function, reg_types)
            return reg_types.get(register)
        return cache[1].get(register)

    def _emit_tcmp_tbr3(
        self,
        function: AssemblyFunction,
        block_name: str,
        layout: FrameLayout,
        compare: AssemblyInstruction,
        branch: AssemblyInstruction,
        *,
        include_budget: bool = True,
        const_override: tuple[int, int] | None = None,
        branch_mode: str = "standard",
        fallthrough_exit: bool = False,
        loop_top_label: str | None = None,
        next_emit_label: str | None = None,
    ) -> list[str]:
        self.current_function = function
        self.current_block = block_name
        self.current_instruction = compare
        _, left, right = compare.registers
        lines = (
            self._instruction_instrumentation(function, block_name, compare)
            if include_budget
            else []
        )
        source_type = self._reg_type(function, left)
        eff_relation = compare.immediate if compare.opcode is AssemblyOpcode.TREL else None
        cmp_imm: int | None = None
        if source_type is AssemblyType.F64:
            lines.extend(self._load_f64_into_xmm(layout, left, "xmm0", "rax"))
            lines.extend(self._load_f64_into_xmm(layout, right, "xmm1", "r10"))
            cmp_left, cmp_right = "xmm0", "xmm1"
        else:
            right_imm = (
                const_override[1]
                if (const_override is not None and const_override[0] == right and left != right)
                else (self._proven_const_int_register(right) if compare.opcode is AssemblyOpcode.TREL else None)
            )
            left_imm = (
                const_override[1]
                if (const_override is not None and const_override[0] == left and left != right)
                else (
                    self._proven_const_int_register(left)
                    if (right_imm is None and compare.opcode is AssemblyOpcode.TREL)
                    else None
                )
            )
            if right_imm is not None and not isinstance(right_imm, bool) and -2147483648 <= right_imm <= 2147483647:
                if const_override is None or const_override[0] != right:
                    lines.extend(self._check_register_initialized(layout, right))
                left_phys = self._physical_operand_if_safe(layout, left)
                if left_phys is not None:
                    cmp_left = left_phys
                else:
                    lines.extend(self._read_register(layout, left, "rax"))
                    cmp_left = "rax"
                cmp_imm = right_imm
                cmp_right = str(right_imm)
            elif left_imm is not None and not isinstance(left_imm, bool) and -2147483648 <= left_imm <= 2147483647:
                if const_override is None or const_override[0] != left:
                    lines.extend(self._check_register_initialized(layout, left))
                right_phys = self._physical_operand_if_safe(layout, right)
                if right_phys is not None:
                    cmp_left = right_phys
                else:
                    lines.extend(self._read_register(layout, right, "rax"))
                    cmp_left = "rax"
                cmp_imm = left_imm
                cmp_right = str(left_imm)
                assert eff_relation in range(6)
                eff_relation = {0: 0, 1: 1, 2: 4, 3: 5, 4: 2, 5: 3}[eff_relation]
            else:
                left_phys = self._physical_operand_if_safe(layout, left)
                right_phys = self._physical_operand_if_safe(layout, right)
                if left_phys is not None and right_phys is not None:
                    cmp_left, cmp_right = left_phys, right_phys
                elif right_phys is not None:
                    lines.extend(self._read_register(layout, left, "rax"))
                    cmp_left, cmp_right = "rax", right_phys
                elif left_phys is not None:
                    lines.extend(self._read_register(layout, right, "r10"))
                    cmp_left, cmp_right = left_phys, "r10"
                else:
                    lines.extend(self._read_register(layout, left, "rax"))
                    lines.extend(self._read_register(layout, right, "r10"))
                    cmp_left, cmp_right = "rax", "r10"

        # The second instruction's limit check intentionally precedes the
        # native compare. The first instruction has already validated and
        # loaded both operands, and the second check may clobber flags.
        if include_budget:
            lines.extend(
                self._instruction_instrumentation(function, block_name, branch)
            )
        neg_lbl = mangle_block(function.name, branch.labels[0])
        zero_lbl = mangle_block(function.name, branch.labels[1])
        pos_lbl = mangle_block(function.name, branch.labels[2])
        if compare.opcode is AssemblyOpcode.TREL:
            assert eff_relation in range(6)
            if source_type is AssemblyType.F64:
                lines.append("    ucomisd xmm0, xmm1")
                if eff_relation == 0:
                    lines.extend((f"    jp {zero_lbl}", f"    je {neg_lbl}", f"    jmp {zero_lbl}"))
                elif eff_relation == 1:
                    lines.extend((f"    jp {neg_lbl}", f"    jne {neg_lbl}", f"    jmp {zero_lbl}"))
                elif eff_relation == 2:
                    lines.extend((f"    jp {zero_lbl}", f"    jb {neg_lbl}", f"    jmp {zero_lbl}"))
                elif eff_relation == 3:
                    lines.extend((f"    jp {zero_lbl}", f"    jbe {neg_lbl}", f"    jmp {zero_lbl}"))
                elif eff_relation == 4:
                    lines.extend((f"    ja {neg_lbl}", f"    jmp {zero_lbl}"))
                else:
                    lines.extend((f"    jae {neg_lbl}", f"    jmp {zero_lbl}"))
            else:
                cond = {0: "e", 1: "ne", 2: "l", 3: "le", 4: "g", 5: "ge"}[eff_relation]
                inv_cond = {0: "ne", 1: "e", 2: "ge", 3: "g", 4: "le", 5: "l"}[eff_relation]
                if cmp_imm == 0:
                    lines.append(f"    test {cmp_left}, {cmp_left}")
                else:
                    lines.append(f"    cmp {cmp_left}, {cmp_right}")
                if branch_mode == "fallthrough_true":
                    lines.append(f"    j{inv_cond} {zero_lbl}")
                elif branch_mode == "loop_backedge":
                    target = loop_top_label or neg_lbl
                    lines.append(f"    j{cond} {target}")
                    if not fallthrough_exit:
                        lines.append(f"    jmp {zero_lbl}")
                elif next_emit_label is not None and branch.labels[0] == next_emit_label:
                    lines.append(f"    j{inv_cond} {zero_lbl}")
                elif next_emit_label is not None and branch.labels[1] == next_emit_label:
                    lines.append(f"    j{cond} {neg_lbl}")
                else:
                    lines.extend((f"    j{cond} {neg_lbl}", f"    jmp {zero_lbl}"))
            return lines
        if source_type is AssemblyType.F64:
            lines.extend(
                (
                    "    ucomisd xmm0, xmm1",
                    f"    jb {neg_lbl}",
                    f"    ja {pos_lbl}",
                    f"    jmp {zero_lbl}",
                )
            )
        else:
            lines.append(f"    cmp {cmp_left}, {cmp_right}")
            if zero_lbl == pos_lbl:
                lines.extend((f"    jl {neg_lbl}", f"    jmp {zero_lbl}"))
            elif neg_lbl == zero_lbl:
                lines.extend((f"    jg {pos_lbl}", f"    jmp {zero_lbl}"))
            elif neg_lbl == pos_lbl:
                lines.extend((f"    je {zero_lbl}", f"    jmp {neg_lbl}"))
            else:
                lines.extend(
                    (
                        f"    jl {neg_lbl}",
                        f"    jg {pos_lbl}",
                        f"    jmp {zero_lbl}",
                    )
                )
        return lines

    def _save_parameters(
        self,
        function: AssemblyFunction,
        layout: FrameLayout,
    ) -> list[str]:
        lines: list[str] = []
        if any(
            parameter.type is AssemblyType.F64 for parameter in function.parameters
        ):
            return self._save_numeric_parameters(function, layout)
        if self._direct_param_moves and self._physical_residence_active and self.current_plan:
            gpr_moves: list[tuple[str, str]] = []
            for position, parameter in enumerate(function.parameters):
                if parameter.register not in self._entry_live_registers:
                    continue
                phys = self.current_plan.physical_register(parameter.register)
                assert phys is not None
                gpr_moves.append((phys, _ARGUMENT_REGISTERS[position]))
            return _emit_parallel_reg_moves(
                gpr_moves,
                scratch="rax",
                move_fn=self._emit_reg_move,
            )
        if function.result_width > 1:
            if layout.hidden_sret_pointer is None:
                raise NativeBackendError("missing hidden sret pointer slot")
            lines.append(
                f"    mov qword ptr {_address(layout.hidden_sret_pointer)}, rdi"
            )
        if not self._physical_residence_active or not self.current_plan:
            for position, parameter in enumerate(function.parameters):
                slot = layout.register(parameter.register)
                native_position = position + (1 if function.result_width > 1 else 0)
                if native_position < len(_ARGUMENT_REGISTERS):
                    source = _ARGUMENT_REGISTERS[native_position]
                    lines.append(f"    mov qword ptr {_address(slot.value)}, {source}")
                else:
                    caller_offset = 16 + (native_position - len(_ARGUMENT_REGISTERS)) * 8
                    lines.extend(
                        (
                            f"    mov rax, qword ptr [rbp + {caller_offset}]",
                            f"    mov qword ptr {_address(slot.value)}, rax",
                        )
                    )
            return lines
        # Snapshot every incoming argument in its logical value slot first.
        # This deliberately avoids parallel-copy cycles when parameters are
        # allocated to ABI argument registers.
        for position, parameter in enumerate(function.parameters):
            slot = layout.register(parameter.register)
            native_position = position + (1 if function.result_width > 1 else 0)
            if native_position < len(_ARGUMENT_REGISTERS):
                source = _ARGUMENT_REGISTERS[native_position]
                lines.append(f"    mov qword ptr {_address(slot.value)}, {source}")
            else:
                caller_offset = (
                    16 + (native_position - len(_ARGUMENT_REGISTERS)) * 8
                )
                lines.extend(
                    (
                        f"    mov rax, qword ptr [rbp + {caller_offset}]",
                        f"    mov qword ptr {_address(slot.value)}, rax",
                    )
                )
        if self._physical_residence_active and self.current_plan:
            for parameter in function.parameters:
                if parameter.register not in self._entry_live_registers:
                    continue
                phys = self.current_plan.physical_register(parameter.register)
                if phys is not None:
                    slot = layout.register(parameter.register)
                    load_op = "movq" if phys.startswith("xmm") else "mov"
                    lines.append(f"    {load_op} {phys}, qword ptr {_address(slot.value)}")
        return lines

    def _save_numeric_parameters(
        self,
        function: AssemblyFunction,
        layout: FrameLayout,
    ) -> list[str]:
        if self._direct_param_moves and self._physical_residence_active and self.current_plan:
            gpr_moves: list[tuple[str, str]] = []
            xmm_moves: list[tuple[str, str]] = []
            cross_moves: list[tuple[str, str]] = []
            integer_index = 0
            float_index = 0
            for parameter in function.parameters:
                if parameter.type is AssemblyType.F64:
                    source = SYSV_FLOAT_ARGUMENT_REGISTERS[float_index]
                    float_index += 1
                else:
                    source = _ARGUMENT_REGISTERS[integer_index]
                    integer_index += 1
                if parameter.register not in self._entry_live_registers:
                    continue
                physical = self.current_plan.physical_register(parameter.register)
                assert physical is not None
                if physical.startswith("xmm") and source.startswith("xmm"):
                    xmm_moves.append((physical, source))
                elif not physical.startswith("xmm") and not source.startswith("xmm"):
                    gpr_moves.append((physical, source))
                else:
                    cross_moves.append((physical, source))
            if not cross_moves:
                return [
                    *_emit_parallel_reg_moves(gpr_moves, scratch="rax", move_fn=self._emit_reg_move),
                    *_emit_parallel_reg_moves(xmm_moves, scratch="xmm0", move_fn=self._emit_reg_move),
                ]
        lines: list[str] = []
        integer_index = 0
        if function.result_width > 1:
            if layout.hidden_sret_pointer is None:
                raise NativeBackendError("missing hidden sret pointer slot")
            lines.append(
                f"    mov qword ptr {_address(layout.hidden_sret_pointer)}, rdi"
            )
            integer_index = 1
        float_index = 0
        stack_index = 0
        for parameter in function.parameters:
            slot = layout.register(parameter.register)
            if parameter.type is AssemblyType.F64 and float_index < len(SYSV_FLOAT_ARGUMENT_REGISTERS):
                source = SYSV_FLOAT_ARGUMENT_REGISTERS[float_index]
                float_index += 1
                lines.append(f"    movq qword ptr {_address(slot.value)}, {source}")
            elif parameter.type is not AssemblyType.F64 and integer_index < len(_ARGUMENT_REGISTERS):
                source = _ARGUMENT_REGISTERS[integer_index]
                integer_index += 1
                lines.append(f"    mov qword ptr {_address(slot.value)}, {source}")
            else:
                caller_offset = 16 + stack_index * 8
                stack_index += 1
                lines.extend((
                    f"    mov rax, qword ptr [rbp + {caller_offset}]",
                    f"    mov qword ptr {_address(slot.value)}, rax",
                ))
        if self._physical_residence_active and self.current_plan:
            for parameter in function.parameters:
                if parameter.register not in self._entry_live_registers:
                    continue
                physical = self.current_plan.physical_register(parameter.register)
                if physical is not None:
                    slot = layout.register(parameter.register)
                    load_op = "movq" if physical.startswith("xmm") else "mov"
                    lines.append(
                        f"    {load_op} {physical}, qword ptr {_address(slot.value)}"
                    )
        return lines

    def _initialize_metadata(
        self,
        function: AssemblyFunction,
        layout: FrameLayout,
    ) -> list[str]:
        lines: list[str] = []
        large_memories = [
            m
            for m in layout.memories
            if m.length > 8
            and (
                self.instruction_budget_mode is InstructionBudgetMode.PER_INSTRUCTION
                or m.index not in self._unobserved_init_memories
            )
        ]
        preserve_metadata_scratch = self._physical_residence_active and bool(large_memories)
        if preserve_metadata_scratch:
            lines.extend(("    mov r10, rdi", "    mov r11, rcx"))

        zero_offsets: list[int] = [
            slot.initialized.offset
            for slot in layout.registers
            if slot.index in self._initialization_tracking_registers
        ]
        for memory in layout.memories:
            if memory.index in self._unobserved_init_memories:
                continue
            if memory.length <= 8:
                zero_offsets.extend(
                    memory.initialized.offset + k for k in range(memory.length)
                )
        if zero_offsets:
            zero_offsets.sort()
            runs: list[tuple[int, int]] = []
            run_start = zero_offsets[0]
            run_len = 1
            for off in zero_offsets[1:]:
                if off == run_start + run_len:
                    run_len += 1
                else:
                    runs.append((run_start, run_len))
                    run_start = off
                    run_len = 1
            runs.append((run_start, run_len))
            need_eax = any(length >= 2 for _, length in runs)
            if need_eax:
                lines.append("    xor eax, eax")
            for start, length in runs:
                pos = start
                rem = length
                while rem > 0:
                    addr = f"[rbp - {-pos}]" if pos < 0 else (f"[rbp + {pos}]" if pos > 0 else "[rbp]")
                    if rem >= 8:
                        lines.append(f"    mov qword ptr {addr}, rax")
                        pos += 8
                        rem -= 8
                    elif rem >= 4:
                        lines.append(f"    mov dword ptr {addr}, eax")
                        pos += 4
                        rem -= 4
                    elif rem >= 2:
                        lines.append(f"    mov word ptr {addr}, ax")
                        pos += 2
                        rem -= 2
                    else:
                        lines.append(f"    mov byte ptr {addr}, 0")
                        pos += 1
                        rem -= 1

        for memory in large_memories:
            lines.extend(
                (
                    f"    lea rdi, {_address(memory.initialized)}",
                    f"    mov ecx, {memory.length}",
                    "    xor eax, eax",
                    "    rep stosb",
                )
            )
        if preserve_metadata_scratch:
            lines.extend(("    mov rdi, r10", "    mov rcx, r11"))
        for parameter in function.parameters:
            if parameter.register not in self._initialization_tracking_registers:
                continue
            slot = layout.register(parameter.register)
            lines.append(
                f"    mov byte ptr {_address(slot.initialized)}, 1"
            )
        return lines

    def _read_register(
        self,
        layout: FrameLayout,
        register: int,
        target: str,
    ) -> list[str]:
        site = self._current_instruction_sites.get(id(self.current_instruction))
        skip_initialization_check = site is not None and (
            (site[0], site[1], register) in self._safe_register_reads
            or (site[0], site[1], register) in self._block_safe_reads
        )
        if not skip_initialization_check and register not in self._initialization_tracking_registers:
            raise NativeBackendError(
                f"register r{register} has an unproven read without initialization tracking"
            )
        if skip_initialization_check:
            phys = (
                self.current_plan.physical_register(register)
                if (self._physical_residence_active and self.current_plan)
                else None
            )
            if phys is None:
                slot = layout.register(register)
                load_op = "movq" if target.startswith("xmm") else "mov"
                return [f"    {load_op} {target}, qword ptr {_address(slot.value)}"]
            if phys != target:
                return [self._emit_reg_move(target, phys)]
            return []
        slot = layout.register(register)
        failure = self._instruction_failure(
            "uninitialized register",
            detail=f"register r{register} is uninitialized\n",
        )
        lines = [
            f"    cmp byte ptr {_address(slot.initialized)}, 0",
            f"    je {failure}",
        ]
        phys = self.current_plan.physical_register(register) if (self._physical_residence_active and self.current_plan) else None
        if phys is None:
            load_op = "movq" if target.startswith("xmm") else "mov"
            lines.append(f"    {load_op} {target}, qword ptr {_address(slot.value)}")
        elif phys != target:
            lines.append(self._emit_reg_move(target, phys))
        return lines

    @staticmethod
    def _emit_reg_move(destination: str, source: str) -> str:
        if destination.startswith("xmm") and source.startswith("xmm"):
            return f"    movapd {destination}, {source}"
        if destination.startswith("xmm") or source.startswith("xmm"):
            return f"    movq {destination}, {source}"
        return f"    mov {destination}, {source}"

    def _check_register_initialized(
        self,
        layout: FrameLayout,
        register: int,
    ) -> list[str]:
        site = self._current_instruction_sites.get(id(self.current_instruction))
        if site is not None and (
            (site[0], site[1], register) in self._safe_register_reads
            or (site[0], site[1], register) in self._block_safe_reads
        ):
            return []
        if register not in self._initialization_tracking_registers:
            raise NativeBackendError(
                f"register r{register} has an unproven check without initialization tracking"
            )
        slot = layout.register(register)
        failure = self._instruction_failure(
            "uninitialized register",
            detail=f"register r{register} is uninitialized\n",
        )
        return [
            f"    cmp byte ptr {_address(slot.initialized)}, 0",
            f"    je {failure}",
        ]

    def _read_register_value(
        self,
        layout: FrameLayout,
        register: int,
        target: str,
    ) -> list[str]:
        phys = (
            self.current_plan.physical_register(register)
            if (self._physical_residence_active and self.current_plan)
            else None
        )
        if phys is None:
            slot = layout.register(register)
            load_op = "movq" if target.startswith("xmm") else "mov"
            return [f"    {load_op} {target}, qword ptr {_address(slot.value)}"]
        if phys != target:
            return [self._emit_reg_move(target, phys)]
        return []

    def _write_register(
        self,
        layout: FrameLayout,
        register: int,
        source: str,
    ) -> list[str]:
        phys = self.current_plan.physical_register(register) if (self._physical_residence_active and self.current_plan) else None
        lines = []
        if phys is None:
            slot = layout.register(register)
            store_op = "movq" if source.startswith("xmm") else "mov"
            lines.append(f"    {store_op} qword ptr {_address(slot.value)}, {source}")
        elif phys != source:
            if (
                self._compact_codegen
                and not phys.startswith("xmm")
                and _INT_LITERAL_RE.fullmatch(source)
            ):
                lines.append(_emit_gpr_imm_load(phys, int(source)))
            else:
                lines.append(self._emit_reg_move(phys, source))
        if register in self._initialization_tracking_registers:
            slot = layout.register(register)
            lines.append(f"    mov byte ptr {_address(slot.initialized)}, 1")
        return lines

    def _emit_f64_binary_op(
        self,
        layout: FrameLayout,
        registers: tuple[int, ...],
        operation: str,
    ) -> list[str]:
        """Emit an IEEE-754 f64 binary operation using direct physical/stack operands."""
        dst, lhs, rhs = registers[0], registers[1], registers[2]
        plan = self.current_plan if self._physical_residence_active else None
        phys_lhs = plan.physical_register(lhs) if plan else None
        phys_rhs = plan.physical_register(rhs) if plan else None
        phys_dst = plan.physical_register(dst) if plan else None

        lines: list[str] = []
        # Check operand initialization before writing into any in-place XMM destination.
        if phys_lhs is not None or not self._is_site_safe_read(lhs):
            lines.extend(self._check_register_initialized(layout, lhs))
        if phys_rhs is not None or not self._is_site_safe_read(rhs):
            lines.extend(self._check_register_initialized(layout, rhs))

        if (
            operation in {"addsd", "mulsd"}
            and phys_dst is not None
            and phys_dst.startswith("xmm")
            and phys_dst == phys_rhs
            and phys_dst != phys_lhs
        ):
            lhs, rhs = rhs, lhs
            phys_lhs, phys_rhs = phys_rhs, phys_lhs

        # Compute directly in phys_dst when it is an XMM register that does not clobber a distinct phys_rhs.
        in_place_xmm = (
            phys_dst is not None
            and phys_dst.startswith("xmm")
            and (phys_dst != phys_rhs or phys_lhs == phys_rhs)
        )
        work_xmm = phys_dst if in_place_xmm else "xmm0"

        if phys_lhs is not None:
            if phys_lhs != work_xmm:
                lines.append(self._emit_reg_move(work_xmm, phys_lhs))
        else:
            lines.append(f"    movq {work_xmm}, qword ptr {_address(layout.register(lhs).value)}")

        if phys_rhs is not None:
            if phys_rhs.startswith("xmm"):
                lines.append(f"    {operation} {work_xmm}, {phys_rhs}")
            else:
                lines.append(f"    movq xmm1, {phys_rhs}")
                lines.append(f"    {operation} {work_xmm}, xmm1")
        else:
            lines.append(f"    {operation} {work_xmm}, qword ptr {_address(layout.register(rhs).value)}")

        if not in_place_xmm:
            if phys_dst is not None:
                if phys_dst != "xmm0":
                    lines.append(self._emit_reg_move(phys_dst, "xmm0"))
            else:
                lines.append(f"    movq qword ptr {_address(layout.register(dst).value)}, xmm0")
        if dst in self._initialization_tracking_registers:
            lines.append(f"    mov byte ptr {_address(layout.register(dst).initialized)}, 1")
        return lines

    def _is_site_safe_read(self, register: int) -> bool:
        site = self._current_instruction_sites.get(id(self.current_instruction))
        return site is not None and (
            (site[0], site[1], register) in self._safe_register_reads
            or (site[0], site[1], register) in self._block_safe_reads
        )

    def _load_f64_into_xmm(
        self,
        layout: FrameLayout,
        register: int,
        xmm_target: str,
        gpr_fallback: str,
    ) -> list[str]:
        """Load an IEEE-754 f64 operand into an XMM register without GPR bounce when possible."""
        plan = self.current_plan if self._physical_residence_active else None
        phys = plan.physical_register(register) if plan else None
        if phys is not None:
            lines = self._check_register_initialized(layout, register)
            if phys != xmm_target:
                lines.append(self._emit_reg_move(xmm_target, phys))
            return lines
        lines = self._check_register_initialized(layout, register)
        lines.append(
            f"    movq {xmm_target}, qword ptr {_address(layout.register(register).value)}"
        )
        return lines

    def _load_f64x2_into_xmm(
        self,
        layout: FrameLayout,
        register: int,
        xmm_target: str,
    ) -> list[str]:
        """Load a 128-bit F64X2 operand into an XMM register without stack traffic when resident."""
        plan = self.current_plan if self._physical_residence_active else None
        phys = plan.physical_register(register) if plan else None
        lines = self._check_register_initialized(layout, register)
        if phys is not None and phys.startswith("xmm"):
            if phys != xmm_target:
                lines.append(self._emit_reg_move(xmm_target, phys))
            return lines
        lines.append(
            f"    movupd {xmm_target}, xmmword ptr {_address(layout.register(register).value)}"
        )
        return lines

    def _write_f64x2_from_xmm(
        self,
        layout: FrameLayout,
        register: int,
        xmm_source: str,
    ) -> list[str]:
        """Store a 128-bit F64X2 result to its resident XMM register or stack slot."""
        plan = self.current_plan if self._physical_residence_active else None
        phys = plan.physical_register(register) if plan else None
        lines: list[str] = []
        if phys is not None and phys.startswith("xmm"):
            if phys != xmm_source:
                lines.append(self._emit_reg_move(phys, xmm_source))
        else:
            lines.append(
                f"    movupd xmmword ptr {_address(layout.register(register).value)}, {xmm_source}"
            )
        if register in self._initialization_tracking_registers:
            lines.append(f"    mov byte ptr {_address(layout.register(register).initialized)}, 1")
        return lines

    @staticmethod
    def _ymm_reg(xmm_reg: str) -> str:
        """Map an XMM register name to its 256-bit YMM alias."""
        return f"y{xmm_reg[1:]}" if xmm_reg.startswith("xmm") else xmm_reg

    def _load_f64x4_into_ymm(
        self,
        layout: FrameLayout,
        register: int,
        ymm_target: str,
    ) -> list[str]:
        """Load a 256-bit F64X4 operand into a YMM register (always unaligned-safe)."""
        plan = self.current_plan if self._physical_residence_active else None
        phys = plan.physical_register(register) if plan else None
        lines = self._check_register_initialized(layout, register)
        if phys is not None and phys.startswith("xmm"):
            phys_ymm = self._ymm_reg(phys)
            if phys_ymm != ymm_target:
                lines.append(f"    vmovupd {ymm_target}, {phys_ymm}")
            return lines
        lines.append(
            f"    vmovupd {ymm_target}, ymmword ptr {_address(layout.register(register).value)}"
        )
        return lines

    def _write_f64x4_from_ymm(
        self,
        layout: FrameLayout,
        register: int,
        ymm_source: str,
    ) -> list[str]:
        """Store a 256-bit F64X4 result to its resident YMM register or stack slot."""
        plan = self.current_plan if self._physical_residence_active else None
        phys = plan.physical_register(register) if plan else None
        lines: list[str] = []
        if phys is not None and phys.startswith("xmm"):
            phys_ymm = self._ymm_reg(phys)
            if phys_ymm != ymm_source:
                lines.append(f"    vmovupd {phys_ymm}, {ymm_source}")
        else:
            lines.append(
                f"    vmovupd ymmword ptr {_address(layout.register(register).value)}, {ymm_source}"
            )
        if register in self._initialization_tracking_registers:
            lines.append(f"    mov byte ptr {_address(layout.register(register).initialized)}, 1")
        return lines

    def _load_f64_into_xmm_vex(
        self,
        layout: FrameLayout,
        register: int,
        xmm_target: str,
    ) -> list[str]:
        """Load scalar F64 into XMM using VEX instructions to avoid AVX-SSE transitions."""
        plan = self.current_plan if self._physical_residence_active else None
        phys = plan.physical_register(register) if plan else None
        lines = self._check_register_initialized(layout, register)
        if phys is not None:
            if phys.startswith("xmm"):
                if phys != xmm_target:
                    lines.append(f"    vmovapd {xmm_target}, {phys}")
            else:
                lines.append(f"    vmovq {xmm_target}, {phys}")
            return lines
        lines.append(
            f"    vmovsd {xmm_target}, qword ptr {_address(layout.register(register).value)}"
        )
        return lines

    def _store_f64_from_xmm_vex(
        self,
        layout: FrameLayout,
        register: int,
        xmm_source: str,
    ) -> list[str]:
        """Store scalar F64 from XMM using VEX instructions to avoid AVX-SSE transitions."""
        plan = self.current_plan if self._physical_residence_active else None
        phys = plan.physical_register(register) if plan else None
        lines: list[str] = []
        if phys is not None:
            if phys.startswith("xmm"):
                if phys != xmm_source:
                    lines.append(f"    vmovapd {phys}, {xmm_source}")
            else:
                lines.append(f"    vmovq {phys}, {xmm_source}")
        else:
            lines.append(
                f"    vmovsd qword ptr {_address(layout.register(register).value)}, {xmm_source}"
            )
        if register in self._initialization_tracking_registers:
            lines.append(f"    mov byte ptr {_address(layout.register(register).initialized)}, 1")
        return lines

    def _snapshot_register(self, layout: FrameLayout, register: int) -> list[str]:
        """Validate and snapshot a logical argument before ABI registers change."""
        lines = list(self._check_register_initialized(layout, register))
        phys = self.current_plan.physical_register(register) if (self._physical_residence_active and self.current_plan) else None
        if phys is not None:
            slot = layout.register(register)
            store_op = "movq" if phys.startswith("xmm") else "mov"
            lines.append(f"    {store_op} qword ptr {_address(slot.value)}, {phys}")
        return lines

    def _load_snapshot(
        self,
        layout: FrameLayout,
        register: int,
        target: str,
    ) -> list[str]:
        slot = layout.register(register)
        load_op = "movq" if target.startswith("xmm") else "mov"
        return [f"    {load_op} {target}, qword ptr {_address(slot.value)}"]

    def _save_caller_saved(self, layout: FrameLayout, physicals: tuple[str, ...]) -> list[str]:
        return [
            f"    mov qword ptr {_address(layout.caller_saved_spill_slot(phys).region)}, {phys}"
            for phys in physicals
        ]

    def _restore_caller_saved(self, layout: FrameLayout, physicals: tuple[str, ...]) -> list[str]:
        return [
            f"    mov {phys}, qword ptr {_address(layout.caller_saved_spill_slot(phys).region)}"
            for phys in physicals
        ]

    def _call_survivor_physicals(
        self, instruction: AssemblyInstruction
    ) -> tuple[str, ...]:
        if not self._physical_residence_active or not self.current_plan:
            return ()
        physicals = {
            self.current_plan.physical_register(register)
            for register in self.current_plan.call_survivors_for(instruction)
        }
        return tuple(phys for phys in CALLER_SAVED_ALLOCATABLE_REGISTERS if phys in physicals)

    def _used_caller_saved_physicals(self) -> tuple[str, ...]:
        if not self._physical_residence_active or not self.current_plan:
            return ()
        return tuple(
            phys for phys in CALLER_SAVED_ALLOCATABLE_REGISTERS
            if phys in self.current_plan.used_physical_registers
        )

    def _restore_callee_saved(self, layout: FrameLayout) -> list[str]:
        if self._leaf_no_frame:
            return [f"    pop {phys}" for phys in reversed(self._leaf_callee_saved)]
        if not self._physical_residence_active or not self.current_plan:
            return []
        lines = []
        for phys in CALLEE_SAVED_ALLOCATABLE_REGISTERS:
            if phys not in self.current_plan.used_physical_registers:
                continue
            slot = layout.callee_saved_slot(phys)
            lines.append(f"    mov {phys}, qword ptr {_address(slot.region)}")
        return lines

    @staticmethod
    def _range_check(
        type_name: AssemblyType,
        register: str,
        failure: str,
    ) -> list[str]:
        minimum, maximum = (
            (-1, 1)
            if type_name is AssemblyType.TRIT
            else (-364, 364)
        )
        return [
            f"    cmp {register}, {minimum}",
            f"    jl {failure}",
            f"    cmp {register}, {maximum}",
            f"    jg {failure}",
        ]

    def _emit_instruction(
        self,
        function: AssemblyFunction,
        block_name: str,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
        *,
        include_budget: bool = True,
        next_emit_label: str | None = None,
    ) -> list[str]:
        self.current_function = function
        self.current_block = block_name
        self.current_instruction = instruction
        opcode = instruction.opcode
        registers = instruction.registers

        instrumentation: list[str] = []
        if include_budget:
            instrumentation = self._instruction_instrumentation(
                function,
                block_name,
                instruction,
            )

        if opcode is AssemblyOpcode.TCONST:
            assert instruction.immediate is not None
            if (
                self.register_allocation
                and not self._compact_ea_active
                and registers[0] in self._folded_const_only_registers
                and registers[0] not in self._initialization_tracking_registers
            ):
                return instrumentation
            type_name = function.type_of(registers[0])
            immediate = (
                _f64_bits(float(instruction.immediate))
                if type_name is AssemblyType.F64
                else instruction.immediate
            )
            plan = self.current_plan if self._physical_residence_active else None
            phys_dst = plan.physical_register(registers[0]) if plan else None
            if type_name is AssemblyType.F64 and immediate == 0:
                if phys_dst is not None and phys_dst.startswith("xmm"):
                    lines = instrumentation + [f"    pxor {phys_dst}, {phys_dst}"]
                    if registers[0] in self._initialization_tracking_registers:
                        lines.append(
                            f"    mov byte ptr {_address(layout.register(registers[0]).initialized)}, 1"
                        )
                    return lines
            if (
                self._compact_codegen
                and type_name is not AssemblyType.F64
                and phys_dst is not None
                and not phys_dst.startswith("xmm")
            ):
                lines = instrumentation + [_emit_gpr_imm_load(phys_dst, int(immediate))]
                if registers[0] in self._initialization_tracking_registers:
                    lines.append(
                        f"    mov byte ptr {_address(layout.register(registers[0]).initialized)}, 1"
                    )
                return lines
            if (
                immediate == 0
                or (
                    type_name is not AssemblyType.F64
                    and -0x80000000 <= int(immediate) <= 0x7FFFFFFF
                )
            ):
                return instrumentation + self._write_register(
                    layout, registers[0], str(immediate)
                )
            return instrumentation + [
                f"    movabs rax, {immediate}",
                *self._write_register(layout, registers[0], "rax"),
            ]
        if opcode is AssemblyOpcode.TCONST_STR:
            assert instruction.static_string is not None
            return instrumentation + [
                f"    lea rax, [rip + {mangle_static_string(instruction.static_string)}]",
                *self._write_register(layout, registers[0], "rax"),
            ]
        if opcode is AssemblyOpcode.TADDR:
            destination = registers[0]
            if instruction.memory is not None:
                memory = layout.memory(instruction.memory)
                if len(registers) > 1:
                    index = registers[1]
                    bounds_failure = self._instruction_failure(
                        "bounds",
                        detail_prefix="array reference index ",
                        detail_suffix=" out of bounds\n",
                        value_register="rax",
                    )
                    # Valid array lengths are non-negative.  An unsigned
                    # comparison therefore rejects both negative indices and
                    # indices at or beyond the upper bound in one branch.
                    source_check = [
                        *self._read_register(layout, index, "rax"),
                        f"    cmp rax, {memory.length}",
                        f"    jae {bounds_failure}",
                    ]
                    address = _address(
                        memory.data,
                        index="rax",
                        scale=memory.element_size,
                    )
                else:
                    address = _address(memory.data)
                    source_check = []
            else:
                source = registers[1]
                source_check = self._read_register(layout, source, "r11")
                address = _address(layout.register(source).value)
            return instrumentation + [
                *source_check,
                f"    lea r10, {address}",
                *self._write_register(layout, destination, "r10"),
            ]
        if opcode is AssemblyOpcode.TAGGADDR:
            destination = registers[0]
            site = self._current_instruction_sites.get(id(instruction))
            if site is None:
                raise NativeBackendError("TAGGADDR is missing its instruction site metadata")
            table = layout.aggregate_table(site[0], site[1])
            lines = list(instrumentation)
            for field_idx, field_reg in enumerate(registers[1:]):
                lines.extend(self._check_register_initialized(layout, field_reg))
                lines.append(f"    lea rax, {_address(layout.register(field_reg).value)}")
                lines.append(f"    mov qword ptr {_address(table, disp_offset=field_idx * 8)}, rax")
            lines.append(f"    lea r10, {_address(table)}")
            lines.extend(self._write_register(layout, destination, "r10"))
            return lines
        if opcode is AssemblyOpcode.TAGGLOAD:
            destination, reference = registers
            field_idx = self._aggregate_field_indices.get(
                (instruction.reference_aggregate or "", instruction.aggregate_field_path)
            )
            if field_idx is None:
                raise NativeBackendError(
                    f"TAGGLOAD could not resolve field '{'.'.join(instruction.aggregate_field_path)}' "
                    f"of aggregate '{instruction.reference_aggregate}'"
                )
            slot_mem = "[r10]" if field_idx == 0 else f"[r10 + {field_idx * 8}]"
            return instrumentation + [
                *self._read_register(layout, reference, "r10"),
                f"    mov r10, qword ptr {slot_mem}",
                "    mov r11, qword ptr [r10]",
                *self._write_register(layout, destination, "r11"),
            ]
        if opcode is AssemblyOpcode.TAGGFIELDADDR:
            destination, reference = registers
            field_idx = self._aggregate_field_indices.get(
                (instruction.reference_aggregate or "", instruction.aggregate_field_path)
            )
            if field_idx is None:
                raise NativeBackendError(
                    f"TAGGFIELDADDR could not resolve field '{'.'.join(instruction.aggregate_field_path)}' "
                    f"of aggregate '{instruction.reference_aggregate}'"
                )
            slot_mem = "[r10]" if field_idx == 0 else f"[r10 + {field_idx * 8}]"
            return instrumentation + [
                *self._read_register(layout, reference, "r10"),
                f"    mov r11, qword ptr {slot_mem}",
                *self._write_register(layout, destination, "r11"),
            ]
        if opcode is AssemblyOpcode.TREFLOAD:
            destination, reference = registers
            type_name = instruction.reference_target
            if self.current_function.reference_storage_size(reference) == 8:
                load = "mov r11, qword ptr [r10]"
            elif type_name is AssemblyType.TRIT:
                load = "movsx r11, byte ptr [r10]"
            elif type_name is AssemblyType.TRYTE:
                load = "movsx r11, word ptr [r10]"
            else:
                load = "mov r11, qword ptr [r10]"
            return instrumentation + [
                *self._read_register(layout, reference, "r10"),
                f"    {load}",
                *self._write_register(layout, destination, "r11"),
            ]
        if opcode is AssemblyOpcode.TSLEN:
            destination, _reference, length = registers
            return instrumentation + [
                *self._read_register(layout, length, "rax"),
                *self._write_register(layout, destination, "rax"),
            ]
        if opcode is AssemblyOpcode.TSLOAD:
            destination, reference, length, index = registers
            type_name = instruction.reference_target
            if type_name is None:
                raise NativeBackendError("TSLOAD is missing its element type")
            hp10_enabled, phys_ref, phys_len = self._slice_hp10_physicals(reference, length)
            plan = self.current_plan if (self._physical_residence_active and self.current_plan is not None) else None
            raw_phys_dst = plan.physical_register(destination) if plan is not None else None
            phys_dst = (
                raw_phys_dst
                if (
                    hp10_enabled
                    or (type_name is AssemblyType.F64 and raw_phys_dst is not None and raw_phys_dst.startswith("xmm"))
                )
                else None
            )
            bounds_proven_active = (
                self.register_allocation and instruction.bounds_proven and not self._compact_ea_active
            )
            raw_phys_idx = (
                plan.physical_register(index)
                if (self.register_allocation and plan is not None and not self._compact_ea_active)
                else None
            )
            idx_reg = raw_phys_idx if (raw_phys_idx is not None and not raw_phys_idx.startswith("xmm")) else "rax"
            bounds_failure = self._instruction_failure(
                "bounds",
                detail_prefix="slice index ",
                detail_suffix=" out of bounds\n",
                value_register=idx_reg,
            )
            base_reg = phys_ref if phys_ref is not None else "r10"
            len_cmp_reg = phys_len if phys_len is not None else "r11"
            dst_load_reg = phys_dst if (phys_dst is not None and type_name in {AssemblyType.F64, AssemblyType.I64}) else "r11"

            if type_name is AssemblyType.F64 and dst_load_reg.startswith("xmm"):
                load = f"movsd {dst_load_reg}, qword ptr [{base_reg} + {idx_reg} * 8]"
            elif type_name in {AssemblyType.F64, AssemblyType.I64}:
                load = f"mov {dst_load_reg}, qword ptr [{base_reg} + {idx_reg} * 8]"
            elif type_name is AssemblyType.TRYTE:
                load = f"movsx r11, word ptr [{base_reg} + {idx_reg} * 2]"
            else:
                load = f"movsx r11, byte ptr [{base_reg} + {idx_reg}]"

            lines = list(instrumentation)
            if phys_ref is None:
                lines.extend(self._read_register(layout, reference, "r10"))
            else:
                lines.extend(self._check_register_initialized(layout, reference))
            if not bounds_proven_active:
                if phys_len is None:
                    lines.extend(self._read_register(layout, length, "r11"))
                else:
                    lines.extend(self._check_register_initialized(layout, length))
            if idx_reg == "rax":
                lines.extend(self._read_register(layout, index, "rax"))
            else:
                lines.extend(self._check_register_initialized(layout, index))
            if not bounds_proven_active:
                lines.append(f"    cmp {idx_reg}, {len_cmp_reg}")
                lines.append(f"    jae {bounds_failure}")
            lines.append(f"    {load}")
            if dst_load_reg == "r11":
                lines.extend(self._write_register(layout, destination, "r11"))
            elif destination in self._initialization_tracking_registers:
                lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
            return lines
        if opcode is AssemblyOpcode.TSSTORE:
            reference, length, index, source = registers
            type_name = instruction.reference_target
            if type_name is None:
                raise NativeBackendError("TSSTORE is missing its element type")
            bounds_failure = self._instruction_failure(
                "bounds",
                detail_prefix="slice index ",
                detail_suffix=" out of bounds\n",
                value_register="rax",
            )
            _, phys_ref, phys_len = self._slice_hp10_physicals(reference, length)
            base_reg = phys_ref if phys_ref is not None else "r10"
            len_cmp_reg = phys_len if phys_len is not None else "r11"
            phys_src = (
                self.current_plan.physical_register(source)
                if (self._physical_residence_active and self.current_plan)
                else None
            )
            use_direct_xmm_store = (
                type_name is AssemblyType.F64
                and phys_src is not None
                and phys_src.startswith("xmm")
            )
            ref_setup = (
                self._check_register_initialized(layout, reference)
                if phys_ref is not None
                else self._read_register(layout, reference, "r10")
            )
            if self.register_allocation and instruction.bounds_proven and not self._compact_ea_active:
                raw_phys_idx = (
                    self.current_plan.physical_register(index)
                    if (self._physical_residence_active and self.current_plan)
                    else None
                )
                idx_reg = raw_phys_idx if (raw_phys_idx is not None and not raw_phys_idx.startswith("xmm")) else "rax"
                idx_setup = (
                    self._check_register_initialized(layout, index)
                    if idx_reg != "rax"
                    else self._read_register(layout, index, "rax")
                )
                lines = instrumentation + [
                    *ref_setup,
                    *idx_setup,
                    *self._check_register_initialized(layout, source),
                    *([] if use_direct_xmm_store else self._read_register_value(layout, source, "r11")),
                ]
            else:
                idx_reg = "rax"
                len_setup = (
                    self._check_register_initialized(layout, length)
                    if phys_len is not None
                    else self._read_register(layout, length, "r11")
                )
                lines = instrumentation + [
                    *ref_setup,
                    *len_setup,
                    *self._read_register(layout, index, "rax"),
                    *self._check_register_initialized(layout, source),
                    f"    cmp rax, {len_cmp_reg}",
                    f"    jae {bounds_failure}",
                    *([] if use_direct_xmm_store else self._read_register_value(layout, source, "r11")),
                ]
            if type_name is AssemblyType.TRYTE:
                lines.append(f"    mov word ptr [{base_reg} + {idx_reg} * 2], r11w")
            elif type_name is AssemblyType.TRIT:
                lines.append(f"    mov byte ptr [{base_reg} + {idx_reg}], r11b")
            elif use_direct_xmm_store:
                lines.append(f"    movsd qword ptr [{base_reg} + {idx_reg} * 8], {phys_src}")
            else:
                lines.append(f"    mov qword ptr [{base_reg} + {idx_reg} * 8], r11")
            return lines
        if opcode is AssemblyOpcode.TSLICE_NO_ALIAS:
            destination, ref_a, len_a, ref_b, len_b = registers
            lbl_seq = getattr(self, "_noalias_label_seq", 0)
            self._noalias_label_seq = lbl_seq + 1
            yes_lbl = f".L__s3_noalias_yes_{lbl_seq}"
            done_lbl = f".L__s3_noalias_done_{lbl_seq}"
            lines = instrumentation + [
                *self._read_register(layout, len_a, "rax"),
                "    cmp rax, 0",
                f"    jle {yes_lbl}",
                *self._read_register(layout, len_b, "r11"),
                "    cmp r11, 0",
                f"    jle {yes_lbl}",
                "    shl rax, 3",
                *self._read_register(layout, ref_a, "r10"),
                "    add rax, r10",
                *self._read_register(layout, ref_b, "r10"),
                "    cmp rax, r10",
                f"    jbe {yes_lbl}",
                "    shl r11, 3",
                "    add r11, r10",
                *self._read_register(layout, ref_a, "r10"),
                "    cmp r11, r10",
                f"    jbe {yes_lbl}",
                "    mov rax, 0",
                f"    jmp {done_lbl}",
                f"{yes_lbl}:",
                "    mov rax, -1",
                f"{done_lbl}:",
                *self._write_register(layout, destination, "rax"),
            ]
            return lines
        if opcode is AssemblyOpcode.TVEC_CPU_HAS_SSE2:
            (destination,) = registers
            if self._compact_codegen:
                cap_sym = "__s3_cpu_cap_sse2"
                self._vec_cpu_cache_symbols.add(cap_sym)
                lbl_seq = getattr(self, "_vec_cpu_label_seq", 0)
                self._vec_cpu_label_seq = lbl_seq + 1
                cached_lbl = f".L__s3_vec_cpu_cached_{lbl_seq}"
                return instrumentation + [
                    f"    movzx eax, byte ptr [rip + {cap_sym}]",
                    "    test eax, eax",
                    f"    jnz {cached_lbl}",
                    "    push rbx",
                    "    push rcx",
                    "    push rdx",
                    "    mov eax, 1",
                    "    cpuid",
                    "    mov r10d, edx",
                    "    pop rdx",
                    "    pop rcx",
                    "    pop rbx",
                    "    test r10d, 67108864",
                    "    mov eax, 1",
                    "    mov r10d, 2",
                    "    cmovnz eax, r10d",
                    f"    mov byte ptr [rip + {cap_sym}], al",
                    f"{cached_lbl}:",
                    "    dec eax",
                    "    neg eax",
                    "    movsxd rax, eax",
                    *self._write_register(layout, destination, "rax"),
                ]
            lines = instrumentation + [
                "    push rbx",
                "    push rcx",
                "    push rdx",
                "    mov eax, 1",
                "    cpuid",
                "    mov r10d, edx",
                "    pop rdx",
                "    pop rcx",
                "    pop rbx",
                "    test r10d, 67108864",
                "    mov eax, 0",
                "    mov r10d, -1",
                "    cmovnz eax, r10d",
                "    movsxd rax, eax",
                *self._write_register(layout, destination, "rax"),
            ]
            return lines
        if opcode in {AssemblyOpcode.TVEC_CPU_HAS_AVX2, AssemblyOpcode.TVEC_CPU_HAS_FMA}:
            (destination,) = registers
            # Check CPUID.1:ECX bits (OSXSAVE|AVX, plus FMA when requested) AND XGETBV XCR0[2:1]==6 (XMM+YMM OS state)
            # before querying AVX2 (CPUID.7.0:EBX bit 5).
            leaf1_mask = 0x18000000 if opcode is AssemblyOpcode.TVEC_CPU_HAS_AVX2 else 0x18001000
            lbl_seq = getattr(self, "_vec_cpu_label_seq", 0)
            self._vec_cpu_label_seq = lbl_seq + 1
            fail_lbl = f".L__s3_vec_cpu_fail_{lbl_seq}"
            done_lbl = f".L__s3_vec_cpu_done_{lbl_seq}"
            if self._compact_codegen:
                cap_sym = (
                    "__s3_cpu_cap_avx2"
                    if opcode is AssemblyOpcode.TVEC_CPU_HAS_AVX2
                    else "__s3_cpu_cap_fma"
                )
                self._vec_cpu_cache_symbols.add(cap_sym)
                cached_lbl = f".L__s3_vec_cpu_cached_{lbl_seq}"
                return instrumentation + [
                    f"    movzx eax, byte ptr [rip + {cap_sym}]",
                    "    test eax, eax",
                    f"    jnz {cached_lbl}",
                    "    push rbx",
                    "    push rcx",
                    "    push rdx",
                    "    mov eax, 1",
                    "    cpuid",
                    "    mov r10d, ecx",
                    f"    and r10d, {leaf1_mask}",
                    f"    cmp r10d, {leaf1_mask}",
                    f"    jne {fail_lbl}",
                    "    xor ecx, ecx",
                    "    xgetbv",
                    "    and eax, 6",
                    "    cmp eax, 6",
                    f"    jne {fail_lbl}",
                    "    mov eax, 7",
                    "    xor ecx, ecx",
                    "    cpuid",
                    "    test ebx, 32",
                    f"    jz {fail_lbl}",
                    "    mov eax, 2",
                    f"    jmp {done_lbl}",
                    f"{fail_lbl}:",
                    "    mov eax, 1",
                    f"{done_lbl}:",
                    f"    mov byte ptr [rip + {cap_sym}], al",
                    "    pop rdx",
                    "    pop rcx",
                    "    pop rbx",
                    f"{cached_lbl}:",
                    "    dec eax",
                    "    neg eax",
                    "    movsxd rax, eax",
                    *self._write_register(layout, destination, "rax"),
                ]
            lines = instrumentation + [
                "    push rbx",
                "    push rcx",
                "    push rdx",
                "    mov eax, 1",
                "    cpuid",
                "    mov r10d, ecx",
                f"    and r10d, {leaf1_mask}",
                f"    cmp r10d, {leaf1_mask}",
                f"    jne {fail_lbl}",
                "    xor ecx, ecx",
                "    xgetbv",
                "    and eax, 6",
                "    cmp eax, 6",
                f"    jne {fail_lbl}",
                "    mov eax, 7",
                "    xor ecx, ecx",
                "    cpuid",
                "    test ebx, 32",
                f"    jz {fail_lbl}",
                "    mov rax, -1",
                f"    jmp {done_lbl}",
                f"{fail_lbl}:",
                "    xor eax, eax",
                f"{done_lbl}:",
                "    pop rdx",
                "    pop rcx",
                "    pop rbx",
                *self._write_register(layout, destination, "rax"),
            ]
            return lines
        if opcode is AssemblyOpcode.TVEC_ZEROUPPER:
            return instrumentation + ["    vzeroupper"]
        if opcode in {AssemblyOpcode.TVEC_LOAD_F64X2, AssemblyOpcode.TVEC_LOAD_F64X4}:
            is_x4 = opcode is AssemblyOpcode.TVEC_LOAD_F64X4
            lanes = 4 if is_x4 else 2
            destination, reference, length, index = registers
            plan = self.current_plan if self._physical_residence_active else None
            phys_dst = plan.physical_register(destination) if plan else None
            lines, base_reg, index_reg = self._prepare_f64x2_slice_access(
                layout, instruction, reference, length, index, instrumentation, lanes=lanes
            )
            if is_x4:
                target_ymm = self._ymm_reg(phys_dst) if (phys_dst is not None and phys_dst.startswith("xmm")) else "ymm0"
                lines.append(f"    vmovupd {target_ymm}, ymmword ptr [{base_reg} + {index_reg} * 8]")
                if target_ymm == "ymm0":
                    lines.extend(self._write_f64x4_from_ymm(layout, destination, "ymm0"))
                elif destination in self._initialization_tracking_registers:
                    lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
            else:
                target_xmm = phys_dst if (phys_dst is not None and phys_dst.startswith("xmm")) else "xmm0"
                lines.append(f"    movupd {target_xmm}, xmmword ptr [{base_reg} + {index_reg} * 8]")
                if target_xmm == "xmm0":
                    lines.extend(self._write_f64x2_from_xmm(layout, destination, "xmm0"))
                elif destination in self._initialization_tracking_registers:
                    lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
            return lines
        if opcode in {AssemblyOpcode.TVEC_STORE_F64X2, AssemblyOpcode.TVEC_STORE_F64X4}:
            is_x4 = opcode is AssemblyOpcode.TVEC_STORE_F64X4
            lanes = 4 if is_x4 else 2
            reference, length, index, source = registers
            plan = self.current_plan if self._physical_residence_active else None
            phys_src = plan.physical_register(source) if plan else None
            lines, base_reg, index_reg = self._prepare_f64x2_slice_access(
                layout, instruction, reference, length, index, instrumentation, lanes=lanes
            )
            if is_x4:
                if phys_src is not None and phys_src.startswith("xmm"):
                    lines.extend(self._check_register_initialized(layout, source))
                    lines.append(f"    vmovupd ymmword ptr [{base_reg} + {index_reg} * 8], {self._ymm_reg(phys_src)}")
                else:
                    lines.extend(self._load_f64x4_into_ymm(layout, source, "ymm0"))
                    lines.append(f"    vmovupd ymmword ptr [{base_reg} + {index_reg} * 8], ymm0")
            else:
                if phys_src is not None and phys_src.startswith("xmm"):
                    lines.extend(self._check_register_initialized(layout, source))
                    lines.append(f"    movupd xmmword ptr [{base_reg} + {index_reg} * 8], {phys_src}")
                else:
                    lines.extend(self._load_f64x2_into_xmm(layout, source, "xmm0"))
                    lines.append(f"    movupd xmmword ptr [{base_reg} + {index_reg} * 8], xmm0")
            return lines
        if opcode is AssemblyOpcode.TVEC_SPLAT_F64X2:
            destination, source = registers
            plan = self.current_plan if self._physical_residence_active else None
            phys_dst = plan.physical_register(destination) if plan else None
            target_xmm = phys_dst if (phys_dst is not None and phys_dst.startswith("xmm")) else "xmm0"
            lines = list(instrumentation)
            lines.extend(self._load_f64_into_xmm(layout, source, target_xmm, "rax"))
            lines.append(f"    unpcklpd {target_xmm}, {target_xmm}")
            if target_xmm == "xmm0":
                lines.extend(self._write_f64x2_from_xmm(layout, destination, "xmm0"))
            elif destination in self._initialization_tracking_registers:
                lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
            return lines
        if opcode is AssemblyOpcode.TVEC_SPLAT_F64X4:
            destination, source = registers
            plan = self.current_plan if self._physical_residence_active else None
            phys_dst = plan.physical_register(destination) if plan else None
            phys_src = plan.physical_register(source) if plan else None
            target_ymm = self._ymm_reg(phys_dst) if (phys_dst is not None and phys_dst.startswith("xmm")) else "ymm0"
            lines = list(instrumentation)
            lines.extend(self._check_register_initialized(layout, source))
            if phys_src is not None and phys_src.startswith("xmm"):
                lines.append(f"    vbroadcastsd {target_ymm}, {phys_src}")
            elif phys_src is not None:
                lines.append(f"    vmovq xmm0, {phys_src}")
                lines.append(f"    vbroadcastsd {target_ymm}, xmm0")
            else:
                lines.append(f"    vbroadcastsd {target_ymm}, qword ptr {_address(layout.register(source).value)}")
            if target_ymm == "ymm0":
                lines.extend(self._write_f64x4_from_ymm(layout, destination, "ymm0"))
            elif destination in self._initialization_tracking_registers:
                lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
            return lines
        if opcode in {
            AssemblyOpcode.TVEC_ADD_F64X2,
            AssemblyOpcode.TVEC_SUB_F64X2,
            AssemblyOpcode.TVEC_MUL_F64X2,
            AssemblyOpcode.TVEC_DIV_F64X2,
        }:
            destination, lhs, rhs = registers
            sse_op = {
                AssemblyOpcode.TVEC_ADD_F64X2: "addpd",
                AssemblyOpcode.TVEC_SUB_F64X2: "subpd",
                AssemblyOpcode.TVEC_MUL_F64X2: "mulpd",
                AssemblyOpcode.TVEC_DIV_F64X2: "divpd",
            }[opcode]
            plan = self.current_plan if self._physical_residence_active else None
            phys_dst = plan.physical_register(destination) if plan else None
            phys_lhs = plan.physical_register(lhs) if plan else None
            phys_rhs = plan.physical_register(rhs) if plan else None
            if (
                opcode in {AssemblyOpcode.TVEC_ADD_F64X2, AssemblyOpcode.TVEC_MUL_F64X2}
                and phys_dst is not None
                and phys_dst.startswith("xmm")
                and phys_dst == phys_rhs
                and phys_dst != phys_lhs
            ):
                lhs, rhs = rhs, lhs
                phys_lhs, phys_rhs = phys_rhs, phys_lhs
            in_place_xmm = (
                phys_dst is not None
                and phys_dst.startswith("xmm")
                and phys_dst != phys_rhs
            )
            work_xmm = phys_dst if in_place_xmm else "xmm0"
            lines = list(instrumentation)
            lines.extend(self._load_f64x2_into_xmm(layout, lhs, work_xmm))
            if phys_rhs is not None and phys_rhs.startswith("xmm"):
                lines.extend(self._check_register_initialized(layout, rhs))
                lines.append(f"    {sse_op} {work_xmm}, {phys_rhs}")
            else:
                lines.extend(self._load_f64x2_into_xmm(layout, rhs, "xmm1"))
                lines.append(f"    {sse_op} {work_xmm}, xmm1")
            if in_place_xmm:
                if destination in self._initialization_tracking_registers:
                    lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
            else:
                lines.extend(self._write_f64x2_from_xmm(layout, destination, work_xmm))
            return lines
        if opcode in {
            AssemblyOpcode.TVEC_ADD_F64X4,
            AssemblyOpcode.TVEC_SUB_F64X4,
            AssemblyOpcode.TVEC_MUL_F64X4,
            AssemblyOpcode.TVEC_DIV_F64X4,
        }:
            destination, lhs, rhs = registers
            avx_op = {
                AssemblyOpcode.TVEC_ADD_F64X4: "vaddpd",
                AssemblyOpcode.TVEC_SUB_F64X4: "vsubpd",
                AssemblyOpcode.TVEC_MUL_F64X4: "vmulpd",
                AssemblyOpcode.TVEC_DIV_F64X4: "vdivpd",
            }[opcode]
            plan = self.current_plan if self._physical_residence_active else None
            phys_dst = plan.physical_register(destination) if plan else None
            phys_lhs = plan.physical_register(lhs) if plan else None
            phys_rhs = plan.physical_register(rhs) if plan else None
            target_ymm = self._ymm_reg(phys_dst) if (phys_dst is not None and phys_dst.startswith("xmm")) else "ymm0"
            lines = list(instrumentation)
            if phys_lhs is not None and phys_lhs.startswith("xmm"):
                lines.extend(self._check_register_initialized(layout, lhs))
                ymm_lhs = self._ymm_reg(phys_lhs)
            else:
                lines.extend(self._load_f64x4_into_ymm(layout, lhs, "ymm0"))
                ymm_lhs = "ymm0"
            if phys_rhs is not None and phys_rhs.startswith("xmm"):
                lines.extend(self._check_register_initialized(layout, rhs))
                ymm_rhs = self._ymm_reg(phys_rhs)
            else:
                lines.extend(self._load_f64x4_into_ymm(layout, rhs, "ymm1"))
                ymm_rhs = "ymm1"
            lines.append(f"    {avx_op} {target_ymm}, {ymm_lhs}, {ymm_rhs}")
            if target_ymm == "ymm0":
                lines.extend(self._write_f64x4_from_ymm(layout, destination, "ymm0"))
            elif destination in self._initialization_tracking_registers:
                lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
            return lines
        if opcode is AssemblyOpcode.TVEC_FMA_F64X4:
            destination, a, b, c = registers
            plan = self.current_plan if self._physical_residence_active else None
            phys_dst = plan.physical_register(destination) if plan else None
            phys_a = plan.physical_register(a) if plan else None
            phys_b = plan.physical_register(b) if plan else None
            phys_c = plan.physical_register(c) if plan else None
            lines = list(instrumentation)
            if phys_dst is not None and phys_dst.startswith("xmm"):
                work_ymm = self._ymm_reg(phys_dst)
                if phys_dst != phys_a and phys_dst != phys_b:
                    lines.extend(self._load_f64x4_into_ymm(layout, c, work_ymm))
                    if phys_a is not None and phys_a.startswith("xmm"):
                        lines.extend(self._check_register_initialized(layout, a))
                        ymm_a = self._ymm_reg(phys_a)
                    else:
                        lines.extend(self._load_f64x4_into_ymm(layout, a, "ymm0"))
                        ymm_a = "ymm0"
                    if phys_b is not None and phys_b.startswith("xmm"):
                        lines.extend(self._check_register_initialized(layout, b))
                        ymm_b = self._ymm_reg(phys_b)
                    else:
                        lines.extend(self._load_f64x4_into_ymm(layout, b, "ymm1"))
                        ymm_b = "ymm1"
                    lines.append(f"    vfmadd231pd {work_ymm}, {ymm_a}, {ymm_b}")
                elif phys_dst == phys_b:
                    lines.extend(self._check_register_initialized(layout, b))
                    if phys_a == phys_dst:
                        lines.extend(self._check_register_initialized(layout, a))
                        ymm_a = work_ymm
                    elif phys_a is not None and phys_a.startswith("xmm"):
                        lines.extend(self._check_register_initialized(layout, a))
                        ymm_a = self._ymm_reg(phys_a)
                    else:
                        lines.extend(self._load_f64x4_into_ymm(layout, a, "ymm0"))
                        ymm_a = "ymm0"
                    if phys_c is not None and phys_c.startswith("xmm"):
                        lines.extend(self._check_register_initialized(layout, c))
                        ymm_c = self._ymm_reg(phys_c)
                    else:
                        lines.extend(self._load_f64x4_into_ymm(layout, c, "ymm1"))
                        ymm_c = "ymm1"
                    lines.append(f"    vfmadd213pd {work_ymm}, {ymm_a}, {ymm_c}")
                else:
                    # phys_dst == phys_a and phys_dst != phys_b
                    lines.extend(self._check_register_initialized(layout, a))
                    if phys_b is not None and phys_b.startswith("xmm"):
                        lines.extend(self._check_register_initialized(layout, b))
                        ymm_b = self._ymm_reg(phys_b)
                    else:
                        lines.extend(self._load_f64x4_into_ymm(layout, b, "ymm0"))
                        ymm_b = "ymm0"
                    if phys_c is not None and phys_c.startswith("xmm"):
                        lines.extend(self._check_register_initialized(layout, c))
                        ymm_c = self._ymm_reg(phys_c)
                    else:
                        lines.extend(self._load_f64x4_into_ymm(layout, c, "ymm1"))
                        ymm_c = "ymm1"
                    lines.append(f"    vfmadd132pd {work_ymm}, {ymm_c}, {ymm_b}")
                if destination in self._initialization_tracking_registers:
                    lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
                return lines
            # Destination is spilled: compute in ymm0 without clobbering a or b.
            lines.extend(self._load_f64x4_into_ymm(layout, c, "ymm0"))
            if phys_a is not None and phys_a.startswith("xmm"):
                lines.extend(self._check_register_initialized(layout, a))
                ymm_a = self._ymm_reg(phys_a)
            else:
                lines.extend(self._load_f64x4_into_ymm(layout, a, "ymm1"))
                ymm_a = "ymm1"
            if phys_b is not None and phys_b.startswith("xmm"):
                lines.extend(self._check_register_initialized(layout, b))
                lines.append(f"    vfmadd231pd ymm0, {ymm_a}, {self._ymm_reg(phys_b)}")
            else:
                lines.extend(self._check_register_initialized(layout, b))
                lines.append(f"    vfmadd231pd ymm0, {ymm_a}, ymmword ptr {_address(layout.register(b).value)}")
            lines.extend(self._write_f64x4_from_ymm(layout, destination, "ymm0"))
            return lines
        if opcode is AssemblyOpcode.TVEC_REDUCE_ADD_F64X2:
            destination, source = registers
            plan = self.current_plan if self._physical_residence_active else None
            phys_dst = plan.physical_register(destination) if plan else None
            lines = list(instrumentation)
            lines.extend(self._load_f64x2_into_xmm(layout, source, "xmm0"))
            lines.append("    movapd xmm1, xmm0")
            lines.append("    unpckhpd xmm1, xmm1")
            lines.append("    addsd xmm0, xmm1")
            if phys_dst is not None:
                lines.append(self._emit_reg_move(phys_dst, "xmm0"))
            else:
                lines.append(f"    movq qword ptr {_address(layout.register(destination).value)}, xmm0")
            if destination in self._initialization_tracking_registers:
                lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
            return lines
        if opcode is AssemblyOpcode.TVEC_REDUCE_ADD_F64X4:
            destination, source = registers
            plan = self.current_plan if self._physical_residence_active else None
            phys_src = plan.physical_register(source) if plan else None
            lines = list(instrumentation)
            if phys_src is not None and phys_src.startswith("xmm"):
                lines.extend(self._check_register_initialized(layout, source))
                src_xmm = phys_src
                src_ymm = self._ymm_reg(phys_src)
            else:
                lines.extend(self._load_f64x4_into_ymm(layout, source, "ymm0"))
                src_xmm = "xmm0"
                src_ymm = "ymm0"
            lines.append(f"    vextractf128 xmm1, {src_ymm}, 1")
            lines.append(f"    vaddpd xmm0, {src_xmm}, xmm1")
            lines.append("    vpermilpd xmm1, xmm0, 1")
            lines.append("    vaddsd xmm0, xmm0, xmm1")
            lines.extend(self._store_f64_from_xmm_vex(layout, destination, "xmm0"))
            return lines
        if opcode is AssemblyOpcode.TVEC_ORDERED_ADD_F64X2:
            destination, acc, vec = registers
            plan = self.current_plan if self._physical_residence_active else None
            phys_dst = plan.physical_register(destination) if plan else None
            phys_vec = plan.physical_register(vec) if plan else None
            lines = list(instrumentation)
            lines.extend(self._load_f64_into_xmm(layout, acc, "xmm0", "rax"))
            lines.extend(self._check_register_initialized(layout, vec))
            if phys_vec is not None and phys_vec.startswith("xmm"):
                lines.append(f"    addsd xmm0, {phys_vec}")
                lines.append(f"    movapd xmm1, {phys_vec}")
                lines.append("    unpckhpd xmm1, xmm1")
                lines.append("    addsd xmm0, xmm1")
            else:
                slot = layout.register(vec).value
                lines.append(f"    addsd xmm0, qword ptr {_address(slot)}")
                lines.append(f"    addsd xmm0, qword ptr {_address(slot, disp_offset=8)}")
            if phys_dst is not None:
                lines.append(self._emit_reg_move(phys_dst, "xmm0"))
            else:
                lines.append(f"    movq qword ptr {_address(layout.register(destination).value)}, xmm0")
            if destination in self._initialization_tracking_registers:
                lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
            return lines
        if opcode is AssemblyOpcode.TVEC_ORDERED_ADD_F64X4:
            destination, acc, vec = registers
            plan = self.current_plan if self._physical_residence_active else None
            phys_vec = plan.physical_register(vec) if plan else None
            lines = list(instrumentation)
            lines.extend(self._load_f64_into_xmm_vex(layout, acc, "xmm0"))
            lines.extend(self._check_register_initialized(layout, vec))
            if phys_vec is not None and phys_vec.startswith("xmm"):
                lines.append(f"    vaddsd xmm0, xmm0, {phys_vec}")
                lines.append(f"    vpermilpd xmm1, {phys_vec}, 1")
                lines.append("    vaddsd xmm0, xmm0, xmm1")
                lines.append(f"    vextractf128 xmm1, {self._ymm_reg(phys_vec)}, 1")
                lines.append("    vaddsd xmm0, xmm0, xmm1")
                lines.append("    vpermilpd xmm1, xmm1, 1")
                lines.append("    vaddsd xmm0, xmm0, xmm1")
            else:
                slot = layout.register(vec).value
                lines.append(f"    vaddsd xmm0, xmm0, qword ptr {_address(slot)}")
                lines.append(f"    vaddsd xmm0, xmm0, qword ptr {_address(slot, disp_offset=8)}")
                lines.append(f"    vaddsd xmm0, xmm0, qword ptr {_address(slot, disp_offset=16)}")
                lines.append(f"    vaddsd xmm0, xmm0, qword ptr {_address(slot, disp_offset=24)}")
            lines.extend(self._store_f64_from_xmm_vex(layout, destination, "xmm0"))
            return lines
        if opcode is AssemblyOpcode.TREFSTORE:
            reference, source = registers
            type_name = instruction.reference_target
            lines = instrumentation + [
                *self._read_register(layout, reference, "r10"),
                *self._read_register(layout, source, "r11"),
            ]
            if type_name in {AssemblyType.TRIT, AssemblyType.TRYTE}:
                overflow = self._overflow_failure(type_name, "r11")
                lines.extend(self._range_check(type_name, "r11", overflow))
            storage_size = self.current_function.reference_storage_size(reference)
            if storage_size == 8:
                lines.append("    mov qword ptr [r10], r11")
            elif type_name is AssemblyType.TRIT:
                lines.append("    mov byte ptr [r10], r11b")
            elif type_name is AssemblyType.TRYTE:
                lines.append("    mov word ptr [r10], r11w")
            else:
                lines.append("    mov qword ptr [r10], r11")
            return lines
        if opcode is AssemblyOpcode.TMOV:
            destination, source = registers
            if destination == source:
                return instrumentation + self._check_register_initialized(layout, source)
            if function.type_of(destination) is AssemblyType.F64X2:
                plan = self.current_plan if self._physical_residence_active else None
                phys_dst = plan.physical_register(destination) if plan else None
                target_xmm = phys_dst if (phys_dst is not None and phys_dst.startswith("xmm")) else "xmm0"
                lines = list(instrumentation)
                lines.extend(self._load_f64x2_into_xmm(layout, source, target_xmm))
                if target_xmm == "xmm0":
                    lines.extend(self._write_f64x2_from_xmm(layout, destination, "xmm0"))
                elif destination in self._initialization_tracking_registers:
                    lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
                return lines
            if function.type_of(destination) is AssemblyType.F64X4:
                plan = self.current_plan if self._physical_residence_active else None
                phys_dst = plan.physical_register(destination) if plan else None
                target_ymm = self._ymm_reg(phys_dst) if (phys_dst is not None and phys_dst.startswith("xmm")) else "ymm0"
                lines = list(instrumentation)
                lines.extend(self._load_f64x4_into_ymm(layout, source, target_ymm))
                if target_ymm == "ymm0":
                    lines.extend(self._write_f64x4_from_ymm(layout, destination, "ymm0"))
                elif destination in self._initialization_tracking_registers:
                    lines.append(f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1")
                return lines
            if self._physical_residence_active and self.current_plan is not None:
                destination_physical = self.current_plan.physical_register(destination)
                source_physical = self.current_plan.physical_register(source)
                if (
                    destination_physical is not None
                    and destination_physical == source_physical
                    and source not in self._folded_const_only_registers
                ):
                    lines = instrumentation + self._check_register_initialized(layout, source)
                    if destination in self._initialization_tracking_registers:
                        lines.append(
                            f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1"
                        )
                    return lines
            if (
                function.type_of(destination) in {AssemblyType.I64, AssemblyType.TRYTE, AssemblyType.TRIT}
                and function.type_of(source) is function.type_of(destination)
            ):
                src_imm = self._proven_const_int_register(source)
                if (
                    src_imm is not None
                    and not isinstance(src_imm, bool)
                    and -2147483648 <= src_imm <= 2147483647
                ):
                    return instrumentation + [
                        *self._check_register_initialized(layout, source),
                        *self._write_register(layout, destination, str(src_imm)),
                    ]
            if self._physical_residence_active and self.current_plan is not None:
                destination_physical = self.current_plan.physical_register(destination)
                source_physical = self.current_plan.physical_register(source)
                if destination_physical is not None:
                    lines = instrumentation + self._read_register(layout, source, destination_physical)
                    if destination in self._initialization_tracking_registers:
                        lines.append(
                            f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1"
                        )
                    return lines
                if source_physical is not None:
                    return instrumentation + [
                        *self._check_register_initialized(layout, source),
                        *self._write_register(layout, destination, source_physical),
                    ]
            # TMOV copies a value version; do not alias a mutable logical register.
            return instrumentation + [
                *self._read_register(layout, source, "rax"),
                *self._write_register(layout, destination, "rax"),
            ]
        if opcode is AssemblyOpcode.TINV:
            type_name = function.type_of(registers[0])
            assert type_name is not None
            if type_name is AssemblyType.F64:
                plan = self.current_plan if self._physical_residence_active else None
                phys_src = plan.physical_register(registers[1]) if plan else None
                phys_dst = plan.physical_register(registers[0]) if plan else None
                if (phys_src is not None and phys_src.startswith("xmm")) or (
                    phys_dst is not None and phys_dst.startswith("xmm")
                ):
                    target_xmm = phys_dst if (phys_dst is not None and phys_dst.startswith("xmm")) else "xmm0"
                    lines = instrumentation + [
                        *self._load_f64_into_xmm(layout, registers[1], target_xmm, "rax"),
                        "    pcmpeqd xmm1, xmm1",
                        "    psllq xmm1, 63",
                        f"    xorpd {target_xmm}, xmm1",
                    ]
                    if target_xmm == "xmm0":
                        lines.extend(self._write_register(layout, registers[0], "xmm0"))
                    elif registers[0] in self._initialization_tracking_registers:
                        lines.append(
                            f"    mov byte ptr {_address(layout.register(registers[0]).initialized)}, 1"
                        )
                    return lines
                return instrumentation + [
                    *self._read_register(layout, registers[1], "rax"),
                    "    movabs r10, 9223372036854775808",
                    "    xor rax, r10",
                    *self._write_register(layout, registers[0], "rax"),
                ]
            overflow = self._overflow_failure(type_name, "rax")
            lines = instrumentation + [
                *self._read_register(layout, registers[1], "rax"),
                "    neg rax",
                f"    jo {overflow}",
            ]
            if type_name in {AssemblyType.TRIT, AssemblyType.TRYTE}:
                lines.extend(self._range_check(type_name, "rax", overflow))
            lines.extend(self._write_register(layout, registers[0], "rax"))
            return lines
        if opcode is AssemblyOpcode.TADD:
            type_name = function.type_of(registers[0])
            assert type_name is not None
            if type_name is AssemblyType.F64:
                return instrumentation + self._emit_f64_binary_op(layout, registers, "addsd")
            rhs_imm = self._proven_const_int_register(registers[2])
            lhs_imm = self._proven_const_int_register(registers[1]) if rhs_imm is None else None
            if type_name is AssemblyType.I64:
                overflow = self._instruction_failure(
                    "overflow",
                    detail="i64 addition overflow\n",
                )
                plan = self.current_plan if (self._physical_residence_active and self.current_plan) else None
                phys_dst = plan.physical_register(registers[0]) if plan else None
                if phys_dst is not None and not phys_dst.startswith("xmm"):
                    phys_lhs = plan.physical_register(registers[1]) if plan else None
                    phys_rhs = plan.physical_register(registers[2]) if plan else None
                    init_mark = (
                        [f"    mov byte ptr {_address(layout.register(registers[0]).initialized)}, 1"]
                        if registers[0] in self._initialization_tracking_registers
                        else []
                    )
                    if rhs_imm is not None and -2147483648 <= rhs_imm <= 2147483647 and phys_dst == phys_lhs:
                        add_lines = [
                            *self._check_register_initialized(layout, registers[1]),
                            *self._check_register_initialized(layout, registers[2]),
                            self._emit_add_imm(phys_dst, rhs_imm),
                        ]
                        if not instruction.no_overflow:
                            add_lines.append(f"    jo {overflow}")
                        add_lines.extend(init_mark)
                        return instrumentation + add_lines
                    if lhs_imm is not None and -2147483648 <= lhs_imm <= 2147483647 and phys_dst == phys_rhs:
                        add_lines = [
                            *self._check_register_initialized(layout, registers[2]),
                            *self._check_register_initialized(layout, registers[1]),
                            self._emit_add_imm(phys_dst, lhs_imm),
                        ]
                        if not instruction.no_overflow:
                            add_lines.append(f"    jo {overflow}")
                        add_lines.extend(init_mark)
                        return instrumentation + add_lines
                    if rhs_imm is None and lhs_imm is None and phys_dst == phys_lhs:
                        rhs_setup = (
                            [*self._check_register_initialized(layout, registers[2]), f"    add {phys_dst}, {phys_rhs}"]
                            if (phys_rhs is not None and not phys_rhs.startswith("xmm"))
                            else [*self._read_register(layout, registers[2], "r10"), f"    add {phys_dst}, r10"]
                        )
                        return instrumentation + [
                            *self._check_register_initialized(layout, registers[1]),
                            *rhs_setup,
                            f"    jo {overflow}",
                            *init_mark,
                        ]
                    if rhs_imm is None and lhs_imm is None and phys_dst == phys_rhs:
                        lhs_setup = (
                            [*self._check_register_initialized(layout, registers[1]), f"    add {phys_dst}, {phys_lhs}"]
                            if (phys_lhs is not None and not phys_lhs.startswith("xmm"))
                            else [*self._read_register(layout, registers[1], "r10"), f"    add {phys_dst}, r10"]
                        )
                        return instrumentation + [
                            *self._check_register_initialized(layout, registers[2]),
                            *lhs_setup,
                            f"    jo {overflow}",
                            *init_mark,
                        ]
                    if rhs_imm is not None and -2147483648 <= rhs_imm <= 2147483647 and phys_lhs is not None and not phys_lhs.startswith("xmm"):
                        add_lines = [
                            *self._check_register_initialized(layout, registers[1]),
                            *self._check_register_initialized(layout, registers[2]),
                            f"    mov {phys_dst}, {phys_lhs}",
                            self._emit_add_imm(phys_dst, rhs_imm),
                        ]
                        if not instruction.no_overflow:
                            add_lines.append(f"    jo {overflow}")
                        add_lines.extend(init_mark)
                        return instrumentation + add_lines
            if rhs_imm is not None and -2147483648 <= rhs_imm <= 2147483647:
                add_setup = [
                    *self._read_register(layout, registers[1], "rax"),
                    *self._check_register_initialized(layout, registers[2]),
                    f"    add rax, {rhs_imm}",
                ]
            elif lhs_imm is not None and -2147483648 <= lhs_imm <= 2147483647:
                add_setup = [
                    *self._read_register(layout, registers[2], "rax"),
                    *self._check_register_initialized(layout, registers[1]),
                    f"    add rax, {lhs_imm}",
                ]
            else:
                add_setup = [
                    *self._read_register(layout, registers[1], "rax"),
                    *self._read_register(layout, registers[2], "r10"),
                    "    add rax, r10",
                ]
            if type_name is AssemblyType.I64:
                overflow = self._instruction_failure(
                    "overflow",
                    detail="i64 addition overflow\n",
                )
                return instrumentation + [
                    *add_setup,
                    f"    jo {overflow}",
                    *self._write_register(layout, registers[0], "rax"),
                ]
            if type_name is AssemblyType.TRYTE and self.register_allocation and not self._compact_ea_active:
                plan = self.current_plan if (self._physical_residence_active and self.current_plan) else None
                phys_dst = plan.physical_register(registers[0]) if plan else None
                phys_lhs = plan.physical_register(registers[1]) if plan else None
                phys_rhs = plan.physical_register(registers[2]) if plan else None
                init_mark = (
                    [f"    mov byte ptr {_address(layout.register(registers[0]).initialized)}, 1"]
                    if registers[0] in self._initialization_tracking_registers
                    else []
                )
                if (
                    instruction.no_overflow
                    and phys_dst is not None
                    and not phys_dst.startswith("xmm")
                    and phys_dst not in {"rax", "r10", "r11", "rsp", "rbp"}
                ):
                    if rhs_imm is not None and -364 <= rhs_imm <= 364:
                        if phys_dst == phys_lhs:
                            return instrumentation + [
                                *self._check_register_initialized(layout, registers[1]),
                                *self._check_register_initialized(layout, registers[2]),
                                self._emit_add_imm(phys_dst, rhs_imm),
                                *init_mark,
                            ]
                        if phys_lhs is not None and not phys_lhs.startswith("xmm"):
                            return instrumentation + [
                                *self._check_register_initialized(layout, registers[1]),
                                *self._check_register_initialized(layout, registers[2]),
                                f"    lea {phys_dst}, [{phys_lhs} + {rhs_imm}]",
                                *init_mark,
                            ]
                    if lhs_imm is not None and -364 <= lhs_imm <= 364:
                        if phys_dst == phys_rhs:
                            return instrumentation + [
                                *self._check_register_initialized(layout, registers[2]),
                                *self._check_register_initialized(layout, registers[1]),
                                self._emit_add_imm(phys_dst, lhs_imm),
                                *init_mark,
                            ]
                        if phys_rhs is not None and not phys_rhs.startswith("xmm"):
                            return instrumentation + [
                                *self._check_register_initialized(layout, registers[2]),
                                *self._check_register_initialized(layout, registers[1]),
                                f"    lea {phys_dst}, [{phys_rhs} + {lhs_imm}]",
                                *init_mark,
                            ]
                lhs_in_range = (
                    registers[1] in self._proven_in_range_registers
                    or (lhs_imm is not None and -364 <= lhs_imm <= 364)
                )
                rhs_in_range = (
                    registers[2] in self._proven_in_range_registers
                    or (rhs_imm is not None and -364 <= rhs_imm <= 364)
                )
                if lhs_in_range and rhs_in_range:
                    if (
                        phys_dst is not None
                        and not phys_dst.startswith("xmm")
                        and phys_dst not in {"rax", "r10", "r11", "rsp", "rbp"}
                        and rhs_imm is None
                        and lhs_imm is None
                        and phys_dst == phys_lhs
                        and phys_rhs is not None
                        and not phys_rhs.startswith("xmm")
                    ):
                        overflow = self._overflow_failure(AssemblyType.TRYTE, phys_dst)
                        return instrumentation + [
                            *self._check_register_initialized(layout, registers[1]),
                            *self._check_register_initialized(layout, registers[2]),
                            f"    add {phys_dst}, {phys_rhs}",
                            f"    lea r10, [{phys_dst} + 364]",
                            "    cmp r10, 728",
                            f"    ja {overflow}",
                            *init_mark,
                        ]
                    if (
                        phys_dst is not None
                        and not phys_dst.startswith("xmm")
                        and phys_dst not in {"rax", "r10", "r11", "rsp", "rbp"}
                        and rhs_imm is not None
                        and -364 <= rhs_imm <= 364
                        and phys_dst == phys_lhs
                    ):
                        overflow = self._overflow_failure(AssemblyType.TRYTE, phys_dst)
                        return instrumentation + [
                            *self._check_register_initialized(layout, registers[1]),
                            *self._check_register_initialized(layout, registers[2]),
                            f"    add {phys_dst}, {rhs_imm}",
                            f"    lea r10, [{phys_dst} + 364]",
                            "    cmp r10, 728",
                            f"    ja {overflow}",
                            *init_mark,
                        ]
            overflow = self._overflow_failure(type_name, "rax")
            return instrumentation + [
                *add_setup,
                f"    jo {overflow}",
                *self._range_check(type_name, "rax", overflow),
                *self._write_register(layout, registers[0], "rax"),
            ]
        if opcode is AssemblyOpcode.TNDIFF:
            type_name = function.type_of(registers[0])
            assert type_name in {AssemblyType.I64, AssemblyType.F64}
            if type_name is AssemblyType.F64:
                return instrumentation + self._emit_f64_binary_op(layout, registers, "subsd")
            overflow = self._instruction_failure(
                "overflow",
                detail="i64 subtraction overflow\n",
            )
            rhs_imm = self._proven_const_int_register(registers[2])
            plan = self.current_plan if (self._physical_residence_active and self.current_plan) else None
            phys_dst = plan.physical_register(registers[0]) if plan else None
            phys_lhs = plan.physical_register(registers[1]) if plan else None
            if phys_dst is not None and not phys_dst.startswith("xmm") and phys_dst == phys_lhs:
                phys_rhs = plan.physical_register(registers[2]) if plan else None
                init_mark = (
                    [f"    mov byte ptr {_address(layout.register(registers[0]).initialized)}, 1"]
                    if registers[0] in self._initialization_tracking_registers
                    else []
                )
                if rhs_imm is not None and -2147483648 <= rhs_imm <= 2147483647:
                    return instrumentation + [
                        *self._check_register_initialized(layout, registers[1]),
                        *self._check_register_initialized(layout, registers[2]),
                        self._emit_sub_imm(phys_dst, rhs_imm),
                        f"    jo {overflow}",
                        *init_mark,
                    ]
                rhs_setup = (
                    [*self._check_register_initialized(layout, registers[2]), f"    sub {phys_dst}, {phys_rhs}"]
                    if (phys_rhs is not None and not phys_rhs.startswith("xmm"))
                    else [*self._read_register(layout, registers[2], "r10"), f"    sub {phys_dst}, r10"]
                )
                return instrumentation + [
                    *self._check_register_initialized(layout, registers[1]),
                    *rhs_setup,
                    f"    jo {overflow}",
                    *init_mark,
                ]
            if rhs_imm is not None and -2147483648 <= rhs_imm <= 2147483647:
                sub_setup = [
                    *self._read_register(layout, registers[1], "rax"),
                    *self._check_register_initialized(layout, registers[2]),
                    f"    sub rax, {rhs_imm}",
                ]
            else:
                sub_setup = [
                    *self._read_register(layout, registers[1], "rax"),
                    *self._read_register(layout, registers[2], "r10"),
                    "    sub rax, r10",
                ]
            return instrumentation + [
                *sub_setup,
                f"    jo {overflow}",
                *self._write_register(layout, registers[0], "rax"),
            ]
        if opcode in {AssemblyOpcode.TMUL, AssemblyOpcode.TDIV}:
            type_name = function.type_of(registers[0])
            assert type_name in {AssemblyType.I64, AssemblyType.F64}
            if type_name is AssemblyType.F64:
                operation = "mulsd" if opcode is AssemblyOpcode.TMUL else "divsd"
                return instrumentation + self._emit_f64_binary_op(layout, registers, operation)
            if opcode is AssemblyOpcode.TMUL:
                overflow = self._instruction_failure("overflow", detail="i64 multiplication overflow\n")
                rhs_imm = self._proven_const_int_register(registers[2])
                lhs_imm = self._proven_const_int_register(registers[1]) if rhs_imm is None else None
                plan = self.current_plan if (self._physical_residence_active and self.current_plan) else None
                phys_dst = plan.physical_register(registers[0]) if plan else None
                if phys_dst is not None and not phys_dst.startswith("xmm"):
                    phys_lhs = plan.physical_register(registers[1]) if plan else None
                    phys_rhs = plan.physical_register(registers[2]) if plan else None
                    init_mark = (
                        [f"    mov byte ptr {_address(layout.register(registers[0]).initialized)}, 1"]
                        if registers[0] in self._initialization_tracking_registers
                        else []
                    )
                    if rhs_imm is not None and not isinstance(rhs_imm, bool) and -2147483648 <= rhs_imm <= 2147483647 and phys_lhs is not None and not phys_lhs.startswith("xmm"):
                        return instrumentation + [
                            *self._check_register_initialized(layout, registers[1]),
                            *self._check_register_initialized(layout, registers[2]),
                            f"    imul {phys_dst}, {phys_lhs}, {rhs_imm}",
                            f"    jo {overflow}",
                            *init_mark,
                        ]
                    if lhs_imm is not None and not isinstance(lhs_imm, bool) and -2147483648 <= lhs_imm <= 2147483647 and phys_rhs is not None and not phys_rhs.startswith("xmm"):
                        return instrumentation + [
                            *self._check_register_initialized(layout, registers[2]),
                            *self._check_register_initialized(layout, registers[1]),
                            f"    imul {phys_dst}, {phys_rhs}, {lhs_imm}",
                            f"    jo {overflow}",
                            *init_mark,
                        ]
                    if rhs_imm is None and lhs_imm is None and phys_dst == phys_lhs and phys_rhs is not None and not phys_rhs.startswith("xmm"):
                        return instrumentation + [
                            *self._check_register_initialized(layout, registers[1]),
                            *self._check_register_initialized(layout, registers[2]),
                            f"    imul {phys_dst}, {phys_rhs}",
                            f"    jo {overflow}",
                            *init_mark,
                        ]
                    if rhs_imm is None and lhs_imm is None and phys_dst == phys_rhs and phys_lhs is not None and not phys_lhs.startswith("xmm"):
                        return instrumentation + [
                            *self._check_register_initialized(layout, registers[2]),
                            *self._check_register_initialized(layout, registers[1]),
                            f"    imul {phys_dst}, {phys_lhs}",
                            f"    jo {overflow}",
                            *init_mark,
                        ]
                if rhs_imm is not None and not isinstance(rhs_imm, bool) and -2147483648 <= rhs_imm <= 2147483647:
                    return instrumentation + [
                        *self._read_register(layout, registers[1], "rax"),
                        *self._check_register_initialized(layout, registers[2]),
                        f"    imul rax, rax, {rhs_imm}",
                        f"    jo {overflow}",
                        *self._write_register(layout, registers[0], "rax"),
                    ]
                if lhs_imm is not None and not isinstance(lhs_imm, bool) and -2147483648 <= lhs_imm <= 2147483647:
                    return instrumentation + [
                        *self._read_register(layout, registers[2], "rax"),
                        *self._check_register_initialized(layout, registers[1]),
                        f"    imul rax, rax, {lhs_imm}",
                        f"    jo {overflow}",
                        *self._write_register(layout, registers[0], "rax"),
                    ]
                return instrumentation + [
                    *self._read_register(layout, registers[1], "rax"),
                    *self._read_register(layout, registers[2], "r10"),
                    "    imul rax, r10",
                    f"    jo {overflow}",
                    *self._write_register(layout, registers[0], "rax"),
                ]
            rhs_imm = self._proven_const_int_register(registers[2])
            if rhs_imm is not None and not isinstance(rhs_imm, bool) and rhs_imm != 0:
                init_check_rhs = self._check_register_initialized(layout, registers[2])
                plan = self.current_plan if (self._physical_residence_active and self.current_plan) else None
                phys_dst = plan.physical_register(registers[0]) if plan else None
                phys_lhs = plan.physical_register(registers[1]) if plan else None
                gpr_dst = (
                    phys_dst
                    if (phys_dst is not None and not phys_dst.startswith("xmm"))
                    else None
                )
                init_mark = (
                    [f"    mov byte ptr {_address(layout.register(registers[0]).initialized)}, 1"]
                    if registers[0] in self._initialization_tracking_registers
                    else []
                )
                if rhs_imm == 1:
                    if gpr_dst is not None and gpr_dst == phys_lhs:
                        return instrumentation + [
                            *self._check_register_initialized(layout, registers[1]),
                            *init_check_rhs,
                            *init_mark,
                        ]
                    if gpr_dst is not None:
                        return instrumentation + [
                            *self._read_register(layout, registers[1], gpr_dst),
                            *init_check_rhs,
                            *init_mark,
                        ]
                    return instrumentation + [
                        *self._read_register(layout, registers[1], "rax"),
                        *init_check_rhs,
                        *self._write_register(layout, registers[0], "rax"),
                    ]
                if rhs_imm == -1:
                    overflow = self._instruction_failure("overflow", detail="i64 division overflow\n")
                    if gpr_dst is not None and gpr_dst == phys_lhs:
                        return instrumentation + [
                            *self._check_register_initialized(layout, registers[1]),
                            *init_check_rhs,
                            f"    neg {gpr_dst}",
                            f"    jo {overflow}",
                            *init_mark,
                        ]
                    return instrumentation + [
                        *self._read_register(layout, registers[1], "rax"),
                        *init_check_rhs,
                        "    neg rax",
                        f"    jo {overflow}",
                        *self._write_register(layout, registers[0], "rax"),
                    ]
                if rhs_imm == -(1 << 63):
                    return instrumentation + [
                        *self._read_register(layout, registers[1], "rax"),
                        *init_check_rhs,
                        "    movabs r10, -9223372036854775808",
                        "    cmp rax, r10",
                        "    sete al",
                        "    movzx rax, al",
                        *self._write_register(layout, registers[0], "rax"),
                    ]
                abs_d = -rhs_imm if rhs_imm < 0 else rhs_imm
                if (abs_d & (abs_d - 1)) == 0:
                    shift_k = abs_d.bit_length() - 1
                    dst_reg = gpr_dst if gpr_dst is not None else "rax"
                    lhs_setup = (
                        self._check_register_initialized(layout, registers[1])
                        if dst_reg == phys_lhs
                        else self._read_register(layout, registers[1], dst_reg)
                    )
                    bias_lines = (
                        [f"    mov r10, {dst_reg}", "    shr r10, 63", f"    add {dst_reg}, r10", f"    sar {dst_reg}, 1"]
                        if shift_k == 1
                        else [
                            f"    mov r10, {dst_reg}",
                            "    sar r10, 63",
                            f"    shr r10, {64 - shift_k}",
                            f"    add {dst_reg}, r10",
                            f"    sar {dst_reg}, {shift_k}",
                        ]
                    )
                    if rhs_imm < 0:
                        bias_lines.append(f"    neg {dst_reg}")
                    finish_lines = (
                        self._write_register(layout, registers[0], "rax")
                        if gpr_dst is None
                        else init_mark
                    )
                    return instrumentation + [
                        *lhs_setup,
                        *init_check_rhs,
                        *bias_lines,
                        *finish_lines,
                    ]
                magic_s64, shift_m, fixup = _signed_magic_div_i64(rhs_imm)
                lines = instrumentation + [
                    *self._read_register(layout, registers[1], "rax"),
                    *init_check_rhs,
                ]
                if fixup == "none":
                    lines.extend([
                        "    mov r11, rdx",
                        f"    movabs r10, {magic_s64}",
                        "    imul r10",
                    ])
                    if shift_m > 0:
                        lines.append(f"    sar rdx, {shift_m}")
                    lines.extend([
                        "    mov rax, rdx",
                        "    shr rax, 63",
                        "    add rax, rdx",
                        "    mov rdx, r11",
                        *self._write_register(layout, registers[0], "rax"),
                    ])
                else:
                    lines.extend([
                        "    push rdx",
                        "    mov r11, rax",
                        f"    movabs r10, {magic_s64}",
                        "    imul r10",
                        "    add rdx, r11" if fixup == "add" else "    sub rdx, r11",
                    ])
                    if shift_m > 0:
                        lines.append(f"    sar rdx, {shift_m}")
                    lines.extend([
                        "    mov rax, rdx",
                        "    shr rax, 63",
                        "    add rax, rdx",
                        "    pop rdx",
                        *self._write_register(layout, registers[0], "rax"),
                    ])
                return lines
            overflow = self._instruction_failure("overflow", detail="i64 division overflow\n")
            divide_by_zero = self._instruction_failure("division by zero", detail="i64 division by zero\n")
            idiv_seq = self._idiv_safe_label_seq
            self._idiv_safe_label_seq = idiv_seq + 1
            safe_label = f".L__s3_idiv_safe_{idiv_seq}"
            return instrumentation + [
                *self._read_register(layout, registers[1], "rax"),
                *self._read_register(layout, registers[2], "r10"),
                "    cmp r10, 0",
                f"    je {divide_by_zero}",
                "    movabs r11, -9223372036854775808",
                "    cmp rax, r11",
                f"    jne {safe_label}",
                "    cmp r10, -1",
                f"    je {overflow}",
                f"{safe_label}:",
                "    mov r11, rdx",
                "    cqo",
                "    idiv r10",
                "    mov rdx, r11",
                *self._write_register(layout, registers[0], "rax"),
            ]
        if opcode is AssemblyOpcode.TREL:
            destination, left, right = registers
            source_type = function.type_of(left)
            relation = instruction.immediate
            assert relation in range(6)
            if source_type is AssemblyType.F64:
                setup = [
                    *self._load_f64_into_xmm(layout, left, "xmm0", "rax"),
                    *self._load_f64_into_xmm(layout, right, "xmm1", "r10"),
                    "    ucomisd xmm0, xmm1",
                ]
                if relation == 0:
                    compare_lines = ["    sete al", "    setnp r11b", "    and al, r11b"]
                elif relation == 1:
                    compare_lines = ["    setne al", "    setp r11b", "    or al, r11b"]
                elif relation == 2:
                    compare_lines = ["    setb al", "    setnp r11b", "    and al, r11b"]
                elif relation == 3:
                    compare_lines = ["    setbe al", "    setnp r11b", "    and al, r11b"]
                elif relation == 4:
                    compare_lines = ["    seta al"]
                else:
                    compare_lines = ["    setae al"]
            else:
                right_imm = self._proven_const_int_register(right)
                left_imm = self._proven_const_int_register(left) if right_imm is None else None
                if right_imm is not None and not isinstance(right_imm, bool) and -2147483648 <= right_imm <= 2147483647:
                    left_phys = self._physical_operand_if_safe(layout, left)
                    if left_phys is not None:
                        setup = [*self._check_register_initialized(layout, right), f"    cmp {left_phys}, {right_imm}"]
                    else:
                        setup = [
                            *self._read_register(layout, left, "rax"),
                            *self._check_register_initialized(layout, right),
                            f"    cmp rax, {right_imm}",
                        ]
                    eff_relation = relation
                elif left_imm is not None and not isinstance(left_imm, bool) and -2147483648 <= left_imm <= 2147483647:
                    right_phys = self._physical_operand_if_safe(layout, right)
                    if right_phys is not None:
                        setup = [*self._check_register_initialized(layout, left), f"    cmp {right_phys}, {left_imm}"]
                    else:
                        setup = [
                            *self._read_register(layout, right, "rax"),
                            *self._check_register_initialized(layout, left),
                            f"    cmp rax, {left_imm}",
                        ]
                    eff_relation = {0: 0, 1: 1, 2: 4, 3: 5, 4: 2, 5: 3}[relation]
                else:
                    left_phys = self._physical_operand_if_safe(layout, left)
                    right_phys = self._physical_operand_if_safe(layout, right)
                    if left_phys is not None and right_phys is not None:
                        setup = [f"    cmp {left_phys}, {right_phys}"]
                    elif right_phys is not None:
                        setup = [*self._read_register(layout, left, "rax"), f"    cmp rax, {right_phys}"]
                    elif left_phys is not None:
                        setup = [*self._read_register(layout, right, "r10"), f"    cmp {left_phys}, r10"]
                    else:
                        setup = [
                            *self._read_register(layout, left, "rax"),
                            *self._read_register(layout, right, "r10"),
                            "    cmp rax, r10",
                        ]
                    eff_relation = relation
                condition = {0: "e", 1: "ne", 2: "l", 3: "le", 4: "g", 5: "ge"}[eff_relation]
                compare_lines = [f"    set{condition} al"]
            return instrumentation + [
                *setup,
                *compare_lines,
                "    movzx r11, al",
                "    neg r11",
                *self._write_register(layout, destination, "r11"),
            ]
        if opcode is AssemblyOpcode.TCVT:
            destination, source = registers
            source_type = function.type_of(source)
            destination_type = function.type_of(destination)
            if destination_type is AssemblyType.F64:
                plan = self.current_plan if self._physical_residence_active else None
                phys_dst = plan.physical_register(destination) if plan else None
                target_xmm = phys_dst if (phys_dst is not None and phys_dst.startswith("xmm")) else "xmm0"
                lines = instrumentation + [
                    *self._read_register(layout, source, "rax"),
                    f"    pxor {target_xmm}, {target_xmm}",
                    f"    cvtsi2sd {target_xmm}, rax",
                ]
                if target_xmm == "xmm0":
                    lines.extend(self._write_register(layout, destination, "xmm0"))
                elif destination in self._initialization_tracking_registers:
                    lines.append(
                        f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1"
                    )
                return lines
            if source_type is AssemblyType.I64 and destination_type is AssemblyType.TRYTE:
                overflow = self._overflow_failure(AssemblyType.TRYTE, "rax")
                return instrumentation + [
                    *self._read_register(layout, source, "rax"),
                    *self._range_check(AssemblyType.TRYTE, "rax", overflow),
                    *self._write_register(layout, destination, "rax"),
                ]
            if self._physical_residence_active and self.current_plan is not None:
                phys_dst = self.current_plan.physical_register(destination)
                if phys_dst is not None and not phys_dst.startswith("xmm"):
                    lines = instrumentation + self._read_register(layout, source, phys_dst)
                    if destination in self._initialization_tracking_registers:
                        lines.append(
                            f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1"
                        )
                    return lines
            return instrumentation + [
                *self._read_register(layout, source, "rax"),
                *self._write_register(layout, destination, "rax"),
            ]
        if opcode in {AssemblyOpcode.TMIN, AssemblyOpcode.TMAX}:
            return instrumentation + self._emit_extreme(function, layout, instruction)
        if opcode is AssemblyOpcode.TCMP:
            source_type = function.type_of(registers[1])
            if source_type is AssemblyType.F64:
                return instrumentation + [
                    *self._load_f64_into_xmm(layout, registers[1], "xmm0", "rax"),
                    *self._load_f64_into_xmm(layout, registers[2], "xmm1", "r10"),
                    "    xor r11d, r11d",
                    "    ucomisd xmm0, xmm1",
                    "    mov rax, -1",
                    "    cmovb r11, rax",
                    "    mov rax, 1",
                    "    cmova r11, rax",
                    "    mov eax, 0",
                    "    cmovp r11, rax",
                    "    mov rax, r11",
                    *self._write_register(layout, registers[0], "rax"),
                ]
            return instrumentation + [
                *self._read_register(layout, registers[1], "rax"),
                *self._read_register(layout, registers[2], "r10"),
                "    xor r11d, r11d",
                "    cmp rax, r10",
                "    mov rax, -1",
                "    cmovl r11, rax",
                "    mov rax, 1",
                "    cmovg r11, rax",
                "    mov rax, r11",
                *self._write_register(layout, registers[0], "rax"),
            ]
        if opcode is AssemblyOpcode.TJMP:
            if next_emit_label is not None and instruction.labels[0] == next_emit_label:
                return instrumentation
            return instrumentation + [
                f"    jmp {mangle_block(function.name, instruction.labels[0])}"
            ]
        if opcode is AssemblyOpcode.TBR3:
            negative, zero, positive = (
                mangle_block(function.name, label)
                for label in instruction.labels
            )
            invalid_trit = self._instruction_failure(
                "invalid trit state",
                detail_prefix="value ",
                detail_suffix=" outside [-1, 1]\n",
                value_register="rax",
            )
            return instrumentation + [
                *self._read_register(layout, registers[0], "rax"),
                "    cmp rax, -1",
                f"    je {negative}",
                "    cmp rax, 0",
                f"    je {zero}",
                "    cmp rax, 1",
                f"    je {positive}",
                f"    jmp {invalid_trit}",
            ]
        if opcode is AssemblyOpcode.TCALL:
            call_lines = self._emit_call(function, layout, instruction)
            if (
                self._budget_register_enabled
                and self._call_crosses_s3_budget_boundary(instruction)
            ):
                return [
                    *instrumentation,
                    *self._store_budget_remaining(),
                    *call_lines,
                    *self._load_budget_remaining(),
                ]
            return instrumentation + call_lines
        if opcode is AssemblyOpcode.TRET:
            if function.result_width > 1:
                return instrumentation + self._emit_multi_return(
                    function,
                    layout,
                    instruction,
                )
            epilogue_tail = (
                ["    dec qword ptr [rip + __s3_frame_count]", "    ret"]
                if self._leaf_no_frame
                else ["    dec qword ptr [rip + __s3_frame_count]", "    leave", "    ret"]
            )
            return_type = function.return_type
            if return_type is AssemblyType.F64:
                return instrumentation + [
                    *self._load_f64_into_xmm(layout, registers[0], "xmm0", "rax"),
                    *self._store_budget_remaining(),
                    *self._restore_callee_saved(layout),
                    *self._restore_budget_register(layout),
                    *epilogue_tail,
                ]
            ret_const = (
                self._proven_const_int_register(registers[0])
                if self._compact_codegen
                else None
            )
            ret_load = (
                [
                    *self._check_register_initialized(layout, registers[0]),
                    _emit_gpr_imm_load("rax", ret_const),
                ]
                if ret_const is not None
                else self._read_register(layout, registers[0], "rax")
            )
            return instrumentation + [
                *ret_load,
                *self._store_budget_remaining(),
                *self._restore_callee_saved(layout),
                *self._restore_budget_register(layout),
                *epilogue_tail,
            ]
        if opcode is AssemblyOpcode.TLOAD:
            return instrumentation + self._emit_load(layout, instruction)
        if opcode is AssemblyOpcode.TSTORE:
            return instrumentation + self._emit_store(layout, instruction)
        raise NativeBackendError(f"unsupported opcode {opcode.value}")

    def _emit_extreme(
        self,
        function: AssemblyFunction,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
    ) -> list[str]:
        destination, left, right = instruction.registers
        type_name = function.type_of(destination)
        assert type_name is not None
        helper_physicals = self._used_caller_saved_physicals()
        lines = [
            *self._read_register(layout, left, "rax"),
            *self._read_register(layout, right, "r10"),
            *self._save_caller_saved(layout, helper_physicals),
        ]
        if type_name is AssemblyType.TRIT:
            lines.extend(
                (
                    "    cmp rax, r10",
                    (
                        "    cmovg rax, r10"
                        if instruction.opcode is AssemblyOpcode.TMIN
                        else "    cmovl rax, r10"
                    ),
                )
            )
        else:
            helper = (
                "__s3_tryte_min"
                if instruction.opcode is AssemblyOpcode.TMIN
                else "__s3_tryte_max"
            )
            lines.extend(
                (
                    "    mov rdi, rax",
                    "    mov rsi, r10",
                    f"    call {helper}",
                )
            )
        lines.extend(self._restore_caller_saved(layout, helper_physicals))
        lines.extend(self._write_register(layout, destination, "rax"))
        return lines

    def _emit_call(
        self,
        function: AssemblyFunction,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
    ) -> list[str]:
        assert instruction.callee is not None
        if (
            instruction.callee in DYNAMIC_BUILTIN_SIGNATURES
            or instruction.callee in BITWISE_INTRINSIC_SIGNATURES
            or composite_vector_runtime_signature(instruction.callee) is not None
        ):
            return self._emit_dynamic_builtin_call(layout, instruction)
        callee = self.functions[instruction.callee]
        destinations = instruction.result_registers
        arguments = instruction.argument_registers
        if callee.result_width == 1:
            if len(destinations) != 1:
                raise NativeBackendError(
                    "scalar native call result requires one destination"
                )
            destination = destinations[0]
            return self._emit_scalar_call(layout, instruction, arguments, destination)
        if destinations and len(destinations) != callee.result_width:
            raise NativeBackendError("multi-cell native call result width mismatch")
        return self._emit_sret_call(layout, instruction, arguments, destinations, callee)

    def _emit_dynamic_builtin_call(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
    ) -> list[str]:
        """Lower an internal dynamic-buffer call using the logical descriptor ABI."""

        assert instruction.callee is not None
        if instruction.callee == "sqrt":
            if len(instruction.result_registers) != 1:
                raise NativeBackendError("sqrt requires one destination register")
            dest = instruction.result_registers[0]
            src = instruction.argument_registers[0]
            plan = self.current_plan if (self._physical_residence_active and self.current_plan) else None
            phys_dst = plan.physical_register(dest) if plan else None
            target_xmm = phys_dst if (phys_dst is not None and phys_dst.startswith("xmm")) else "xmm0"
            lines = [
                *self._read_register(layout, src, target_xmm),
                f"    sqrtsd {target_xmm}, {target_xmm}",
            ]
            if target_xmm == "xmm0":
                lines.extend(self._write_register(layout, dest, "xmm0"))
            elif dest in self._initialization_tracking_registers:
                lines.append(f"    mov byte ptr {_address(layout.register(dest).initialized)}, 1")
            return lines
        if instruction.callee in BITWISE_INTRINSIC_SIGNATURES:
            return self._emit_bitwise_intrinsic(layout, instruction)
        vector_len_shifts = {
            "tryte_vector_len": 1,
            "i64_vector_len": 3,
            "f64_vector_len": 3,
        }
        if instruction.callee in vector_len_shifts:
            return self._emit_primitive_vector_len(
                layout,
                instruction,
                byte_shift=vector_len_shifts[instruction.callee],
            )
        vector_get_shifts = {
            "tryte_vector_get": 1,
            "i64_vector_get": 3,
            "f64_vector_get": 3,
        }
        if instruction.callee in vector_get_shifts:
            return self._emit_checked_primitive_vector_get(
                layout,
                instruction,
                byte_shift=vector_get_shifts[instruction.callee],
                sign_extend=instruction.callee == "tryte_vector_get",
            )
        composite_signature = composite_vector_runtime_signature(instruction.callee)
        if composite_signature is not None:
            operation = self._composite_operation(instruction.callee)
            if len(composite_signature[1]) > 1 or operation in {"get", "pop"}:
                return self._emit_dynamic_sret_call(layout, instruction)
            return self._emit_dynamic_call_with_wrapper(layout, instruction)
        if len(instruction.result_registers) != 1:
            raise NativeBackendError(
                "dynamic builtin calls must return exactly one logical cell"
            )
        arguments = instruction.argument_registers
        stack_arguments = arguments[len(_ARGUMENT_REGISTERS):]
        padding = 1 if len(stack_arguments) % 2 else 0
        survivor_physicals = self._call_survivor_physicals(instruction)
        lines: list[str] = []
        if self.register_allocation:
            for register in arguments:
                lines.extend(self._snapshot_register(layout, register))
            lines.extend(self._save_caller_saved(layout, survivor_physicals))
        if padding:
            lines.append("    sub rsp, 8")
        for register in reversed(stack_arguments):
            lines.extend(
                self._load_snapshot(layout, register, "rax")
                if self.register_allocation
                else self._read_register(layout, register, "rax")
            )
            lines.append("    push rax")
        for register, target in zip(
            arguments[: len(_ARGUMENT_REGISTERS)],
            _ARGUMENT_REGISTERS,
            strict=False,
        ):
            lines.extend(
                self._load_snapshot(layout, register, target)
                if self.register_allocation
                else self._read_register(layout, register, target)
            )
        assert instruction.callee is not None
        lines.append(f"    call __s3_builtin_{instruction.callee}")
        cleanup = (len(stack_arguments) + padding) * 8
        if cleanup:
            lines.append(f"    add rsp, {cleanup}")
        if self.register_allocation:
            lines.extend(self._restore_caller_saved(layout, survivor_physicals))
        if instruction.callee == "tryte_vector_pop":
            lines.append("    movsx rax, ax")
        lines.extend(self._write_register(layout, instruction.result_registers[0], "rax"))
        return lines

    def _emit_bitwise_intrinsic(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
    ) -> list[str]:
        """Emit inline scratch-only x86-64 ALU instructions for pure 64-bit bitwise intrinsics."""
        assert instruction.callee is not None
        if len(instruction.result_registers) != 1:
            raise NativeBackendError("bitwise intrinsic requires one destination register")
        dest = instruction.result_registers[0]
        callee = instruction.callee
        args = instruction.argument_registers
        lines: list[str] = []

        if callee == "f64_trunc_i64":
            overflow = self._overflow_failure(AssemblyType.I64, "rax")
            ok_lbl = f".L__s3_f64_trunc_ok_{self._budget_segment_counter}"
            self._budget_segment_counter += 1
            lines.extend(self._read_register(layout, args[0], "xmm0"))
            lines.extend(
                (
                    "    cvttsd2si rax, xmm0",
                    "    movabs r10, -9223372036854775808",
                    "    cmp rax, r10",
                    f"    jne {ok_lbl}",
                    "    movq r11, xmm0",
                    "    movabs r10, -4332462841530417152",
                    "    cmp r11, r10",
                    f"    jne {overflow}",
                    f"{ok_lbl}:",
                )
            )
            lines.extend(self._write_register(layout, dest, "rax"))
            return lines
        if callee == "f64_abs":
            lines.extend(self._read_register(layout, args[0], "xmm0"))
            lines.extend(
                (
                    "    movq rax, xmm0",
                    "    movabs r10, 9223372036854775807",
                    "    and rax, r10",
                    "    movq xmm0, rax",
                )
            )
            lines.extend(self._write_register(layout, dest, "xmm0"))
            return lines
        if callee == "f64_copysign":
            lines.extend(self._read_register(layout, args[0], "xmm0"))
            lines.extend(self._read_register(layout, args[1], "xmm1"))
            lines.extend(
                (
                    "    movq rax, xmm0",
                    "    movq r11, xmm1",
                    "    movabs r10, 9223372036854775807",
                    "    and rax, r10",
                    "    not r10",
                    "    and r11, r10",
                    "    or rax, r11",
                    "    movq xmm0, rax",
                )
            )
            lines.extend(self._write_register(layout, dest, "xmm0"))
            return lines
        if callee in ("f64_min", "f64_max"):
            sse_op = "minsd" if callee == "f64_min" else "maxsd"
            eq_op = "orpd" if callee == "f64_min" else "andpd"
            lbl_id = self._budget_segment_counter
            self._budget_segment_counter += 1
            nan_lbl = f".L__s3_{callee}_nan_{lbl_id}"
            eq_lbl = f".L__s3_{callee}_eq_{lbl_id}"
            done_lbl = f".L__s3_{callee}_done_{lbl_id}"
            lines.extend(self._read_register(layout, args[0], "xmm0"))
            lines.extend(self._read_register(layout, args[1], "xmm1"))
            lines.extend(
                (
                    "    ucomisd xmm0, xmm1",
                    f"    jp {nan_lbl}",
                    f"    je {eq_lbl}",
                    f"    {sse_op} xmm0, xmm1",
                    f"    jmp {done_lbl}",
                    f"{nan_lbl}:",
                    "    addsd xmm0, xmm1",
                    f"    jmp {done_lbl}",
                    f"{eq_lbl}:",
                    f"    {eq_op} xmm0, xmm1",
                    f"{done_lbl}:",
                )
            )
            lines.extend(self._write_register(layout, dest, "xmm0"))
            return lines
        if callee == "i64_not":
            lines.extend(self._read_register(layout, args[0], "rax"))
            lines.append("    not rax")
            lines.extend(self._write_register(layout, dest, "rax"))
            return lines
        if callee == "i64_ctz":
            lines.extend(self._read_register(layout, args[0], "r10"))
            lines.extend(
                (
                    "    bsf rax, r10",
                    "    mov r11d, 64",
                    "    cmovz rax, r11",
                )
            )
            lines.extend(self._write_register(layout, dest, "rax"))
            return lines
        if callee in ("i64_and", "i64_or", "i64_xor"):
            alu_op = {"i64_and": "and", "i64_or": "or", "i64_xor": "xor"}[callee]
            plan = self.current_plan if (self._physical_residence_active and self.current_plan) else None
            phys_dst = plan.physical_register(dest) if plan else None
            rhs_imm = self._proven_const_int_register(args[1])
            lhs_imm = self._proven_const_int_register(args[0]) if rhs_imm is None else None
            if phys_dst is not None and not phys_dst.startswith("xmm"):
                phys_lhs = plan.physical_register(args[0]) if plan else None
                phys_rhs = plan.physical_register(args[1]) if plan else None
                init_mark = (
                    [f"    mov byte ptr {_address(layout.register(dest).initialized)}, 1"]
                    if dest in self._initialization_tracking_registers
                    else []
                )
                if rhs_imm is not None and not isinstance(rhs_imm, bool) and -2147483648 <= rhs_imm <= 2147483647:
                    if phys_dst == phys_lhs:
                        return [
                            *self._check_register_initialized(layout, args[0]),
                            *self._check_register_initialized(layout, args[1]),
                            f"    {alu_op} {phys_dst}, {rhs_imm}",
                            *init_mark,
                        ]
                    if phys_lhs is not None and not phys_lhs.startswith("xmm"):
                        return [
                            *self._check_register_initialized(layout, args[0]),
                            *self._check_register_initialized(layout, args[1]),
                            f"    mov {phys_dst}, {phys_lhs}",
                            f"    {alu_op} {phys_dst}, {rhs_imm}",
                            *init_mark,
                        ]
                if lhs_imm is not None and not isinstance(lhs_imm, bool) and -2147483648 <= lhs_imm <= 2147483647:
                    if phys_dst == phys_rhs:
                        return [
                            *self._check_register_initialized(layout, args[1]),
                            *self._check_register_initialized(layout, args[0]),
                            f"    {alu_op} {phys_dst}, {lhs_imm}",
                            *init_mark,
                        ]
                    if phys_rhs is not None and not phys_rhs.startswith("xmm"):
                        return [
                            *self._check_register_initialized(layout, args[1]),
                            *self._check_register_initialized(layout, args[0]),
                            f"    mov {phys_dst}, {phys_rhs}",
                            f"    {alu_op} {phys_dst}, {lhs_imm}",
                            *init_mark,
                        ]
                if rhs_imm is None and lhs_imm is None:
                    if phys_dst == phys_lhs and phys_rhs is not None and not phys_rhs.startswith("xmm"):
                        return [
                            *self._check_register_initialized(layout, args[0]),
                            *self._check_register_initialized(layout, args[1]),
                            f"    {alu_op} {phys_dst}, {phys_rhs}",
                            *init_mark,
                        ]
                    if phys_dst == phys_rhs and phys_lhs is not None and not phys_lhs.startswith("xmm"):
                        return [
                            *self._check_register_initialized(layout, args[1]),
                            *self._check_register_initialized(layout, args[0]),
                            f"    {alu_op} {phys_dst}, {phys_lhs}",
                            *init_mark,
                        ]
                    if phys_lhs is not None and not phys_lhs.startswith("xmm") and phys_rhs is not None and not phys_rhs.startswith("xmm"):
                        return [
                            *self._check_register_initialized(layout, args[0]),
                            *self._check_register_initialized(layout, args[1]),
                            f"    mov {phys_dst}, {phys_lhs}",
                            f"    {alu_op} {phys_dst}, {phys_rhs}",
                            *init_mark,
                        ]
            if rhs_imm is not None and not isinstance(rhs_imm, bool) and -2147483648 <= rhs_imm <= 2147483647:
                lines.extend(self._read_register(layout, args[0], "rax"))
                lines.extend(self._check_register_initialized(layout, args[1]))
                lines.append(f"    {alu_op} rax, {rhs_imm}")
                lines.extend(self._write_register(layout, dest, "rax"))
                return lines
            if lhs_imm is not None and not isinstance(lhs_imm, bool) and -2147483648 <= lhs_imm <= 2147483647:
                lines.extend(self._read_register(layout, args[1], "rax"))
                lines.extend(self._check_register_initialized(layout, args[0]))
                lines.append(f"    {alu_op} rax, {lhs_imm}")
                lines.extend(self._write_register(layout, dest, "rax"))
                return lines
            lines.extend(self._read_register(layout, args[0], "rax"))
            lines.extend(self._read_register(layout, args[1], "r10"))
            lines.append(f"    {alu_op} rax, r10")
            lines.extend(self._write_register(layout, dest, "rax"))
            return lines
        if callee in ("i64_shl", "i64_shr"):
            shift_op = "shl" if callee == "i64_shl" else "shr"
            shift_imm = self._proven_const_int_register(args[1])
            plan = self.current_plan if (self._physical_residence_active and self.current_plan) else None
            phys_dst = plan.physical_register(dest) if plan else None
            phys_lhs = plan.physical_register(args[0]) if plan else None
            if shift_imm is not None and not isinstance(shift_imm, bool):
                if 0 <= shift_imm < 64:
                    if phys_dst is not None and not phys_dst.startswith("xmm"):
                        init_mark = (
                            [f"    mov byte ptr {_address(layout.register(dest).initialized)}, 1"]
                            if dest in self._initialization_tracking_registers
                            else []
                        )
                        setup = (
                            [*self._check_register_initialized(layout, args[0])]
                            if phys_dst == phys_lhs
                            else self._read_register(layout, args[0], phys_dst)
                        )
                        shift_lines = [f"    {shift_op} {phys_dst}, {shift_imm}"] if shift_imm > 0 else []
                        return [
                            *setup,
                            *self._check_register_initialized(layout, args[1]),
                            *shift_lines,
                            *init_mark,
                        ]
                    lines.extend(self._read_register(layout, args[0], "rax"))
                    lines.extend(self._check_register_initialized(layout, args[1]))
                    if shift_imm > 0:
                        lines.append(f"    {shift_op} rax, {shift_imm}")
                    lines.extend(self._write_register(layout, dest, "rax"))
                    return lines
                # Constant shift outside 0..63 yields 0 under S3 64-bit masked shift semantics
                lines.extend(self._check_register_initialized(layout, args[0]))
                lines.extend(self._check_register_initialized(layout, args[1]))
                if phys_dst is not None and not phys_dst.startswith("xmm"):
                    lines.append(f"    xor {phys_dst}, {phys_dst}")
                    if dest in self._initialization_tracking_registers:
                        lines.append(f"    mov byte ptr {_address(layout.register(dest).initialized)}, 1")
                    return lines
                lines.append("    xor rax, rax")
                lines.extend(self._write_register(layout, dest, "rax"))
                return lines
            lines.extend(self._read_register(layout, args[0], "rax"))
            lines.extend(self._read_register(layout, args[1], "r10"))
            lines.extend(
                (
                    "    mov r11, rcx",
                    "    mov rcx, r10",
                    f"    {shift_op} rax, cl",
                    "    test rcx, -64",
                    "    mov r10d, 0",
                    "    cmovnz rax, r10",
                    "    mov rcx, r11",
                )
            )
            lines.extend(self._write_register(layout, dest, "rax"))
            return lines
        raise NativeBackendError(f"unsupported bitwise intrinsic '{callee}'")

    def _emit_primitive_vector_len(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
        *,
        byte_shift: int,
    ) -> list[str]:
        """Read the primitive vector's stored byte length without a runtime call."""

        if len(instruction.argument_registers) != 1 or len(instruction.result_registers) != 1:
            raise NativeBackendError("vector length lowering requires one argument and result")
        argument = instruction.argument_registers[0]
        destination = instruction.result_registers[0]
        survivor_physicals = self._call_survivor_physicals(instruction)
        lines: list[str] = []
        if self._physical_residence_active:
            lines.extend(self._snapshot_register(layout, argument))
            lines.extend(self._save_caller_saved(layout, survivor_physicals))
            lines.extend(self._load_snapshot(layout, argument, "r10"))
        else:
            lines.extend(self._read_register(layout, argument, "r10"))
        lines.extend(
            (
                "    mov r11, qword ptr [r10]",
                "    mov rax, qword ptr [r11 + 8]",
                f"    sar rax, {byte_shift}",
            )
        )
        if self._physical_residence_active:
            lines.extend(self._restore_caller_saved(layout, survivor_physicals))
        lines.extend(self._write_register(layout, destination, "rax"))
        return lines

    def _emit_checked_primitive_vector_get(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
        *,
        byte_shift: int,
        sign_extend: bool,
    ) -> list[str]:
        """Inline the checked descriptor lookup and load for primitive vectors."""

        if len(instruction.argument_registers) != 2 or len(instruction.result_registers) != 1:
            raise NativeBackendError("vector get lowering requires two arguments and one result")
        vector_register, index_register = instruction.argument_registers
        destination = instruction.result_registers[0]
        survivor_physicals = self._call_survivor_physicals(instruction)
        lines: list[str] = []
        if self._physical_residence_active:
            for register in (vector_register, index_register):
                lines.extend(self._snapshot_register(layout, register))
            lines.extend(self._save_caller_saved(layout, survivor_physicals))
            lines.extend(self._load_snapshot(layout, vector_register, "rdi"))
            lines.extend(self._load_snapshot(layout, index_register, "rsi"))
        else:
            lines.extend(self._read_register(layout, vector_register, "rdi"))
            lines.extend(self._read_register(layout, index_register, "rsi"))
        lines.append("    mov r10, qword ptr [rdi]")
        if not instruction.bounds_proven:
            lines.extend(
                (
                    "    test rsi, rsi",
                    "    js __s3_fail_bounds",
                    "    mov rax, rsi",
                    f"    shl rax, {byte_shift}",
                    "    jc __s3_fail_bounds",
                    "    cmp rax, qword ptr [r10 + 8]",
                    "    jae __s3_fail_bounds",
                )
            )
            lines.append("    mov r11, qword ptr [r10]")
            load_address = "[r11 + rax]"
        else:
            lines.append("    mov r11, qword ptr [r10]")
            load_address = f"[r11 + rsi*{1 << byte_shift}]"
        lines.extend(
            (
                (
                    f"    movsx rax, word ptr {load_address}"
                    if sign_extend
                    else f"    mov rax, qword ptr {load_address}"
                ),
            )
        )
        if self._physical_residence_active:
            lines.extend(self._restore_caller_saved(layout, survivor_physicals))
        lines.extend(self._write_register(layout, destination, "rax"))
        return lines

    def _emit_dynamic_call_with_wrapper(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
    ) -> list[str]:
        """Marshal a single-result call to a specialized composite wrapper."""

        assert instruction.callee is not None
        arguments = instruction.argument_registers
        stack_arguments = arguments[len(_ARGUMENT_REGISTERS):]
        padding = 1 if len(stack_arguments) % 2 else 0
        survivor_physicals = self._call_survivor_physicals(instruction)
        lines: list[str] = []
        if self._physical_residence_active:
            for register in arguments:
                lines.extend(self._snapshot_register(layout, register))
            lines.extend(self._save_caller_saved(layout, survivor_physicals))
        if padding:
            lines.append("    sub rsp, 8")
        for register in reversed(stack_arguments):
            lines.extend(
                self._load_snapshot(layout, register, "rax")
                if self._physical_residence_active
                else self._read_register(layout, register, "rax")
            )
            lines.append("    push rax")
        for register, target in zip(
            arguments[: len(_ARGUMENT_REGISTERS)],
            _ARGUMENT_REGISTERS,
            strict=False,
        ):
            lines.extend(
                self._load_snapshot(layout, register, target)
                if self._physical_residence_active
                else self._read_register(layout, register, target)
            )
        lines.append(f"    call {self._composite_wrapper_labels[instruction.callee]}")
        cleanup = (len(stack_arguments) + padding) * 8
        if cleanup:
            lines.append(f"    add rsp, {cleanup}")
        if self._physical_residence_active:
            lines.extend(self._restore_caller_saved(layout, survivor_physicals))
        lines.extend(self._write_register(layout, instruction.result_registers[0], "rax"))
        return lines

    def _emit_dynamic_sret_call(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
    ) -> list[str]:
        """Use the established hidden-sret ABI for multi-cell vector reads."""

        assert instruction.callee is not None
        signature = composite_vector_runtime_signature(instruction.callee)
        assert signature is not None
        result_width = len(signature[1])
        if len(instruction.result_registers) != result_width:
            raise NativeBackendError("composite vector result width mismatch")
        arguments = instruction.argument_registers
        stack_argument_capacity = max(len(_ARGUMENT_REGISTERS) - 1, 0)
        stack_arguments = arguments[stack_argument_capacity:]
        pushed_words = len(stack_arguments)
        padding = 1 if (pushed_words + 1) % 2 else 0
        sret_size = result_width * 8
        survivor_physicals = self._call_survivor_physicals(instruction)
        lines: list[str] = []
        if self._physical_residence_active:
            for register in arguments:
                lines.extend(self._snapshot_register(layout, register))
            lines.extend(self._save_caller_saved(layout, survivor_physicals))
        if padding:
            lines.append("    sub rsp, 8")
        lines.append(f"    sub rsp, {sret_size}")
        lines.append("    mov rdi, rsp")
        for register in reversed(stack_arguments):
            lines.extend(
                self._load_snapshot(layout, register, "rax")
                if self._physical_residence_active
                else self._read_register(layout, register, "rax")
            )
            lines.append("    push rax")
        for register, target in zip(
            arguments[:stack_argument_capacity],
            _ARGUMENT_REGISTERS[1:],
            strict=False,
        ):
            lines.extend(
                self._load_snapshot(layout, register, target)
                if self._physical_residence_active
                else self._read_register(layout, register, target)
            )
        lines.append(f"    call {self._composite_wrapper_labels[instruction.callee]}")
        if self._physical_residence_active:
            lines.extend(self._restore_caller_saved(layout, survivor_physicals))
        for index, destination in enumerate(instruction.result_registers):
            lines.append(f"    mov rax, qword ptr [rsp + {pushed_words * 8 + index * 8}]")
            lines.extend(self._write_register(layout, destination, "rax"))
        cleanup = sret_size + (pushed_words + padding) * 8
        if cleanup:
            lines.append(f"    add rsp, {cleanup}")
        return lines

    @staticmethod
    def _composite_operation(name: str) -> str:
        return name.rsplit("__", 1)[-1]

    def _composite_vector_layout(
        self,
        name: str,
    ) -> tuple[tuple[IRType, ...], int, str]:
        cells = composite_vector_runtime_cell_types(name)
        if cells is None:
            raise NativeBackendError("malformed composite vector builtin")
        try:
            stride = sum(_COMPOSITE_CELL_SIZES[cell] for cell in cells)
        except KeyError as error:
            raise NativeBackendError("unsupported composite vector cell type") from error
        return cells, stride, self._composite_operation(name)

    def _render_composite_vector_wrappers(self) -> list[str]:
        if not self._composite_builtins:
            return []
        lines = [".section .text"]
        for name in self._composite_builtins:
            cells, stride, operation = self._composite_vector_layout(name)
            label = self._composite_wrapper_labels[name]
            metadata = self._composite_metadata_labels[name]
            lines.extend((f".type {label},@function", f"{label}:"))
            if operation == "new":
                lines.extend((f"    mov esi, {stride}", "    jmp __s3_vec_new"))
            elif operation in {"len", "capacity"}:
                lines.extend(
                    (
                        f"    mov esi, {stride}",
                        f"    jmp __s3_vec_{operation}_stride",
                    )
                )
            elif operation == "reserve":
                lines.extend((f"    mov edx, {stride}", "    jmp __s3_vec_reserve"))
            elif operation in {"push", "set"}:
                lines.extend(self._render_composite_vector_buffered_wrapper(
                    operation,
                    len(cells),
                    stride,
                    metadata,
                ))
            elif operation == "get":
                lines.extend(
                    (
                        f"    lea rcx, [rip + {metadata}]",
                        f"    mov r8d, {len(cells)}",
                        f"    mov r9d, {stride}",
                        "    jmp __s3_composite_vector_get",
                    )
                )
            elif operation == "pop":
                lines.extend(
                    (
                        f"    lea rdx, [rip + {metadata}]",
                        f"    mov ecx, {len(cells)}",
                        f"    mov r8d, {stride}",
                        "    jmp __s3_composite_vector_pop",
                    )
                )
            elif operation == "clone":
                lines.extend(
                    (
                        f"    lea rsi, [rip + {metadata}]",
                        f"    mov edx, {len(cells)}",
                        f"    mov ecx, {stride}",
                        "    jmp __s3_composite_vector_clone",
                    )
                )
            elif operation == "slice":
                lines.extend(
                    (
                        f"    lea rcx, [rip + {metadata}]",
                        f"    mov r8d, {len(cells)}",
                        f"    mov r9d, {stride}",
                        "    jmp __s3_composite_vector_slice",
                    )
                )
            else:
                raise NativeBackendError(
                    f"unsupported composite vector operation '{operation}'"
                )
            lines.extend((f".size {label}, .-{label}", ""))
        return lines

    @staticmethod
    def _render_composite_vector_buffered_wrapper(
        operation: str,
        cell_count: int,
        stride: int,
        metadata: str,
    ) -> list[str]:
        if cell_count < 1:
            raise NativeBackendError("composite vector elements must contain cells")
        stack_bytes = cell_count * 8 + (8 if cell_count % 2 == 0 else 0)
        if operation == "push":
            source_registers = ("rsi", "rdx", "rcx", "r8", "r9")
            first_stack_cell = 5
            call_arguments = (
                "    mov rsi, r10",
                f"    lea rdx, [rip + {metadata}]",
                f"    mov ecx, {cell_count}",
                f"    mov r8d, {stride}",
                "    call __s3_composite_vector_push",
            )
        else:
            source_registers = ("rdx", "rcx", "r8", "r9")
            first_stack_cell = 4
            call_arguments = (
                "    mov rdx, r10",
                f"    lea rcx, [rip + {metadata}]",
                f"    mov r8d, {cell_count}",
                f"    mov r9d, {stride}",
                "    call __s3_composite_vector_set",
            )
        lines = [f"    sub rsp, {stack_bytes}", "    mov r10, rsp"]
        for index, register in enumerate(source_registers[:cell_count]):
            lines.append(f"    mov qword ptr [r10 + {index * 8}], {register}")
        for index in range(len(source_registers), cell_count):
            source_offset = stack_bytes + 8 + (index - first_stack_cell) * 8
            lines.extend(
                (
                    f"    mov rax, qword ptr [rsp + {source_offset}]",
                    f"    mov qword ptr [r10 + {index * 8}], rax",
                )
            )
        lines.extend(call_arguments)
        lines.extend((f"    add rsp, {stack_bytes}", "    ret"))
        return lines

    def _render_composite_vector_metadata(self) -> list[str]:
        if not self._composite_builtins:
            return []
        lines = [".section .rodata"]
        for name in self._composite_builtins:
            cells, _, _ = self._composite_vector_layout(name)
            metadata = self._composite_metadata_labels[name]
            kinds = ", ".join(str(_COMPOSITE_METADATA_KINDS[cell]) for cell in cells)
            lines.extend((f"{metadata}:", f"    .byte {kinds}"))
        lines.append("")
        return lines

    def _emit_scalar_call(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
        arguments: tuple[int, ...],
        destination: int,
    ) -> list[str]:
        assert instruction.callee is not None
        callee = self.functions[instruction.callee]
        if callee.return_type is AssemblyType.F64 or any(
            parameter.type is AssemblyType.F64 for parameter in callee.parameters
        ):
            return self._emit_numeric_scalar_call(
                layout, instruction, arguments, destination, callee
            )
        stack_arguments = arguments[len(_ARGUMENT_REGISTERS) :]
        padding = 1 if len(stack_arguments) % 2 else 0
        survivor_physicals = self._call_survivor_physicals(instruction)
        lines: list[str] = []
        if self._physical_residence_active:
            for register in arguments:
                lines.extend(self._snapshot_register(layout, register))
            lines.extend(self._save_caller_saved(layout, survivor_physicals))
        if padding:
            lines.append("    sub rsp, 8")
        for register in reversed(stack_arguments):
            lines.extend(
                self._load_snapshot(layout, register, "rax")
                if self._physical_residence_active
                else self._read_register(layout, register, "rax")
            )
            lines.append("    push rax")
        for register, target in zip(
            arguments[: len(_ARGUMENT_REGISTERS)],
            _ARGUMENT_REGISTERS,
            strict=False,
        ):
            lines.extend(
                self._load_snapshot(layout, register, target)
                if self._physical_residence_active
                else self._read_register(layout, register, target)
            )
        assert instruction.callee is not None
        lines.append(f"    call {function_symbol(callee)}")
        cleanup = (len(stack_arguments) + padding) * 8
        if cleanup:
            lines.append(f"    add rsp, {cleanup}")
        if self._physical_residence_active:
            lines.extend(self._restore_caller_saved(layout, survivor_physicals))
        lines.extend(self._write_register(layout, destination, "rax"))
        return lines

    def _emit_numeric_scalar_call(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
        arguments: tuple[int, ...],
        destination: int,
        callee: AssemblyFunction,
    ) -> list[str]:
        integer_index = 0
        float_index = 0
        register_arguments: list[tuple[int, str, bool]] = []
        stack_arguments: list[int] = []
        for argument, parameter in zip(arguments, callee.parameters, strict=True):
            if parameter.type is AssemblyType.F64 and float_index < len(SYSV_FLOAT_ARGUMENT_REGISTERS):
                register_arguments.append((argument, SYSV_FLOAT_ARGUMENT_REGISTERS[float_index], True))
                float_index += 1
            elif parameter.type is not AssemblyType.F64 and integer_index < len(_ARGUMENT_REGISTERS):
                register_arguments.append((argument, _ARGUMENT_REGISTERS[integer_index], False))
                integer_index += 1
            else:
                stack_arguments.append(argument)
        padding = 1 if len(stack_arguments) % 2 else 0
        survivor_physicals = self._call_survivor_physicals(instruction)
        lines: list[str] = []
        if self._physical_residence_active:
            for register in arguments:
                lines.extend(self._snapshot_register(layout, register))
            lines.extend(self._save_caller_saved(layout, survivor_physicals))
        if padding:
            lines.append("    sub rsp, 8")
        for register in reversed(stack_arguments):
            lines.extend(
                self._load_snapshot(layout, register, "rax")
                if self._physical_residence_active
                else self._read_register(layout, register, "rax")
            )
            lines.append("    push rax")
        for register, target, is_float in register_arguments:
            if is_float:
                lines.extend(
                    self._load_snapshot(layout, register, target)
                    if self._physical_residence_active
                    else self._load_f64_into_xmm(layout, register, target, "rax")
                )
            else:
                lines.extend(
                    self._load_snapshot(layout, register, target)
                    if self._physical_residence_active
                    else self._read_register(layout, register, target)
                )
        lines.append(f"    call {function_symbol(callee)}")
        cleanup = (len(stack_arguments) + padding) * 8
        if cleanup:
            lines.append(f"    add rsp, {cleanup}")
        if self._physical_residence_active:
            lines.extend(self._restore_caller_saved(layout, survivor_physicals))
        ret_reg = "xmm0" if callee.return_type is AssemblyType.F64 else "rax"
        lines.extend(self._write_register(layout, destination, ret_reg))
        return lines

    def _emit_sret_call(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
        arguments: tuple[int, ...],
        destinations: tuple[int, ...],
        callee: AssemblyFunction,
    ) -> list[str]:
        sret_size = callee.result_width * 8
        has_f64_arg = any(
            param.type is AssemblyType.F64 for param in callee.parameters
        )
        register_assignments: list[tuple[int, str, bool]] = []
        stack_arguments: list[tuple[int, bool]] = []
        if has_f64_arg:
            int_idx = 1  # rdi is reserved for hidden sret pointer
            flt_idx = 0
            for register, param in zip(arguments, callee.parameters, strict=True):
                if param.type is AssemblyType.F64:
                    if flt_idx < len(SYSV_FLOAT_ARGUMENT_REGISTERS):
                        register_assignments.append(
                            (register, SYSV_FLOAT_ARGUMENT_REGISTERS[flt_idx], True)
                        )
                        flt_idx += 1
                    else:
                        stack_arguments.append((register, True))
                else:
                    if int_idx < len(_ARGUMENT_REGISTERS):
                        register_assignments.append(
                            (register, _ARGUMENT_REGISTERS[int_idx], False)
                        )
                        int_idx += 1
                    else:
                        stack_arguments.append((register, False))
        else:
            stack_argument_capacity = max(len(_ARGUMENT_REGISTERS) - 1, 0)
            for register, target in zip(
                arguments[:stack_argument_capacity],
                _ARGUMENT_REGISTERS[1:],
                strict=False,
            ):
                register_assignments.append((register, target, False))
            for register in arguments[stack_argument_capacity:]:
                stack_arguments.append((register, False))

        pushed_words = len(stack_arguments)
        padding = 1 if (pushed_words + callee.result_width) % 2 else 0
        survivor_physicals = self._call_survivor_physicals(instruction)
        lines: list[str] = []
        if self._physical_residence_active:
            for register in arguments:
                lines.extend(self._snapshot_register(layout, register))
            lines.extend(self._save_caller_saved(layout, survivor_physicals))
        if padding:
            lines.append("    sub rsp, 8")
        lines.append(f"    sub rsp, {sret_size}")
        lines.append("    mov rdi, rsp")
        for register, _is_float in reversed(stack_arguments):
            lines.extend(
                self._load_snapshot(layout, register, "rax")
                if self._physical_residence_active
                else self._read_register(layout, register, "rax")
            )
            lines.append("    push rax")
        for register, target, is_float in register_assignments:
            if is_float:
                lines.extend(
                    self._load_snapshot(layout, register, target)
                    if self._physical_residence_active
                    else self._load_f64_into_xmm(layout, register, target, "rax")
                )
            else:
                lines.extend(
                    self._load_snapshot(layout, register, target)
                    if self._physical_residence_active
                    else self._read_register(layout, register, target)
                )
        assert instruction.callee is not None
        lines.append(f"    call {function_symbol(callee)}")
        if self._physical_residence_active:
            lines.extend(self._restore_caller_saved(layout, survivor_physicals))
        if destinations:
            for index, destination in enumerate(destinations):
                lines.append(
                    f"    mov rax, qword ptr [rsp + {pushed_words * 8 + index * 8}]"
                )
                lines.extend(self._write_register(layout, destination, "rax"))
        cleanup = sret_size + (pushed_words + padding) * 8
        if cleanup:
            lines.append(f"    add rsp, {cleanup}")
        return lines

    def _emit_multi_return(
        self,
        function: AssemblyFunction,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
    ) -> list[str]:
        if len(instruction.registers) != function.result_width:
            raise NativeBackendError("multi-cell native return width mismatch")
        if layout.hidden_sret_pointer is None:
            raise NativeBackendError("missing hidden sret pointer slot")
        lines = [
            f"    mov r11, qword ptr {_address(layout.hidden_sret_pointer)}"
        ]
        for index, register in enumerate(instruction.registers):
            lines.extend(self._read_register(layout, register, "rax"))
            lines.append(f"    mov qword ptr [r11 + {index * 8}], rax")
        lines.extend(self._restore_callee_saved(layout))
        lines.extend(self._store_budget_remaining())
        lines.extend(self._restore_budget_register(layout))
        lines.extend(
            (
                "    dec qword ptr [rip + __s3_frame_count]",
                "    leave",
                "    ret",
            )
        )
        return lines

    def _memory_bounds(self, memory: MemorySlot, index: str) -> list[str]:
        failure = self._instruction_failure(
            "bounds",
            detail_prefix="index ",
            detail_suffix=f" outside [0, {memory.length})\n",
            value_register=index,
        )
        return [
            f"    cmp {index}, {memory.length}",
            f"    jae {failure}",
        ]

    def _memory_index_target(self, register: int, fallback: str) -> str:
        if (not self._compact_ea_active and not self.register_allocation) or not self._physical_residence_active:
            return fallback
        if self.current_plan is None:
            return fallback
        physical = self.current_plan.physical_register(register)
        if physical is None or physical.startswith("xmm") or physical in {"rax", "r10", "r11", "rsp", "rbp"}:
            return fallback
        return physical

    def _analyze_entry_memory_init(
        self, function: AssemblyFunction
    ) -> tuple[frozenset[int], dict[int, int], frozenset[int], frozenset[int]]:
        """Identify fixed memories fully initialized in entry and unique immutable entry stores."""
        if (
            not self.register_allocation
            or self._compact_ea_active
            or not function.blocks
            or not function.memory_objects
        ):
            return frozenset(), {}, frozenset(), frozenset()

        entry = function.blocks[0]
        mem_by_idx = {m.index: m for m in function.memory_objects}
        escaped: set[int] = set()
        stores_by_mem: dict[int, list[tuple[str, int, AssemblyInstruction]]] = {}
        entry_loads_by_mem: dict[int, list[int]] = {}
        entry_has_predecessor = False

        for block in function.blocks:
            if block.instructions:
                term = block.instructions[-1]
                if term.opcode in {AssemblyOpcode.TJMP, AssemblyOpcode.TBR3} and entry.label in term.labels:
                    entry_has_predecessor = True
            for idx, ins in enumerate(block.instructions):
                if ins.opcode in {AssemblyOpcode.TADDR, AssemblyOpcode.TAGGADDR} and ins.memory is not None:
                    escaped.add(ins.memory)
                elif ins.opcode is AssemblyOpcode.TSTORE and ins.memory is not None:
                    stores_by_mem.setdefault(ins.memory, []).append((block.label, idx, ins))
                elif ins.opcode is AssemblyOpcode.TLOAD and ins.memory is not None and block.label == entry.label:
                    entry_loads_by_mem.setdefault(ins.memory, []).append(idx)

        def _entry_const_index(ins: AssemblyInstruction, cur_idx: int, length: int) -> int | None:
            info = self._const_int_registers.get(ins.registers[0])
            if info is None:
                return None
            def_block, def_idx, val = info
            if def_block == entry.label and def_idx < cur_idx and 0 <= val < length:
                return val
            return None

        entry_fully_init: set[int] = set()
        entry_last_store_idx: dict[int, int] = {}
        for m_idx, mem in mem_by_idx.items():
            if m_idx in escaped or mem.element_type in {AssemblyType.F64X2, AssemblyType.F64X4}:
                continue
            stored_indices: set[int] = set()
            last_idx = -1
            for blk, idx, ins in stores_by_mem.get(m_idx, ()):
                if blk != entry.label:
                    continue
                k = _entry_const_index(ins, idx, mem.length)
                if k is not None:
                    stored_indices.add(k)
                    if idx > last_idx:
                        last_idx = idx
            if len(stored_indices) == mem.length:
                entry_fully_init.add(m_idx)
                entry_last_store_idx[m_idx] = last_idx

        unique_immutable_stores: set[int] = set()
        unobserved_init: set[int] = set()
        for m_idx, mem in mem_by_idx.items():
            if m_idx in escaped or mem.element_type in {AssemblyType.F64X2, AssemblyType.F64X4}:
                continue
            loads_in_entry = entry_loads_by_mem.get(m_idx, ())
            all_loads_after_init = (
                m_idx in entry_fully_init
                and (not loads_in_entry or min(loads_in_entry) > entry_last_store_idx[m_idx])
            )
            if mem.mutable:
                if all_loads_after_init:
                    unobserved_init.add(m_idx)
                continue
            if entry_has_predecessor:
                continue
            all_stores = stores_by_mem.get(m_idx, ())
            if not all_stores:
                continue
            seen_indices: set[int] = set()
            all_unique_in_entry = True
            for blk, idx, ins in all_stores:
                if blk != entry.label:
                    all_unique_in_entry = False
                    break
                k = _entry_const_index(ins, idx, mem.length)
                if k is None or k in seen_indices:
                    all_unique_in_entry = False
                    break
                seen_indices.add(k)
            if all_unique_in_entry:
                for _, _, ins in all_stores:
                    unique_immutable_stores.add(id(ins))
                if all_loads_after_init:
                    unobserved_init.add(m_idx)

        return (
            frozenset(entry_fully_init),
            entry_last_store_idx,
            frozenset(unique_immutable_stores),
            frozenset(unobserved_init),
        )

    def _analyze_proven_in_range_registers(
        self, function: AssemblyFunction
    ) -> frozenset[int]:
        """Registers of type trit/tryte proven to always hold an in-range value."""
        if not self.register_allocation or self._compact_ea_active or not function.blocks:
            return frozenset()

        param_regs = {p.register for p in function.parameters}
        addr_taken: set[int] = set()
        for block in function.blocks:
            for ins in block.instructions:
                if (
                    ins.opcode is AssemblyOpcode.TADDR
                    and ins.memory is None
                    and len(ins.registers) == 2
                ):
                    addr_taken.add(ins.registers[1])
                elif ins.opcode is AssemblyOpcode.TAGGADDR:
                    addr_taken.update(ins.registers[1:])
        mem_by_idx = {m.index: m for m in function.memory_objects}
        no_write = {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE}
        checked_ops = {
            AssemblyOpcode.TADD,
            AssemblyOpcode.TNDIFF,
            AssemblyOpcode.TMUL,
            AssemblyOpcode.TDIV,
            AssemblyOpcode.TINV,
        }
        defs_by_reg: dict[int, list[AssemblyInstruction]] = {}
        for block in function.blocks:
            for ins in block.instructions:
                if ins.opcode is AssemblyOpcode.TCALL:
                    written = ins.registers[: ins.result_width]
                elif ins.is_terminator or ins.opcode in no_write or not ins.registers:
                    written = ()
                else:
                    written = (ins.registers[0],)
                for reg in written:
                    defs_by_reg.setdefault(reg, []).append(ins)

        candidates = [
            reg
            for reg, defs in defs_by_reg.items()
            if reg not in param_regs
            and reg not in addr_taken
            and defs
            and function.type_of(reg) in {AssemblyType.TRIT, AssemblyType.TRYTE}
        ]
        proven: set[int] = set()
        changed = True
        while changed:
            changed = False
            for reg in candidates:
                if reg in proven:
                    continue
                reg_type = function.type_of(reg)
                lo, hi = (-1, 1) if reg_type is AssemblyType.TRIT else (-364, 364)
                ok = True
                for ins in defs_by_reg[reg]:
                    if ins.opcode is AssemblyOpcode.TCONST:
                        if not isinstance(ins.immediate, int) or not (lo <= ins.immediate <= hi):
                            ok = False
                            break
                    elif ins.opcode is AssemblyOpcode.TLOAD:
                        if ins.memory is None or mem_by_idx[ins.memory].element_type is not reg_type:
                            ok = False
                            break
                    elif ins.opcode in checked_ops:
                        continue
                    elif ins.opcode in {AssemblyOpcode.TMIN, AssemblyOpcode.TMAX}:
                        if (
                            len(ins.registers) != 3
                            or ins.registers[1] not in proven
                            or ins.registers[2] not in proven
                            or function.type_of(ins.registers[1]) is not reg_type
                            or function.type_of(ins.registers[2]) is not reg_type
                        ):
                            ok = False
                            break
                    elif ins.opcode is AssemblyOpcode.TMOV:
                        src = ins.registers[1]
                        if src not in proven or function.type_of(src) is not reg_type:
                            ok = False
                            break
                    else:
                        ok = False
                        break
                if ok:
                    proven.add(reg)
                    changed = True
        return frozenset(proven)

    def _analyze_proven_fixed_array_bounds(
        self, function: AssemblyFunction
    ) -> frozenset[int]:
        """Prove 0 <= iv < memory.length for TLOAD/TSTORE in canonical induction loops."""
        if (
            not self.register_allocation
            or self._compact_ea_active
            or not function.blocks
            or not function.memory_objects
        ):
            return frozenset()

        from .loop_bounds import _find_natural_loops

        loops = _find_natural_loops(function)
        if not loops:
            return frozenset()

        block_map = {b.label: b for b in function.blocks}
        known = set(block_map)
        preds: dict[str, list[str]] = {lbl: [] for lbl in known}
        for b in function.blocks:
            if not b.instructions:
                continue
            term = b.instructions[-1]
            if term.opcode is AssemblyOpcode.TJMP and term.labels and term.labels[0] in known:
                preds[term.labels[0]].append(b.label)
            elif term.opcode is AssemblyOpcode.TBR3:
                for lbl in dict.fromkeys(term.labels):
                    if lbl in known:
                        preds[lbl].append(b.label)

        param_regs = {p.register for p in function.parameters}
        addr_taken: set[int] = set()
        for block in function.blocks:
            for ins in block.instructions:
                if (
                    ins.opcode is AssemblyOpcode.TADDR
                    and ins.memory is None
                    and len(ins.registers) == 2
                ):
                    addr_taken.add(ins.registers[1])
                elif ins.opcode is AssemblyOpcode.TAGGADDR:
                    addr_taken.update(ins.registers[1:])
        mem_by_idx = {m.index: m for m in function.memory_objects}
        no_write = {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE}

        def _const_val(reg: int) -> int | None:
            info = self._const_int_registers.get(reg)
            return None if info is None else info[2]

        def _guard_upper_bound(block: AssemblyBlock, iv: int, target_label: str) -> int | None:
            if len(block.instructions) < 2:
                return None
            br = block.instructions[-1]
            if br.opcode is not AssemblyOpcode.TBR3 or len(br.labels) < 3:
                return None
            if br.labels[0] != target_label or target_label in br.labels[1:]:
                return None
            cond_reg = br.registers[0]
            rel = block.instructions[-2]
            if (
                rel.opcode is not AssemblyOpcode.TREL
                or rel.immediate not in (2, 3)
                or len(rel.registers) != 3
                or rel.registers[0] != cond_reg
                or rel.registers[1] != iv
            ):
                return None
            bound = _const_val(rel.registers[2])
            if bound is None or bound < 0:
                return None
            return bound if rel.immediate == 2 else bound + 1

        proven_ids: set[int] = set()
        for header_label, loop_blocks in loops:
            if len(loop_blocks) > 4:
                continue
            in_loop_writes: dict[int, list[tuple[str, int, AssemblyInstruction]]] = {}
            out_loop_writes: dict[int, list[tuple[str, int, AssemblyInstruction]]] = {}
            for b in function.blocks:
                bucket = in_loop_writes if b.label in loop_blocks else out_loop_writes
                for idx, ins in enumerate(b.instructions):
                    if ins.opcode is AssemblyOpcode.TCALL:
                        written = ins.registers[: ins.result_width]
                    elif ins.is_terminator or ins.opcode in no_write or not ins.registers:
                        written = ()
                    else:
                        written = (ins.registers[0],)
                    for reg in written:
                        bucket.setdefault(reg, []).append((b.label, idx, ins))

            for iv, writes in in_loop_writes.items():
                if len(writes) != 1 or iv in param_regs or iv in addr_taken:
                    continue
                if function.type_of(iv) not in {AssemblyType.TRYTE, AssemblyType.I64}:
                    continue
                # Verify every outside entry predecessor of header_label initializes iv to a constant >= 0
                # (or fallback to checking all outside writes when iv is initialized in a dominating block).
                entry_preds = [p for p in preds.get(header_label, ()) if p not in loop_blocks]

                def _is_nonneg_init(ins: AssemblyInstruction) -> bool:
                    if ins.opcode is AssemblyOpcode.TCONST and isinstance(ins.immediate, int) and ins.immediate >= 0:
                        return True
                    if ins.opcode is AssemblyOpcode.TMOV and len(ins.registers) == 2:
                        cv = _const_val(ins.registers[1])
                        return cv is not None and cv >= 0
                    return False

                init_ok = False
                if entry_preds:
                    all_preds_init = True
                    for ep in entry_preds:
                        last_iv_write = None
                        for oins in block_map[ep].instructions:
                            if oins.opcode is AssemblyOpcode.TCALL:
                                ow = oins.registers[: oins.result_width]
                            elif oins.is_terminator or oins.opcode in no_write or not oins.registers:
                                ow = ()
                            else:
                                ow = (oins.registers[0],)
                            if iv in ow:
                                last_iv_write = oins
                        if last_iv_write is None or not _is_nonneg_init(last_iv_write):
                            all_preds_init = False
                            break
                    init_ok = all_preds_init
                if not init_ok:
                    out_writes = out_loop_writes.get(iv, ())
                    init_ok = bool(out_writes) and all(_is_nonneg_init(oins) for _, _, oins in out_writes)
                if not init_ok:
                    continue

                # Verify the sole in-loop write increments iv by a positive constant
                upd_blk, upd_idx, uins = writes[0]
                step_ok = False
                if uins.opcode is AssemblyOpcode.TADD and len(uins.registers) == 3:
                    lhs, rhs = uins.registers[1], uins.registers[2]
                    if lhs == iv and (_const_val(rhs) or 0) > 0:
                        step_ok = True
                    elif rhs == iv and (_const_val(lhs) or 0) > 0:
                        step_ok = True
                elif uins.opcode is AssemblyOpcode.TMOV and len(uins.registers) == 2 and upd_idx > 0:
                    tmp = uins.registers[1]
                    prev = block_map[upd_blk].instructions[upd_idx - 1]
                    if prev.opcode is AssemblyOpcode.TADD and len(prev.registers) == 3 and prev.registers[0] == tmp:
                        lhs, rhs = prev.registers[1], prev.registers[2]
                        if (lhs == iv and (_const_val(rhs) or 0) > 0) or (rhs == iv and (_const_val(lhs) or 0) > 0):
                            step_ok = True
                if not step_ok:
                    continue

                # Check every loop block whose incoming edges all prove iv < K
                for blk_label in loop_blocks:
                    blk_preds = preds.get(blk_label, ())
                    if not blk_preds:
                        continue
                    bounds = [_guard_upper_bound(block_map[p], iv, blk_label) for p in blk_preds]
                    if any(b is None for b in bounds):
                        continue
                    max_bound = max(b for b in bounds if b is not None)
                    block = block_map[blk_label]
                    iv_aliases = {iv}
                    for idx, ins in enumerate(block.instructions):
                        if blk_label == upd_blk and idx >= upd_idx:
                            break
                        if ins.opcode is AssemblyOpcode.TMOV and len(ins.registers) == 2:
                            if ins.registers[1] in iv_aliases:
                                iv_aliases.add(ins.registers[0])
                            else:
                                iv_aliases.discard(ins.registers[0])
                        elif ins.opcode is AssemblyOpcode.TLOAD and ins.memory is not None:
                            if ins.registers[1] in iv_aliases and mem_by_idx[ins.memory].length >= max_bound:
                                proven_ids.add(id(ins))
                            iv_aliases.discard(ins.registers[0])
                        elif ins.opcode is AssemblyOpcode.TSTORE and ins.memory is not None:
                            if ins.registers[0] in iv_aliases and mem_by_idx[ins.memory].length >= max_bound:
                                proven_ids.add(id(ins))
                        elif not ins.is_terminator and ins.registers:
                            iv_aliases.discard(ins.registers[0])
        return frozenset(proven_ids)

    def _analyze_local_safe_reads(
        self, function: AssemblyFunction
    ) -> frozenset[tuple[str, int, int]]:
        if not self.register_allocation or self._compact_ea_active:
            return frozenset()
        slice_regs = set(function.slice_registers)
        addr_taken: set[int] = set()
        for block in function.blocks:
            for inst in block.instructions:
                if (
                    inst.opcode is AssemblyOpcode.TADDR
                    and inst.memory is None
                    and len(inst.registers) == 2
                ):
                    addr_taken.add(inst.registers[1])
                elif inst.opcode is AssemblyOpcode.TAGGADDR:
                    addr_taken.update(inst.registers[1:])
        excluded = slice_regs | addr_taken
        if not function.blocks:
            return frozenset()
        entry_label = function.blocks[0].label
        param_regs = {
            p.register for p in function.parameters if p.register not in excluded
        }
        all_regs = {r for r in function.all_register_types if r not in excluded}

        def _inst_rw(instruction: AssemblyInstruction) -> tuple[set[int], tuple[int, ...]]:
            if instruction.opcode is AssemblyOpcode.TCALL:
                return set(instruction.registers[: instruction.result_width]), instruction.registers[instruction.result_width :]
            if instruction.opcode in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE}:
                return set(), instruction.registers
            if instruction.is_terminator or not instruction.registers:
                return set(), instruction.registers
            return {instruction.registers[0]}, instruction.registers[1:]

        known = {b.label for b in function.blocks}
        block_map = {b.label: b for b in function.blocks}
        succs: dict[str, list[str]] = {}
        preds: dict[str, list[str]] = {b.label: [] for b in function.blocks}
        for b in function.blocks:
            term = b.instructions[-1] if b.instructions else None
            if term is not None and term.opcode is AssemblyOpcode.TJMP:
                s = [lbl for lbl in term.labels[:1] if lbl in known]
            elif term is not None and term.opcode is AssemblyOpcode.TBR3:
                s = [lbl for lbl in term.labels if lbl in known]
            else:
                s = []
            succs[b.label] = s
            for dst in s:
                preds[dst].append(b.label)

        reachable: set[str] = set()
        stack = [entry_label]
        while stack:
            cur = stack.pop()
            if cur in reachable:
                continue
            reachable.add(cur)
            stack.extend(succs[cur])

        order = [b.label for b in function.blocks if b.label in reachable]
        entry_out = set(param_regs)
        for ins in block_map[entry_label].instructions:
            written, _ = _inst_rw(ins)
            for r in written:
                if r not in excluded:
                    entry_out.add(r)

        init_in: dict[str, set[int]] = {
            lbl: (set(param_regs) if lbl == entry_label else set())
            for lbl in order
        }
        init_out: dict[str, set[int]] = {
            lbl: (set(entry_out) if lbl == entry_label else set(all_regs))
            for lbl in order
        }
        changed = True
        while changed:
            changed = False
            for lbl in order:
                if lbl == entry_label:
                    continue
                r_preds = [p for p in preds[lbl] if p in reachable]
                cur_in = set.intersection(*(init_out[p] for p in r_preds)) if r_preds else set()
                init_in[lbl] = cur_in
                cur = set(cur_in)
                for ins in block_map[lbl].instructions:
                    written, _ = _inst_rw(ins)
                    for r in written:
                        if r not in excluded:
                            cur.add(r)
                if cur != init_out[lbl]:
                    init_out[lbl] = cur
                    changed = True

        safe: set[tuple[str, int, int]] = set()
        for block in function.blocks:
            if block.label not in reachable:
                continue
            init_in_block = set(init_in[block.label])
            for index, instruction in enumerate(block.instructions):
                written, reads = _inst_rw(instruction)
                for r in reads:
                    if r in init_in_block:
                        safe.add((block.label, index, r))
                for r in written:
                    if r not in excluded:
                        init_in_block.add(r)
        return frozenset(safe)

    def _analyze_const_int_registers(
        self, function: AssemblyFunction
    ) -> dict[int, tuple[str, int, int]]:
        if not self.register_allocation:
            return {}
        no_write_opcodes = {
            AssemblyOpcode.TSTORE,
            AssemblyOpcode.TSSTORE,
        }
        param_regs = {p.register for p in function.parameters}
        writes: dict[int, int] = {}
        const_defs: dict[int, tuple[str, int, int]] = {}
        for block in function.blocks:
            for index, instruction in enumerate(block.instructions):
                if instruction.opcode is AssemblyOpcode.TCALL:
                    written = instruction.registers[: instruction.result_width]
                elif (
                    instruction.is_terminator
                    or instruction.opcode in no_write_opcodes
                    or not instruction.registers
                ):
                    written = ()
                else:
                    written = (instruction.registers[0],)
                for reg in written:
                    writes[reg] = writes.get(reg, 0) + 1
                    if (
                        instruction.opcode is AssemblyOpcode.TCONST
                        and isinstance(instruction.immediate, int)
                        and not isinstance(instruction.immediate, bool)
                    ):
                        const_defs[reg] = (block.label, index, instruction.immediate)
        return {
            reg: info
            for reg, info in const_defs.items()
            if reg not in param_regs and writes.get(reg, 0) == 1
        }

    def _slice_hp10_physicals(
        self, reference: int, length: int
    ) -> tuple[bool, str | None, str | None]:
        hp10_enabled = (
            self._physical_residence_active
            and self.current_plan is not None
            and (
                self.current_function is None
                or self.hp10_by_function.get(self.current_function.name, True)
            )
        )
        if not hp10_enabled or self.current_plan is None:
            return False, None, None
        return (
            True,
            self.current_plan.physical_register(reference),
            self.current_plan.physical_register(length),
        )

    def _prepare_f64x2_slice_access(
        self,
        layout: _FrameLayout,
        instruction: AssemblyInstruction,
        reference: int,
        length: int,
        index: int,
        instrumentation: list[str],
        *,
        lanes: int = 2,
    ) -> tuple[list[str], str]:
        """Prepare base GPR and index rax for packed f64x2/f64x4 slice load/store."""
        bounds_failure = self._instruction_failure(
            "bounds",
            detail_prefix="slice index ",
            detail_suffix=" out of bounds\n",
            value_register="rax",
        )
        lines = list(instrumentation)
        hp10_active, phys_ref, phys_len = self._slice_hp10_physicals(reference, length)
        proven = bool(
            self.register_allocation
            and instruction.bounds_proven
            and not self._compact_ea_active
        )
        if hp10_active and phys_ref is not None and proven:
            base_reg = phys_ref
            lines.extend(self._check_register_initialized(layout, reference))
        else:
            base_reg = "r10"
            lines.extend(self._read_register(layout, reference, "r10"))
        plan = self.current_plan if self._physical_residence_active else None
        phys_idx = plan.physical_register(index) if plan is not None else None
        if (
            proven
            and phys_idx is not None
            and not phys_idx.startswith("xmm")
            and phys_idx not in {base_reg, "rsp", "rbp"}
        ):
            index_reg = phys_idx
            lines.extend(self._check_register_initialized(layout, index))
        else:
            index_reg = "rax"
            lines.extend(self._read_register(layout, index, "rax"))
        if not proven:
            if hp10_active and phys_len is not None:
                len_reg = phys_len
                lines.extend(self._check_register_initialized(layout, length))
            else:
                len_reg = "r11"
                lines.extend(self._read_register(layout, length, "r11"))
            lines.append("    test rax, rax")
            lines.append(f"    js {bounds_failure}")
            lines.append(f"    add rax, {lanes - 1}")
            lines.append(f"    cmp rax, {len_reg}")
            lines.append(f"    jae {bounds_failure}")
            lines.append(f"    sub rax, {lanes - 1}")
        return lines, base_reg, index_reg

    def _proven_const_int_register(self, register: int) -> int | None:
        if not self.register_allocation or self._compact_ea_active:
            return None
        info = self._const_int_registers.get(register)
        if info is None:
            return None
        def_block, def_index, const_val = info
        site = self._current_instruction_sites.get(id(self.current_instruction))
        if site is None:
            return None
        cur_block, cur_index = site
        if def_block == cur_block and def_index < cur_index:
            return const_val
        if (
            self._entry_block_label is not None
            and def_block == self._entry_block_label
            and cur_block != self._entry_block_label
        ):
            return const_val
        if register not in self._initialization_tracking_registers:
            return const_val
        return None

    def _analyze_folded_const_only_registers(
        self, function: AssemblyFunction
    ) -> frozenset[int]:
        if (
            not self.register_allocation
            or self._compact_ea_active
            or not self._const_int_registers
        ):
            return frozenset()
        int_fold_types = {AssemblyType.I64, AssemblyType.TRYTE, AssemblyType.TRIT}
        mem_by_idx = {m.index: m for m in function.memory_objects}
        candidates = {
            reg
            for reg in self._const_int_registers
            if reg not in self._initialization_tracking_registers
            and reg not in self._entry_live_registers
            and function.type_of(reg) in int_fold_types
        }
        if not candidates:
            return frozenset()
        defs_count: dict[int, int] = {}
        uses_by_reg: dict[int, list[tuple[str, int, AssemblyInstruction]]] = {
            reg: [] for reg in candidates
        }
        for block in function.blocks:
            for idx, instruction in enumerate(block.instructions):
                uses, defs = instruction_use_def(instruction)
                for reg in defs:
                    defs_count[reg] = defs_count.get(reg, 0) + 1
                for reg in uses:
                    if reg in candidates:
                        uses_by_reg[reg].append((block.label, idx, instruction))
        folded: set[int] = set()
        for reg in candidates:
            if defs_count.get(reg, 0) != 1:
                continue
            def_block, def_index, const_val = self._const_int_registers[reg]
            reg_type = function.type_of(reg)
            fits_imm32 = -2147483648 <= const_val <= 2147483647
            ok = True
            for blk_label, idx, ins in uses_by_reg[reg]:
                if not (
                    (blk_label == def_block and def_index < idx)
                    or (
                        self._entry_block_label is not None
                        and def_block == self._entry_block_label
                        and blk_label != self._entry_block_label
                    )
                    or reg not in self._initialization_tracking_registers
                ):
                    ok = False
                    break
                if ins.opcode is AssemblyOpcode.TMOV:
                    if (
                        reg_type is not AssemblyType.I64
                        or not fits_imm32
                        or len(ins.registers) != 2
                        or ins.registers[1] != reg
                        or ins.registers[0] == reg
                        or function.type_of(ins.registers[0]) is not reg_type
                    ):
                        ok = False
                        break
                    continue
                if (
                    self._compact_codegen
                    and ins.opcode is AssemblyOpcode.TRET
                    and function.result_width == 1
                    and function.return_type in int_fold_types
                    and len(ins.registers) == 1
                    and ins.registers[0] == reg
                ):
                    continue
                if ins.opcode is AssemblyOpcode.TLOAD and ins.memory is not None and len(ins.registers) == 2:
                    mem = mem_by_idx.get(ins.memory)
                    if (
                        ins.registers[1] == reg
                        and mem is not None
                        and 0 <= const_val < mem.length
                    ):
                        continue
                    ok = False
                    break
                if ins.opcode is AssemblyOpcode.TSTORE and ins.memory is not None and len(ins.registers) == 2:
                    mem = mem_by_idx.get(ins.memory)
                    if (
                        ins.registers[0] == reg
                        and ins.registers[1] != reg
                        and mem is not None
                        and 0 <= const_val < mem.length
                        and (mem.mutable or id(ins) in self._entry_unique_immutable_stores)
                    ):
                        continue
                    ok = False
                    break
                if len(ins.registers) != 3:
                    ok = False
                    break
                dst, lhs, rhs = ins.registers
                if lhs == rhs:
                    ok = False
                    break
                if ins.opcode is AssemblyOpcode.TREL:
                    if (
                        not fits_imm32
                        or function.type_of(lhs) is not reg_type
                        or function.type_of(rhs) is not reg_type
                        or reg not in (lhs, rhs)
                    ):
                        ok = False
                        break
                    other = rhs if reg == lhs else lhs
                    if other in self._const_int_registers:
                        ok = False
                        break
                    continue
                if function.type_of(dst) is not reg_type:
                    ok = False
                    break
                if ins.opcode is AssemblyOpcode.TADD:
                    if not fits_imm32 or reg not in (lhs, rhs):
                        ok = False
                        break
                    other = rhs if reg == lhs else lhs
                    if other in self._const_int_registers:
                        ok = False
                        break
                elif reg_type is AssemblyType.I64 and (
                    ins.opcode is AssemblyOpcode.TMUL
                    or (
                        ins.opcode is AssemblyOpcode.TCALL
                        and ins.callee in {"i64_and", "i64_or", "i64_xor"}
                    )
                ):
                    if not fits_imm32 or reg not in (lhs, rhs):
                        ok = False
                        break
                    other = rhs if reg == lhs else lhs
                    if other in self._const_int_registers:
                        ok = False
                        break
                elif reg_type is AssemblyType.I64 and ins.opcode is AssemblyOpcode.TNDIFF:
                    if not fits_imm32 or reg != rhs:
                        ok = False
                        break
                elif reg_type is AssemblyType.I64 and ins.opcode is AssemblyOpcode.TDIV:
                    if const_val == 0 or reg != rhs:
                        ok = False
                        break
                elif (
                    reg_type is AssemblyType.I64
                    and ins.opcode is AssemblyOpcode.TCALL
                    and ins.callee in {"i64_shl", "i64_shr"}
                    and 0 <= const_val < 64
                ):
                    if reg != rhs:
                        ok = False
                        break
                else:
                    ok = False
                    break
            if ok:
                folded.add(reg)
        return frozenset(folded)

    def _proven_const_memory_index(
        self, index_register: int, memory: MemorySlot
    ) -> int | None:
        const_index = self._proven_const_int_register(index_register)
        if const_index is None or not (0 <= const_index < memory.length):
            return None
        return const_index

    def _emit_load(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
    ) -> list[str]:
        destination, index_register = instruction.registers
        assert instruction.memory is not None
        memory = layout.memory(instruction.memory)
        plan = self.current_plan if self._physical_residence_active else None
        phys_dst = plan.physical_register(destination) if plan else None
        if memory.element_type in {AssemblyType.F64X2, AssemblyType.F64X4}:
            is_x4 = memory.element_type is AssemblyType.F64X4
            mov_op = "vmovupd" if is_x4 else "movupd"
            ptr_kind = "ymmword ptr" if is_x4 else "xmmword ptr"
            if phys_dst is not None and phys_dst.startswith("xmm"):
                target_reg = self._ymm_reg(phys_dst) if is_x4 else phys_dst
                scratch_reg = None
            else:
                target_reg = "ymm0" if is_x4 else "xmm0"
                scratch_reg = target_reg

            def _finish_vec_load() -> list[str]:
                if scratch_reg is not None:
                    return (
                        self._write_f64x4_from_ymm(layout, destination, "ymm0")
                        if is_x4
                        else self._write_f64x2_from_xmm(layout, destination, "xmm0")
                    )
                if destination in self._initialization_tracking_registers:
                    return [f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1"]
                return []

            const_index = self._proven_const_memory_index(index_register, memory)
            if const_index is not None:
                uninitialized = self._instruction_failure(
                    "uninitialized memory",
                    detail=f"index {const_index} is uninitialized in m{memory.index}\n",
                )
                return [
                    f"    cmp byte ptr {_address(memory.initialized, disp_offset=const_index)}, 0",
                    f"    je {uninitialized}",
                    f"    {mov_op} {target_reg}, {ptr_kind} {_address(memory.data, disp_offset=const_index * memory.element_size)}",
                    *_finish_vec_load(),
                ]

            index_target = self._memory_index_target(index_register, "r10")
            uninitialized = self._instruction_failure(
                "uninitialized memory",
                detail_prefix="index ",
                detail_suffix=f" is uninitialized in m{memory.index}\n",
                value_register=index_target,
            )
            scale_lines = (
                [f"    mov r11, {index_target}", "    shl r11, 2"]
                if is_x4
                else [f"    lea r11, [{index_target} + {index_target}]"]
            )
            return [
                *self._read_register(layout, index_register, index_target),
                *self._memory_bounds(memory, index_target),
                f"    cmp byte ptr {_address(memory.initialized, index=index_target)}, 0",
                f"    je {uninitialized}",
                *scale_lines,
                f"    {mov_op} {target_reg}, {ptr_kind} {_address(memory.data, index='r11', scale=8)}",
                *_finish_vec_load(),
            ]

        direct_xmm = (
            phys_dst
            if (memory.element_type is AssemblyType.F64 and phys_dst is not None and phys_dst.startswith("xmm"))
            else None
        )
        direct_gpr = (
            phys_dst
            if (
                direct_xmm is None
                and self.register_allocation
                and not self._compact_ea_active
                and phys_dst is not None
                and not phys_dst.startswith("xmm")
                and phys_dst not in {"rax", "r10", "r11", "rsp", "rbp"}
            )
            else None
        )
        dst_reg = direct_gpr or "rax"
        if direct_xmm is not None:
            load = f"movsd {direct_xmm}, qword ptr"
        elif memory.element_size == 8:
            load = f"mov {dst_reg}, qword ptr"
        elif memory.element_size == 1:
            load = f"movsx {dst_reg}, byte ptr"
        else:
            load = f"movsx {dst_reg}, word ptr"

        def _finish_dst_write() -> list[str]:
            if direct_xmm is None and direct_gpr is None:
                return self._write_register(layout, destination, "rax")
            if destination in self._initialization_tracking_registers:
                return [f"    mov byte ptr {_address(layout.register(destination).initialized)}, 1"]
            return []

        site = self._current_instruction_sites.get(id(instruction))
        cur_block = site[0] if site is not None else None
        init_proven = (
            self.register_allocation
            and not self._compact_ea_active
            and memory.index in self._entry_fully_initialized_memories
            and (
                cur_block != self._entry_block_label
                or (
                    site is not None
                    and site[1] > self._entry_memory_last_store_idx[memory.index]
                )
            )
        )
        bounds_proven = (
            self.register_allocation
            and not self._compact_ea_active
            and (instruction.bounds_proven or id(instruction) in self._proven_fixed_array_bounds)
        )

        const_index = self._proven_const_memory_index(index_register, memory)
        if const_index is not None:
            init_lines: list[str] = []
            if not init_proven:
                uninitialized = self._instruction_failure(
                    "uninitialized memory",
                    detail=f"index {const_index} is uninitialized in m{memory.index}\n",
                )
                init_lines = [
                    (
                        f"    cmp byte ptr "
                        f"{_address(memory.initialized, disp_offset=const_index)}, 0"
                    ),
                    f"    je {uninitialized}",
                ]
            return [
                *init_lines,
                (
                    f"    {load} "
                    f"{_address(memory.data, disp_offset=const_index * memory.element_size)}"
                ),
                *_finish_dst_write(),
            ]

        index_target = self._memory_index_target(index_register, "r10")
        init_lines = []
        if not init_proven:
            uninitialized = self._instruction_failure(
                "uninitialized memory",
                detail_prefix="index ",
                detail_suffix=f" is uninitialized in m{memory.index}\n",
                value_register=index_target,
            )
            init_lines = [
                (
                    f"    cmp byte ptr "
                    f"{_address(memory.initialized, index=index_target)}, 0"
                ),
                f"    je {uninitialized}",
            ]
        bounds_lines = [] if bounds_proven else self._memory_bounds(memory, index_target)
        return [
            *self._read_register(layout, index_register, index_target),
            *bounds_lines,
            *init_lines,
            (
                f"    {load} "
                f"{_address(memory.data, index=index_target, scale=memory.element_size)}"
            ),
            *_finish_dst_write(),
        ]

    def _emit_store(
        self,
        layout: FrameLayout,
        instruction: AssemblyInstruction,
    ) -> list[str]:
        index_register, source_register = instruction.registers
        assert instruction.memory is not None
        memory = layout.memory(instruction.memory)
        plan = self.current_plan if self._physical_residence_active else None
        phys_src = plan.physical_register(source_register) if plan else None
        if memory.element_type in {AssemblyType.F64X2, AssemblyType.F64X4}:
            is_x4 = memory.element_type is AssemblyType.F64X4
            mov_op = "vmovupd" if is_x4 else "movupd"
            ptr_kind = "ymmword ptr" if is_x4 else "xmmword ptr"
            scratch_name = "ymm0" if is_x4 else "xmm0"
            if phys_src is not None and phys_src.startswith("xmm"):
                vec_src = self._ymm_reg(phys_src) if is_x4 else phys_src
            else:
                vec_src = scratch_name
            const_index = (
                self._proven_const_memory_index(index_register, memory)
                if memory.mutable
                else None
            )
            if const_index is not None:
                if vec_src != scratch_name:
                    lines = [*self._check_register_initialized(layout, source_register)]
                elif is_x4:
                    lines = self._load_f64x4_into_ymm(layout, source_register, "ymm0")
                else:
                    lines = self._load_f64x2_into_xmm(layout, source_register, "xmm0")
                init_address = _address(memory.initialized, disp_offset=const_index)
                data_address = _address(memory.data, disp_offset=const_index * memory.element_size)
                lines.extend((
                    f"    {mov_op} {ptr_kind} {data_address}, {vec_src}",
                    f"    mov byte ptr {init_address}, 1",
                ))
                return lines

            index_target = self._memory_index_target(index_register, "rax")
            lines = [
                *self._read_register(layout, index_register, index_target),
                *self._check_register_initialized(layout, source_register),
                *self._memory_bounds(memory, index_target),
            ]
            init_address = _address(memory.initialized, index=index_target)
            if not memory.mutable:
                immutable = self._instruction_failure(
                    "immutable memory",
                    detail_prefix="index ",
                    detail_suffix=f" already initialized in immutable m{memory.index}\n",
                    value_register="rax",
                )
                lines.extend((
                    f"    cmp byte ptr {init_address}, 0",
                    f"    jne {immutable}",
                ))
            if vec_src == scratch_name:
                lines.append(
                    f"    {mov_op} {scratch_name}, {ptr_kind} {_address(layout.register(source_register).value)}"
                )
            scale_lines = (
                [f"    mov r11, {index_target}", "    shl r11, 2"]
                if is_x4
                else [f"    lea r11, [{index_target} + {index_target}]"]
            )
            lines.extend((
                *scale_lines,
                f"    {mov_op} {ptr_kind} {_address(memory.data, index='r11', scale=8)}, {vec_src}",
                f"    mov byte ptr {init_address}, 1",
            ))
            return lines

        site = self._current_instruction_sites.get(id(instruction))
        cur_block = site[0] if site is not None else None
        unique_immutable = id(instruction) in self._entry_unique_immutable_stores
        skip_init_write = (
            self.register_allocation
            and not self._compact_ea_active
            and (
                (
                    cur_block != self._entry_block_label
                    and memory.mutable
                    and memory.index in self._entry_fully_initialized_memories
                )
                or memory.index in self._unobserved_init_memories
            )
        )
        bounds_proven = (
            self.register_allocation
            and not self._compact_ea_active
            and (instruction.bounds_proven or id(instruction) in self._proven_fixed_array_bounds)
        )
        skip_range_check = (
            self.register_allocation
            and not self._compact_ea_active
            and source_register in self._proven_in_range_registers
        )

        direct_xmm = (
            phys_src
            if (memory.element_type is AssemblyType.F64 and phys_src is not None and phys_src.startswith("xmm"))
            else None
        )
        direct_gpr_src = (
            phys_src
            if (
                direct_xmm is None
                and self.register_allocation
                and not self._compact_ea_active
                and phys_src is not None
                and phys_src in _GPR_SUBREG_8
                and phys_src not in {"rax", "r10", "r11", "rsp", "rbp"}
            )
            else None
        )
        src_val_reg = direct_gpr_src or "r10"
        const_index = (
            self._proven_const_memory_index(index_register, memory)
            if (memory.mutable or unique_immutable)
            else None
        )
        if const_index is not None:
            lines = (
                [*self._check_register_initialized(layout, source_register)]
                if (direct_xmm is not None or direct_gpr_src is not None)
                else [*self._read_register(layout, source_register, "r10")]
            )
            if memory.element_type in {AssemblyType.TRIT, AssemblyType.TRYTE} and not skip_range_check:
                overflow = self._overflow_failure(memory.element_type, src_val_reg)
                lines.extend(self._range_check(memory.element_type, src_val_reg, overflow))
            init_address = _address(memory.initialized, disp_offset=const_index)
            data_address = _address(
                memory.data, disp_offset=const_index * memory.element_size
            )
            if direct_xmm is not None:
                lines.append(f"    movsd qword ptr {data_address}, {direct_xmm}")
                if not skip_init_write:
                    lines.append(f"    mov byte ptr {init_address}, 1")
                return lines
            if memory.element_size == 8:
                source = src_val_reg
                size = "qword"
            elif memory.element_size == 1:
                source = _GPR_SUBREG_8[src_val_reg]
                size = "byte"
            else:
                source = _GPR_SUBREG_16[src_val_reg]
                size = "word"
            lines.append(f"    mov {size} ptr {data_address}, {source}")
            if not skip_init_write:
                lines.append(f"    mov byte ptr {init_address}, 1")
            return lines

        index_target = self._memory_index_target(index_register, "rax")
        lines = [
            *self._read_register(layout, index_register, index_target),
            *(
                self._check_register_initialized(layout, source_register)
                if (direct_xmm is not None or direct_gpr_src is not None)
                else self._read_register(layout, source_register, "r10")
            ),
            *([] if bounds_proven else self._memory_bounds(memory, index_target)),
        ]
        if memory.element_type in {AssemblyType.TRIT, AssemblyType.TRYTE} and not skip_range_check:
            overflow = self._overflow_failure(memory.element_type, src_val_reg)
            lines.extend(self._range_check(memory.element_type, src_val_reg, overflow))
        init_address = _address(memory.initialized, index=index_target)
        if not memory.mutable:
            immutable = self._instruction_failure(
                "immutable memory",
                detail_prefix="index ",
                detail_suffix=(
                    f" already initialized in immutable m{memory.index}\n"
                ),
                value_register=index_target,
            )
            lines.extend(
                (
                    f"    cmp byte ptr {init_address}, 0",
                    f"    jne {immutable}",
                )
            )
        data_address = _address(
            memory.data,
            index=index_target,
            scale=memory.element_size,
        )
        if direct_xmm is not None:
            lines.append(f"    movsd qword ptr {data_address}, {direct_xmm}")
            if not skip_init_write:
                lines.append(f"    mov byte ptr {init_address}, 1")
            return lines
        if memory.element_size == 8:
            source = src_val_reg
            size = "qword"
        elif memory.element_size == 1:
            source = _GPR_SUBREG_8[src_val_reg]
            size = "byte"
        else:
            source = _GPR_SUBREG_16[src_val_reg]
            size = "word"
        lines.append(f"    mov {size} ptr {data_address}, {source}")
        if not skip_init_write:
            lines.append(f"    mov byte ptr {init_address}, 1")
        return lines

    def _overflow_failure(
        self,
        type_name: AssemblyType,
        value_register: str,
    ) -> str:
        minimum, maximum = (
            (-1, 1)
            if type_name is AssemblyType.TRIT
            else (-364, 364)
        )
        return self._instruction_failure(
            "overflow",
            detail_prefix=f"{type_name.value} result ",
            detail_suffix=f" outside [{minimum}, {maximum}]\n",
            value_register=value_register,
        )

    def _instruction_failure(
        self,
        category: str,
        *,
        detail: str | None = None,
        detail_prefix: str | None = None,
        detail_suffix: str | None = None,
        value_register: str | None = None,
    ) -> str:
        assert self.current_function is not None
        assert self.current_block is not None
        assert self.current_instruction is not None
        return self._new_failure_site(
            category=category,
            function=self.current_function.name,
            block=self.current_block,
            opcode=self.current_instruction.opcode.value,
            instruction=self.current_instruction,
            detail=detail,
            detail_prefix=detail_prefix,
            detail_suffix=detail_suffix,
            value_register=value_register,
        )

    @staticmethod
    def _call_crosses_s3_budget_boundary(instruction: AssemblyInstruction) -> bool:
        assert instruction.callee is not None
        return (
            instruction.callee not in DYNAMIC_BUILTIN_SIGNATURES
            and instruction.callee not in BITWISE_INTRINSIC_SIGNATURES
            and composite_vector_runtime_signature(instruction.callee) is None
        )

    def _load_budget_remaining(self) -> list[str]:
        if not self._budget_register_enabled:
            return []
        return [
            "    mov r15, qword ptr [rip + __s3_instruction_remaining]"
        ]

    def _store_budget_remaining(self) -> list[str]:
        if not self._budget_register_enabled:
            return []
        return [
            "    mov qword ptr [rip + __s3_instruction_remaining], r15"
        ]

    def _restore_budget_register(self, layout: FrameLayout) -> list[str]:
        if not self._budget_register_enabled or self._leaf_no_frame:
            return []
        slot = layout.callee_saved_slot("r15")
        return [f"    mov r15, qword ptr {_address(slot.region)}"]

    def _render_budget_state(self) -> list[str]:
        return [
            ".section .data",
            ".align 8",
            ".local __s3_instruction_remaining",
            "__s3_instruction_remaining:",
            f"    .quad {self.max_instructions}",
            "",
        ]

    def _new_failure_site(
        self,
        *,
        category: str,
        function: str,
        block: str,
        opcode: str,
        instruction: AssemblyInstruction | None,
        detail: str | None = None,
        detail_prefix: str | None = None,
        detail_suffix: str | None = None,
        value_register: str | None = None,
    ) -> str:
        source_loc = (
            "unknown"
            if instruction is None or instruction.source is None
            else f"{instruction.source.line}:{instruction.source.column}"
        )
        source = f"source {source_loc}"
        assembly_line = (
            ""
            if instruction is None or instruction.line is None
            else f", assembly line {instruction.line}"
        )
        # Preserve original runtime diagnostics when the failing S3
        # instruction lives in a V18 cloned fast path. Do not trust
        # synthetic labels supplied directly by untrusted Assembly.
        if (
            self._trusted_auto_guard_blocks.get(function)
            and block.endswith("__v18_autoguard_fast")
        ):
            block=block[:-len("__v18_autoguard_fast")]
        header = f"runtime error [{category}] in function '{function}'\n"
        op_tag = f"{opcode}{assembly_line}"
        context = f"{header}at {source} (block {block}, {op_tag}): "
        if value_register is None:
            assert detail is not None
            prefix = context + detail
            suffix = None
        else:
            assert detail_prefix is not None
            assert detail_suffix is not None
            prefix = context + detail_prefix
            suffix = detail_suffix

        key = (prefix, suffix, value_register)
        can_reuse = (
            self.instruction_budget_mode is not InstructionBudgetMode.PER_INSTRUCTION
        )
        if can_reuse:
            existing_index = self._failure_site_indexes.get(key)
            if existing_index is not None:
                return self.failure_sites[existing_index].label

        site = FailureSite(
            len(self.failure_sites),
            prefix,
            suffix,
            value_register,
            category=category if value_register is None else None,
            function_name=function if value_register is None else None,
            header=header if value_register is None else None,
            source_loc=source_loc if value_register is None else None,
            block=block if value_register is None else None,
            op_tag=op_tag if value_register is None else None,
            detail=detail if value_register is None else None,
        )
        self.failure_sites.append(site)
        if can_reuse:
            self._failure_site_indexes[key] = site.index
        return site.label

    @staticmethod
    def _collect_referenced_failure_sites(lines: list[str]) -> frozenset[int]:
        found: set[int] = set()
        for line in lines:
            if ".L__s3_failure_site_" in line:
                for match in _FAILURE_SITE_REF_RE.findall(line):
                    found.add(int(match))
        return frozenset(found)

    def _render_failure_sections(
        self,
        referenced_indexes: frozenset[int],
    ) -> tuple[list[str], list[str]]:
        active_sites = [
            site for site in self.failure_sites if site.index in referenced_indexes
        ]
        if not active_sites:
            return [], []

        compact_candidates: list[FailureSite] = []
        direct_sites: list[FailureSite] = []
        for site in active_sites:
            if (
                self.recoverable_error_handler is None
                and site.value_register is None
                and site.category is not None
                and site.function_name is not None
                and site.source_loc is not None
                and site.block is not None
                and site.op_tag is not None
                and site.detail is not None
                and len(site.prefix.encode("ascii")) <= 512
                and all(
                    len(part.encode("ascii")) <= 255
                    for part in (
                        site.category,
                        site.function_name,
                        site.source_loc,
                        site.block,
                        site.op_tag,
                        site.detail,
                    )
                )
            ):
                compact_candidates.append(site)
            else:
                direct_sites.append(site)

        use_compact = self._compact_codegen and len(compact_candidates) >= 4
        use_u8_table = False
        string_pool: list[str] = []
        pool_offsets: dict[str, int] = {}
        pool_ids: dict[str, int] = {}
        pool_bytes = 0
        glue_strings = (
            "runtime error [",
            "] in function '",
            "'\nat source ",
            " (block ",
            ", ",
            "): ",
        )
        glue_offsets: list[int] = []
        table_entries_u8: list[tuple[int, int, int, int, int, int]] = []
        table_entries_u16: list[tuple[int, int, int, int, int, int]] = []
        if use_compact:
            for g in glue_strings:
                glue_offsets.append(pool_bytes)
                pool_offsets[g] = pool_bytes
                pool_ids[g] = len(string_pool)
                string_pool.append(g)
                pool_bytes += 1 + len(g.encode("ascii"))
            for site in compact_candidates:
                parts = (
                    site.category,
                    site.function_name,
                    site.source_loc,
                    site.block,
                    site.op_tag,
                    site.detail,
                )
                offs: list[int] = []
                ids: list[int] = []
                for p in parts:
                    assert p is not None
                    off = pool_offsets.get(p)
                    if off is None:
                        off = pool_bytes
                        pool_offsets[p] = off
                        pool_ids[p] = len(string_pool)
                        string_pool.append(p)
                        pool_bytes += 1 + len(p.encode("ascii"))
                    offs.append(off)
                    ids.append(pool_ids[p])
                table_entries_u8.append((ids[0], ids[1], ids[2], ids[3], ids[4], ids[5]))
                table_entries_u16.append((offs[0], offs[1], offs[2], offs[3], offs[4], offs[5]))
            if len(string_pool) <= 256 and len(compact_candidates) <= 10000:
                use_u8_table = True
            elif pool_bytes > 0xFFFF or len(compact_candidates) > 5400:
                use_compact = False

        if not use_compact:
            direct_sites = active_sites
            compact_candidates = []

        handler_lines = [".section .text"]
        if compact_candidates:
            mid = len(compact_candidates) // 2
            for pos, site in enumerate(compact_candidates[:mid]):
                handler_lines.extend(
                    (
                        f"{site.label}:",
                        f"    push {pos}",
                        "    jmp __s3_fail_indexed",
                    )
                )
            if use_u8_table:
                handler_lines.extend(
                    (
                        "__s3_fail_indexed:",
                        "    pop rax",
                        "    imul eax, eax, 6",
                        "    lea rbp, [rip + .L__s3_ftab]",
                        "    add rbp, rax",
                        "    lea r8, [rip + .L__s3_fstr]",
                        "    sub rsp, 512",
                        "    mov rdi, rsp",
                        "    xor ebx, ebx",
                        ".L__s3_floop:",
                        "    mov eax, ebx",
                        "    call .L__s3_fcopy",
                        "    movzx eax, byte ptr [rbp + rbx]",
                        "    call .L__s3_fcopy",
                        "    inc ebx",
                        "    cmp ebx, 6",
                        "    jne .L__s3_floop",
                        "    mov rsi, rsp",
                        "    mov rdx, rdi",
                        "    sub rdx, rsp",
                        "    jmp __s3_fail_message",
                        ".L__s3_fcopy:",
                        "    mov rsi, r8",
                        "    test eax, eax",
                        "    jz .L__s3_fcopy_found",
                        ".L__s3_fcopy_skip:",
                        "    movzx ecx, byte ptr [rsi]",
                        "    lea rsi, [rsi + rcx + 1]",
                        "    dec eax",
                        "    jnz .L__s3_fcopy_skip",
                        ".L__s3_fcopy_found:",
                        "    movzx ecx, byte ptr [rsi]",
                        "    inc rsi",
                        "    test ecx, ecx",
                        "    jz .L__s3_fcopy_done",
                        ".L__s3_fcopy_loop:",
                        "    mov dl, byte ptr [rsi]",
                        "    mov byte ptr [rdi], dl",
                        "    inc rsi",
                        "    inc rdi",
                        "    dec ecx",
                        "    jnz .L__s3_fcopy_loop",
                        ".L__s3_fcopy_done:",
                        "    ret",
                    )
                )
            else:
                handler_lines.extend(
                    (
                        "__s3_fail_indexed:",
                        "    pop rax",
                        "    imul eax, eax, 12",
                        "    lea r8, [rip + .L__s3_ftab]",
                        "    add r8, rax",
                        "    lea r9, [rip + .L__s3_fstr]",
                        "    lea r11, [rip + .L__s3_fglue]",
                        "    sub rsp, 512",
                        "    mov rdi, rsp",
                        "    xor r10d, r10d",
                        ".L__s3_floop:",
                        "    movzx eax, byte ptr [r11 + r10]",
                        "    call .L__s3_fcopy",
                        "    movzx eax, word ptr [r8 + r10*2]",
                        "    call .L__s3_fcopy",
                        "    inc r10d",
                        "    cmp r10d, 6",
                        "    jne .L__s3_floop",
                        "    mov rsi, rsp",
                        "    mov rdx, rdi",
                        "    sub rdx, rsp",
                        "    jmp __s3_fail_message",
                        ".L__s3_fcopy:",
                        "    movzx ecx, byte ptr [r9 + rax]",
                        "    test ecx, ecx",
                        "    jz .L__s3_fcopy_done",
                        "    lea rsi, [r9 + rax + 1]",
                        ".L__s3_fcopy_loop:",
                        "    mov dl, byte ptr [rsi]",
                        "    mov byte ptr [rdi], dl",
                        "    inc rsi",
                        "    inc rdi",
                        "    dec ecx",
                        "    jnz .L__s3_fcopy_loop",
                        ".L__s3_fcopy_done:",
                        "    ret",
                    )
                )
            for pos, site in enumerate(compact_candidates[mid:], start=mid):
                handler_lines.extend(
                    (
                        f"{site.label}:",
                        f"    push {pos}",
                        "    jmp __s3_fail_indexed",
                    )
                )

        for site in direct_sites:
            handler_lines.append(f"{site.label}:")
            if site.value_register is None:
                handler_lines.extend(
                    (
                        f"    lea rsi, [rip + {site.prefix_label}]",
                        f"    mov edx, {len(site.prefix.encode('ascii'))}",
                        "    jmp __s3_fail_message",
                    )
                )
            else:
                assert site.suffix is not None
                handler_lines.extend(
                    (
                        f"    mov rdi, {site.value_register}",
                        f"    lea rsi, [rip + {site.prefix_label}]",
                        f"    mov edx, {len(site.prefix.encode('ascii'))}",
                        f"    lea rcx, [rip + {site.suffix_label}]",
                        f"    mov r8d, {len(site.suffix.encode('ascii'))}",
                        "    jmp __s3_fail_value",
                    )
                )
        handler_lines.append("")

        data_lines = [".section .rodata"]
        if compact_candidates:
            if not use_u8_table:
                data_lines.append(".L__s3_fglue:")
                data_lines.append(f"    .byte {', '.join(str(v) for v in glue_offsets)}")
            data_lines.append(".L__s3_fstr:")
            for s in string_pool:
                raw_len = len(s.encode("ascii"))
                data_lines.append(f"    .byte {raw_len}")
                data_lines.append(f'    .ascii "{self._escape_ascii(s)}"')
            if use_u8_table:
                data_lines.append(".L__s3_ftab:")
                for entry in table_entries_u8:
                    data_lines.append(f"    .byte {', '.join(str(v) for v in entry)}")
            else:
                data_lines.append(".align 2")
                data_lines.append(".L__s3_ftab:")
                for entry in table_entries_u16:
                    data_lines.append(f"    .word {', '.join(str(v) for v in entry)}")
        for site in direct_sites:
            data_lines.extend(
                (
                    f"{site.prefix_label}:",
                    f'    .ascii "{self._escape_ascii(site.prefix)}"',
                )
            )
            if site.suffix is not None:
                data_lines.extend(
                    (
                        f"{site.suffix_label}:",
                        f'    .ascii "{self._escape_ascii(site.suffix)}"',
                    )
                )
        data_lines.append("")
        return handler_lines, data_lines

    def _render_static_string_data(self) -> list[str]:
        if not self.program.static_strings:
            return []
        lines = [".section .rodata"]
        for entry in self.program.static_strings:
            lines.extend(
                (
                    f"{mangle_static_string(entry.id)}:",
                    f'    .asciz "{self._escape_ascii(entry.value)}"',
                )
            )
        lines.append("")
        return lines

    @staticmethod
    def _escape_ascii(value: str) -> str:
        return (
            value.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
        )
