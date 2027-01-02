"""Verified conservative O0/O1 optimization pipeline for S3 IR."""

from __future__ import annotations

import math
import struct
from dataclasses import replace
from enum import Enum

from .cfg import ControlFlowGraph, remove_unreachable_blocks_cfg
from .initialization import analyze_initialization
from .ir import (
    IRBasicBlock,
    IRFunction,
    IRInstruction,
    IRMemoryObject,
    IRModule,
    IROpcode,
    IRRegister,
    IRType,
)
from .memory_effects import (
    function_has_alias_observable_memory,
    function_has_memory_effects,
)
from .passes import _FunctionPass, _PassManager
from .ternary import (
    TernaryRangeError,
    TernaryWidth,
    add,
    compare,
    invert,
    tritwise_max,
    tritwise_min,
)
from .verifier import verify_ir
from .numeric import (
    NumericError,
    checked_i64_add,
    checked_i64_div,
    checked_i64_mul,
    checked_i64_neg,
    checked_i64_sub,
    checked_i64_to_tryte,
    validate_f64,
)
from .scalar_promotion import promote_scalar_memory_ir
from .ir_loop_opt import (
    merge_linear_blocks,
    scalar_replace_fixed_arrays,
    unroll_small_constant_loops,
)


class OptimizationLevel(Enum):
    O0 = "O0"
    O1 = "O1"

    @classmethod
    def parse(cls, value: str | OptimizationLevel) -> OptimizationLevel:
        if isinstance(value, cls):
            return value
        normalized = value.upper()
        if not normalized.startswith("O"):
            normalized = f"O{normalized}"
        try:
            return cls(normalized)
        except ValueError as error:
            raise ValueError(f"unsupported optimization level {value!r}") from error


_FOLDABLE = {
    IROpcode.MOVE,
    IROpcode.INVERT,
    IROpcode.ADD,
    IROpcode.NUMERIC_DIFFERENCE,
    IROpcode.MULTIPLY,
    IROpcode.DIVIDE,
    IROpcode.CONVERT,
    IROpcode.MINIMUM,
    IROpcode.MAXIMUM,
    IROpcode.COMPARE,
    IROpcode.RELATE,
}

_REMOVABLE_WHEN_DEAD = {
    IROpcode.CONST,
    IROpcode.CONST_STR,
    IROpcode.MOVE,
    IROpcode.INVERT,
    IROpcode.MINIMUM,
    IROpcode.MAXIMUM,
    IROpcode.COMPARE,
    IROpcode.RELATE,
}

_RELATIONAL_PATTERN_TO_CODE: dict[tuple[int, int, int], int] = {
    (0, -1, 0): 0,
    (-1, 0, -1): 1,
    (-1, 0, 0): 2,
    (-1, -1, 0): 3,
    (0, 0, -1): 4,
    (0, -1, -1): 5,
}


def _extract_relational_arm(
    block: IRBasicBlock | None,
) -> tuple[int, int, str] | None:
    if block is None or len(block.instructions) != 4:
        return None
    i0, i1, i2, i3 = block.instructions
    if (
        i0.opcode is not IROpcode.CONST
        or i0.immediate != 0
        or i0.result is None
    ):
        return None
    if (
        i1.opcode is not IROpcode.CONST
        or i1.immediate not in (-1, 0)
        or i1.result is None
    ):
        return None
    if (
        i2.opcode is not IROpcode.STORE
        or i2.operands != (i0.result, i1.result)
        or i2.memory is None
        or not i2.initialization
    ):
        return None
    if i3.opcode is not IROpcode.JUMP or len(i3.targets) != 1:
        return None
    return int(i1.immediate), i2.memory, i3.targets[0]


def _fold_relational_memory_diamonds(function: IRFunction) -> IRFunction:
    """Fold compiler-synthesized 4-block relational memory diamonds in O1."""
    blocks = list(function.blocks)
    changed = True
    while changed:
        changed = False
        block_map = {b.name: b for b in blocks}
        reg_uses: dict[int, int] = {}
        mem_uses: dict[int, int] = {}
        pred_counts: dict[str, int] = {}
        for blk in blocks:
            for inst in blk.instructions:
                for op in inst.operands:
                    reg_uses[op] = reg_uses.get(op, 0) + 1
                if inst.memory is not None:
                    mem_uses[inst.memory] = mem_uses.get(inst.memory, 0) + 1
                for tgt in inst.targets:
                    pred_counts[tgt] = pred_counts.get(tgt, 0) + 1

        for idx, blk in enumerate(blocks):
            if len(blk.instructions) < 2:
                continue
            cmp_inst = blk.instructions[-2]
            br_inst = blk.instructions[-1]
            if (
                cmp_inst.opcode is not IROpcode.COMPARE
                or cmp_inst.result is None
                or br_inst.opcode is not IROpcode.BRANCH3
                or br_inst.operands != (cmp_inst.result,)
                or reg_uses.get(cmp_inst.result, 0) != 1
                or len(br_inst.targets) != 3
            ):
                continue
            neg_name, zero_name, pos_name = br_inst.targets
            if not (
                neg_name.startswith("rel_neg_")
                and zero_name.startswith("rel_zero_")
                and pos_name.startswith("rel_pos_")
            ):
                continue
            if (
                pred_counts.get(neg_name, 0) != 1
                or pred_counts.get(zero_name, 0) != 1
                or pred_counts.get(pos_name, 0) != 1
            ):
                continue
            arm_neg = _extract_relational_arm(block_map.get(neg_name))
            arm_zero = _extract_relational_arm(block_map.get(zero_name))
            arm_pos = _extract_relational_arm(block_map.get(pos_name))
            if arm_neg is None or arm_zero is None or arm_pos is None:
                continue
            neg_val, mem_id, cont_name = arm_neg
            zero_val, mem_z, cont_z = arm_zero
            pos_val, mem_p, cont_p = arm_pos
            if (
                mem_id != mem_z
                or mem_id != mem_p
                or cont_name != cont_z
                or cont_name != cont_p
                or not cont_name.startswith("rel_cont_")
                or mem_uses.get(mem_id, 0) != 4
                or pred_counts.get(cont_name, 0) != 3
            ):
                continue
            cont_blk = block_map.get(cont_name)
            if cont_blk is None or len(cont_blk.instructions) < 3:
                continue
            c0, c1 = cont_blk.instructions[0], cont_blk.instructions[1]
            if (
                c0.opcode is not IROpcode.CONST
                or c0.immediate != 0
                or c0.result is None
                or c1.opcode is not IROpcode.LOAD
                or c1.operands != (c0.result,)
                or c1.memory != mem_id
                or c1.result is None
            ):
                continue

            arm_vals = (neg_val, zero_val, pos_val)
            rest = cont_blk.instructions[2:]
            removed_names = {neg_name, zero_name, pos_name, cont_name}
            rel_code = _RELATIONAL_PATTERN_TO_CODE.get(arm_vals)

            if (
                rel_code is not None
                and len(rest) == 1
                and rest[0].opcode is IROpcode.BRANCH3
                and rest[0].operands == (c1.result,)
                and reg_uses.get(c1.result, 0) == 1
                and len(rest[0].targets) == 3
            ):
                rel_inst = IRInstruction(
                    IROpcode.RELATE,
                    result=c1.result,
                    operands=cmp_inst.operands,
                    immediate=rel_code,
                    location=cmp_inst.location,
                )
                new_insts = (*blk.instructions[:-2], rel_inst, rest[0])
                blocks[idx] = replace(blk, instructions=new_insts)
                blocks = [b for b in blocks if b.name not in removed_names]
                changed = True
                break

    used_memories = {
        inst.memory
        for blk in blocks
        for inst in blk.instructions
        if inst.memory is not None
    }
    defined_regs = {
        param.register for param in function.parameters
    } | {
        res
        for blk in blocks
        for inst in blk.instructions
        for res in inst.results
    }
    return replace(
        function,
        registers=tuple(
            r for r in function.registers if r.index in defined_regs
        ),
        memory_objects=tuple(
            m for m in function.memory_objects if m.index in used_memories
        ),
        blocks=tuple(blocks),
    )


def instruction_count(module: IRModule) -> int:
    return sum(
        len(block.instructions)
        for function in module.functions
        for block in function.blocks
    )





def _remove_unreachable(function: IRFunction) -> IRFunction:
    return remove_unreachable_blocks_cfg(function)


def _jump_redirects(function: IRFunction) -> dict[str, str]:
    return {
        block.name: block.instructions[0].targets[0]
        for block in function.blocks
        if block.name != "entry"
        and len(block.instructions) == 1
        and block.instructions[0].opcode is IROpcode.JUMP
    }


def _resolve_redirect(
    target: str,
    redirects: dict[str, str],
) -> str:
    current = target
    seen: set[str] = set()
    while current in redirects and current not in seen:
        seen.add(current)
        current = redirects[current]
    return target if current in seen else current


def _thread_jumps(function: IRFunction) -> IRFunction:
    redirects = _jump_redirects(function)
    if not redirects:
        return function
    blocks: list[IRBasicBlock] = []
    for block in function.blocks:
        instructions = list(block.instructions)
        terminator = instructions[-1]
        if terminator.opcode in {IROpcode.JUMP, IROpcode.BRANCH3}:
            targets = tuple(
                _resolve_redirect(target, redirects)
                for target in terminator.targets
            )
            if (
                terminator.opcode is IROpcode.BRANCH3
                and len(set(targets)) == 1
            ):
                instructions[-1] = replace(
                    terminator,
                    opcode=IROpcode.JUMP,
                    operands=(),
                    targets=(targets[0],),
                )
            elif (
                terminator.opcode is not IROpcode.BRANCH3
                or len(set(targets)) == len(targets)
            ):
                instructions[-1] = replace(terminator, targets=targets)
        blocks.append(replace(block, instructions=tuple(instructions)))
    return _remove_unreachable(replace(function, blocks=tuple(blocks)))


def _width(type_name: IRType) -> TernaryWidth:
    return (
        TernaryWidth.TRIT
        if type_name is IRType.TRIT
        else TernaryWidth.TRYTE
    )


def _fold_instruction(
    instruction: IRInstruction,
    constants: dict[int, int],
    register_types: dict[int, IRType],
) -> IRInstruction:
    if instruction.result is None or instruction.opcode not in _FOLDABLE:
        return instruction
    if not all(operand in constants for operand in instruction.operands):
        return instruction
    operands = tuple(constants[operand] for operand in instruction.operands)
    result_type = register_types[instruction.result]
    try:
        if instruction.opcode is IROpcode.MOVE:
            value = operands[0]
        elif instruction.opcode is IROpcode.INVERT:
            if result_type is IRType.I64:
                value = checked_i64_neg(operands[0])
            elif result_type is IRType.F64:
                value = validate_f64(-float(operands[0]))
            else:
                value = invert(operands[0], _width(result_type))
        elif instruction.opcode is IROpcode.ADD:
            if result_type is IRType.I64:
                value = checked_i64_add(operands[0], operands[1])
            elif result_type is IRType.F64:
                value = validate_f64(float(operands[0]) + float(operands[1]))
                if not math.isfinite(value):
                    return instruction
            else:
                value = add(operands[0], operands[1], _width(result_type))
        elif instruction.opcode is IROpcode.NUMERIC_DIFFERENCE:
            if result_type is IRType.I64:
                value = checked_i64_sub(operands[0], operands[1])
            elif result_type is IRType.F64:
                value = validate_f64(float(operands[0]) - float(operands[1]))
                if not math.isfinite(value):
                    return instruction
            else:
                return instruction
        elif instruction.opcode is IROpcode.MULTIPLY:
            if result_type is IRType.I64:
                value = checked_i64_mul(operands[0], operands[1])
            elif result_type is IRType.F64:
                value = validate_f64(float(operands[0]) * float(operands[1]))
                if not math.isfinite(value):
                    return instruction
            else:
                return instruction
        elif instruction.opcode is IROpcode.DIVIDE:
            if result_type is IRType.I64:
                value = checked_i64_div(operands[0], operands[1])
            elif result_type is IRType.F64:
                if float(operands[1]) == 0.0:
                    return instruction
                value = validate_f64(float(operands[0]) / float(operands[1]))
                if not math.isfinite(value):
                    return instruction
            else:
                return instruction
        elif instruction.opcode is IROpcode.CONVERT:
            src_type = register_types[instruction.operands[0]]
            if result_type is IRType.I64 and src_type in {IRType.TRIT, IRType.TRYTE, IRType.I64}:
                value = int(operands[0])
            elif result_type is IRType.F64 and src_type in {IRType.TRIT, IRType.TRYTE, IRType.I64, IRType.F64}:
                value = validate_f64(float(operands[0]))
                if not math.isfinite(value):
                    return instruction
            elif result_type is IRType.TRYTE and src_type is IRType.I64:
                value = checked_i64_to_tryte(int(operands[0]))
            else:
                return instruction
        elif instruction.opcode is IROpcode.MINIMUM:
            value = tritwise_min(
                operands[0],
                operands[1],
                _width(result_type),
            )
        elif instruction.opcode is IROpcode.MAXIMUM:
            value = tritwise_max(
                operands[0],
                operands[1],
                _width(result_type),
            )
        elif instruction.opcode is IROpcode.RELATE:
            left_v, right_v = operands[0], operands[1]
            rel = instruction.immediate
            if rel == 0:
                cond = left_v == right_v
            elif rel == 1:
                cond = left_v != right_v
            elif rel == 2:
                cond = left_v < right_v
            elif rel == 3:
                cond = left_v <= right_v
            elif rel == 4:
                cond = left_v > right_v
            elif rel == 5:
                cond = left_v >= right_v
            else:
                return instruction
            value = -1 if cond else 0
        else:
            source_type = register_types[instruction.operands[0]]
            if source_type is IRType.I64:
                value = -1 if operands[0] < operands[1] else (1 if operands[0] > operands[1] else 0)
            elif source_type is IRType.F64:
                l_f, r_f = float(operands[0]), float(operands[1])
                if math.isnan(l_f) or math.isnan(r_f):
                    return instruction
                value = -1 if l_f < r_f else (1 if l_f > r_f else 0)
            else:
                value = compare(
                    operands[0],
                    operands[1],
                    _width(source_type),
                )
    except (TernaryRangeError, NumericError, ZeroDivisionError, OverflowError, ValueError):
        return instruction
    return IRInstruction(
        IROpcode.CONST,
        result=instruction.result,
        immediate=value,
        location=instruction.location,
    )


def _fold_constants(function: IRFunction) -> IRFunction:
    register_types = {
        register.index: register.type for register in function.registers
    }
    def_counts: dict[int, int] = {}
    for block in function.blocks:
        for instruction in block.instructions:
            for reg in instruction.results:
                def_counts[reg] = def_counts.get(reg, 0) + 1
    entry_constants: dict[int, int | float] = {}
    if function.blocks:
        for instruction in function.blocks[0].instructions:
            folded = _fold_instruction(instruction, entry_constants, register_types)
            reg = folded.result
            if reg is None or def_counts.get(reg, 0) != 1:
                continue
            if folded.opcode is IROpcode.CONST and folded.immediate is not None:
                entry_constants[reg] = folded.immediate

    blocks: list[IRBasicBlock] = []
    folded_branch = False
    for block in function.blocks:
        constants: dict[int, int | float] = dict(entry_constants)
        instructions: list[IRInstruction] = []
        for instruction in block.instructions:
            folded = _fold_instruction(
                instruction,
                constants,
                register_types,
            )
            if (
                folded.opcode is IROpcode.BRANCH3
                and len(folded.operands) == 1
                and folded.operands[0] in constants
                and constants[folded.operands[0]] in (-1, 0, 1)
                and len(folded.targets) == 3
            ):
                tval = constants[folded.operands[0]]
                taken = folded.targets[0 if tval == -1 else (1 if tval == 0 else 2)]
                folded = IRInstruction(
                    IROpcode.JUMP,
                    targets=(taken,),
                    location=folded.location,
                )
                folded_branch = True
            instructions.append(folded)
            if folded.result is not None:
                if (
                    folded.opcode is IROpcode.CONST
                    and folded.immediate is not None
                ):
                    constants[folded.result] = folded.immediate
                else:
                    constants.pop(folded.result, None)
        blocks.append(replace(block, instructions=tuple(instructions)))
    result = replace(function, blocks=tuple(blocks))
    if folded_branch:
        result = merge_linear_blocks(_thread_jumps(_remove_unreachable(result)))
    return result


def _eliminate_dead_pure_instructions(function: IRFunction) -> IRFunction:
    register_types = {r.index: r.type for r in function.registers}
    blocks = list(function.blocks)
    changed = True
    while changed:
        used = {
            operand
            for block in blocks
            for instruction in block.instructions
            for operand in instruction.operands
        }
        changed = False
        updated: list[IRBasicBlock] = []
        for block in blocks:
            def _is_dead_pure(ins: IRInstruction) -> bool:
                if ins.result is None or ins.result in used:
                    return False
                if ins.opcode in _REMOVABLE_WHEN_DEAD:
                    return True
                res_type = register_types.get(ins.result)
                if res_type is IRType.F64 and ins.opcode in {
                    IROpcode.ADD,
                    IROpcode.NUMERIC_DIFFERENCE,
                    IROpcode.MULTIPLY,
                    IROpcode.DIVIDE,
                }:
                    return True
                if ins.opcode is IROpcode.CONVERT and ins.operands:
                    src_type = register_types.get(ins.operands[0])
                    if (
                        res_type in {IRType.I64, IRType.F64}
                        and src_type in {IRType.TRIT, IRType.TRYTE, IRType.I64}
                    ):
                        return True
                return False

            instructions = tuple(
                instruction
                for instruction in block.instructions
                if not _is_dead_pure(instruction)
            )
            if len(instructions) != len(block.instructions):
                changed = True
            updated.append(replace(block, instructions=instructions))
        blocks = updated

    defined = {
        parameter.register for parameter in function.parameters
    } | {
        result
        for block in blocks
        for instruction in block.instructions
        for result in instruction.results
    }
    used_memories = {
        instruction.memory
        for block in blocks
        for instruction in block.instructions
        if instruction.memory is not None
    }
    remaining_memories = [
        memory
        for memory in function.memory_objects
        if memory.index in used_memories
    ]
    if len(remaining_memories) != len(function.memory_objects):
        mem_remap = {m.index: new_i for new_i, m in enumerate(remaining_memories)}
        new_memories = tuple(replace(m, index=mem_remap[m.index]) for m in remaining_memories)
        remapped_blocks: list[IRBasicBlock] = []
        for blk in blocks:
            new_insns = tuple(
                replace(ins, memory=mem_remap[ins.memory])
                if (ins.memory is not None and ins.memory in mem_remap and mem_remap[ins.memory] != ins.memory)
                else ins
                for ins in blk.instructions
            )
            remapped_blocks.append(replace(blk, instructions=new_insns))
        blocks = remapped_blocks
    else:
        new_memories = function.memory_objects
    return replace(
        function,
        registers=tuple(
            register
            for register in function.registers
            if register.index in defined
        ),
        memory_objects=new_memories,
        blocks=tuple(blocks),
    )


_INLINE_SCALAR_TYPES = frozenset({
    IRType.TRIT,
    IRType.TRYTE,
    IRType.I64,
    IRType.F64,
})

_INLINE_ALLOWED_OPCODES = frozenset({
    IROpcode.CONST,
    IROpcode.MOVE,
    IROpcode.INVERT,
    IROpcode.ADD,
    IROpcode.NUMERIC_DIFFERENCE,
    IROpcode.MULTIPLY,
    IROpcode.DIVIDE,
    IROpcode.CONVERT,
    IROpcode.MINIMUM,
    IROpcode.MAXIMUM,
    IROpcode.COMPARE,
    IROpcode.RELATE,
    IROpcode.JUMP,
    IROpcode.BRANCH3,
    IROpcode.RETURN,
})


def _deduplicate_entry_constants(function: IRFunction) -> IRFunction:
    """Deduplicate identical single-definition scalar CONSTs in the entry block."""
    if function.external or not function.blocks:
        return function
    if function_has_alias_observable_memory(function):
        return function
    has_slice_ops = any(
        ins.opcode in {IROpcode.SLICE_LOAD, IROpcode.SLICE_STORE}
        for blk in function.blocks
        for ins in blk.instructions
    )
    if has_slice_ops:
        return function
    reg_types = {r.index: r.type for r in function.registers}
    param_regs = {p.register for p in function.parameters}
    def_counts: dict[int, int] = {}
    use_counts: dict[int, int] = {}
    store_val_uses: dict[int, int] = {}
    for blk in function.blocks:
        for ins in blk.instructions:
            for r in ins.results:
                def_counts[r] = def_counts.get(r, 0) + 1
            for op in ins.operands:
                use_counts[op] = use_counts.get(op, 0) + 1
            if (
                ins.opcode is IROpcode.STORE
                and ins.initialization
                and len(ins.operands) == 2
            ):
                val_reg = ins.operands[1]
                store_val_uses[val_reg] = store_val_uses.get(val_reg, 0) + 1

    entry = function.blocks[0]
    seen: dict[tuple[IRType, object], int] = {}
    remap: dict[int, int] = {}
    new_entry_insns: list[IRInstruction] = []
    for ins in entry.instructions:
        if (
            ins.opcode is IROpcode.CONST
            and ins.result is not None
            and ins.immediate is not None
            and ins.result not in param_regs
            and def_counts.get(ins.result, 0) == 1
            and not (
                use_counts.get(ins.result, 0) == 1
                and store_val_uses.get(ins.result, 0) == 1
            )
        ):
            rtype = reg_types.get(ins.result)
            if rtype in _INLINE_SCALAR_TYPES:
                if rtype is IRType.F64:
                    val_key: object = struct.pack("<d", float(ins.immediate))
                else:
                    val_key = int(ins.immediate)
                key = (rtype, val_key)
                canon = seen.get(key)
                if canon is not None:
                    remap[ins.result] = canon
                    continue
                seen[key] = ins.result
        new_entry_insns.append(ins)

    if not remap:
        return function

    new_blocks: list[IRBasicBlock] = []
    for b_idx, blk in enumerate(function.blocks):
        src_insns = new_entry_insns if b_idx == 0 else blk.instructions
        rewritten: list[IRInstruction] = []
        for ins in src_insns:
            if ins.operands and any(op in remap for op in ins.operands):
                rewritten.append(
                    replace(
                        ins,
                        operands=tuple(remap.get(op, op) for op in ins.operands),
                    )
                )
            else:
                rewritten.append(ins)
        new_blocks.append(replace(blk, instructions=tuple(rewritten)))

    return replace(
        function,
        registers=tuple(r for r in function.registers if r.index not in remap),
        blocks=tuple(new_blocks),
    )


def _is_acyclic_cfg(function: IRFunction) -> bool:
    block_map = {b.name: b for b in function.blocks}
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def _dfs(name: str) -> bool:
        st = state.get(name, 0)
        if st == 1:
            return False
        if st == 2:
            return True
        state[name] = 1
        blk = block_map.get(name)
        if blk is not None and blk.instructions:
            for tgt in blk.instructions[-1].targets:
                if not _dfs(tgt):
                    return False
        state[name] = 2
        return True

    return bool(function.blocks) and _dfs(function.blocks[0].name)


def _is_inlinable_leaf(function: IRFunction) -> bool:
    if (
        function.external
        or function.exported
        or function.name == "main"
        or len(function.result_types) != 1
        or function.return_type not in _INLINE_SCALAR_TYPES
        or function.memory_objects
        or not (1 <= len(function.blocks) <= 16)
    ):
        return False
    if any(p.type not in _INLINE_SCALAR_TYPES for p in function.parameters):
        return False
    if any(r.type not in _INLINE_SCALAR_TYPES for r in function.registers):
        return False
    total_insns = 0
    for blk in function.blocks:
        total_insns += len(blk.instructions)
        if total_insns > 32:
            return False
        for ins in blk.instructions:
            if ins.opcode not in _INLINE_ALLOWED_OPCODES:
                return False
    return _is_acyclic_cfg(function)


def _inline_leaf_calls_in_function(
    caller: IRFunction,
    inlinable: dict[str, IRFunction],
) -> tuple[IRFunction, bool]:
    if (
        caller.external
        or len(caller.result_types) != 1
        or not caller.blocks
    ):
        return caller, False
    for blk in caller.blocks:
        for ins in blk.instructions:
            if ins.opcode in {
                IROpcode.SLICE_LOAD,
                IROpcode.SLICE_STORE,
                IROpcode.AGGREGATE_FIELD_LOAD,
                IROpcode.AGGREGATE_FIELD_ADDRESS,
                IROpcode.AGGREGATE_ADDRESS_OF,
            }:
                return caller, False

    total_insns = sum(len(b.instructions) for b in caller.blocks)
    if total_insns > 512:
        return caller, False

    next_reg = max((r.index for r in caller.registers), default=-1) + 1
    next_mem = max((m.index for m in caller.memory_objects), default=-1) + 1
    existing_blocks = {b.name for b in caller.blocks}
    new_registers = list(caller.registers)
    new_memories = list(caller.memory_objects)
    blocks = list(caller.blocks)
    seq = 0
    inlined_count = 0

    changed = True
    while changed and inlined_count < 16 and total_insns <= 512:
        changed = False
        for b_idx, blk in enumerate(blocks):
            call_pos: int | None = None
            callee: IRFunction | None = None
            for i_idx, ins in enumerate(blk.instructions):
                if (
                    ins.opcode is IROpcode.CALL
                    and ins.callee is not None
                    and ins.callee != caller.name
                    and ins.result is not None
                    and len(ins.results) == 1
                    and ins.callee in inlinable
                ):
                    cand = inlinable[ins.callee]
                    if len(ins.operands) == len(cand.parameters):
                        call_pos = i_idx
                        callee = cand
                        break
            if call_pos is None or callee is None:
                continue

            call_ins = blk.instructions[call_pos]
            assert call_ins.result is not None
            callee_insns = sum(len(cb.instructions) for cb in callee.blocks)
            if total_insns + callee_insns + len(callee.parameters) > 512:
                continue

            while True:
                prefix = f"_inl_{seq}_"
                cont_name = f"_inl_cont_{seq}"
                seq += 1
                cloned_names = {
                    cb.name: f"{prefix}{cb.name}" for cb in callee.blocks
                }
                if cont_name not in existing_blocks and not (
                    set(cloned_names.values()) & existing_blocks
                ):
                    break
            existing_blocks.add(cont_name)
            existing_blocks.update(cloned_names.values())

            reg_map: dict[int, int] = {}
            for creg in callee.registers:
                fresh = next_reg
                next_reg += 1
                reg_map[creg.index] = fresh
                new_registers.append(IRRegister(fresh, creg.type))

            return_count = sum(
                1
                for cb in callee.blocks
                for cins in cb.instructions
                if cins.opcode is IROpcode.RETURN
            )
            ret_mem_idx: int | None = None
            zero_reg_idx: int | None = None
            if return_count > 1:
                ret_mem_idx = next_mem
                next_mem += 1
                new_memories.append(
                    IRMemoryObject(
                        ret_mem_idx,
                        callee.return_type,
                        1,
                        mutable=True,
                    )
                )
                zero_reg_idx = next_reg
                next_reg += 1
                new_registers.append(IRRegister(zero_reg_idx, IRType.TRYTE))

            prefix_insns = list(blk.instructions[:call_pos])
            if zero_reg_idx is not None:
                prefix_insns.append(
                    IRInstruction(
                        IROpcode.CONST,
                        result=zero_reg_idx,
                        immediate=0,
                        location=call_ins.location,
                    )
                )
            for param, arg_reg in zip(callee.parameters, call_ins.operands):
                prefix_insns.append(
                    IRInstruction(
                        IROpcode.MOVE,
                        result=reg_map[param.register],
                        operands=(arg_reg,),
                        location=call_ins.location,
                    )
                )
            prefix_insns.append(
                IRInstruction(
                    IROpcode.JUMP,
                    targets=(cloned_names[callee.blocks[0].name],),
                    location=call_ins.location,
                )
            )
            prefix_blk = replace(blk, instructions=tuple(prefix_insns))

            cloned_blocks: list[IRBasicBlock] = []
            for cb in callee.blocks:
                new_cinsns: list[IRInstruction] = []
                for cins in cb.instructions:
                    if cins.opcode is IROpcode.RETURN and len(cins.operands) == 1:
                        if ret_mem_idx is not None and zero_reg_idx is not None:
                            new_cinsns.append(
                                IRInstruction(
                                    IROpcode.STORE,
                                    operands=(zero_reg_idx, reg_map[cins.operands[0]]),
                                    memory=ret_mem_idx,
                                    location=cins.location,
                                )
                            )
                        else:
                            new_cinsns.append(
                                IRInstruction(
                                    IROpcode.MOVE,
                                    result=call_ins.result,
                                    operands=(reg_map[cins.operands[0]],),
                                    location=cins.location,
                                )
                            )
                        new_cinsns.append(
                            IRInstruction(
                                IROpcode.JUMP,
                                targets=(cont_name,),
                                location=cins.location,
                            )
                        )
                    else:
                        new_res = (
                            reg_map[cins.result]
                            if cins.result is not None
                            else None
                        )
                        new_ress = tuple(reg_map[r] for r in cins.results)
                        new_ops = tuple(reg_map[r] for r in cins.operands)
                        new_tgts = tuple(
                            cloned_names.get(t, t) for t in cins.targets
                        )
                        new_cinsns.append(
                            replace(
                                cins,
                                result=new_res,
                                results=new_ress,
                                operands=new_ops,
                                targets=new_tgts,
                            )
                        )
                cloned_blocks.append(
                    IRBasicBlock(cloned_names[cb.name], tuple(new_cinsns))
                )

            cont_prefix = (
                (
                    IRInstruction(
                        IROpcode.LOAD,
                        result=call_ins.result,
                        operands=(zero_reg_idx,),
                        memory=ret_mem_idx,
                        location=call_ins.location,
                    ),
                )
                if ret_mem_idx is not None and zero_reg_idx is not None
                else ()
            )
            cont_blk = IRBasicBlock(
                cont_name,
                cont_prefix + blk.instructions[call_pos + 1:],
            )
            blocks[b_idx : b_idx + 1] = [prefix_blk, *cloned_blocks, cont_blk]
            total_insns += callee_insns + len(callee.parameters)
            inlined_count += 1
            changed = True
            break

    if inlined_count == 0:
        return caller, False
    return (
        replace(
            caller,
            registers=tuple(new_registers),
            memory_objects=tuple(new_memories),
            blocks=tuple(blocks),
        ),
        True,
    )


def _inline_small_leaf_functions(module: IRModule) -> tuple[IRModule, set[str]]:
    inlinable = {
        fn.name: fn for fn in module.functions if _is_inlinable_leaf(fn)
    }
    if not inlinable:
        return module, set()
    updated_fns: list[IRFunction] = []
    changed_names: set[str] = set()
    for fn in module.functions:
        new_fn, did_inline = _inline_leaf_calls_in_function(fn, inlinable)
        updated_fns.append(new_fn)
        if did_inline:
            changed_names.add(fn.name)
    if not changed_names:
        return module, set()
    return replace(module, functions=tuple(updated_fns)), changed_names


def _run_ssa_optimizations(
    function: IRFunction,
    *,
    preserve_memory_observability: bool = False,
) -> IRFunction:
    if (
        function_has_memory_effects(function)
        and function_has_alias_observable_memory(function)
    ):
        # Avoid broad SSA rewrites here: memory-observable loops can have
        # incomplete undef inputs in the current out-of-SSA representation.
        # This IR-level pass moves only proven immutable vector-length queries.
        from .ssa_optimizer.loops import hoist_readonly_vector_length_queries

        optimized, _hoisted = hoist_readonly_vector_length_queries(function)
        return optimized
    from .ssa import SSABuilder
    from .ssa_opt import run_fixpoint_pipeline

    ssa_fn = SSABuilder.build_function(function)
    disabled_passes = {"global_dse"} if preserve_memory_observability else set()
    ssa_fn, _telemetry = run_fixpoint_pipeline(ssa_fn, disabled_passes=disabled_passes)
    optimized = ssa_fn.to_ir()
    if _has_undefined_register_use(optimized):
        return function
    if _has_return_instruction(function) and not _has_return_instruction(optimized):
        return function
    return replace(
        optimized,
        external=function.external,
        exported=function.exported,
    )


def _has_return_instruction(function: IRFunction) -> bool:
    return any(
        instruction.opcode is IROpcode.RETURN
        for block in function.blocks
        for instruction in block.instructions
    )


def _mark_proven_vector_bounds_checks(function: IRFunction) -> IRFunction:
    from .ssa_optimizer.loops import mark_proven_vector_bounds_checks

    return mark_proven_vector_bounds_checks(function)


def _has_undefined_register_use(function: IRFunction) -> bool:
    defined = {parameter.register for parameter in function.parameters}
    for block in function.blocks:
        for instruction in block.instructions:
            for operand in instruction.operands:
                if operand not in defined:
                    return True
            defined.update(instruction.results)
    return False


def _auto_vectorize_if_f64(
    function: IRFunction,
    *,
    allow_fp_reassociation: bool = False,
    enable_avx2: bool = True,
) -> IRFunction:
    has_f64 = any(r.type is IRType.F64 for r in function.registers) or any(
        m.element_type is IRType.F64 for m in function.memory_objects
    )
    if not has_f64:
        return function
    try:
        from .auto_vectorize import auto_vectorize_function
    except ImportError:
        return function

    return auto_vectorize_function(
        function,
        allow_fp_reassociation=allow_fp_reassociation,
        enable_avx2=enable_avx2,
    )[0]


_O1_PASSES = (
    _FunctionPass(
        "fold-relational-memory-diamonds",
        _fold_relational_memory_diamonds,
    ),
    _FunctionPass("remove-unreachable-blocks", _remove_unreachable),
    _FunctionPass("thread-empty-jumps", _thread_jumps),
    _FunctionPass("ssa-optimizations", _run_ssa_optimizations),
    _FunctionPass("fold-constants", _fold_constants),
    _FunctionPass(
        "eliminate-dead-pure-instructions",
        _eliminate_dead_pure_instructions,
    ),
    _FunctionPass(
        "auto-vectorize-f64-avx2",
        lambda function: _auto_vectorize_if_f64(function, enable_avx2=True),
    ),
    _FunctionPass(
        "bounded-vector-bounds-elimination",
        _mark_proven_vector_bounds_checks,
    ),
)


def _promote_slice_function_scalars(function: IRFunction) -> IRFunction:
    """Promote non-escaping scalar locals in slice-bearing functions that bypassed SSA."""
    has_slice_ops = any(
        ins.opcode in {IROpcode.SLICE_LOAD, IROpcode.SLICE_STORE}
        for block in function.blocks
        for ins in block.instructions
    )
    if not has_slice_ops:
        return function
    return promote_scalar_memory_ir(function)


def _unroll_and_sroa_pipeline(function: IRFunction) -> IRFunction:
    """Speculatively unroll small constant loops + SROA + fold, rejecting multi-block bloat."""
    orig_insns = sum(len(b.instructions) for b in function.blocks)
    orig_blocks = len(function.blocks)
    cur = unroll_small_constant_loops(function)
    unrolled = cur is not function
    was_multiblock_unroll = unrolled and len(cur.blocks) > orig_blocks

    has_slice_ops = any(
        ins.opcode in {IROpcode.SLICE_LOAD, IROpcode.SLICE_STORE}
        for block in function.blocks
        for ins in block.instructions
    )

    def _run_sroa_fold(fn: IRFunction) -> IRFunction:
        state = merge_linear_blocks(fn)
        state = promote_scalar_memory_ir(
            state,
            allow_partial_block_forward=not has_slice_ops,
        )
        state = _fold_constants(state)
        state = scalar_replace_fixed_arrays(state)
        for _ in range(16):
            prev = state
            state = promote_scalar_memory_ir(
                state,
                allow_partial_block_forward=not has_slice_ops,
            )
            state = _fold_constants(state)
            state = merge_linear_blocks(state)
            state = _eliminate_dead_pure_instructions(state)
            if state == prev:
                break
        return state

    candidate = _run_sroa_fold(cur)
    if was_multiblock_unroll:
        cand_insns = sum(len(b.instructions) for b in candidate.blocks)
        if cand_insns > orig_insns:
            # Multi-block unroll did not fold down; keep the compact loop and still run SROA/fold.
            return _run_sroa_fold(function)
    return candidate


def _o1_passes(
    *,
    preserve_memory_observability: bool = False,
    allow_fp_reassociation: bool = False,
    enable_auto_vectorize: bool = True,
    unroll_small_loops: bool = True,
) -> tuple[_FunctionPass, ...]:
    auto_vec_passes: tuple[_FunctionPass, ...] = (
        (
            _FunctionPass(
                "auto-vectorize-f64-avx2",
                lambda function: _auto_vectorize_if_f64(
                    function,
                    allow_fp_reassociation=allow_fp_reassociation,
                    enable_avx2=True,
                ),
            ),
            _O1_PASSES[7],
        )
        if enable_auto_vectorize
        else ()
    )
    if not preserve_memory_observability:
        unroll_pass: tuple[_FunctionPass, ...] = (
            (_FunctionPass("unroll-sroa-fold", _unroll_and_sroa_pipeline),)
            if unroll_small_loops
            else ()
        )
        return (
            _O1_PASSES[0],
            _O1_PASSES[1],
            _O1_PASSES[2],
            *unroll_pass,
            _O1_PASSES[3],
            _FunctionPass("promote-scalar-memory", _promote_slice_function_scalars),
            _O1_PASSES[4],
            _FunctionPass("merge-linear-blocks-post-fold", merge_linear_blocks),
            _FunctionPass("fold-constants-post-merge", _fold_constants),
            _O1_PASSES[5],
            _FunctionPass("deduplicate-entry-constants", _deduplicate_entry_constants),
            *auto_vec_passes,
        )
    return (
        _O1_PASSES[1],
        _O1_PASSES[2],
        _FunctionPass(
            "ssa-optimizations-preserve-memory",
            lambda function: _run_ssa_optimizations(
                function,
                preserve_memory_observability=True,
            ),
        ),
        _O1_PASSES[4],
        _O1_PASSES[5],
        *auto_vec_passes,
    )


def optimize_ir(
    module: IRModule,
    level: OptimizationLevel | str = OptimizationLevel.O0,
    *,
    preserve_memory_observability: bool = False,
    allow_fp_reassociation: bool = False,
    enable_auto_vectorize: bool = True,
    unroll_small_loops: bool = True,
) -> IRModule:
    selected = OptimizationLevel.parse(level)
    verify_ir(module)
    analyze_initialization(module)
    if selected is OptimizationLevel.O0:
        return module
    optimized = _PassManager(
        _o1_passes(
            preserve_memory_observability=preserve_memory_observability,
            allow_fp_reassociation=allow_fp_reassociation,
            enable_auto_vectorize=enable_auto_vectorize,
            unroll_small_loops=unroll_small_loops,
        )
    ).run(module)
    if not preserve_memory_observability:
        inlined_module, changed_fns = _inline_small_leaf_functions(optimized)
        if changed_fns:
            reopt_passes = _o1_passes(
                preserve_memory_observability=False,
                allow_fp_reassociation=allow_fp_reassociation,
                enable_auto_vectorize=enable_auto_vectorize,
                unroll_small_loops=unroll_small_loops,
            )
            final_fns: list[IRFunction] = []
            for fn in inlined_module.functions:
                if fn.name in changed_fns:
                    cur = fn
                    for p in reopt_passes:
                        cur = p.transform(cur)
                    final_fns.append(cur)
                else:
                    final_fns.append(fn)
            optimized = replace(inlined_module, functions=tuple(final_fns))
    verify_ir(optimized)
    analyze_initialization(optimized)
    return optimized


def optimize_dynamic_ir(
    module: IRModule,
    level: OptimizationLevel | str = OptimizationLevel.O0,
    *,
    allow_fp_reassociation: bool = False,
    enable_auto_vectorize: bool = True,
) -> IRModule:
    """Run only transformations proven safe for dynamic/reference-bearing IR."""
    selected = OptimizationLevel.parse(level)
    verify_ir(module)
    analyze_initialization(module)
    if selected is OptimizationLevel.O0:
        return module

    from .ssa_optimizer.loops import (
        hoist_readonly_vector_length_queries,
        mark_proven_vector_bounds_checks,
    )

    def _opt_fn(function: IRFunction) -> IRFunction:
        base = _eliminate_dead_pure_instructions(
            _fold_constants(
                promote_scalar_memory_ir(
                    _thread_jumps(
                        _remove_unreachable(
                            _fold_relational_memory_diamonds(
                                hoist_readonly_vector_length_queries(function)[0]
                            )
                        )
                    )
                )
            )
        )
        if enable_auto_vectorize:
            base = mark_proven_vector_bounds_checks(
                _auto_vectorize_if_f64(
                    base,
                    allow_fp_reassociation=allow_fp_reassociation,
                    enable_avx2=True,
                )
            )
        return base

    optimized = replace(
        module,
        functions=tuple(_opt_fn(function) for function in module.functions),
    )
    verify_ir(optimized)
    analyze_initialization(optimized)
    return optimized
