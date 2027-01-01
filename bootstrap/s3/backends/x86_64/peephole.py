"""Post-HP Assembly peephole optimization pass for x86_64 codegen.

Cleans up redundant virtual-register moves, dead index constants left behind
by scalar promotion, duplicate block-local loads of non-escaping scalar
memories, and trivial producer->TMOV pairs before register allocation and
logical instruction budgeting.
"""

from __future__ import annotations

from dataclasses import replace
import struct

from ...assembly import (
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyOpcode,
    AssemblyProgram,
    AssemblyType,
)
from .liveness import analyze_liveness, instruction_use_def

_PURE_DCE_OPCODES = frozenset({
    AssemblyOpcode.TCONST,
    AssemblyOpcode.TCONST_STR,
    AssemblyOpcode.TMOV,
    AssemblyOpcode.TREL,
    AssemblyOpcode.TMIN,
    AssemblyOpcode.TMAX,
    AssemblyOpcode.TCMP,
    AssemblyOpcode.TVEC_CPU_HAS_SSE2,
    AssemblyOpcode.TVEC_CPU_HAS_AVX2,
    AssemblyOpcode.TVEC_CPU_HAS_FMA,
    AssemblyOpcode.TVEC_SPLAT_F64X2,
    AssemblyOpcode.TVEC_ADD_F64X2,
    AssemblyOpcode.TVEC_SUB_F64X2,
    AssemblyOpcode.TVEC_MUL_F64X2,
    AssemblyOpcode.TVEC_DIV_F64X2,
    AssemblyOpcode.TVEC_REDUCE_ADD_F64X2,
    AssemblyOpcode.TVEC_ORDERED_ADD_F64X2,
    AssemblyOpcode.TVEC_SPLAT_F64X4,
    AssemblyOpcode.TVEC_ADD_F64X4,
    AssemblyOpcode.TVEC_SUB_F64X4,
    AssemblyOpcode.TVEC_MUL_F64X4,
    AssemblyOpcode.TVEC_DIV_F64X4,
    AssemblyOpcode.TVEC_FMA_F64X4,
    AssemblyOpcode.TVEC_REDUCE_ADD_F64X4,
    AssemblyOpcode.TVEC_ORDERED_ADD_F64X4,
})
_PURE_DCE_NAMES = frozenset(op.name for op in _PURE_DCE_OPCODES)

_F64_PURE_OPCODES = frozenset({
    AssemblyOpcode.TINV,
    AssemblyOpcode.TADD,
    AssemblyOpcode.TNDIFF,
    AssemblyOpcode.TMUL,
})
_F64_PURE_NAMES = frozenset(op.name for op in _F64_PURE_OPCODES)

_COALESCE_PRODUCER_NAMES = frozenset({
    "TCONST",
    "TCONST_STR",
    "TMOV",
    "TINV",
    "TADD",
    "TNDIFF",
    "TMUL",
    "TDIV",
    "TREL",
    "TCVT",
    "TMIN",
    "TMAX",
    "TCMP",
    "TLOAD",
    "TAGGLOAD",
    "TREFLOAD",
    "TSLEN",
    "TSLOAD",
    "TVEC_LOAD_F64X2",
    "TVEC_SPLAT_F64X2",
    "TVEC_ADD_F64X2",
    "TVEC_SUB_F64X2",
    "TVEC_MUL_F64X2",
    "TVEC_DIV_F64X2",
    "TVEC_REDUCE_ADD_F64X2",
    "TVEC_ORDERED_ADD_F64X2",
    "TVEC_LOAD_F64X4",
    "TVEC_SPLAT_F64X4",
    "TVEC_ADD_F64X4",
    "TVEC_SUB_F64X4",
    "TVEC_MUL_F64X4",
    "TVEC_DIV_F64X4",
    "TVEC_FMA_F64X4",
    "TVEC_REDUCE_ADD_F64X4",
    "TVEC_ORDERED_ADD_F64X4",
})
_COALESCE_SAFE_OVERLAP_NAMES = frozenset({
    "TMOV",
    "TINV",
    "TCVT",
    "TVEC_ADD_F64X4",
    "TVEC_SUB_F64X4",
    "TVEC_MUL_F64X4",
    "TVEC_DIV_F64X4",
    "TVEC_FMA_F64X4",
})
_NO_USE_REWRITE_NAMES = frozenset({"TCONST", "TCONST_STR", "TJMP", "TVEC_ZEROUPPER"})
_ALL_USE_REWRITE_NAMES = frozenset({
    "TRET",
    "TSTORE",
    "TSSTORE",
    "TREFSTORE",
    "TVEC_STORE_F64X2",
    "TVEC_STORE_F64X4",
})
_ADDR_OP_NAMES = frozenset({"TADDR", "TAGGADDR"})


def _non_escaping_scalar_memories(function: AssemblyFunction) -> frozenset[int]:
    """Return length-1 scalar memory indices that never appear in TADDR/TAGGADDR."""
    escaped: set[int] = set()
    for block in function.blocks:
        for ins in block.instructions:
            if ins.opcode.name in _ADDR_OP_NAMES and ins.memory is not None:
                escaped.add(ins.memory)
    return frozenset(
        mem.index
        for mem in function.memory_objects
        if mem.length == 1 and mem.index not in escaped
    )


def _non_escaping_array_memories(function: AssemblyFunction) -> frozenset[int]:
    """Return length > 1 fixed-array memory indices that never appear in TADDR/TAGGADDR."""
    escaped: set[int] = set()
    for block in function.blocks:
        for ins in block.instructions:
            if ins.opcode.name in _ADDR_OP_NAMES and ins.memory is not None:
                escaped.add(ins.memory)
    return frozenset(
        mem.index
        for mem in function.memory_objects
        if mem.length > 1 and mem.index not in escaped
    )


def _forward_local_array_loads(
    function: AssemblyFunction,
    array_mems: frozenset[int],
) -> tuple[AssemblyFunction, bool]:
    """Replace duplicate intra-block ``TLOAD dst, m[idx]`` on non-escaping arrays with ``TMOV``."""
    if not array_mems:
        return function, False
    reg_types = function.all_register_types
    t_load = AssemblyOpcode.TLOAD
    t_store = AssemblyOpcode.TSTORE
    t_mov = AssemblyOpcode.TMOV
    changed = False
    new_blocks = []
    for block in function.blocks:
        # Map (mem_idx, idx_reg) -> cached_val_reg
        cache: dict[tuple[int, int], int] = {}
        new_insns: list[AssemblyInstruction] = []
        block_changed = False
        for ins in block.instructions:
            op = ins.opcode
            if op is t_load and ins.memory in array_mems and len(ins.registers) == 2:
                dst, idx_reg = ins.registers
                key = (ins.memory, idx_reg)
                cached = cache.get(key)
                if cached is not None and reg_types.get(cached) == reg_types.get(dst):
                    new_insns.append(
                        replace(
                            ins,
                            opcode=t_mov,
                            registers=(dst, cached),
                            memory=None,
                        )
                    )
                    changed = True
                    block_changed = True
                    if dst != idx_reg:
                        cache = {k: v for k, v in cache.items() if k[1] != dst and v != dst}
                    continue
                new_insns.append(ins)
                cache = {k: v for k, v in cache.items() if k[1] != dst and v != dst}
                if dst != idx_reg:
                    cache[key] = dst
                continue

            if op is t_store and ins.memory in array_mems and len(ins.registers) == 2:
                idx_reg, src_reg = ins.registers
                # Invalidate any other index in this array (could alias idx_reg),
                # then record the exact stored (mem, idx_reg) -> src_reg.
                cache = {k: v for k, v in cache.items() if k[0] != ins.memory}
                cache[(ins.memory, idx_reg)] = src_reg
                new_insns.append(ins)
                continue

            _, defs = instruction_use_def(ins)
            if defs and cache:
                cache = {k: v for k, v in cache.items() if k[1] not in defs and v not in defs}
            new_insns.append(ins)
        new_blocks.append(replace(block, instructions=tuple(new_insns)) if block_changed else block)
    return (replace(function, blocks=tuple(new_blocks)), True) if changed else (function, False)


def _rewrite_instruction_uses(
    instruction: AssemblyInstruction,
    mapping: dict[int, int],
) -> AssemblyInstruction:
    """Substitute source operands according to ``mapping``, preserving defs."""
    if not mapping:
        return instruction
    op_name = instruction.opcode.name
    regs = instruction.registers
    if op_name in _NO_USE_REWRITE_NAMES:
        return instruction
    if op_name in _ALL_USE_REWRITE_NAMES:
        new_regs = tuple(mapping.get(r, r) for r in regs)
        return replace(instruction, registers=new_regs) if new_regs != regs else instruction
    if op_name == "TCALL":
        rw = instruction.result_width
        res = regs[:rw]
        args = tuple(mapping.get(r, r) for r in regs[rw:])
        new_regs = res + args
        return replace(instruction, registers=new_regs) if new_regs != regs else instruction
    if op_name == "TBR3":
        new_regs = (mapping.get(regs[0], regs[0]),)
        return replace(instruction, registers=new_regs) if new_regs != regs else instruction
    if not regs:
        return instruction
    new_tail = tuple(mapping.get(r, r) for r in regs[1:])
    if new_tail == regs[1:]:
        return instruction
    return replace(instruction, registers=(regs[0],) + new_tail)


def _forward_local_scalar_loads(
    function: AssemblyFunction,
    scalar_mems: frozenset[int],
) -> tuple[AssemblyFunction, bool]:
    """Replace redundant intra-block scalar TLOADs with TMOV from cached values."""
    if not scalar_mems:
        return function, False
    reg_types = function.all_register_types
    t_const = AssemblyOpcode.TCONST
    t_load = AssemblyOpcode.TLOAD
    t_store = AssemblyOpcode.TSTORE
    t_mov = AssemblyOpcode.TMOV
    changed = False
    new_blocks = []
    for block in function.blocks:
        const_zero: set[int] = set()
        mem_val: dict[int, int] = {}
        new_insns: list[AssemblyInstruction] = []
        block_changed = False
        for ins in block.instructions:
            _, defs = instruction_use_def(ins)
            op = ins.opcode
            if op is t_const and ins.immediate == 0 and ins.registers:
                const_zero.add(ins.registers[0])
            elif defs:
                for d in defs:
                    const_zero.discard(d)
                mem_val = {m: r for m, r in mem_val.items() if r not in defs}

            if (
                op is t_load
                and ins.memory in scalar_mems
                and len(ins.registers) == 2
                and ins.registers[1] in const_zero
            ):
                m_idx = ins.memory
                dst = ins.registers[0]
                cached = mem_val.get(m_idx)
                if cached is not None and reg_types.get(cached) == reg_types.get(dst):
                    new_insns.append(
                        replace(
                            ins,
                            opcode=t_mov,
                            registers=(dst, cached),
                            memory=None,
                        )
                    )
                    changed = True
                    block_changed = True
                    continue
                new_insns.append(ins)
                mem_val[m_idx] = dst
                continue

            if op is t_store and ins.memory in scalar_mems and len(ins.registers) == 2:
                if ins.registers[0] in const_zero:
                    mem_val[ins.memory] = ins.registers[1]
                else:
                    mem_val.pop(ins.memory, None)
            new_insns.append(ins)
        new_blocks.append(replace(block, instructions=tuple(new_insns)) if block_changed else block)
    return (replace(function, blocks=tuple(new_blocks)), True) if changed else (function, False)


def _propagate_local_copies(function: AssemblyFunction) -> tuple[AssemblyFunction, bool]:
    """Propagate intra-block TMOV copies and drop trivial self-TMOVs."""
    reg_types = function.all_register_types
    t_mov = AssemblyOpcode.TMOV
    changed = False
    new_blocks = []
    for block in function.blocks:
        copies: dict[int, int] = {}
        new_insns: list[AssemblyInstruction] = []
        block_changed = False
        for ins in block.instructions:
            rewritten = _rewrite_instruction_uses(ins, copies)
            if rewritten is not ins:
                changed = True
                block_changed = True
                ins = rewritten
            if ins.opcode is t_mov and ins.registers[0] == ins.registers[1]:
                changed = True
                block_changed = True
                continue
            _, defs = instruction_use_def(ins)
            if defs:
                for d in defs:
                    copies.pop(d, None)
                if copies:
                    copies = {k: v for k, v in copies.items() if v not in defs}
            if ins.opcode is t_mov:
                dst, src = ins.registers
                if dst != src and reg_types.get(dst) == reg_types.get(src):
                    copies[dst] = copies.get(src, src)
            new_insns.append(ins)
        new_blocks.append(replace(block, instructions=tuple(new_insns)) if block_changed else block)
    return (replace(function, blocks=tuple(new_blocks)), True) if changed else (function, False)


def _coalesce_adjacent_tmovs(function: AssemblyFunction) -> tuple[AssemblyFunction, bool]:
    """Fold ``OP tmp, ...; TMOV dst, tmp`` and safe single-def TMOV copies."""
    t_mov = AssemblyOpcode.TMOV
    has_candidate = False
    for block in function.blocks:
        insns = block.instructions
        n_ins = len(insns)
        for i in range(n_ins):
            ins = insns[i]
            if ins.opcode is t_mov and ins.registers[0] != ins.registers[1]:
                has_candidate = True
                break
            if i + 1 < n_ins and insns[i + 1].opcode is t_mov and ins.opcode.name in _COALESCE_PRODUCER_NAMES:
                has_candidate = True
                break
        if has_candidate:
            break
    if not has_candidate:
        return function, False

    reg_types = function.all_register_types
    liveness = analyze_liveness(function)
    param_regs = {param.register for param in function.parameters}
    def_counts: dict[int, int] = {r: 1 for r in param_regs}
    single_def_pos: dict[int, tuple[str, int]] = {}
    for block in function.blocks:
        lbl = block.label
        for idx, ins in enumerate(block.instructions):
            _, defs = instruction_use_def(ins)
            for r in defs:
                def_counts[r] = def_counts.get(r, 0) + 1
                single_def_pos[r] = (lbl, idx)

    changed = False
    new_blocks = []
    aliases: dict[int, int] = {}
    for block in function.blocks:
        lbl = block.label
        blk_live = liveness.blocks[lbl]
        blk_live_in = blk_live.live_in
        blk_live_out = blk_live.live_out
        insns = list(block.instructions)
        out: list[AssemblyInstruction] = []
        block_changed = False
        i = 0
        while i < len(insns):
            ins = insns[i]
            if i + 1 < len(insns) and insns[i + 1].opcode is t_mov:
                nxt = insns[i + 1]
                dst, src = nxt.registers
                _, defs = instruction_use_def(ins)
                if (
                    ins.opcode.name in _COALESCE_PRODUCER_NAMES
                    and len(defs) == 1
                    and ins.registers
                    and ins.registers[0] == src
                    and def_counts.get(src, 0) == 1
                    and src not in blk_live_in
                    and src not in blk_live_out
                    and reg_types.get(dst) == reg_types.get(src)
                ):
                    used_later = any(
                        src in instruction_use_def(insns[j])[0]
                        for j in range(i + 2, len(insns))
                    )
                    tail = ins.registers[1:]
                    safe_overlap = (
                        dst not in tail
                        or ins.opcode.name in _COALESCE_SAFE_OVERLAP_NAMES
                        or (len(tail) >= 2 and dst == tail[0] and dst not in tail[1:])
                    )
                    if not used_later and safe_overlap:
                        coalesced = replace(
                            ins,
                            registers=(dst,) + tail,
                            source=nxt.source or ins.source,
                            line=ins.line,
                        )
                        out.append(coalesced)
                        def_counts[src] = 0
                        def_counts[dst] = def_counts.get(dst, 0) + 1
                        i += 2
                        changed = True
                        block_changed = True
                        continue
            if ins.opcode is t_mov:
                dst, src = ins.registers
                if (
                    dst != src
                    and dst not in param_regs
                    and def_counts.get(dst, 0) == 1
                    and def_counts.get(src, 0) == 1
                    and reg_types.get(dst) == reg_types.get(src)
                    and dst not in blk_live_in
                    and (
                        src in param_regs
                        or (single_def_pos.get(src, ("", 999999))[0] == lbl and single_def_pos[src][1] < i)
                    )
                    and not any(dst in instruction_use_def(insns[j])[0] for j in range(i))
                ):
                    root = aliases.get(src, src)
                    aliases[dst] = root
                    changed = True
                    block_changed = True
                    i += 1
                    continue
            out.append(ins)
            i += 1
        new_blocks.append(replace(block, instructions=tuple(out)) if block_changed else block)
    if aliases:
        final_blocks = []
        for block in new_blocks:
            rewritten_insns = []
            blk_rewritten = False
            for ins in block.instructions:
                rw = _rewrite_instruction_uses(ins, aliases)
                if rw is not ins:
                    blk_rewritten = True
                rewritten_insns.append(rw)
            final_blocks.append(replace(block, instructions=tuple(rewritten_insns)) if blk_rewritten else block)
        return replace(function, blocks=tuple(final_blocks)), True
    return (replace(function, blocks=tuple(new_blocks)), True) if changed else (function, False)


def _eliminate_dead_pure(function: AssemblyFunction) -> tuple[AssemblyFunction, bool]:
    """Fixed-point liveness-based elimination of non-trapping dead defs."""
    any_changed = False
    cur = function
    f64_vec_types = {AssemblyType.F64, AssemblyType.F64X2, AssemblyType.F64X4}
    while True:
        liveness = analyze_liveness(cur)
        reg_types = cur.all_register_types
        pass_changed = False
        new_blocks = []
        for block in cur.blocks:
            live = set(liveness.blocks[block.label].live_out)
            kept_rev: list[AssemblyInstruction] = []
            block_changed = False
            for ins in reversed(block.instructions):
                uses, defs = instruction_use_def(ins)
                op_name = ins.opcode.name
                is_f64_pure = (
                    op_name in _F64_PURE_NAMES
                    and bool(ins.registers)
                    and reg_types.get(ins.registers[0]) in f64_vec_types
                )
                if (
                    (op_name in _PURE_DCE_NAMES or is_f64_pure)
                    and len(defs) == 1
                    and ins.registers
                    and ins.registers[0] not in live
                ):
                    pass_changed = True
                    any_changed = True
                    block_changed = True
                    continue
                live.difference_update(defs)
                live.update(uses)
                kept_rev.append(ins)
            if block_changed:
                kept_rev.reverse()
                new_blocks.append(replace(block, instructions=tuple(kept_rev)))
            else:
                new_blocks.append(block)
        if not pass_changed:
            break
        cur = replace(cur, blocks=tuple(new_blocks))
    return cur, any_changed


def _mark_bounded_loop_increments(function: AssemblyFunction) -> AssemblyFunction:
    """Mark proven-safe +1 (and bounded TRYTE/vector-limit) IV updates as ``no_overflow``."""
    from .loop_bounds import _find_natural_loops

    t_const = AssemblyOpcode.TCONST
    t_rel = AssemblyOpcode.TREL
    t_br3 = AssemblyOpcode.TBR3
    t_add = AssemblyOpcode.TADD
    t_ndiff = AssemblyOpcode.TNDIFF
    t_mov = AssemblyOpcode.TMOV
    reg_types = function.all_register_types
    def_counts: dict[int, int] = {p.register: 1 for p in function.parameters}
    const_defs: dict[int, int] = {}
    ndiff_defs: dict[int, tuple[int, int]] = {}
    preds: dict[str, set[str]] = {block.label: set() for block in function.blocks}
    block_by_label = {block.label: block for block in function.blocks}
    addr_taken: set[int] = set()

    for block in function.blocks:
        insns = block.instructions
        if insns:
            term = insns[-1]
            if term.opcode is AssemblyOpcode.TJMP or term.opcode is t_br3:
                for tgt in term.labels:
                    if tgt in preds:
                        preds[tgt].add(block.label)
        for ins in insns:
            if ins.opcode is AssemblyOpcode.TADDR and ins.memory is None and len(ins.registers) == 2:
                addr_taken.add(ins.registers[1])
            _, defs = instruction_use_def(ins)
            for r in defs:
                def_counts[r] = def_counts.get(r, 0) + 1
            if ins.opcode is t_const and isinstance(ins.immediate, int) and not isinstance(ins.immediate, bool) and ins.registers:
                const_defs[ins.registers[0]] = ins.immediate
            elif ins.opcode is t_ndiff and len(ins.registers) == 3:
                ndiff_defs[ins.registers[0]] = (ins.registers[1], ins.registers[2])

    global_consts = {r: v for r, v in const_defs.items() if def_counts.get(r, 0) == 1}
    loops_by_header = {hdr: lblocks for hdr, lblocks in _find_natural_loops(function)}
    updates: dict[str, list[AssemblyInstruction]] = {}

    for cond in function.blocks:
        c_insns = cond.instructions
        if len(c_insns) < 2:
            continue
        trel = c_insns[-2]
        tbr3 = c_insns[-1]
        if (
            trel.opcode is not t_rel
            or trel.immediate not in (2, 3)
            or len(trel.registers) != 3
            or tbr3.opcode is not t_br3
            or not tbr3.registers
            or tbr3.registers[0] != trel.registers[0]
        ):
            continue
        true_lbl, f1, f2 = tbr3.labels
        if true_lbl == f1 or true_lbl == f2 or preds.get(true_lbl) != {cond.label}:
            continue
        iv_reg = trel.registers[1]
        bound_reg = trel.registers[2]
        if iv_reg in addr_taken:
            continue
        iv_type = reg_types.get(iv_reg)
        if iv_type not in {AssemblyType.I64, AssemblyType.TRYTE}:
            continue
        if iv_type is AssemblyType.I64 and trel.immediate != 2:
            continue
        true_blk = block_by_label.get(true_lbl)
        if true_blk is None:
            continue

        # For TRYTE IVs, verify constant upper bound and non-negative outside initialization
        tryte_bound_hi: int | None = None
        if iv_type is AssemblyType.TRYTE:
            bound_val = global_consts.get(bound_reg)
            if bound_val is None or bound_val < 0:
                continue
            tryte_bound_hi = (bound_val - 1) if trel.immediate == 2 else bound_val
            if tryte_bound_hi >= 364:
                continue
            loop_blocks = loops_by_header.get(cond.label)
            if not loop_blocks:
                continue
            entry_preds = [p for p in preds.get(cond.label, ()) if p not in loop_blocks]
            if not entry_preds:
                continue
            init_nonneg = True
            for ep in entry_preds:
                last_w = None
                for oins in block_by_label[ep].instructions:
                    _, od = instruction_use_def(oins)
                    if iv_reg in od:
                        last_w = oins
                if last_w is None:
                    init_nonneg = False
                    break
                if last_w.opcode is t_const and isinstance(last_w.immediate, int) and last_w.immediate >= 0:
                    continue
                if last_w.opcode is t_mov and len(last_w.registers) == 2 and (global_consts.get(last_w.registers[1], -1) >= 0):
                    continue
                init_nonneg = False
                break
            if not init_nonneg:
                continue

        # Find target blocks where iv < bound holds before any write to iv:
        # 1) true_blk itself, or 2) the sole block writing iv in a natural loop whose header is cond.label.
        candidate_blocks: list[AssemblyBlock] = [true_blk]
        loop_blocks = loops_by_header.get(cond.label)
        if loop_blocks:
            iv_write_blocks: list[str] = []
            for lb in loop_blocks:
                if lb == cond.label:
                    continue
                for ins in block_by_label[lb].instructions:
                    _, defs = instruction_use_def(ins)
                    if iv_reg in defs:
                        iv_write_blocks.append(lb)
            if len(iv_write_blocks) == 1 and iv_write_blocks[0] != true_lbl:
                candidate_blocks = [block_by_label[iv_write_blocks[0]]]

        max_safe_step = 1
        if iv_type is AssemblyType.TRYTE and tryte_bound_hi is not None:
            max_safe_step = 364 - tryte_bound_hi
        elif (
            cond.label.startswith(("vec4u_header_", "vec4_header_", "vec_header_"))
            and def_counts.get(bound_reg, 0) == 1
            and bound_reg in ndiff_defs
        ):
            _, sub_r = ndiff_defs[bound_reg]
            if sub_r in global_consts and global_consts[sub_r] >= 0:
                max_safe_step = global_consts[sub_r] + 1

        for target_blk in candidate_blocks:
            if target_blk.label in updates:
                continue
            local_consts: dict[int, int] = dict(global_consts)
            new_insns: list[AssemblyInstruction] = []
            blk_changed = False
            iv_clobbered = False
            for ins in target_blk.instructions:
                _, defs = instruction_use_def(ins)
                if (
                    not iv_clobbered
                    and not ins.no_overflow
                    and ins.opcode is t_add
                    and len(ins.registers) == 3
                ):
                    dst, lhs, rhs = ins.registers
                    step_val = (
                        local_consts.get(rhs)
                        if lhs == iv_reg
                        else (local_consts.get(lhs) if rhs == iv_reg else None)
                    )
                    if step_val is not None and 1 <= step_val <= max_safe_step:
                        ins = replace(ins, no_overflow=True)
                        blk_changed = True
                if ins.opcode is t_const and ins.registers and isinstance(ins.immediate, int) and not isinstance(ins.immediate, bool):
                    local_consts[ins.registers[0]] = ins.immediate
                elif defs:
                    for d in defs:
                        local_consts.pop(d, None)
                if iv_reg in defs:
                    iv_clobbered = True
                new_insns.append(ins)
            if blk_changed:
                updates[target_blk.label] = new_insns

    if not updates:
        return function
    return replace(
        function,
        blocks=tuple(
            replace(b, instructions=tuple(updates[b.label])) if b.label in updates else b
            for b in function.blocks
        ),
    )


def _propagate_single_pred_guard_copies(
    function: AssemblyFunction,
) -> tuple[AssemblyFunction, bool]:
    """Rewrite single-def TMOV sources into dominated single-predecessor guard chains."""
    reg_types = function.all_register_types
    t_mov = AssemblyOpcode.TMOV
    t_jmp = AssemblyOpcode.TJMP
    known_labels = {block.label for block in function.blocks}
    block_by_label = {block.label: idx for idx, block in enumerate(function.blocks)}
    preds: dict[str, list[str]] = {block.label: [] for block in function.blocks}
    def_counts: dict[int, int] = {}
    use_blocks: dict[int, set[str]] = {}
    block_defs: dict[str, set[int]] = {block.label: set() for block in function.blocks}
    term_ops = frozenset((AssemblyOpcode.TRET, AssemblyOpcode.TJMP, AssemblyOpcode.TBR3))

    for block in function.blocks:
        insns = block.instructions
        if insns:
            term = insns[-1]
            if term.opcode in term_ops:
                for lbl in term.labels:
                    if lbl in preds:
                        preds[lbl].append(block.label)
        b_defs = block_defs[block.label]
        for ins in insns:
            uses, defs = instruction_use_def(ins)
            for d in defs:
                def_counts[d] = def_counts.get(d, 0) + 1
                b_defs.add(d)
            for u in uses:
                s = use_blocks.get(u)
                if s is None:
                    use_blocks[u] = {block.label}
                else:
                    s.add(block.label)

    # Map block_label -> {src_reg: dst_reg} rewrites
    rewrites_by_block: dict[str, dict[int, int]] = {}
    for block in function.blocks:
        insns = block.instructions
        if not insns or insns[-1].opcode is not t_jmp or not insns[-1].labels:
            continue
        first_target = insns[-1].labels[0]
        if first_target not in known_labels or preds.get(first_target) != [block.label]:
            continue
        # Collect candidate TMOV (dst, src) pairs where neither dst nor src is rewritten later in block
        candidates: list[tuple[int, int]] = []
        n_ins = len(insns)
        for i, ins in enumerate(insns[:-1]):
            if ins.opcode is not t_mov or len(ins.registers) < 2:
                continue
            dst, src = ins.registers[0], ins.registers[1]
            if dst == src or def_counts.get(src, 0) != 1:
                continue
            if reg_types.get(dst) is not reg_types.get(src):
                continue
            redefined = False
            for j in range(i + 1, n_ins):
                u_j, d_j = instruction_use_def(insns[j])
                if dst in d_j or src in d_j or src in u_j:
                    redefined = True
                    break
            if not redefined:
                candidates.append((dst, src))
        if not candidates:
            continue

        for dst, src in candidates:
            non_local_uses = use_blocks.get(src, set()) - {block.label}
            if not non_local_uses:
                continue
            # BFS across unique-predecessor blocks where neither dst nor src is written
            chain_set: set[str] = set()
            queue = [first_target]
            while queue:
                cur_lbl = queue.pop()
                if cur_lbl == block.label or cur_lbl in chain_set:
                    continue
                cur_preds = preds.get(cur_lbl)
                if not cur_preds or len(cur_preds) != 1:
                    continue
                pred_lbl = cur_preds[0]
                if pred_lbl != block.label and pred_lbl not in chain_set:
                    continue
                c_defs = block_defs[cur_lbl]
                if dst in c_defs or src in c_defs:
                    continue
                chain_set.add(cur_lbl)
                cur_insns = function.blocks[block_by_label[cur_lbl]].instructions
                if cur_insns and cur_insns[-1].opcode in term_ops:
                    for nxt in cur_insns[-1].labels:
                        if nxt in block_by_label and nxt not in chain_set:
                            queue.append(nxt)
            if not non_local_uses <= chain_set:
                continue
            for target_lbl in non_local_uses:
                rw = rewrites_by_block.setdefault(target_lbl, {})
                rw[src] = dst

    if not rewrites_by_block:
        return function, False

    new_blocks = []
    changed = False
    for block in function.blocks:
        rw = rewrites_by_block.get(block.label)
        if not rw:
            new_blocks.append(block)
            continue
        new_insns: list[AssemblyInstruction] = []
        block_changed = False
        for ins in block.instructions:
            uses, defs = instruction_use_def(ins)
            if uses & rw.keys():
                new_regs = list(ins.registers)
                for idx, reg in enumerate(new_regs):
                    if reg in rw and reg in uses and reg not in defs:
                        new_regs[idx] = rw[reg]
                # Handle read-modify-write registers carefully: Instruction USEs precede DEFs?
                # Above keeps dst unchanged if a reg is both read & written cleanly.
                regs_tuple = tuple(new_regs)
                if regs_tuple != ins.registers:
                    ins = replace(ins, registers=regs_tuple)
                    block_changed = True
            new_insns.append(ins)
        if block_changed:
            changed = True
            new_blocks.append(replace(block, instructions=tuple(new_insns)))
        else:
            new_blocks.append(block)
    if not changed:
        return function, False
    return replace(function, blocks=tuple(new_blocks)), True


def _deduplicate_entry_f64_constants(
    function: AssemblyFunction,
) -> tuple[AssemblyFunction, bool]:
    """Share identical single-def F64 TCONST registers defined in the entry block."""
    if not function.blocks:
        return function, False
    reg_types = function.all_register_types
    def_counts: dict[int, int] = {p.register: 1 for p in function.parameters}
    for blk in function.blocks:
        for ins in blk.instructions:
            _, defs = instruction_use_def(ins)
            for r in defs:
                def_counts[r] = def_counts.get(r, 0) + 1

    entry = function.blocks[0]
    first_by_bits: dict[int, int] = {}
    aliases: dict[int, int] = {}
    drop_indices: set[int] = set()
    for idx, ins in enumerate(entry.instructions):
        if (
            ins.opcode is AssemblyOpcode.TCONST
            and ins.registers
            and ins.immediate is not None
            and reg_types.get(ins.registers[0]) is AssemblyType.F64
            and def_counts.get(ins.registers[0], 0) == 1
        ):
            reg = ins.registers[0]
            bits = struct.unpack("<Q", struct.pack("<d", float(ins.immediate)))[0]
            canonical = first_by_bits.get(bits)
            if canonical is None:
                first_by_bits[bits] = reg
            else:
                aliases[reg] = canonical
                drop_indices.add(idx)

    if not aliases:
        return function, False

    new_blocks = []
    for b_idx, blk in enumerate(function.blocks):
        new_insns = []
        for i_idx, ins in enumerate(blk.instructions):
            if b_idx == 0 and i_idx in drop_indices:
                continue
            new_insns.append(_rewrite_instruction_uses(ins, aliases))
        new_blocks.append(replace(blk, instructions=tuple(new_insns)))
    return replace(function, blocks=tuple(new_blocks)), True


def optimize_post_hp_function(function: AssemblyFunction) -> AssemblyFunction:
    """Clean up post-HP Assembly for lower register pressure and budget count."""
    if function.external or not function.blocks:
        return function
    scalar_mems = _non_escaping_scalar_memories(function)
    array_mems = _non_escaping_array_memories(function)
    cur = function
    for _ in range(24):
        cur, ch0 = _deduplicate_entry_f64_constants(cur)
        cur, ch1 = _forward_local_scalar_loads(cur, scalar_mems)
        cur, ch1b = _forward_local_array_loads(cur, array_mems)
        cur, ch2 = _propagate_local_copies(cur)
        cur, ch3 = _coalesce_adjacent_tmovs(cur)
        cur, ch4 = _eliminate_dead_pure(cur)
        cur, ch5 = _propagate_single_pred_guard_copies(cur)
        if not (ch0 or ch1 or ch1b or ch2 or ch3 or ch4 or ch5):
            break
    return _mark_bounded_loop_increments(cur)


def optimize_post_hp_program(program: AssemblyProgram) -> AssemblyProgram:
    """Apply ``optimize_post_hp_function`` across all non-external functions."""
    return replace(
        program,
        functions=tuple(optimize_post_hp_function(fn) for fn in program.functions),
    )

