"""Automatic SSE2 F64 loop vectorization pass on S3 IR."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .diagnostics import SourceLocation
from .ir import (
    IRBasicBlock,
    IRFunction,
    IRInstruction,
    IRMemoryObject,
    IROpcode,
    IRRegister,
    IRType,
)
from .ssa_optimizer.loops import analyze_loop_facts


@dataclass(frozen=True, slots=True)
class LoopVectorizationRecord:
    header: str
    attempted: bool
    applied: bool
    vector_width: int
    vector_isa: str
    scalar_remainder: bool
    reject_reason: str | None = None
    pattern: str | None = None


@dataclass(frozen=True, slots=True)
class AutoVectorizationReport:
    function_name: str
    attempted: int
    applied: int
    vector_width: int
    vector_isa: str
    vector_loop_count: int
    scalar_remainder: bool
    reject_reasons: tuple[str, ...]
    loops: tuple[LoopVectorizationRecord, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "VECTORIZATION_ATTEMPTED": self.attempted,
            "VECTORIZATION_APPLIED": self.applied,
            "VECTOR_WIDTH": self.vector_width,
            "VECTOR_ISA": self.vector_isa,
            "VECTOR_LOOP_COUNT": self.vector_loop_count,
            "SCALAR_REMAINDER": self.scalar_remainder,
            "VECTORIZATION_REJECT_REASON": list(self.reject_reasons),
        }


def _find_canonical_induction_header(
    header_block: IRBasicBlock,
    body_name: str,
) -> tuple[int, int] | None:
    """Match `load mem_i; relate (i < bound, imm=2); branch3 cond -> (body, ...)`."""
    if len(header_block.instructions) < 3:
        return None
    term = header_block.instructions[-1]
    if term.opcode is not IROpcode.BRANCH3 or not term.targets or term.targets[0] != body_name:
        return None
    cond_reg = term.operands[0]
    relate_ins = next(
        (ins for ins in reversed(header_block.instructions[:-1]) if ins.result == cond_reg),
        None,
    )
    if relate_ins is None or relate_ins.opcode is not IROpcode.RELATE or relate_ins.immediate != 2:
        return None
    lhs_reg, bound_reg = relate_ins.operands
    load_ins = next(
        (ins for ins in header_block.instructions[:-1] if ins.result == lhs_reg and ins.opcode is IROpcode.LOAD),
        None,
    )
    if load_ins is None or load_ins.memory is None:
        return None
    return load_ins.memory, bound_reg


def _global_single_def_constants(function: IRFunction) -> dict[int, int | float]:
    """Map single-definition CONST (and MOVE-aliased CONST) registers across a function."""
    def_counts: dict[int, int] = {}
    def_insns: dict[int, IRInstruction] = {}
    for block in function.blocks:
        for ins in block.instructions:
            for r in ins.results:
                def_counts[r] = def_counts.get(r, 0) + 1
                def_insns[r] = ins
    consts: dict[int, int | float] = {
        r: ins.immediate
        for r, ins in def_insns.items()
        if def_counts.get(r, 0) == 1
        and ins.opcode is IROpcode.CONST
        and ins.immediate is not None
    }
    changed = True
    while changed:
        changed = False
        for r, ins in def_insns.items():
            if r not in consts and def_counts.get(r, 0) == 1 and ins.opcode is IROpcode.MOVE and len(ins.operands) == 1:
                src = ins.operands[0]
                if src in consts:
                    consts[r] = consts[src]
                    changed = True
    return consts


def _unwrap_local_move(reg: int, by_res: dict[int, IRInstruction]) -> int:
    seen: set[int] = set()
    cur = reg
    while cur not in seen:
        seen.add(cur)
        ins = by_res.get(cur)
        if ins is not None and ins.opcode is IROpcode.MOVE and len(ins.operands) == 1:
            cur = ins.operands[0]
        else:
            break
    return cur


def _is_const_value(
    reg: int,
    expected: int | float,
    by_res: dict[int, IRInstruction],
    global_consts: dict[int, int | float],
) -> bool:
    unwrapped = _unwrap_local_move(reg, by_res)
    if unwrapped in global_consts and global_consts[unwrapped] == expected:
        return True
    ins = by_res.get(unwrapped)
    return ins is not None and ins.opcode is IROpcode.CONST and ins.immediate == expected


def _match_induction_step(
    body_block: IRBasicBlock,
    mem_i: int,
    global_consts: dict[int, int | float] | None = None,
) -> IRInstruction | None:
    """Verify body ends with `mem_i = mem_i + 1; jump header` and has no other store to mem_i."""
    consts = global_consts or {}
    stores_to_i = [
        ins for ins in body_block.instructions
        if ins.opcode is IROpcode.STORE and ins.memory == mem_i
    ]
    if len(stores_to_i) != 1:
        return None
    step_store = stores_to_i[0]
    if not body_block.instructions or body_block.instructions[-1].opcode is not IROpcode.JUMP:
        return None
    by_res = {ins.result: ins for ins in body_block.instructions if ins.result is not None}
    val_reg = _unwrap_local_move(step_store.operands[1], by_res)
    add_ins = by_res.get(val_reg)
    if add_ins is None or add_ins.opcode is not IROpcode.ADD:
        return None
    op0, op1 = add_ins.operands
    i0 = by_res.get(_unwrap_local_move(op0, by_res))
    i1 = by_res.get(_unwrap_local_move(op1, by_res))
    if _is_load_of_mem(i0, mem_i) and _is_const_value(op1, 1, by_res, consts):
        return step_store
    if _is_load_of_mem(i1, mem_i) and _is_const_value(op0, 1, by_res, consts):
        return step_store
    return None


def _is_load_of_mem(ins: IRInstruction | None, mem: int) -> bool:
    return ins is not None and ins.opcode is IROpcode.LOAD and ins.memory == mem


_VEC_BINOPS: dict[tuple[IROpcode, int], IROpcode] = {
    (IROpcode.ADD, 2): IROpcode.VEC_ADD_F64X2,
    (IROpcode.NUMERIC_DIFFERENCE, 2): IROpcode.VEC_SUB_F64X2,
    (IROpcode.MULTIPLY, 2): IROpcode.VEC_MUL_F64X2,
    (IROpcode.DIVIDE, 2): IROpcode.VEC_DIV_F64X2,
    (IROpcode.ADD, 4): IROpcode.VEC_ADD_F64X4,
    (IROpcode.NUMERIC_DIFFERENCE, 4): IROpcode.VEC_SUB_F64X4,
    (IROpcode.MULTIPLY, 4): IROpcode.VEC_MUL_F64X4,
    (IROpcode.DIVIDE, 4): IROpcode.VEC_DIV_F64X4,
}


@dataclass(frozen=True, slots=True)
class _ScalarReductionSpec:
    store_ins: IRInstruction
    acc_mem: int
    acc_load_reg: int
    term_reg: int


def _match_f64_reduction(
    acc_store: IRInstruction,
    body_block: IRBasicBlock,
    mem_i: int,
    by_res: dict[int, IRInstruction],
    mem_objs_by_idx: dict[int, IRMemoryObject],
    global_consts: dict[int, int | float],
) -> _ScalarReductionSpec | None:
    if acc_store.opcode is not IROpcode.STORE or acc_store.memory is None:
        return None
    acc_mem = acc_store.memory
    if acc_mem == mem_i:
        return None
    acc_mem_obj = mem_objs_by_idx.get(acc_mem)
    if (
        acc_mem_obj is None
        or not acc_mem_obj.mutable
        or acc_mem_obj.length != 1
        or acc_mem_obj.element_type is not IRType.F64
        or not _is_const_value(acc_store.operands[0], 0, by_res, global_consts)
    ):
        return None
    acc_loads = [
        ins
        for ins in body_block.instructions
        if ins.opcode is IROpcode.LOAD and ins.memory == acc_mem
    ]
    if len(acc_loads) != 1 or not _is_const_value(acc_loads[0].operands[0], 0, by_res, global_consts):
        return None
    acc_load_reg = acc_loads[0].result
    if acc_load_reg is None:
        return None
    acc_val_reg = _unwrap_local_move(acc_store.operands[1], by_res)
    add_ins = by_res.get(acc_val_reg)
    if add_ins is None or add_ins.opcode is not IROpcode.ADD:
        return None
    lhs_u = _unwrap_local_move(add_ins.operands[0], by_res)
    rhs_u = _unwrap_local_move(add_ins.operands[1], by_res)
    if lhs_u == acc_load_reg and rhs_u != acc_load_reg:
        return _ScalarReductionSpec(acc_store, acc_mem, acc_load_reg, rhs_u)
    if rhs_u == acc_load_reg and lhs_u != acc_load_reg:
        return _ScalarReductionSpec(acc_store, acc_mem, acc_load_reg, lhs_u)
    return None


def _build_vector_tier_blocks(
    *,
    loop_header: str,
    tier_prefix: str,
    lanes: int,
    mem_i: int,
    bound_reg: int,
    scalar_entry_target: str,
    guard_fail_target: str,
    body_block: IRBasicBlock,
    slice_stores: list[IRInstruction],
    reductions: list[_ScalarReductionSpec],
    written_memories: set[int],
    loop_defined_all: set[int],
    by_res: dict[int, IRInstruction],
    value_types: dict[int, IRType],
    allow_fp_reassociation: bool,
    loc: SourceLocation | None,
    alloc_reg,
    alloc_vec_mem,
) -> tuple[str, list[IRBasicBlock]] | None:
    """Lower one vectorized tier (AVX2 lanes=4 or SSE2 lanes=2) for an eligible loop."""
    vec_type = IRType.F64X4 if lanes == 4 else IRType.F64X2
    load_op = IROpcode.VEC_LOAD_F64X4 if lanes == 4 else IROpcode.VEC_LOAD_F64X2
    store_op = IROpcode.VEC_STORE_F64X4 if lanes == 4 else IROpcode.VEC_STORE_F64X2
    splat_op = IROpcode.VEC_SPLAT_F64X4 if lanes == 4 else IROpcode.VEC_SPLAT_F64X2
    add_op = IROpcode.VEC_ADD_F64X4 if lanes == 4 else IROpcode.VEC_ADD_F64X2
    reduce_op = IROpcode.VEC_REDUCE_ADD_F64X4 if lanes == 4 else IROpcode.VEC_REDUCE_ADD_F64X2
    ordered_add_op = IROpcode.VEC_ORDERED_ADD_F64X4 if lanes == 4 else IROpcode.VEC_ORDERED_ADD_F64X2
    cpu_op = IROpcode.VEC_CPU_HAS_AVX2 if lanes == 4 else IROpcode.VEC_CPU_HAS_SSE2

    use_reassoc_reduction = allow_fp_reassociation and bool(reductions)
    use_ordered_reduction = (not allow_fp_reassociation) and bool(reductions)

    # Compute local register use counts for safe single-use FMA contraction
    use_counts: dict[int, int] = {}
    for ins in body_block.instructions:
        for op_r in ins.operands:
            root = _unwrap_local_move(op_r, by_res)
            use_counts[root] = use_counts.get(root, 0) + 1

    # Track order of slice stores to handle pre-store loads vs post-store loads cleanly
    first_slice_store_pos: dict[int, int] = {}
    for pos, ins in enumerate(body_block.instructions):
        if ins.opcode is IROpcode.SLICE_STORE:
            first_slice_store_pos.setdefault(ins.operands[0], pos)

    vec_insns: list[IRInstruction] = []
    preloop_splat_insns: list[IRInstruction] = []
    preloop_zero_addr: int | None = None
    vec_i_addr = alloc_reg(IRType.I64, loc)
    vec_i_val = alloc_reg(IRType.I64, loc)
    vec_insns.append(IRInstruction(IROpcode.CONST, result=vec_i_addr, immediate=0, location=loc))
    vec_insns.append(IRInstruction(IROpcode.LOAD, result=vec_i_val, operands=(vec_i_addr,), memory=mem_i, location=loc))

    invariant_splat_cache: dict[tuple[object, ...], int] = {}
    input_slices: dict[int, int] = {}
    output_slices: dict[int, int] = {}
    fma_used = False

    def make_splat(scalar_reg: int, *, hoist_invariant: bool = False) -> int:
        vreg = alloc_reg(vec_type, loc)
        target_list = preloop_splat_insns if hoist_invariant else vec_insns
        target_list.append(IRInstruction(splat_op, result=vreg, operands=(scalar_reg,), location=loc))
        return vreg

    def ensure_preloop_zero_addr() -> int:
        nonlocal preloop_zero_addr
        if preloop_zero_addr is None:
            preloop_zero_addr = alloc_reg(IRType.I64, loc)
            preloop_splat_insns.append(IRInstruction(IROpcode.CONST, result=preloop_zero_addr, immediate=0, location=loc))
        return preloop_zero_addr

    def match_fma_operands(mul_reg: int) -> tuple[int, int] | None:
        if lanes != 4 or not allow_fp_reassociation:
            return None
        root = _unwrap_local_move(mul_reg, by_res)
        mul_ins = by_res.get(root)
        if mul_ins is None or mul_ins.opcode is not IROpcode.MULTIPLY:
            return None
        if value_types.get(root) is not IRType.F64:
            return None
        return mul_ins.operands[0], mul_ins.operands[1]

    red_by_ins_id = {id(spec.store_ins): spec for spec in reductions}
    slice_store_set = {id(ss) for ss in slice_stores}

    def lower_lane_group(
        target_insns: list[IRInstruction],
        idx_val_reg: int,
        idx_addr_reg: int,
        *,
        acc_mem_overrides: dict[int, int] | None = None,
        record_metadata: bool = True,
    ) -> list[tuple[_ScalarReductionSpec, int]] | None:
        nonlocal fma_used
        expr_cache: dict[int, int] = {}
        latest_stored_slice: dict[int, int] = {}
        unsupported = False
        local_reassoc_mems: list[tuple[_ScalarReductionSpec, int]] = []

        def lower_vec_expr(reg: int, min_store_pos: int | None = None) -> int | None:
            nonlocal unsupported, fma_used
            if reg in expr_cache:
                return expr_cache[reg]
            if reg not in loop_defined_all:
                if value_types.get(reg) is not IRType.F64:
                    unsupported = True
                    return None
                cached = invariant_splat_cache.get(("reg", reg))
                if cached is not None:
                    expr_cache[reg] = cached
                    return cached
                vreg = make_splat(reg, hoist_invariant=True)
                invariant_splat_cache[("reg", reg)] = vreg
                expr_cache[reg] = vreg
                return vreg
            ins = by_res.get(reg)
            if ins is None:
                unsupported = True
                return None
            if ins.opcode is IROpcode.MOVE and len(ins.operands) == 1:
                vreg = lower_vec_expr(ins.operands[0], min_store_pos)
                if vreg is not None:
                    expr_cache[reg] = vreg
                return vreg
            if ins.opcode is IROpcode.LOAD and ins.memory is not None and ins.memory not in written_memories:
                if value_types.get(reg) is not IRType.F64:
                    unsupported = True
                    return None
                cached = invariant_splat_cache.get(("mem", ins.memory))
                if cached is not None:
                    expr_cache[reg] = cached
                    return cached
                pz = ensure_preloop_zero_addr()
                val_reg = alloc_reg(IRType.F64, loc)
                preloop_splat_insns.append(
                    IRInstruction(IROpcode.LOAD, result=val_reg, operands=(pz,), memory=ins.memory, location=loc)
                )
                vreg = make_splat(val_reg, hoist_invariant=True)
                invariant_splat_cache[("mem", ins.memory)] = vreg
                expr_cache[reg] = vreg
                return vreg
            if ins.opcode is IROpcode.CONST:
                if value_types.get(reg) is not IRType.F64:
                    unsupported = True
                    return None
                key = ("const", ins.immediate)
                cached = invariant_splat_cache.get(key)
                if cached is not None:
                    expr_cache[reg] = cached
                    return cached
                c_reg = alloc_reg(IRType.F64, loc)
                preloop_splat_insns.append(
                    IRInstruction(IROpcode.CONST, result=c_reg, immediate=ins.immediate, location=loc)
                )
                vreg = make_splat(c_reg, hoist_invariant=True)
                invariant_splat_cache[key] = vreg
                expr_cache[reg] = vreg
                return vreg
            if ins.opcode is IROpcode.SLICE_LOAD:
                s_ptr, s_len, _ = ins.operands
                if s_ptr in loop_defined_all or s_len in loop_defined_all:
                    unsupported = True
                    return None
                if record_metadata:
                    input_slices[s_ptr] = s_len
                if s_ptr in latest_stored_slice:
                    vreg = latest_stored_slice[s_ptr]
                    expr_cache[reg] = vreg
                    return vreg
                vreg = alloc_reg(vec_type, loc)
                target_insns.append(IRInstruction(
                    load_op,
                    result=vreg,
                    operands=(s_ptr, s_len, idx_val_reg),
                    location=loc,
                    reference_target=IRType.F64,
                    reference_is_slice=True,
                    bounds_proven=True,
                ))
                expr_cache[reg] = vreg
                return vreg
            if lanes == 4 and allow_fp_reassociation and ins.opcode is IROpcode.ADD:
                if value_types.get(reg) is not IRType.F64:
                    unsupported = True
                    return None
                lhs_r, rhs_r = ins.operands
                lhs_root = _unwrap_local_move(lhs_r, by_res)
                rhs_root = _unwrap_local_move(rhs_r, by_res)
                lhs_mul = match_fma_operands(lhs_r) if use_counts.get(lhs_root, 0) <= 1 and lhs_root not in expr_cache else None
                rhs_mul = match_fma_operands(rhs_r) if lhs_mul is None and use_counts.get(rhs_root, 0) <= 1 and rhs_root not in expr_cache else None
                if lhs_mul is not None:
                    va = lower_vec_expr(lhs_mul[0], min_store_pos)
                    vb = lower_vec_expr(lhs_mul[1], min_store_pos)
                    vc = lower_vec_expr(rhs_r, min_store_pos)
                    if va is None or vb is None or vc is None:
                        return None
                    vreg = alloc_reg(IRType.F64X4, loc)
                    target_insns.append(IRInstruction(IROpcode.VEC_FMA_F64X4, result=vreg, operands=(va, vb, vc), location=loc))
                    fma_used = True
                    expr_cache[reg] = vreg
                    return vreg
                if rhs_mul is not None:
                    va = lower_vec_expr(rhs_mul[0], min_store_pos)
                    vb = lower_vec_expr(rhs_mul[1], min_store_pos)
                    vc = lower_vec_expr(lhs_r, min_store_pos)
                    if va is None or vb is None or vc is None:
                        return None
                    vreg = alloc_reg(IRType.F64X4, loc)
                    target_insns.append(IRInstruction(IROpcode.VEC_FMA_F64X4, result=vreg, operands=(va, vb, vc), location=loc))
                    fma_used = True
                    expr_cache[reg] = vreg
                    return vreg
            vec_op = _VEC_BINOPS.get((ins.opcode, lanes))
            if vec_op is not None:
                if value_types.get(reg) is not IRType.F64:
                    unsupported = True
                    return None
                lhs_v = lower_vec_expr(ins.operands[0], min_store_pos)
                rhs_v = lower_vec_expr(ins.operands[1], min_store_pos)
                if lhs_v is None or rhs_v is None:
                    return None
                vreg = alloc_reg(vec_type, loc)
                target_insns.append(IRInstruction(vec_op, result=vreg, operands=(lhs_v, rhs_v), location=loc))
                expr_cache[reg] = vreg
                return vreg
            unsupported = True
            return None

        for pos, ins in enumerate(body_block.instructions):
            ins_id = id(ins)
            if ins_id in slice_store_set:
                out_ptr, out_len, _, val_reg = ins.operands
                if out_ptr in loop_defined_all or out_len in loop_defined_all:
                    return None
                for prev_pos in range(pos):
                    prev_ins = body_block.instructions[prev_pos]
                    if (
                        prev_ins.opcode is IROpcode.SLICE_LOAD
                        and prev_ins.operands[0] == out_ptr
                        and prev_ins.result is not None
                        and prev_ins.result not in expr_cache
                    ):
                        needed = any(
                            r == prev_ins.result
                            for tail_ins in body_block.instructions[pos + 1 :]
                            for r in tail_ins.operands
                        )
                        if needed:
                            if lower_vec_expr(prev_ins.result) is None:
                                return None
                vval = lower_vec_expr(val_reg, pos)
                if unsupported or vval is None:
                    return None
                if record_metadata:
                    output_slices[out_ptr] = out_len
                target_insns.append(IRInstruction(
                    store_op,
                    operands=(out_ptr, out_len, idx_val_reg, vval),
                    location=loc,
                    reference_target=IRType.F64,
                    reference_mutable=True,
                    reference_is_slice=True,
                    bounds_proven=True,
                ))
                latest_stored_slice[out_ptr] = vval
            elif ins_id in red_by_ins_id:
                spec = red_by_ins_id[ins_id]
                term_mul = match_fma_operands(spec.term_reg) if use_reassoc_reduction else None
                if use_reassoc_reduction and term_mul is not None:
                    va = lower_vec_expr(term_mul[0], pos)
                    vb = lower_vec_expr(term_mul[1], pos)
                    if unsupported or va is None or vb is None:
                        return None
                    vec_mem_idx = (
                        acc_mem_overrides[spec.acc_mem]
                        if acc_mem_overrides is not None and spec.acc_mem in acc_mem_overrides
                        else alloc_vec_mem(vec_type)
                    )
                    local_reassoc_mems.append((spec, vec_mem_idx))
                    vb_acc = alloc_reg(vec_type, loc)
                    vb_next = alloc_reg(vec_type, loc)
                    target_insns.extend((
                        IRInstruction(IROpcode.LOAD, result=vb_acc, operands=(idx_addr_reg,), memory=vec_mem_idx, location=loc),
                        IRInstruction(IROpcode.VEC_FMA_F64X4, result=vb_next, operands=(va, vb, vb_acc), location=loc),
                        IRInstruction(IROpcode.STORE, operands=(idx_addr_reg, vb_next), memory=vec_mem_idx, location=loc),
                    ))
                    fma_used = True
                else:
                    vterm = lower_vec_expr(spec.term_reg, pos)
                    if unsupported or vterm is None:
                        return None
                    if use_reassoc_reduction:
                        vec_mem_idx = (
                            acc_mem_overrides[spec.acc_mem]
                            if acc_mem_overrides is not None and spec.acc_mem in acc_mem_overrides
                            else alloc_vec_mem(vec_type)
                        )
                        local_reassoc_mems.append((spec, vec_mem_idx))
                        vb_acc = alloc_reg(vec_type, loc)
                        vb_next = alloc_reg(vec_type, loc)
                        target_insns.extend((
                            IRInstruction(IROpcode.LOAD, result=vb_acc, operands=(idx_addr_reg,), memory=vec_mem_idx, location=loc),
                            IRInstruction(add_op, result=vb_next, operands=(vb_acc, vterm), location=loc),
                            IRInstruction(IROpcode.STORE, operands=(idx_addr_reg, vb_next), memory=vec_mem_idx, location=loc),
                        ))
                    else:
                        assert use_ordered_reduction
                        ord_acc = alloc_reg(IRType.F64, loc)
                        ord_next = alloc_reg(IRType.F64, loc)
                        target_insns.extend((
                            IRInstruction(IROpcode.LOAD, result=ord_acc, operands=(idx_addr_reg,), memory=spec.acc_mem, location=loc),
                            IRInstruction(ordered_add_op, result=ord_next, operands=(ord_acc, vterm), location=loc),
                            IRInstruction(IROpcode.STORE, operands=(idx_addr_reg, ord_next), memory=spec.acc_mem, location=loc),
                        ))
        return local_reassoc_mems

    reassoc_vec_mems = lower_lane_group(vec_insns, vec_i_val, vec_i_addr, record_metadata=True)
    if reassoc_vec_mems is None:
        return None

    # Step induction variable: mem_i = mem_i + lanes; jump vec_header
    vec_header_name = f"{tier_prefix}_header_{loop_header}"
    vec_body_name = f"{tier_prefix}_body_{loop_header}"
    vec_pre_name = f"{tier_prefix}_pre_{loop_header}"

    c_step = alloc_reg(IRType.I64, loc)
    i_next = alloc_reg(IRType.I64, loc)
    vec_insns.extend((
        IRInstruction(IROpcode.CONST, result=c_step, immediate=lanes, location=loc),
        IRInstruction(IROpcode.ADD, result=i_next, operands=(vec_i_val, c_step), location=loc),
        IRInstruction(IROpcode.STORE, operands=(vec_i_addr, i_next), memory=mem_i, location=loc),
        IRInstruction(IROpcode.JUMP, targets=(vec_header_name,), location=loc),
    ))

    # For pure reassociative single-accumulator AVX2 reductions, prepend a 4-way
    # unrolled loop (16 elements/iter, 4 independent YMM accumulators) to break
    # the single-chain 5-cycle vfmadd231pd/vaddpd loop-carried latency dependency.
    has_non_red_scalar_store = any(
        ins.opcode in {IROpcode.STORE, IROpcode.REFERENCE_STORE}
        and ins.memory not in ({mem_i} | {s.acc_mem for s in reductions})
        for ins in body_block.instructions
    )
    # Respect the 512-vreg HP-02 cost-model headroom (~45-55 vregs for 4x unrolling + later loops)
    can_unroll_4x = (
        lanes == 4
        and use_reassoc_reduction
        and not slice_stores
        and not has_non_red_scalar_store
        and len(reassoc_vec_mems) == 1
        and len(value_types) <= 320
    )
    extra_unroll_mems: list[int] = []
    unroll_blocks: list[IRBasicBlock] = []
    preloop_jump_target = vec_header_name
    preloop_extra_insns: list[IRInstruction] = []
    if can_unroll_4x:
        primary_spec, primary_vec_mem = reassoc_vec_mems[0]
        extra_unroll_mems = [alloc_vec_mem(vec_type) for _ in range(3)]
        lane_mems = [primary_vec_mem, *extra_unroll_mems]

        u_header_name = f"vec4u_header_{loop_header}"
        u_header_f0 = f"{u_header_name}_f0"
        u_header_f1 = f"{u_header_name}_f1"
        u_body_name = f"vec4u_body_{loop_header}"
        u_exit_name = f"vec4u_exit_{loop_header}"

        u_c15 = alloc_reg(IRType.I64, loc)
        u_limit_reg = alloc_reg(IRType.I64, loc)
        preloop_extra_insns.extend((
            IRInstruction(IROpcode.CONST, result=u_c15, immediate=15, location=loc),
            IRInstruction(IROpcode.NUMERIC_DIFFERENCE, result=u_limit_reg, operands=(bound_reg, u_c15), location=loc),
        ))
        preloop_jump_target = u_header_name

        uh_a0 = alloc_reg(IRType.I64, loc)
        uh_i = alloc_reg(IRType.I64, loc)
        uh_cond = alloc_reg(IRType.TRIT, loc)
        unroll_blocks.append(IRBasicBlock(
            name=u_header_name,
            instructions=(
                IRInstruction(IROpcode.CONST, result=uh_a0, immediate=0, location=loc),
                IRInstruction(IROpcode.LOAD, result=uh_i, operands=(uh_a0,), memory=mem_i, location=loc),
                IRInstruction(IROpcode.RELATE, result=uh_cond, operands=(uh_i, u_limit_reg), immediate=2, location=loc),
                IRInstruction(IROpcode.BRANCH3, operands=(uh_cond,), targets=(u_body_name, u_header_f0, u_header_f1), location=loc),
            ),
        ))
        for f_name in (u_header_f0, u_header_f1):
            unroll_blocks.append(IRBasicBlock(
                name=f_name,
                instructions=(IRInstruction(IROpcode.JUMP, targets=(u_exit_name,), location=loc),),
            ))

        ub_a0 = alloc_reg(IRType.I64, loc)
        ub_i0 = alloc_reg(IRType.I64, loc)
        u_insns: list[IRInstruction] = [
            IRInstruction(IROpcode.CONST, result=ub_a0, immediate=0, location=loc),
            IRInstruction(IROpcode.LOAD, result=ub_i0, operands=(ub_a0,), memory=mem_i, location=loc),
        ]
        for k in range(4):
            if k == 0:
                u_idx_k = ub_i0
            else:
                u_off = alloc_reg(IRType.I64, loc)
                u_idx_k = alloc_reg(IRType.I64, loc)
                u_insns.append(IRInstruction(IROpcode.CONST, result=u_off, immediate=4 * k, location=loc))
                u_insns.append(IRInstruction(IROpcode.ADD, result=u_idx_k, operands=(ub_i0, u_off), location=loc))
            if lower_lane_group(
                u_insns,
                u_idx_k,
                ub_a0,
                acc_mem_overrides={primary_spec.acc_mem: lane_mems[k]},
                record_metadata=False,
            ) is None:
                return None
        u_c16 = alloc_reg(IRType.I64, loc)
        u_inext = alloc_reg(IRType.I64, loc)
        u_insns.extend((
            IRInstruction(IROpcode.CONST, result=u_c16, immediate=16, location=loc),
            IRInstruction(IROpcode.ADD, result=u_inext, operands=(ub_i0, u_c16), location=loc),
            IRInstruction(IROpcode.STORE, operands=(ub_a0, u_inext), memory=mem_i, location=loc),
            IRInstruction(IROpcode.JUMP, targets=(u_header_name,), location=loc),
        ))
        unroll_blocks.append(IRBasicBlock(name=u_body_name, instructions=tuple(u_insns)))

        ue_a0 = alloc_reg(IRType.I64, loc)
        ue_v0 = alloc_reg(vec_type, loc)
        ue_v1 = alloc_reg(vec_type, loc)
        ue_v2 = alloc_reg(vec_type, loc)
        ue_v3 = alloc_reg(vec_type, loc)
        ue_v01 = alloc_reg(vec_type, loc)
        ue_v23 = alloc_reg(vec_type, loc)
        ue_tot = alloc_reg(vec_type, loc)
        unroll_blocks.append(IRBasicBlock(
            name=u_exit_name,
            instructions=(
                IRInstruction(IROpcode.CONST, result=ue_a0, immediate=0, location=loc),
                IRInstruction(IROpcode.LOAD, result=ue_v0, operands=(ue_a0,), memory=lane_mems[0], location=loc),
                IRInstruction(IROpcode.LOAD, result=ue_v1, operands=(ue_a0,), memory=lane_mems[1], location=loc),
                IRInstruction(IROpcode.LOAD, result=ue_v2, operands=(ue_a0,), memory=lane_mems[2], location=loc),
                IRInstruction(IROpcode.LOAD, result=ue_v3, operands=(ue_a0,), memory=lane_mems[3], location=loc),
                IRInstruction(add_op, result=ue_v01, operands=(ue_v0, ue_v1), location=loc),
                IRInstruction(add_op, result=ue_v23, operands=(ue_v2, ue_v3), location=loc),
                IRInstruction(add_op, result=ue_tot, operands=(ue_v01, ue_v23), location=loc),
                IRInstruction(IROpcode.STORE, operands=(ue_a0, ue_tot), memory=primary_vec_mem, location=loc),
                IRInstruction(IROpcode.JUMP, targets=(vec_header_name,), location=loc),
            ),
        ))

    extra_blocks: list[IRBasicBlock] = [*unroll_blocks]
    if reassoc_vec_mems:
        vec_init_name = f"{tier_prefix}_init_{loop_header}"
        vec_reduce_name = f"{tier_prefix}_reduce_{loop_header}"
        post_guard_target = vec_init_name
        vec_header_false_target = vec_reduce_name

        vi_c0f = alloc_reg(IRType.F64, loc)
        vi_v0 = alloc_reg(vec_type, loc)
        vi_a0 = alloc_reg(IRType.I64, loc)
        init_insns: list[IRInstruction] = [
            IRInstruction(IROpcode.CONST, result=vi_c0f, immediate=0.0, location=loc),
            IRInstruction(splat_op, result=vi_v0, operands=(vi_c0f,), location=loc),
            IRInstruction(IROpcode.CONST, result=vi_a0, immediate=0, location=loc),
        ]
        for _, vec_mem_idx in reassoc_vec_mems:
            init_insns.append(IRInstruction(IROpcode.STORE, operands=(vi_a0, vi_v0), memory=vec_mem_idx, location=loc))
        for vec_mem_idx in extra_unroll_mems:
            init_insns.append(IRInstruction(IROpcode.STORE, operands=(vi_a0, vi_v0), memory=vec_mem_idx, location=loc))
        init_insns.append(IRInstruction(IROpcode.JUMP, targets=(f"{tier_prefix}_preloop_{loop_header}",), location=loc))
        extra_blocks.append(IRBasicBlock(name=vec_init_name, instructions=tuple(init_insns)))

        vr_a0 = alloc_reg(IRType.I64, loc)
        red_insns: list[IRInstruction] = [
            IRInstruction(IROpcode.CONST, result=vr_a0, immediate=0, location=loc),
        ]
        reduced_lanes: list[tuple[_ScalarReductionSpec, int]] = []
        for spec, vec_mem_idx in reassoc_vec_mems:
            vr_vec = alloc_reg(vec_type, loc)
            vr_lane = alloc_reg(IRType.F64, loc)
            red_insns.append(IRInstruction(IROpcode.LOAD, result=vr_vec, operands=(vr_a0,), memory=vec_mem_idx, location=loc))
            red_insns.append(IRInstruction(reduce_op, result=vr_lane, operands=(vr_vec,), location=loc))
            reduced_lanes.append((spec, vr_lane))
        if lanes == 4:
            red_insns.append(IRInstruction(IROpcode.VEC_ZEROUPPER, location=loc))
        for spec, vr_lane in reduced_lanes:
            vr_acc = alloc_reg(IRType.F64, loc)
            vr_sum = alloc_reg(IRType.F64, loc)
            red_insns.extend((
                IRInstruction(IROpcode.LOAD, result=vr_acc, operands=(vr_a0,), memory=spec.acc_mem, location=loc),
                IRInstruction(IROpcode.ADD, result=vr_sum, operands=(vr_acc, vr_lane), location=loc),
                IRInstruction(IROpcode.STORE, operands=(vr_a0, vr_sum), memory=spec.acc_mem, location=loc),
            ))
        red_insns.append(IRInstruction(IROpcode.JUMP, targets=(scalar_entry_target,), location=loc))
        extra_blocks.append(IRBasicBlock(name=vec_reduce_name, instructions=tuple(red_insns)))
    else:
        post_guard_target = f"{tier_prefix}_preloop_{loop_header}"
        if lanes == 4:
            vec_exit_name = f"{tier_prefix}_exit_{loop_header}"
            vec_header_false_target = vec_exit_name
            extra_blocks.append(IRBasicBlock(
                name=vec_exit_name,
                instructions=(
                    IRInstruction(IROpcode.VEC_ZEROUPPER, location=loc),
                    IRInstruction(IROpcode.JUMP, targets=(scalar_entry_target,), location=loc),
                ),
            ))
        else:
            vec_header_false_target = scalar_entry_target

    vec_preloop_name = f"{tier_prefix}_preloop_{loop_header}"
    vp_c_step = alloc_reg(IRType.I64, loc)
    vec_limit_reg = alloc_reg(IRType.I64, loc)
    extra_blocks.append(IRBasicBlock(
        name=vec_preloop_name,
        instructions=(
            *preloop_splat_insns,
            *preloop_extra_insns,
            IRInstruction(IROpcode.CONST, result=vp_c_step, immediate=lanes - 1, location=loc),
            IRInstruction(IROpcode.NUMERIC_DIFFERENCE, result=vec_limit_reg, operands=(bound_reg, vp_c_step), location=loc),
            IRInstruction(IROpcode.JUMP, targets=(preloop_jump_target,), location=loc),
        ),
    ))

    # Build guards: CPUID + (optional FMA) + i >= 0 + bound <= len + pairwise SLICE_NO_ALIAS
    all_slices: dict[int, int] = dict(output_slices)
    for k, v in input_slices.items():
        all_slices.setdefault(k, v)
    all_lens = list(all_slices.values())

    alias_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    seen_alias_ptrs: set[tuple[int, int]] = set()
    for out_ptr, out_len in output_slices.items():
        for other_ptr, other_len in sorted(all_slices.items()):
            if other_ptr == out_ptr:
                continue
            key = (min(out_ptr, other_ptr), max(out_ptr, other_ptr))
            if key not in seen_alias_ptrs:
                seen_alias_ptrs.add(key)
                alias_pairs.append(((out_ptr, out_len), (other_ptr, other_len)))

    guard_checks: list[tuple[str, tuple[IRInstruction, ...], int, str]] = []
    cpu_reg = alloc_reg(IRType.TRIT, loc)
    guard_checks.append((
        vec_pre_name,
        (IRInstruction(cpu_op, result=cpu_reg, location=loc),),
        cpu_reg,
        scalar_entry_target if lanes == 4 else guard_fail_target,
    ))
    if lanes == 4 and fma_used:
        fma_reg = alloc_reg(IRType.TRIT, loc)
        guard_checks.append((
            f"{tier_prefix}_fma_{loop_header}",
            (IRInstruction(IROpcode.VEC_CPU_HAS_FMA, result=fma_reg, location=loc),),
            fma_reg,
            scalar_entry_target,
        ))
    g_i_addr = alloc_reg(IRType.I64, loc)
    g_i_val = alloc_reg(IRType.I64, loc)
    g_c0 = alloc_reg(IRType.I64, loc)
    g_i_ge0 = alloc_reg(IRType.TRIT, loc)
    guard_checks.append((
        f"{tier_prefix}_bnd_i_{loop_header}",
        (
            IRInstruction(IROpcode.CONST, result=g_i_addr, immediate=0, location=loc),
            IRInstruction(IROpcode.LOAD, result=g_i_val, operands=(g_i_addr,), memory=mem_i, location=loc),
            IRInstruction(IROpcode.CONST, result=g_c0, immediate=0, location=loc),
            IRInstruction(IROpcode.RELATE, result=g_i_ge0, operands=(g_i_val, g_c0), immediate=5, location=loc),
        ),
        g_i_ge0,
        guard_fail_target,
    ))
    g_c_lanes = alloc_reg(IRType.I64, loc)
    g_bnd_lanes = alloc_reg(IRType.TRIT, loc)
    guard_checks.append((
        f"{tier_prefix}_bnd_n_{loop_header}",
        (
            IRInstruction(IROpcode.CONST, result=g_c_lanes, immediate=lanes, location=loc),
            IRInstruction(IROpcode.RELATE, result=g_bnd_lanes, operands=(bound_reg, g_c_lanes), immediate=5, location=loc),
        ),
        g_bnd_lanes,
        scalar_entry_target if lanes == 4 else guard_fail_target,
    ))
    for l_idx, s_len in enumerate(dict.fromkeys(all_lens)):
        bnd_reg = alloc_reg(IRType.TRIT, loc)
        guard_checks.append((
            f"{tier_prefix}_bnd_{l_idx}_{loop_header}",
            (IRInstruction(IROpcode.RELATE, result=bnd_reg, operands=(bound_reg, s_len), immediate=3, location=loc),),
            bnd_reg,
            guard_fail_target,
        ))
    for idx_alias, ((p_a, l_a), (p_b, l_b)) in enumerate(alias_pairs):
        alias_reg = alloc_reg(IRType.TRIT, loc)
        guard_checks.append((
            f"{tier_prefix}_alias_{idx_alias}_{loop_header}",
            (IRInstruction(IROpcode.SLICE_NO_ALIAS, result=alias_reg, operands=(p_a, l_a, p_b, l_b), location=loc),),
            alias_reg,
            guard_fail_target,
        ))

    pre_blocks: list[IRBasicBlock] = []
    shared_fails: dict[str, tuple[str, str]] = {}
    fail_blocks: list[IRBasicBlock] = []
    for g_idx, (blk_name, check_insns, cond_r, on_fail_target) in enumerate(guard_checks):
        next_blk = guard_checks[g_idx + 1][0] if g_idx + 1 < len(guard_checks) else post_guard_target
        if on_fail_target not in shared_fails:
            f_idx = len(shared_fails)
            exit0 = f"{tier_prefix}_fail_{f_idx}_{loop_header}_f0"
            exit1 = f"{tier_prefix}_fail_{f_idx}_{loop_header}_f1"
            shared_fails[on_fail_target] = (exit0, exit1)
            fail_blocks.append(IRBasicBlock(name=exit0, instructions=(IRInstruction(IROpcode.JUMP, targets=(on_fail_target,), location=loc),)))
            fail_blocks.append(IRBasicBlock(name=exit1, instructions=(IRInstruction(IROpcode.JUMP, targets=(on_fail_target,), location=loc),)))
        else:
            exit0, exit1 = shared_fails[on_fail_target]
        pre_blocks.append(IRBasicBlock(
            name=blk_name,
            instructions=(
                *check_insns,
                IRInstruction(
                    IROpcode.BRANCH3,
                    operands=(cond_r,),
                    targets=(next_blk, exit0, exit1),
                    location=loc,
                ),
            ),
        ))
    pre_blocks.extend(fail_blocks)

    vh_addr = alloc_reg(IRType.I64, loc)
    vh_i = alloc_reg(IRType.I64, loc)
    vh_cond = alloc_reg(IRType.TRIT, loc)
    vh_exit0 = f"{vec_header_name}_f0"
    vh_exit1 = f"{vec_header_name}_f1"
    vec_header_block = IRBasicBlock(
        name=vec_header_name,
        instructions=(
            IRInstruction(IROpcode.CONST, result=vh_addr, immediate=0, location=loc),
            IRInstruction(IROpcode.LOAD, result=vh_i, operands=(vh_addr,), memory=mem_i, location=loc),
            IRInstruction(IROpcode.RELATE, result=vh_cond, operands=(vh_i, vec_limit_reg), immediate=2, location=loc),
            IRInstruction(IROpcode.BRANCH3, operands=(vh_cond,), targets=(vec_body_name, vh_exit0, vh_exit1), location=loc),
        ),
    )
    vh_exit0_blk = IRBasicBlock(name=vh_exit0, instructions=(IRInstruction(IROpcode.JUMP, targets=(vec_header_false_target,), location=loc),))
    vh_exit1_blk = IRBasicBlock(name=vh_exit1, instructions=(IRInstruction(IROpcode.JUMP, targets=(vec_header_false_target,), location=loc),))
    vec_body_block = IRBasicBlock(name=vec_body_name, instructions=tuple(vec_insns))

    return vec_pre_name, [*pre_blocks, vec_header_block, vh_exit0_blk, vh_exit1_blk, vec_body_block, *extra_blocks]


def auto_vectorize_function(
    function: IRFunction,
    *,
    allow_fp_reassociation: bool = False,
    enable_avx2: bool = False,
) -> tuple[IRFunction, AutoVectorizationReport]:
    """Identify eligible scalar F64 while-loops and transform them to AVX2/SSE2 + scalar remainder."""
    default_width = 4 if enable_avx2 else 2
    default_isa = "AVX2" if enable_avx2 else "SSE2"
    analysis = analyze_loop_facts(function)
    if not analysis.loops:
        return function, AutoVectorizationReport(
            function_name=function.name,
            attempted=0,
            applied=0,
            vector_width=default_width,
            vector_isa=default_isa,
            vector_loop_count=0,
            scalar_remainder=True,
            reject_reasons=(),
            loops=(),
        )

    blocks_by_name = {b.name: b for b in function.blocks}
    predecessors: dict[str, list[str]] = {b.name: [] for b in function.blocks}
    for b in function.blocks:
        if b.instructions:
            term = b.instructions[-1]
            for tgt in term.targets:
                if tgt in predecessors:
                    predecessors[tgt].append(b.name)

    next_reg = max((r.index for r in function.registers), default=-1) + 1
    new_registers: list[IRRegister] = list(function.registers)
    next_mem = max((m.index for m in function.memory_objects), default=-1) + 1
    new_memories: list[IRMemoryObject] = list(function.memory_objects)
    mem_objs_by_idx = {m.index: m for m in function.memory_objects}
    global_consts = _global_single_def_constants(function)
    value_types = {r.index: r.type for r in function.registers}

    def alloc_reg(ir_type: IRType, loc: SourceLocation | None = None) -> int:
        nonlocal next_reg
        idx = next_reg
        next_reg += 1
        new_registers.append(IRRegister(index=idx, type=ir_type, location=loc))
        value_types[idx] = ir_type
        return idx

    def alloc_vec_mem(vec_type: IRType) -> int:
        nonlocal next_mem
        idx = next_mem
        next_mem += 1
        new_memories.append(IRMemoryObject(idx, vec_type, 1, True))
        return idx

    updated_blocks: dict[str, IRBasicBlock] = {b.name: b for b in function.blocks}
    inserted_blocks: dict[str, list[IRBasicBlock]] = {}
    records: list[LoopVectorizationRecord] = []
    attempted = 0
    applied = 0
    cascade_sse2_after_avx2 = enable_avx2 and len(analysis.loops) == 1

    def reject(loop_header: str, reason: str) -> None:
        records.append(LoopVectorizationRecord(
            header=loop_header,
            attempted=True,
            applied=False,
            vector_width=default_width,
            vector_isa=default_isa,
            scalar_remainder=True,
            reject_reason=reason,
        ))

    for loop in analysis.loops:
        attempted += 1
        non_header = [name for name in loop.blocks if name != loop.header]
        if len(non_header) != 1:
            reject(loop.header, "MULTI_BLOCK_LOOP_BODY")
            continue

        body_name = non_header[0]
        header_block = updated_blocks[loop.header]
        body_block = updated_blocks[body_name]

        ind = _find_canonical_induction_header(header_block, body_name)
        if ind is None:
            reject(loop.header, "NON_CANONICAL_INDUCTION")
            continue
        mem_i, bound_reg = ind
        loop_defined_all = {
            ins.result
            for bname in loop.blocks
            for ins in updated_blocks[bname].instructions
            if ins.result is not None
        }
        if bound_reg in loop_defined_all:
            reject(loop.header, "LOOP_BOUND_NOT_INVARIANT")
            continue

        step_store = _match_induction_step(body_block, mem_i, global_consts)
        if step_store is None:
            reject(loop.header, "NON_CANONICAL_INDUCTION_STEP")
            continue

        ext_preds = [p for p in predecessors[loop.header] if p not in loop.blocks]
        if len(ext_preds) != 1:
            reject(loop.header, "IRREDUCIBLE_OR_MULTI_PREHEADER")
            continue
        preheader_name = ext_preds[0]
        preheader_block = updated_blocks[preheader_name]
        if not preheader_block.instructions or preheader_block.instructions[-1].opcode is not IROpcode.JUMP:
            reject(loop.header, "PREHEADER_NOT_UNCONDITIONAL_JUMP")
            continue

        if any(ins.opcode is IROpcode.CALL for ins in body_block.instructions):
            reject(loop.header, "CONTAINS_CALL_OR_SIDE_EFFECT")
            continue

        other_stores = [
            ins
            for ins in body_block.instructions
            if ins.opcode in {IROpcode.STORE, IROpcode.REFERENCE_STORE} and ins is not step_store
        ]
        slice_stores = [ins for ins in body_block.instructions if ins.opcode is IROpcode.SLICE_STORE]
        slice_loads = [ins for ins in body_block.instructions if ins.opcode is IROpcode.SLICE_LOAD]
        by_res = {ins.result: ins for ins in body_block.instructions if ins.result is not None}

        if not slice_stores and not other_stores:
            reject(loop.header, "NO_VECTOR_STORE_OR_REDUCTION")
            continue

        if not slice_stores and other_stores:
            has_f64_store = any(
                value_types.get(ins.operands[1]) is IRType.F64
                for ins in other_stores
                if ins.opcode is IROpcode.STORE
            )
            if has_f64_store and not allow_fp_reassociation:
                reject(loop.header, "STRICT_FP_REDUCTION_REASSOCIATION_FORBIDDEN")
                continue

        bad_slice_store = any(
            ss.reference_target is not IRType.F64
            or not _is_load_of_mem(by_res.get(_unwrap_local_move(ss.operands[2], by_res)), mem_i)
            for ss in slice_stores
        )
        bad_slice_load = any(
            sl.reference_target is not IRType.F64
            or not _is_load_of_mem(by_res.get(_unwrap_local_move(sl.operands[2], by_res)), mem_i)
            for sl in slice_loads
        )
        if bad_slice_store or bad_slice_load:
            reject(loop.header, "NON_CONTIGUOUS_OR_NON_F64_MEMORY_ACCESS")
            continue

        reductions: list[_ScalarReductionSpec] = []
        bad_reduction = False
        seen_acc_mems: set[int] = set()
        for acc_store in other_stores:
            spec = _match_f64_reduction(acc_store, body_block, mem_i, by_res, mem_objs_by_idx, global_consts)
            if spec is None or spec.acc_mem in seen_acc_mems:
                bad_reduction = True
                break
            seen_acc_mems.add(spec.acc_mem)
            reductions.append(spec)
        if bad_reduction or (reductions and not slice_loads):
            reject(loop.header, "UNSUPPORTED_SCALAR_STORE_OR_REDUCTION")
            continue

        written_memories = {
            ins.memory
            for ins in body_block.instructions
            if ins.opcode is IROpcode.STORE and ins.memory is not None
        }
        loc = (slice_stores[0] if slice_stores else other_stores[0]).location

        common_kwargs = dict(
            loop_header=loop.header,
            mem_i=mem_i,
            bound_reg=bound_reg,
            body_block=body_block,
            slice_stores=slice_stores,
            reductions=reductions,
            written_memories=written_memories,
            loop_defined_all=loop_defined_all,
            by_res=by_res,
            value_types=value_types,
            allow_fp_reassociation=allow_fp_reassociation,
            loc=loc,
            alloc_reg=alloc_reg,
            alloc_vec_mem=alloc_vec_mem,
        )

        # Snapshot allocation cursor in case lowering fails on an unsupported expression
        saved_reg_count = len(new_registers)
        saved_mem_count = len(new_memories)
        if enable_avx2:
            if cascade_sse2_after_avx2:
                sse2_built = _build_vector_tier_blocks(
                    tier_prefix="vec",
                    lanes=2,
                    scalar_entry_target=loop.header,
                    guard_fail_target=loop.header,
                    **common_kwargs,
                )
                if sse2_built is None:
                    del new_registers[saved_reg_count:]
                    del new_memories[saved_mem_count:]
                    next_reg = max((r.index for r in new_registers), default=-1) + 1
                    next_mem = max((m.index for m in new_memories), default=-1) + 1
                    reject(loop.header, "UNSUPPORTED_LOOP_EXPRESSION")
                    continue
                sse2_entry, sse2_blocks = sse2_built
                avx_built = _build_vector_tier_blocks(
                    tier_prefix="vec4",
                    lanes=4,
                    scalar_entry_target=sse2_entry,
                    guard_fail_target=loop.header,
                    **common_kwargs,
                )
                if avx_built is None:
                    del new_registers[saved_reg_count:]
                    del new_memories[saved_mem_count:]
                    next_reg = max((r.index for r in new_registers), default=-1) + 1
                    next_mem = max((m.index for m in new_memories), default=-1) + 1
                    reject(loop.header, "UNSUPPORTED_LOOP_EXPRESSION")
                    continue
                entry_target, avx_blocks = avx_built
                all_tier_blocks = [*avx_blocks, *sse2_blocks]
            else:
                avx_built = _build_vector_tier_blocks(
                    tier_prefix="vec4",
                    lanes=4,
                    scalar_entry_target=loop.header,
                    guard_fail_target=loop.header,
                    **common_kwargs,
                )
                if avx_built is None:
                    del new_registers[saved_reg_count:]
                    del new_memories[saved_mem_count:]
                    next_reg = max((r.index for r in new_registers), default=-1) + 1
                    next_mem = max((m.index for m in new_memories), default=-1) + 1
                    reject(loop.header, "UNSUPPORTED_LOOP_EXPRESSION")
                    continue
                entry_target, all_tier_blocks = avx_built
            out_width, out_isa = 4, "AVX2"
        else:
            sse2_built = _build_vector_tier_blocks(
                tier_prefix="vec",
                lanes=2,
                scalar_entry_target=loop.header,
                guard_fail_target=loop.header,
                **common_kwargs,
            )
            if sse2_built is None:
                del new_registers[saved_reg_count:]
                del new_memories[saved_mem_count:]
                next_reg = max((r.index for r in new_registers), default=-1) + 1
                next_mem = max((m.index for m in new_memories), default=-1) + 1
                reject(loop.header, "UNSUPPORTED_LOOP_EXPRESSION")
                continue
            entry_target, all_tier_blocks = sse2_built
            out_width, out_isa = 2, "SSE2"

        old_preheader = updated_blocks[preheader_name]
        old_jump = old_preheader.instructions[-1]
        updated_blocks[preheader_name] = replace(
            old_preheader,
            instructions=(
                *old_preheader.instructions[:-1],
                replace(old_jump, targets=(entry_target,)),
            ),
        )
        inserted_blocks[preheader_name] = all_tier_blocks
        applied += 1
        if slice_stores and reductions:
            pattern_label = f"MIXED_MULTI_STORE_REDUCTION_F64X{out_width}" if len(slice_stores) > 1 else f"MIXED_ELEMENTWISE_REDUCTION_F64X{out_width}"
        elif len(slice_stores) > 1:
            pattern_label = f"MULTI_STORE_F64X{out_width}"
        elif slice_stores:
            pattern_label = f"ELEMENTWISE_F64X{out_width}"
        else:
            pattern_label = f"REDUCTION_F64X{out_width}"
        records.append(LoopVectorizationRecord(
            header=loop.header,
            attempted=True,
            applied=True,
            vector_width=out_width,
            vector_isa=out_isa,
            scalar_remainder=True,
            pattern=pattern_label,
        ))

    if applied == 0:
        reject_reasons = tuple(r.reject_reason for r in records if r.reject_reason)
        return function, AutoVectorizationReport(
            function_name=function.name,
            attempted=attempted,
            applied=0,
            vector_width=default_width,
            vector_isa=default_isa,
            vector_loop_count=0,
            scalar_remainder=True,
            reject_reasons=reject_reasons,
            loops=tuple(records),
        )

    final_blocks: list[IRBasicBlock] = []
    for b in function.blocks:
        final_blocks.append(updated_blocks[b.name])
        if b.name in inserted_blocks:
            final_blocks.extend(inserted_blocks[b.name])

    reject_reasons = tuple(r.reject_reason for r in records if r.reject_reason)
    new_fn = replace(
        function,
        registers=tuple(new_registers),
        memory_objects=tuple(new_memories),
        blocks=tuple(final_blocks),
    )
    return new_fn, AutoVectorizationReport(
        function_name=function.name,
        attempted=attempted,
        applied=applied,
        vector_width=default_width,
        vector_isa=default_isa,
        vector_loop_count=applied,
        scalar_remainder=True,
        reject_reasons=reject_reasons,
        loops=tuple(records),
    )
