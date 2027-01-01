"""Static S3 IR Mathematical Structure Recognizer for Predictive Compute V2.

Analyzes real S3 IR functions (reusing ControlFlowGraph, DominatorTree,
discover_loop_info, instruction_memory_effect, and AliasAnalysis) to identify
provably pure bounded scalar affine, coupled linear, and coupled affine loop
recurrences while cleanly rejecting side effects, memory aliasing, internal
branching, non-affine arithmetic, and floating-point loops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .alias_analysis import AliasAnalysis
from .cfg import ControlFlowGraph
from .dominance import DominatorTree
from .ir import IRBasicBlock, IRFunction, IRInstruction, IRModule, IROpcode, IRType
from .memory_effects import MemoryEffect, instruction_memory_effect
from .predictive_math_ir import (
    ArithmeticDomain,
    MathOptIR,
    MathematicalOptimizationPlan,
    ParamExpr,
    build_math_opt_plan,
    canonicalize_arithmetic_domain,
)
from .ssa_optimizer.loops import LoopInfo, discover_loop_info


class PatternClass:
    SCALAR_AFFINE_RECURRENCE = "SCALAR_AFFINE_RECURRENCE"
    COUPLED_LINEAR_SYSTEM = "COUPLED_LINEAR_SYSTEM"
    COUPLED_AFFINE_SYSTEM = "COUPLED_AFFINE_SYSTEM"
    REJECTED_NON_AFFINE = "REJECTED_NON_AFFINE"
    REJECTED_SIDE_EFFECTS = "REJECTED_SIDE_EFFECTS"
    REJECTED_ALIASING = "REJECTED_ALIASING"
    REJECTED_FLOATING_POINT = "REJECTED_FLOATING_POINT"
    REJECTED_UNBOUNDED_CONTROL_FLOW = "REJECTED_UNBOUNDED_CONTROL_FLOW"


@dataclass(frozen=True, slots=True)
class _SymLin:
    """Affine form in loop state memories with ParamExpr coefficients."""

    state_coeffs: dict[int, ParamExpr]
    bias: ParamExpr

    def is_pure_param_expr(self) -> bool:
        return len(self.state_coeffs) == 0


@dataclass(frozen=True, slots=True)
class _SymDiv:
    num: "_SymVal"
    den: "_SymVal"


@dataclass(frozen=True, slots=True)
class _SymMod:
    inner: _SymLin
    modulus: ParamExpr


@dataclass(frozen=True, slots=True)
class _SymNonAffine:
    reason: str


_SymVal = _SymLin | _SymDiv | _SymMod | _SymNonAffine


@dataclass(frozen=True, slots=True)
class RecognizerResult:
    """Structured V2 analysis summary of one S3 IR loop."""

    function_name: str
    loop_header: str
    pattern_class: str
    recognized: bool
    state_variables: tuple[str, ...] = ()
    state_memories: tuple[int, ...] = ()
    initial_state_exprs: tuple[ParamExpr, ...] = ()
    transition_matrix: tuple[tuple[ParamExpr, ...], ...] = ()
    affine_bias: tuple[ParamExpr, ...] = ()
    induction_memory: int | None = None
    induction_initial_expr: ParamExpr | None = None
    induction_step: int | None = None
    trip_count_bound_expr: ParamExpr | None = None
    trip_count_inclusive: bool = False
    iteration_count_formula: str | None = None
    output_memory: int | None = None
    output_state_index: int | None = None
    output_memories: tuple[int, ...] = ()
    output_state_indices: tuple[int | None, ...] = ()
    unreduced_induction_state_index: int | None = None
    loop_kind: str = "while"
    math_opt_plan: MathematicalOptimizationPlan | None = None
    arithmetic_domain: str = ArithmeticDomain.MIXED_OR_UNKNOWN
    modulus_expr: ParamExpr | None = None
    overflow_semantics: str = "CHECKED_SIGNED_I64"
    proof_obligations_required: tuple[str, ...] = ()
    side_effect_analysis: dict[str, Any] = field(default_factory=dict)
    alias_analysis: dict[str, Any] = field(default_factory=dict)
    cost_model_features: dict[str, Any] = field(default_factory=dict)
    specialization: str | None = None
    rejection_reason: str | None = None
    param_register_names: dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_name": self.function_name,
            "loop_header": self.loop_header,
            "pattern_class": self.pattern_class,
            "recognized": self.recognized,
            "state_variables": list(self.state_variables),
            "state_memories": list(self.state_memories),
            "initial_state_exprs": [e.to_dict(self.param_register_names) for e in self.initial_state_exprs],
            "transition_matrix": [
                [cell.to_dict(self.param_register_names) for cell in row]
                for row in self.transition_matrix
            ],
            "affine_bias": [e.to_dict(self.param_register_names) for e in self.affine_bias],
            "induction_memory": self.induction_memory,
            "induction_initial_expr": (
                self.induction_initial_expr.to_dict(self.param_register_names)
                if self.induction_initial_expr is not None
                else None
            ),
            "induction_step": self.induction_step,
            "trip_count_bound_expr": (
                self.trip_count_bound_expr.to_dict(self.param_register_names)
                if self.trip_count_bound_expr is not None
                else None
            ),
            "trip_count_inclusive": self.trip_count_inclusive,
            "iteration_count_formula": self.iteration_count_formula,
            "output_memory": self.output_memory,
            "output_state_index": self.output_state_index,
            "output_memories": list(self.output_memories),
            "output_state_indices": list(self.output_state_indices),
            "unreduced_induction_state_index": self.unreduced_induction_state_index,
            "loop_kind": self.loop_kind,
            "math_opt_plan": self.math_opt_plan.to_dict() if self.math_opt_plan is not None else None,
            "arithmetic_domain": self.arithmetic_domain,
            "modulus_expr": (
                self.modulus_expr.to_dict(self.param_register_names)
                if self.modulus_expr is not None
                else None
            ),
            "overflow_semantics": self.overflow_semantics,
            "proof_obligations_required": list(self.proof_obligations_required),
            "side_effect_analysis": self.side_effect_analysis,
            "alias_analysis": self.alias_analysis,
            "cost_model_features": self.cost_model_features,
            "specialization": self.specialization,
            "rejection_reason": self.rejection_reason,
        }


def _zero_lin() -> _SymLin:
    return _SymLin(state_coeffs={}, bias=ParamExpr(0, ()))


def _add_lin(a: _SymLin, b: _SymLin) -> _SymLin:
    merged: dict[int, ParamExpr] = dict(a.state_coeffs)
    for m, coeff in b.state_coeffs.items():
        if m in merged:
            nc = merged[m].add(coeff)
            if nc.const == 0 and not nc.param_coeffs:
                merged.pop(m)
            else:
                merged[m] = nc
        else:
            merged[m] = coeff
    return _SymLin(state_coeffs=merged, bias=a.bias.add(b.bias))


def _neg_lin(a: _SymLin) -> _SymLin:
    return _SymLin(
        state_coeffs={m: c.neg() for m, c in a.state_coeffs.items()},
        bias=a.bias.neg(),
    )


def _mul_lin(a: _SymVal, b: _SymVal) -> _SymVal:
    if isinstance(a, _SymNonAffine):
        return a
    if isinstance(b, _SymNonAffine):
        return b
    if isinstance(a, _SymDiv) or isinstance(b, _SymDiv):
        # Preserve exact `(num / den) * den` for structural modulo simplification
        if isinstance(a, _SymDiv) and a.den == b:
            return _SymDiv(num=_SymNonAffine("__exact_quot_mul__:" + repr((a.num, a.den))), den=a.den)
        if isinstance(b, _SymDiv) and b.den == a:
            return _SymDiv(num=_SymNonAffine("__exact_quot_mul__:" + repr((b.num, b.den))), den=b.den)
        return _SymNonAffine("nonlinear_division_product")
    if isinstance(a, _SymMod) or isinstance(b, _SymMod):
        return _SymNonAffine("arithmetic_after_modulo")
    # Both _SymLin
    if a.is_pure_param_expr() and b.is_pure_param_expr():
        if a.bias.is_constant():
            return _SymLin(state_coeffs={}, bias=b.bias.scale_int(a.bias.const))
        if b.bias.is_constant():
            return _SymLin(state_coeffs={}, bias=a.bias.scale_int(b.bias.const))
        return _SymNonAffine("nonlinear_param_param_product")
    if a.is_pure_param_expr():
        factor = a.bias
        if factor.is_constant():
            c = factor.const
            if c == 0:
                return _zero_lin()
            return _SymLin(
                state_coeffs={m: sc.scale_int(c) for m, sc in b.state_coeffs.items()},
                bias=b.bias.scale_int(c),
            )
        if b.bias.is_constant() and all(sc.is_constant() for sc in b.state_coeffs.values()):
            # factor * (c * state + d) -> ParamExpr coefficients and bias!
            return _SymLin(
                state_coeffs={m: factor.scale_int(sc.const) for m, sc in b.state_coeffs.items()},
                bias=factor.scale_int(b.bias.const),
            )
        return _SymNonAffine("bilinear_param_state_product")
    if b.is_pure_param_expr():
        return _mul_lin(b, a)
    return _SymNonAffine("nonlinear_state_state_product")


def _extract_condition(
    function: IRFunction,
    loop: LoopInfo,
    blocks: dict[str, IRBasicBlock],
) -> tuple[int, _SymVal | None, bool, set[str], int | None, str | None]:
    """Identify condition memory, upper bound expression, inclusive flag, condition blocks, and scratch trit memory.

    Returns (ind_mem, bound_reg, is_inclusive, condition_blocks, scratch_trit_mem, error_reason).
    """
    header = blocks[loop.header]
    if not header.instructions:
        return -1, None, False, set(), None, "empty_loop_header"
    term = header.instructions[-1]
    if term.opcode is not IROpcode.BRANCH3 or len(term.operands) != 1 or len(term.targets) != 3:
        return -1, None, False, set(), None, "non_branch3_loop_header"

    defs = {ins.result: ins for ins in header.instructions if ins.result is not None}
    cond_op = defs.get(term.operands[0])
    if cond_op is None:
        return -1, None, False, set(), None, "header_condition_not_local"

    # Case 1 (O1): relate(load(i), bound) with immediate 2 (<) or 3 (<=)
    if cond_op.opcode is IROpcode.RELATE and len(cond_op.operands) == 2:
        rel_kind = cond_op.immediate
        if rel_kind not in (2, 3):
            return -1, None, False, set(), None, f"unsupported_relation_{rel_kind}"
        load_ins = defs.get(cond_op.operands[0])
        if load_ins is None or load_ins.opcode is not IROpcode.LOAD or load_ins.memory is None:
            return -1, None, False, set(), None, "condition_lhs_not_induction_load"
        return load_ins.memory, cond_op.operands[1], rel_kind == 3, {loop.header}, None, None

    # Case 2: compare(load(i), bound) -> either _lower_for (t_neg inside loop, t_zero/t_pos outside)
    # or O0 rel_neg/rel_zero/rel_pos -> rel_cont -> branch3
    if cond_op.opcode is IROpcode.COMPARE and len(cond_op.operands) == 2:
        load_ins = defs.get(cond_op.operands[0])
        if load_ins is None or load_ins.opcode is not IROpcode.LOAD or load_ins.memory is None:
            return -1, None, False, set(), None, "condition_lhs_not_induction_load"
        t_neg, t_zero, t_pos = term.targets
        if t_neg in loop.blocks and t_zero not in loop.blocks and t_pos not in loop.blocks:
            return load_ins.memory, cond_op.operands[1], False, {loop.header}, None, None
        if not ({t_neg, t_zero, t_pos} <= loop.blocks):
            return -1, None, False, set(), None, "compare_targets_outside_loop"
        b_neg, b_zero, b_pos = blocks[t_neg], blocks[t_zero], blocks[t_pos]

        def _stored_trit(blk: IRBasicBlock) -> tuple[int, int, str] | None:
            bdefs = {ins.result: ins for ins in blk.instructions if ins.result is not None}
            stores = [ins for ins in blk.instructions if ins.opcode is IROpcode.STORE]
            if len(stores) != 1 or stores[0].memory is None:
                return None
            val_ins = bdefs.get(stores[0].operands[1])
            if val_ins is None or val_ins.opcode is not IROpcode.CONST or not isinstance(val_ins.immediate, int):
                return None
            if not blk.instructions or blk.instructions[-1].opcode is not IROpcode.JUMP or len(blk.instructions[-1].targets) != 1:
                return None
            return stores[0].memory, int(val_ins.immediate), blk.instructions[-1].targets[0]

        s_neg = _stored_trit(b_neg)
        s_zero = _stored_trit(b_zero)
        s_pos = _stored_trit(b_pos)
        if not (s_neg and s_zero and s_pos):
            return -1, None, False, set(), None, "malformed_o0_compare_blocks"
        if len({s_neg[0], s_zero[0], s_pos[0]}) != 1 or len({s_neg[2], s_zero[2], s_pos[2]}) != 1:
            return -1, None, False, set(), None, "inconsistent_o0_compare_continuation"
        scratch_mem = s_neg[0]
        cont_name = s_neg[2]
        if cont_name not in loop.blocks:
            return -1, None, False, set(), None, "compare_cont_outside_loop"
        v_neg, v_zero, v_pos = s_neg[1], s_zero[1], s_pos[1]
        if v_neg == -1 and v_zero == 0 and v_pos == 0:
            is_inc = False  # strict <
        elif v_neg == -1 and v_zero == -1 and v_pos == 0:
            is_inc = True   # <=
        else:
            return -1, None, False, set(), None, "unsupported_o0_relation_truth_table"
        cond_blocks = {loop.header, t_neg, t_zero, t_pos, cont_name}
        return load_ins.memory, cond_op.operands[1], is_inc, cond_blocks, scratch_mem, None

    return -1, None, False, set(), None, "unrecognized_loop_header_condition"


def _evaluate_entry_to_preheader(
    function: IRFunction,
    preheader_name: str,
    blocks: dict[str, IRBasicBlock],
) -> tuple[dict[int, _SymVal], dict[int, _SymVal], str | None]:
    """Symbolically evaluate register & scalar memory state reaching preheader."""
    reg_env: dict[int, _SymVal] = {
        p.register: _SymLin(state_coeffs={}, bias=ParamExpr.from_param(p.register))
        for p in function.parameters
    }
    mem_env: dict[int, _SymVal] = {}

    # Walk straight-line chain from block 0 to preheader_name
    chain: list[IRBasicBlock] = []
    cur = function.blocks[0]
    visited: set[str] = set()
    while True:
        if cur.name in visited:
            return {}, {}, "cycle_before_preheader"
        visited.add(cur.name)
        chain.append(cur)
        if cur.name == preheader_name:
            break
        if not cur.instructions or cur.instructions[-1].opcode is not IROpcode.JUMP or len(cur.instructions[-1].targets) != 1:
            return {}, {}, "non_linear_entry_path_to_preheader"
        cur = blocks[cur.instructions[-1].targets[0]]

    reg_types = {r.index: r.type for r in function.registers} | {p.register: p.type for p in function.parameters}
    for blk in chain:
        for ins in blk.instructions:
            op = ins.opcode
            if op is IROpcode.CONST:
                if isinstance(ins.immediate, int) and not isinstance(ins.immediate, bool):
                    reg_env[ins.result] = _SymLin({}, ParamExpr.from_const(ins.immediate))
                else:
                    reg_env[ins.result] = _SymNonAffine("non_integer_const_in_preheader")
            elif op is IROpcode.MOVE:
                reg_env[ins.result] = reg_env.get(ins.operands[0], _SymNonAffine("undef_move"))
            elif op is IROpcode.CONVERT:
                src_t = reg_types.get(ins.operands[0])
                dst_t = reg_types.get(ins.result)
                if src_t in (IRType.TRIT, IRType.TRYTE, IRType.I64) and dst_t is IRType.I64:
                    reg_env[ins.result] = reg_env.get(ins.operands[0], _SymNonAffine("undef_convert"))
                else:
                    reg_env[ins.result] = _SymNonAffine("unsupported_preheader_convert")
            elif op is IROpcode.LOAD:
                if ins.memory is None or ins.memory not in mem_env:
                    reg_env[ins.result] = _SymNonAffine("uninitialized_mem_load")
                else:
                    reg_env[ins.result] = mem_env[ins.memory]
            elif op is IROpcode.STORE:
                if ins.memory is not None:
                    mem_env[ins.memory] = reg_env.get(ins.operands[1], _SymNonAffine("undef_store"))
            elif op is IROpcode.INVERT:
                val = reg_env.get(ins.operands[0], _SymNonAffine("undef"))
                reg_env[ins.result] = _neg_lin(val) if isinstance(val, _SymLin) else _SymNonAffine("nonlin_invert")
            elif op is IROpcode.ADD:
                la = reg_env.get(ins.operands[0], _SymNonAffine("undef"))
                lb = reg_env.get(ins.operands[1], _SymNonAffine("undef"))
                reg_env[ins.result] = _add_lin(la, lb) if isinstance(la, _SymLin) and isinstance(lb, _SymLin) else _SymNonAffine("nonlin_add")
            elif op is IROpcode.NUMERIC_DIFFERENCE:
                la = reg_env.get(ins.operands[0], _SymNonAffine("undef"))
                lb = reg_env.get(ins.operands[1], _SymNonAffine("undef"))
                reg_env[ins.result] = _add_lin(la, _neg_lin(lb)) if isinstance(la, _SymLin) and isinstance(lb, _SymLin) else _SymNonAffine("nonlin_sub")
            elif op is IROpcode.MULTIPLY:
                la = reg_env.get(ins.operands[0], _SymNonAffine("undef"))
                lb = reg_env.get(ins.operands[1], _SymNonAffine("undef"))
                reg_env[ins.result] = _mul_lin(la, lb)
            elif op is IROpcode.JUMP:
                pass
            else:
                if ins.result is not None:
                    reg_env[ins.result] = _SymNonAffine(f"unsupported_preheader_op_{op.value}")
    return reg_env, mem_env, None


def _analyze_loop(function: IRFunction, loop: LoopInfo) -> RecognizerResult:
    blocks = {blk.name: blk for blk in function.blocks}
    param_names = {p.register: p.name for p in function.parameters}
    reg_types = {r.index: r.type for r in function.registers} | {p.register: p.type for p in function.parameters}
    mem_types = {m.index: m.element_type for m in function.memory_objects}

    def _reject(pattern: str, reason: str, *, domain: str = ArithmeticDomain.MIXED_OR_UNKNOWN, side_fx: dict[str, Any] | None = None, alias_fx: dict[str, Any] | None = None) -> RecognizerResult:
        return RecognizerResult(
            function_name=function.name,
            loop_header=loop.header,
            pattern_class=pattern,
            recognized=False,
            arithmetic_domain=domain,
            side_effect_analysis=side_fx or {"pure": False},
            alias_analysis=alias_fx or {"alias_free": False},
            rejection_reason=reason,
            param_register_names=param_names,
        )

    if len(loop.preheaders) != 1 or len(loop.backedges) != 1:
        return _reject(
            PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW,
            "requires_single_preheader_and_single_backedge",
        )

    # Check memory effects, floating-point ops, calls, aliasing, and returns across ALL loop blocks
    escaped_memories = {
        ins.memory
        for blk in function.blocks
        for ins in blk.instructions
        if ins.opcode in {IROpcode.ADDRESS_OF, IROpcode.AGGREGATE_ADDRESS_OF, IROpcode.AGGREGATE_FIELD_ADDRESS}
        and ins.memory is not None
    }
    reads_mems: set[int] = set()
    writes_mems: set[int] = set()
    for bname in sorted(loop.blocks):
        blk = blocks[bname]
        for ins in blk.instructions:
            if ins.opcode is IROpcode.RETURN:
                return _reject(
                    PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW,
                    "early_exit_return_inside_loop",
                )
            if ins.opcode is IROpcode.CALL:
                return _reject(
                    PatternClass.REJECTED_SIDE_EFFECTS,
                    f"call_in_loop:{ins.callee}",
                    side_fx={"pure": False, "callee": ins.callee},
                )
            # Check F64 involvement
            if ins.result is not None and reg_types.get(ins.result) in (IRType.F64, IRType.F64X2, IRType.F64X4):
                return _reject(
                    PatternClass.REJECTED_FLOATING_POINT,
                    "floating_point_loop_rejected_for_non_associativity",
                    domain=ArithmeticDomain.F64,
                )
            if ins.opcode in {
                IROpcode.REFERENCE_LOAD,
                IROpcode.REFERENCE_STORE,
                IROpcode.SLICE_LOAD,
                IROpcode.SLICE_STORE,
                IROpcode.SLICE_LENGTH,
            }:
                return _reject(
                    PatternClass.REJECTED_ALIASING,
                    f"external_reference_or_slice_access:{ins.opcode.value}",
                )
            eff = instruction_memory_effect(function, ins)
            if ins.opcode in (IROpcode.LOAD, IROpcode.STORE):
                if ins.memory is None or ins.memory in escaped_memories:
                    return _reject(
                        PatternClass.REJECTED_ALIASING,
                        "escaped_or_unidentified_memory_access",
                    )
                if mem_types.get(ins.memory) in (IRType.F64, IRType.F64X2, IRType.F64X4):
                    return _reject(
                        PatternClass.REJECTED_FLOATING_POINT,
                        "floating_point_memory_in_loop",
                        domain=ArithmeticDomain.F64,
                    )
                if eff in (MemoryEffect.READ, MemoryEffect.READ_WRITE):
                    reads_mems.add(ins.memory)
                if eff in (MemoryEffect.WRITE, MemoryEffect.READ_WRITE):
                    writes_mems.add(ins.memory)
            elif eff is not MemoryEffect.NONE:
                return _reject(
                    PatternClass.REJECTED_SIDE_EFFECTS,
                    f"unexpected_memory_effect:{ins.opcode.value}:{eff.value}",
                )

    # Disjointness verification across modified scalar objects via AliasAnalysis
    alias_pairs_checked = 0
    w_list = sorted(writes_mems)
    for idx_a, ma in enumerate(w_list):
        for mb in w_list[idx_a + 1 :]:
            alias_pairs_checked += 1
            if AliasAnalysis.may_alias(ma, mb):
                return _reject(PatternClass.REJECTED_ALIASING, f"may_alias_m{ma}_m{mb}")

    ind_mem, bound_reg, is_inclusive, cond_blocks, scratch_trit_mem, cond_err = _extract_condition(
        function, loop, blocks
    )
    if cond_err is not None:
        return _reject(PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW, cond_err)

    non_cond_blocks = loop.blocks - cond_blocks
    body_entry_candidates = {
        tgt
        for cname in cond_blocks
        for tgt in (blocks[cname].instructions[-1].targets if blocks[cname].instructions else ())
        if tgt in non_cond_blocks
    }
    if len(body_entry_candidates) != 1:
        return _reject(
            PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW,
            "control_flow_or_branching_inside_loop_body",
        )
    body_chain: list[IRBasicBlock] = []
    seen_chain: set[str] = set()
    cur_bname = next(iter(body_entry_candidates))
    while True:
        if cur_bname in seen_chain or cur_bname not in non_cond_blocks:
            return _reject(
                PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW,
                "control_flow_or_branching_inside_loop_body",
            )
        blk = blocks[cur_bname]
        if any(ins.opcode is IROpcode.BRANCH3 for ins in blk.instructions):
            return _reject(
                PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW,
                "conditional_branch_inside_loop_body",
            )
        if not blk.instructions or blk.instructions[-1].opcode is not IROpcode.JUMP or len(blk.instructions[-1].targets) != 1:
            return _reject(
                PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW,
                "non_unconditional_loop_body_terminator",
            )
        seen_chain.add(cur_bname)
        body_chain.append(blk)
        nxt_bname = blk.instructions[-1].targets[0]
        if nxt_bname == loop.header:
            if cur_bname != loop.backedges[0]:
                return _reject(
                    PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW,
                    "loop_body_does_not_branch_to_header",
                )
            break
        cur_bname = nxt_bname
    if frozenset(seen_chain) != non_cond_blocks:
        return _reject(
            PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW,
            "control_flow_or_branching_inside_loop_body",
        )
    body_instructions = tuple(ins for blk in body_chain for ins in blk.instructions)
    loop_kind = "for" if (len(body_chain) >= 2 and scratch_trit_mem is None) else "while"

    pre_reg_env, pre_mem_env, pre_err = _evaluate_entry_to_preheader(function, loop.preheaders[0], blocks)
    if pre_err is not None:
        return _reject(PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW, pre_err)

    # Resolve upper bound expression (must be loop-invariant pure ParamExpr and not rewritten in loop)
    header_defs = {ins.result: ins for ins in blocks[loop.header].instructions if ins.result is not None}
    bound_sym: _SymVal | None = None
    assert bound_reg is not None
    if bound_reg in pre_reg_env:
        bound_sym = pre_reg_env[bound_reg]
    elif bound_reg in header_defs:
        # e.g., constant or load from read-only memory
        h_ins = header_defs[bound_reg]
        if h_ins.opcode is IROpcode.CONST and isinstance(h_ins.immediate, int):
            bound_sym = _SymLin({}, ParamExpr.from_const(h_ins.immediate))
        elif h_ins.opcode is IROpcode.LOAD and h_ins.memory is not None and h_ins.memory not in writes_mems:
            bound_sym = pre_mem_env.get(h_ins.memory)
    if not isinstance(bound_sym, _SymLin) or not bound_sym.is_pure_param_expr():
        return _reject(PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW, "loop_bound_not_loop_invariant_affine")
    bound_expr = bound_sym.bias

    # Initial induction value
    ind_init_sym = pre_mem_env.get(ind_mem)
    if not isinstance(ind_init_sym, _SymLin) or not ind_init_sym.is_pure_param_expr():
        return _reject(PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW, "induction_init_not_pure_param_expr")
    ind_init_expr = ind_init_sym.bias

    # Symbolically execute loop body starting with symbolic state memories
    active_state_mems = sorted(m for m in writes_mems if m != scratch_trit_mem)
    sym_reg: dict[int, _SymVal] = dict(pre_reg_env)
    sym_mem: dict[int, _SymVal] = dict(pre_mem_env)
    for m in active_state_mems:
        sym_mem[m] = _SymLin(state_coeffs={m: ParamExpr.from_const(1)}, bias=ParamExpr(0, ()))

    # Map division register to clean (num, den) for exact `num - (num / den) * den` recognition
    div_pairs: dict[int, tuple[_SymVal, _SymVal]] = {}
    mul_div_pairs: dict[int, tuple[_SymVal, _SymVal]] = {}

    for ins in body_instructions:
        op = ins.opcode
        if op is IROpcode.CONST:
            if isinstance(ins.immediate, int) and not isinstance(ins.immediate, bool):
                sym_reg[ins.result] = _SymLin({}, ParamExpr.from_const(ins.immediate))
            else:
                sym_reg[ins.result] = _SymNonAffine("non_integer_const_in_body")
        elif op is IROpcode.MOVE:
            src_r = ins.operands[0]
            sym_reg[ins.result] = sym_reg.get(src_r, _SymNonAffine("undef_move"))
            if src_r in div_pairs:
                div_pairs[ins.result] = div_pairs[src_r]
            if src_r in mul_div_pairs:
                mul_div_pairs[ins.result] = mul_div_pairs[src_r]
        elif op is IROpcode.CONVERT:
            src_r = ins.operands[0]
            src_t = reg_types.get(src_r)
            dst_t = reg_types.get(ins.result)
            if src_t in (IRType.TRIT, IRType.TRYTE, IRType.I64) and dst_t is IRType.I64:
                sym_reg[ins.result] = sym_reg.get(src_r, _SymNonAffine("undef_convert"))
            else:
                return _reject(PatternClass.REJECTED_NON_AFFINE, "unsupported_body_opcode:convert")
        elif op is IROpcode.LOAD:
            if ins.memory is None or ins.memory not in sym_mem:
                return _reject(PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW, "load_uninitialized_memory_in_body")
            sym_reg[ins.result] = sym_mem[ins.memory]
        elif op is IROpcode.STORE:
            assert ins.memory is not None
            sym_mem[ins.memory] = sym_reg.get(ins.operands[1], _SymNonAffine("undef_store"))
        elif op is IROpcode.INVERT:
            val = sym_reg.get(ins.operands[0], _SymNonAffine("undef"))
            sym_reg[ins.result] = _neg_lin(val) if isinstance(val, _SymLin) else _SymNonAffine("nonlin_invert")
        elif op is IROpcode.ADD:
            la = sym_reg.get(ins.operands[0], _SymNonAffine("undef"))
            lb = sym_reg.get(ins.operands[1], _SymNonAffine("undef"))
            if isinstance(la, _SymLin) and isinstance(lb, _SymLin):
                sym_reg[ins.result] = _add_lin(la, lb)
            else:
                sym_reg[ins.result] = _SymNonAffine("non_affine_add")
        elif op is IROpcode.NUMERIC_DIFFERENCE:
            op0, op1 = ins.operands[0], ins.operands[1]
            # Check structural modulo pattern: num - (num / den) * den
            if op1 in mul_div_pairs:
                q_num, q_den = mul_div_pairs[op1]
                num_val = sym_reg.get(op0, _SymNonAffine("undef"))
                if num_val == q_num and isinstance(num_val, _SymLin) and isinstance(q_den, _SymLin) and q_den.is_pure_param_expr():
                    sym_reg[ins.result] = _SymMod(inner=num_val, modulus=q_den.bias)
                    continue
            la = sym_reg.get(op0, _SymNonAffine("undef"))
            lb = sym_reg.get(op1, _SymNonAffine("undef"))
            if isinstance(la, _SymLin) and isinstance(lb, _SymLin):
                sym_reg[ins.result] = _add_lin(la, _neg_lin(lb))
            else:
                sym_reg[ins.result] = _SymNonAffine("non_affine_sub")
        elif op is IROpcode.MULTIPLY:
            op0, op1 = ins.operands[0], ins.operands[1]
            if op0 in div_pairs:
                d_num, d_den = div_pairs[op0]
                other = sym_reg.get(op1)
                if other == d_den:
                    mul_div_pairs[ins.result] = (d_num, d_den)
                    sym_reg[ins.result] = _SymNonAffine("quotient_times_modulus_pending_sub")
                    continue
            if op1 in div_pairs:
                d_num, d_den = div_pairs[op1]
                other = sym_reg.get(op0)
                if other == d_den:
                    mul_div_pairs[ins.result] = (d_num, d_den)
                    sym_reg[ins.result] = _SymNonAffine("quotient_times_modulus_pending_sub")
                    continue
            la = sym_reg.get(op0, _SymNonAffine("undef"))
            lb = sym_reg.get(op1, _SymNonAffine("undef"))
            sym_reg[ins.result] = _mul_lin(la, lb)
        elif op is IROpcode.DIVIDE:
            num_val = sym_reg.get(ins.operands[0], _SymNonAffine("undef"))
            den_val = sym_reg.get(ins.operands[1], _SymNonAffine("undef"))
            div_pairs[ins.result] = (num_val, den_val)
            sym_reg[ins.result] = _SymDiv(num=num_val, den=den_val)
        elif op is IROpcode.JUMP:
            pass
        else:
            return _reject(PatternClass.REJECTED_NON_AFFINE, f"unsupported_body_opcode:{op.value}")

    # Verify induction update: i' = i + positive_const_step
    ind_next = sym_mem.get(ind_mem)
    if not isinstance(ind_next, _SymLin):
        return _reject(PatternClass.REJECTED_NON_AFFINE, "induction_update_not_affine")
    if set(ind_next.state_coeffs.keys()) != {ind_mem}:
        return _reject(PatternClass.REJECTED_NON_AFFINE, "induction_depends_on_other_state")
    ind_self_coeff = ind_next.state_coeffs[ind_mem]
    if not (ind_self_coeff.is_constant() and ind_self_coeff.const == 1):
        return _reject(PatternClass.REJECTED_NON_AFFINE, "induction_multiplier_not_1")
    if not ind_next.bias.is_constant() or ind_next.bias.const <= 0:
        return _reject(PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW, "induction_step_must_be_positive_constant")
    ind_step = ind_next.bias.const

    # Identify recurrence state memories (exclude induction unless another var depends on it)
    non_ind_mems = [m for m in active_state_mems if m != ind_mem]
    if not non_ind_mems:
        return _reject(PatternClass.REJECTED_NON_AFFINE, "trivial_induction_only_loop")

    # Check if any non-induction update references ind_mem directly (e.g. sum += i)
    uses_ind_var = False
    for m in non_ind_mems:
        upd = sym_mem[m]
        if isinstance(upd, _SymLin) and ind_mem in upd.state_coeffs:
            uses_ind_var = True
        elif isinstance(upd, _SymMod) and ind_mem in upd.inner.state_coeffs:
            uses_ind_var = True
        elif isinstance(upd, _SymNonAffine):
            return _reject(PatternClass.REJECTED_NON_AFFINE, upd.reason)
        elif not isinstance(upd, (_SymLin, _SymMod)):
            return _reject(PatternClass.REJECTED_NON_AFFINE, "non_affine_state_update")

    recurrence_mems = list(non_ind_mems)
    if uses_ind_var:
        recurrence_mems.append(ind_mem)
    recurrence_mems_tuple = tuple(recurrence_mems)

    # Check domain homogeneity across recurrence_mems (supporting k>=3 shift chains and unreduced induction driver)
    mod_mems: set[int] = set()
    moduli_seen: list[ParamExpr] = []
    shift_map: dict[int, int] = {}  # target_mem -> source_mem
    for m in recurrence_mems_tuple:
        upd = sym_mem[m]
        if isinstance(upd, _SymMod):
            mod_mems.add(m)
            moduli_seen.append(upd.modulus)
        elif isinstance(upd, _SymLin):
            if (
                upd.bias.is_constant()
                and upd.bias.const == 0
                and len(upd.state_coeffs) == 1
            ):
                src_m, coeff_expr = next(iter(upd.state_coeffs.items()))
                if coeff_expr.is_constant() and coeff_expr.const == 1:
                    shift_map[m] = src_m
        else:
            return _reject(PatternClass.REJECTED_NON_AFFINE, "unsupported_state_update_form")

    unreduced_ind_idx: int | None = None
    if moduli_seen:
        first_mod = moduli_seen[0]
        if any(m != first_mod for m in moduli_seen):
            return _reject(PatternClass.REJECTED_NON_AFFINE, "mixed_or_inconsistent_modular_updates")

        def _shift_reaches_mod(start_m: int) -> bool:
            cur = start_m
            for _ in range(len(recurrence_mems_tuple) + 1):
                if cur in mod_mems:
                    return True
                if cur not in shift_map:
                    return False
                cur = shift_map[cur]
            return False

        for m in recurrence_mems_tuple:
            if m in mod_mems:
                continue
            if uses_ind_var and m == ind_mem:
                unreduced_ind_idx = recurrence_mems_tuple.index(ind_mem)
                continue
            if m in shift_map and _shift_reaches_mod(shift_map[m]):
                continue
            return _reject(PatternClass.REJECTED_NON_AFFINE, "mixed_or_inconsistent_modular_updates")

        arith_domain = ArithmeticDomain.MODULAR
        modulus_expr: ParamExpr | None = first_mod
    else:
        arith_domain = ArithmeticDomain.I64_CHECKED
        modulus_expr = None

    # Build initial state vector, transition matrix A, and affine bias vector b
    d = len(recurrence_mems_tuple)
    init_exprs: list[ParamExpr] = []
    mat: list[tuple[ParamExpr, ...]] = []
    bias_vec: list[ParamExpr] = []

    for m in recurrence_mems_tuple:
        init_val = pre_mem_env.get(m)
        if not isinstance(init_val, _SymLin) or not init_val.is_pure_param_expr():
            return _reject(PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW, f"state_m{m}_init_not_pure")
        init_exprs.append(init_val.bias)

        upd = sym_mem[m]
        lin = upd.inner if isinstance(upd, _SymMod) else upd
        assert isinstance(lin, _SymLin)
        row = tuple(lin.state_coeffs.get(col_m, ParamExpr(0, ())) for col_m in recurrence_mems_tuple)
        mat.append(row)
        bias_vec.append(lin.bias)

    # Trace post-loop exit block(s) to find returned memory / state index (single or multi-return)
    exit_targets: set[str] = set()
    for ex_name in loop.exits:
        ex_blk = blocks[ex_name]
        if len(ex_blk.instructions) == 1 and ex_blk.instructions[0].opcode is IROpcode.JUMP:
            exit_targets.add(ex_blk.instructions[0].targets[0])
        else:
            exit_targets.add(ex_name)
    if len(exit_targets) != 1:
        return _reject(PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW, "multiple_divergent_loop_exits")
    merge_blk = blocks[next(iter(exit_targets))]
    if len(merge_blk.instructions) == 1 and merge_blk.instructions[0].opcode is IROpcode.JUMP:
        merge_blk = blocks[merge_blk.instructions[0].targets[0]]

    output_memories_list: list[int] = []
    output_state_indices_list: list[int | None] = []
    if len(merge_blk.instructions) >= 2 and merge_blk.instructions[-1].opcode is IROpcode.RETURN:
        ret_ops = merge_blk.instructions[-1].operands
        reg_to_mem: dict[int, int] = {}
        for ins in merge_blk.instructions[:-1]:
            if ins.opcode is IROpcode.LOAD and ins.result is not None and ins.memory is not None:
                reg_to_mem[ins.result] = ins.memory
            elif ins.opcode is IROpcode.MOVE and ins.result is not None and ins.operands:
                if ins.operands[0] in reg_to_mem:
                    reg_to_mem[ins.result] = reg_to_mem[ins.operands[0]]
        for ret_reg in ret_ops:
            om = reg_to_mem.get(ret_reg)
            if om is not None:
                output_memories_list.append(om)
                output_state_indices_list.append(
                    recurrence_mems_tuple.index(om) if om in recurrence_mems_tuple else None
                )
            else:
                output_memories_list.append(-1)
                output_state_indices_list.append(None)

    clean_out_mems = tuple(om for om in output_memories_list if om >= 0)
    output_memory: int | None = output_memories_list[0] if len(output_memories_list) == 1 and output_memories_list[0] >= 0 else None
    output_state_idx: int | None = (
        output_state_indices_list[0]
        if len(output_state_indices_list) == 1
        else None
    )

    has_nonzero_bias = any(b.const != 0 or len(b.param_coeffs) > 0 for b in bias_vec)
    if d == 1:
        pattern_cls = PatternClass.SCALAR_AFFINE_RECURRENCE
    elif has_nonzero_bias:
        pattern_cls = PatternClass.COUPLED_AFFINE_SYSTEM
    else:
        pattern_cls = PatternClass.COUPLED_LINEAR_SYSTEM

    # Check exact Fibonacci specialization & k x k companion detection
    specialization: str | None = None
    if (
        arith_domain in (ArithmeticDomain.I64_CHECKED, ArithmeticDomain.MODULAR)
        and d == 2
        and not has_nonzero_bias
        and all(cell.is_constant() for row in mat for cell in row)
        and all(e.is_constant() for e in init_exprs)
    ):
        c_mat = [[cell.const for cell in row] for row in mat]
        c_init = [e.const for e in init_exprs]
        if c_mat == [[0, 1], [1, 1]] and c_init == [0, 1]:
            specialization = "FIBONACCI_FAST_DOUBLING"
    elif (
        d >= 3
        and not has_nonzero_bias
        and all(cell.is_constant() for row in mat[:-1] for cell in row)
    ):
        is_comp = True
        for row_idx in range(d - 1):
            expected_row = [1 if col_idx == row_idx + 1 else 0 for col_idx in range(d)]
            actual_row = [mat[row_idx][col_idx].const for col_idx in range(d)]
            if actual_row != expected_row:
                is_comp = False
                break
        if is_comp:
            specialization = "COMPANION_KXK"

    obligations = [
        "SINGLE_ENTRY_NATURAL_LOOP",
        "PURE_NO_SIDE_EFFECTS",
        "MEMORY_DISJOINT_NO_ALIAS",
        "AFFINE_TRANSITION_EXTRACTABLE",
        "INDUCTION_BASE_AND_STEP_PARITY",
    ]
    if arith_domain == ArithmeticDomain.I64_CHECKED:
        obligations.append("NO_SIGNED_I64_OVERFLOW")
        overflow_sem = "CHECKED_SIGNED_I64"
    else:
        obligations.append("MODULAR_RING_NONNEGATIVE_EUCLIDEAN_AND_INTERMEDIATE_I64")
        overflow_sem = "MODULAR_EXPLICIT"

    trip_formula = (
        f"max(0, (N - i0) // {ind_step})"
        if (ind_step == 1 and not is_inclusive)
        else (
            f"max(0, ((N - i0) + {ind_step - 1}) // {ind_step})"
            if not is_inclusive
            else f"max(0, (N - i0) // {ind_step} + 1)"
        )
    )

    state_types = tuple(mem_types.get(m, IRType.I64).value for m in recurrence_mems_tuple)
    math_opt_plan = build_math_opt_plan(
        function_name=function.name,
        loop_header=loop.header,
        pattern_class=pattern_cls,
        state_memories=recurrence_mems_tuple,
        state_types=state_types,
        transition_matrix=tuple(mat),
        affine_bias=tuple(bias_vec),
        initial_state_exprs=tuple(init_exprs),
        induction_memory=ind_mem,
        induction_initial_expr=ind_init_expr,
        trip_count_bound_expr=bound_expr,
        induction_step=ind_step,
        trip_count_inclusive=is_inclusive,
        iteration_count_formula=trip_formula,
        arithmetic_domain=arith_domain,
        overflow_semantics=overflow_sem,
        modulus_expr=modulus_expr,
        specialization=specialization,
        proof_obligations_required=tuple(obligations),
        alias_pairs_checked=alias_pairs_checked,
        output_memories=clean_out_mems,
        output_state_indices=tuple(output_state_indices_list),
        param_register_names=param_names,
        unreduced_induction_state_index=unreduced_ind_idx,
        loop_kind=loop_kind,
    )

    return RecognizerResult(
        function_name=function.name,
        loop_header=loop.header,
        pattern_class=pattern_cls,
        recognized=True,
        state_variables=tuple(f"m{m}" for m in recurrence_mems_tuple),
        state_memories=recurrence_mems_tuple,
        initial_state_exprs=tuple(init_exprs),
        transition_matrix=tuple(mat),
        affine_bias=tuple(bias_vec),
        induction_memory=ind_mem,
        induction_initial_expr=ind_init_expr,
        induction_step=ind_step,
        trip_count_bound_expr=bound_expr,
        trip_count_inclusive=is_inclusive,
        iteration_count_formula=trip_formula,
        output_memory=output_memory,
        output_state_index=output_state_idx,
        output_memories=clean_out_mems,
        output_state_indices=tuple(output_state_indices_list),
        unreduced_induction_state_index=unreduced_ind_idx,
        loop_kind=loop_kind,
        math_opt_plan=math_opt_plan,
        arithmetic_domain=arith_domain,
        modulus_expr=modulus_expr,
        overflow_semantics=overflow_sem,
        proof_obligations_required=tuple(obligations),
        side_effect_analysis={
            "pure": True,
            "calls_in_loop": 0,
            "escaped_memories": len(escaped_memories),
        },
        alias_analysis={
            "alias_free": True,
            "distinct_state_memories": list(recurrence_mems_tuple),
            "alias_pairs_checked": alias_pairs_checked,
        },
        cost_model_features={
            "state_dimension": d,
            "has_bias": has_nonzero_bias,
            "is_modular": modulus_expr is not None,
            "body_instructions": len(body_instructions),
            "loop_kind": loop_kind,
        },
        specialization=specialization,
        rejection_reason=None,
        param_register_names=param_names,
    )


def analyze_ir_function(function: IRFunction) -> list[RecognizerResult]:
    """Discover and classify all natural loops inside one S3 IRFunction."""
    loops = discover_loop_info(function)
    return [_analyze_loop(function, loop) for loop in loops]


def analyze_ir_module(module: IRModule) -> dict[str, list[RecognizerResult]]:
    """Analyze every function inside an S3 IRModule and return per-function results."""
    return {
        fn.name: analyze_ir_function(fn)
        for fn in module.functions
        if discover_loop_info(fn)
    }
