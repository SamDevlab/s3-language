"""S3 Native Mathematical Optimization Engine (V3 Predictive IR Lowering).

Opt-in IR-to-IR lowering pass transforming certified pure recurrence loops into
runtime-guarded O(log T) binary-exponentiation / fast-doubling / O(1) closed-form
control flow inside S3 IR itself.

Key guarantees:
  1. Zero Python runtime dependency: lowers to standard S3 IR opcodes, passes
     verify_ir() + analyze_initialization(), and compiles to standalone native
     x86-64 ELF binaries and shared libraries via X8664Backend + NativeToolchain.
  2. Default OFF (opt-in only). Unselected functions and negative controls are
     left byte-for-byte untouched.
  3. 100% semantic preservation: every lowered fast path sits behind non-overflowing
     runtime precondition guards (modulus > 0, sign/overflow intervals, small-T
     selector cutoff). Any failing guard jumps directly to the original unmodified
     loop, preserving T=0, negative bounds, signed i64 overflow traps, and div-by-0.
  4. Verified via the independent V3 translation-validation checker
     (predictive_proof_checker.verify_translation_certificate) before returning.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Mapping

from .alias_analysis import AliasAnalysis
from .initialization import analyze_initialization
from .ir import (
    IRBasicBlock,
    IRFunction,
    IRInstruction,
    IRMemoryObject,
    IRModule,
    IROpcode,
    IRParameter,
    IRRegister,
    IRType,
)
from .numeric import I64_MAX, I64_MIN
from .predictive_discovery import (
    DiscoveryStatus,
    discover_ir_patterns,
)
from .predictive_proof_checker import (
    IR_SCHEMA_VERSION,
    CheckerVerdict,
    PredictiveVerificationCache,
    _deserialize_verdict,
    _serialize_verdict,
    clear_predictive_caches as _clear_verification_cache,
    extract_callee_submodule,
    verify_translation_certificate,
)
from .predictive_recognizer import (
    ArithmeticDomain,
    ParamExpr,
    RecognizerResult,
    _extract_condition,
    analyze_ir_function,
)
from .predictive_scev import (
    CRChain,
    SCEVLoopTelemetry,
    SymPoly,
    _DeltaExpr,
    _de_add,
    _de_mul,
    _de_neg,
    _de_sub,
    _evaluate_preheader_polys,
    _find_single_path,
    analyze_scev_function,
    cr_add,
    cr_const,
    sym_as_const,
    sym_const,
    sym_zero,
)
from .predictive_selector import (
    CostModelParams,
    SelectorDecision,
    select_ir_strategy,
    select_native_discovery_cutoff,
    select_native_small_t_cutoff,
)
from .predictive_verifier import (
    CHECKER_VERSION,
    COMPILER_VERSION,
    CorrectnessClass,
    ProofObligation,
    TransformationCertificate,
    hash_ir_function,
    hash_source,
    make_certificate_id,
    verify_ir_recurrence,
)
from .ssa_optimizer.loops import discover_loop_info
from .verifier import verify_ir

_FAST_MULMOD_LIMIT = 3_037_000_499  # floor(sqrt(I64_MAX)): (m - 1)^2 < I64_MAX
_SAFE_PEASANT_LIMIT = I64_MAX // 2  # 4_611_686_018_427_387_903: 2*(m - 1) < I64_MAX
_MULMOD_HELPER_NAME = "__s3_pred_mulmod_i64"


@dataclass(frozen=True, slots=True)
class PredictiveLoweringResult:
    """Result of running S3 native predictive IR lowering across an IRModule."""

    module: IRModule
    certificates: tuple[TransformationCertificate, ...]
    verdicts: tuple[CheckerVerdict, ...]
    lowered_functions: tuple[str, ...]
    skipped_functions: dict[str, str]


class _IRFnBuilder:
    """Incremental SSA-safe IR builder extending an existing IRFunction with new blocks."""

    def __init__(self, orig_fn: IRFunction, prefix: str = "__s3_pred") -> None:
        self.orig_fn = orig_fn
        self.prefix = prefix
        self.registers: list[IRRegister] = list(orig_fn.registers)
        self.memory_objects: list[IRMemoryObject] = list(orig_fn.memory_objects)
        self._blocks: dict[str, list[IRInstruction]] = {
            blk.name: list(blk.instructions) for blk in orig_fn.blocks
        }
        self._block_order: list[str] = [blk.name for blk in orig_fn.blocks]
        self._next_reg = (max((r.index for r in self.registers), default=-1) + 1)
        self._next_mem = (max((m.index for m in self.memory_objects), default=-1) + 1)
        self._label_seq = 0
        self._tryte_zero: int | None = None
        self.param_types: dict[int, IRType] = {p.register: p.type for p in orig_fn.parameters}
        self.mem_types: dict[int, IRType] = {m.index: m.element_type for m in orig_fn.memory_objects}

    def new_reg(self, ty: IRType = IRType.I64) -> int:
        idx = self._next_reg
        self._next_reg += 1
        self.registers.append(IRRegister(index=idx, type=ty))
        return idx

    def new_mem(self, ty: IRType = IRType.I64, length: int = 1) -> int:
        idx = self._next_mem
        self._next_mem += 1
        self.memory_objects.append(IRMemoryObject(index=idx, element_type=ty, length=int(length), mutable=True))
        self.mem_types[idx] = ty
        return idx

    def new_block(self, suffix: str) -> str:
        self._label_seq += 1
        name = f"{self.prefix}_{suffix}_{self._label_seq}"
        while name in self._blocks:
            self._label_seq += 1
            name = f"{self.prefix}_{suffix}_{self._label_seq}"
        self._blocks[name] = []
        self._block_order.append(name)
        return name

    def emit(self, blk: str, instr: IRInstruction) -> None:
        self._blocks[blk].append(instr)

    def block_instrs(self, blk: str) -> list[IRInstruction]:
        return self._blocks[blk]

    def const_i64(self, blk: str, value: int) -> int:
        reg = self.new_reg(IRType.I64)
        self.emit(blk, IRInstruction(opcode=IROpcode.CONST, result=reg, immediate=int(value)))
        return reg

    def const_tryte(self, blk: str, value: int) -> int:
        reg = self.new_reg(IRType.TRYTE)
        self.emit(blk, IRInstruction(opcode=IROpcode.CONST, result=reg, immediate=int(value)))
        return reg

    def init_tryte_zero(self, blk: str) -> int:
        if self._tryte_zero is None:
            self._tryte_zero = self.const_tryte(blk, 0)
        return self._tryte_zero

    def _slot_idx_reg(self, blk: str) -> int:
        # Always use a block-local tryte 0 if _tryte_zero wasn't emitted in dominator dispatch
        if self._tryte_zero is not None:
            return self._tryte_zero
        return self.const_tryte(blk, 0)

    def load(self, blk: str, mem: int, idx_reg: int | None = None) -> int:
        reg = self.new_reg(IRType.I64)
        idx = idx_reg if idx_reg is not None else self._slot_idx_reg(blk)
        self.emit(blk, IRInstruction(opcode=IROpcode.LOAD, result=reg, operands=(idx,), memory=mem))
        return reg

    def store(self, blk: str, mem: int, val_reg: int, *, init: bool = False, idx_reg: int | None = None) -> None:
        idx = idx_reg if idx_reg is not None else self._slot_idx_reg(blk)
        self.emit(
            blk,
            IRInstruction(
                opcode=IROpcode.STORE,
                operands=(idx, val_reg),
                memory=mem,
                initialization=init,
            ),
        )

    def convert(self, blk: str, src_reg: int, dst_ty: IRType) -> int:
        res = self.new_reg(dst_ty)
        self.emit(blk, IRInstruction(opcode=IROpcode.CONVERT, result=res, operands=(src_reg,)))
        return res

    def add(self, blk: str, a: int, b: int) -> int:
        res = self.new_reg(IRType.I64)
        self.emit(blk, IRInstruction(opcode=IROpcode.ADD, result=res, operands=(a, b)))
        return res

    def sub(self, blk: str, a: int, b: int) -> int:
        res = self.new_reg(IRType.I64)
        self.emit(blk, IRInstruction(opcode=IROpcode.NUMERIC_DIFFERENCE, result=res, operands=(a, b)))
        return res

    def mul(self, blk: str, a: int, b: int) -> int:
        res = self.new_reg(IRType.I64)
        self.emit(blk, IRInstruction(opcode=IROpcode.MULTIPLY, result=res, operands=(a, b)))
        return res

    def div(self, blk: str, a: int, b: int) -> int:
        res = self.new_reg(IRType.I64)
        self.emit(blk, IRInstruction(opcode=IROpcode.DIVIDE, result=res, operands=(a, b)))
        return res

    def mod_nonneg(self, blk: str, a: int, m: int) -> int:
        q = self.div(blk, a, m)
        qm = self.mul(blk, q, m)
        return self.sub(blk, a, qm)

    def relate(self, blk: str, rel: int, a: int, b: int) -> int:
        """Emit RELATE (0:==, 1:!=, 2:<, 3:<=, 4:>, 5:>=)."""
        res = self.new_reg(IRType.TRIT)
        self.emit(blk, IRInstruction(opcode=IROpcode.RELATE, result=res, operands=(a, b), immediate=rel))
        return res

    def jump(self, blk: str, target: str) -> None:
        self.emit(blk, IRInstruction(opcode=IROpcode.JUMP, targets=(target,)))

    def branch(self, blk: str, cond_trit: int, true_blk: str, false_blk: str) -> None:
        assert true_blk != false_blk, "branch requires distinct true and false blocks"
        false_pos = self.new_block(f"{blk}_p1")
        self.jump(false_pos, false_blk)
        self.emit(blk, IRInstruction(opcode=IROpcode.BRANCH3, operands=(cond_trit,), targets=(true_blk, false_blk, false_pos)))

    def branch_cmp(self, blk: str, rel: int, a: int, b: int, true_blk: str, false_blk: str) -> None:
        c = self.relate(blk, rel, a, b)
        self.branch(blk, c, true_blk, false_blk)

    def call1(self, blk: str, callee: str, operands: tuple[int, ...]) -> int:
        res = self.new_reg(IRType.I64)
        self.emit(blk, IRInstruction(opcode=IROpcode.CALL, result=res, operands=operands, callee=callee))
        return res

    def emit_param_expr(self, blk: str, expr: ParamExpr) -> int:
        """Emit checked i64 evaluation of linear ParamExpr = const + sum(coeff * param_reg)."""
        if expr.is_constant():
            return self.const_i64(blk, expr.const)
        acc: int | None = self.const_i64(blk, expr.const) if expr.const != 0 else None
        for reg, coeff in expr.param_coeffs:
            r_val = reg
            if self.param_types.get(reg) in (IRType.TRIT, IRType.TRYTE):
                r_val = self.convert(blk, reg, IRType.I64)
            if coeff == 1:
                term = r_val
            elif coeff == -1:
                z = self.const_i64(blk, 0)
                term = self.sub(blk, z, r_val)
            else:
                c = self.const_i64(blk, coeff)
                term = self.mul(blk, c, r_val)
            acc = term if acc is None else self.add(blk, acc, term)
        assert acc is not None
        return acc

    def build(self) -> IRFunction:
        blocks = tuple(
            IRBasicBlock(name=name, instructions=tuple(self._blocks[name]))
            for name in self._block_order
        )
        return replace(
            self.orig_fn,
            registers=tuple(self.registers),
            memory_objects=tuple(self.memory_objects),
            blocks=blocks,
        )


def build_mulmod_helper_function() -> IRFunction:
    """Build pure-IR Russian Peasant mulmod(a, b, m) avoiding i64 product overflow.

    Requires 0 <= a < m, 0 <= b < m, and 0 < m <= I64_MAX // 2 so 2*(m - 1) < I64_MAX.
    """
    dummy = IRFunction(
        name=_MULMOD_HELPER_NAME,
        parameters=(
            IRParameter(name="a", register=0, type=IRType.I64),
            IRParameter(name="b", register=1, type=IRType.I64),
            IRParameter(name="m", register=2, type=IRType.I64),
        ),
        return_type=IRType.I64,
        registers=(
            IRRegister(index=0, type=IRType.I64),
            IRRegister(index=1, type=IRType.I64),
            IRRegister(index=2, type=IRType.I64),
        ),
        blocks=(IRBasicBlock(name="entry", instructions=()),),
        exported=False,
    )
    bldr = _IRFnBuilder(dummy, prefix="__mm")
    entry = "entry"
    bldr.init_tryte_zero(entry)
    m_res = bldr.new_mem(IRType.I64)
    m_a = bldr.new_mem(IRType.I64)
    m_b = bldr.new_mem(IRType.I64)

    c0 = bldr.const_i64(entry, 0)
    c2 = bldr.const_i64(entry, 2)
    bldr.store(entry, m_res, c0, init=True)
    bldr.store(entry, m_a, 0, init=True)
    bldr.store(entry, m_b, 1, init=True)

    loop_cond = bldr.new_block("cond")
    loop_body = bldr.new_block("body")
    add_res = bldr.new_block("add_res")
    reduce_res = bldr.new_block("red_res")
    step_double = bldr.new_block("dbl")
    reduce_a = bldr.new_block("red_a")
    loop_next = bldr.new_block("next")
    exit_blk = bldr.new_block("exit")

    bldr.jump(entry, loop_cond)

    cur_b = bldr.load(loop_cond, m_b)
    bldr.branch_cmp(loop_cond, 4, cur_b, c0, loop_body, exit_blk)  # cur_b > 0

    b_val = bldr.load(loop_body, m_b)
    half_b = bldr.div(loop_body, b_val, c2)
    twice_b = bldr.mul(loop_body, half_b, c2)
    bit = bldr.sub(loop_body, b_val, twice_b)
    bldr.store(loop_body, m_b, half_b)
    bldr.branch_cmp(loop_body, 1, bit, c0, add_res, step_double)  # bit != 0

    # res = (res + a) % m via safe subtraction since 0 <= res, a < m <= I64_MAX // 2
    r_val = bldr.load(add_res, m_res)
    a_val = bldr.load(add_res, m_a)
    r_sum = bldr.add(add_res, r_val, a_val)
    bldr.store(add_res, m_res, r_sum)
    bldr.branch_cmp(add_res, 5, r_sum, 2, reduce_res, step_double)  # r_sum >= m

    r_sum2 = bldr.load(reduce_res, m_res)
    r_red = bldr.sub(reduce_res, r_sum2, 2)
    bldr.store(reduce_res, m_res, r_red)
    bldr.jump(reduce_res, step_double)

    # a = (a + a) % m
    a_cur = bldr.load(step_double, m_a)
    a_dbl = bldr.add(step_double, a_cur, a_cur)
    bldr.store(step_double, m_a, a_dbl)
    bldr.branch_cmp(step_double, 5, a_dbl, 2, reduce_a, loop_next)  # a_dbl >= m

    a_dbl2 = bldr.load(reduce_a, m_a)
    a_red = bldr.sub(reduce_a, a_dbl2, 2)
    bldr.store(reduce_a, m_a, a_red)
    bldr.jump(reduce_a, loop_next)

    bldr.jump(loop_next, loop_cond)

    ans = bldr.load(exit_blk, m_res)
    bldr.emit(exit_blk, IRInstruction(opcode=IROpcode.RETURN, operands=(ans,)))
    return bldr.build()


def _emit_add_mod(bldr: _IRFnBuilder, cur_blk: str, u: int, v: int, m: int) -> tuple[int, str]:
    """Compute (u + v) % m assuming 0 <= u, v < m <= I64_MAX // 2 without division."""
    m_out = bldr.new_mem(IRType.I64)
    s = bldr.add(cur_blk, u, v)
    bldr.store(cur_blk, m_out, s, init=True)
    red_blk = bldr.new_block("addm_red")
    join_blk = bldr.new_block("addm_done")
    bldr.branch_cmp(cur_blk, 5, s, m, red_blk, join_blk)  # s >= m
    s_loaded = bldr.load(red_blk, m_out)
    s_sub = bldr.sub(red_blk, s_loaded, m)
    bldr.store(red_blk, m_out, s_sub)
    bldr.jump(red_blk, join_blk)
    return bldr.load(join_blk, m_out), join_blk


def _emit_mulmod_step(
    bldr: _IRFnBuilder,
    cur_blk: str,
    u: int,
    v: int,
    m: int,
    *,
    use_peasant_helper: bool,
) -> int:
    if use_peasant_helper:
        return bldr.call1(cur_blk, _MULMOD_HELPER_NAME, (u, v, m))
    return bldr.mod_nonneg(cur_blk, bldr.mul(cur_blk, u, v), m)


def _find_single_preheader_and_exit(fn: IRFunction, loop_header: str) -> tuple[str | None, str | None, str | None]:
    """Find (preheader_block_name, post_loop_block_name, skip_reason)."""
    loops = discover_loop_info(fn)
    loop = next((lp for lp in loops if lp.header == loop_header), None)
    if loop is None:
        return None, None, "LOOP_INFO_NOT_FOUND"

    preheaders: list[str] = []
    for blk in fn.blocks:
        if blk.name in loop.blocks:
            continue
        if not blk.instructions:
            continue
        last = blk.instructions[-1]
        if loop_header in last.targets:
            if last.opcode is not IROpcode.JUMP:
                return None, None, "NON_JUMP_PREHEADER"
            preheaders.append(blk.name)
    if len(preheaders) != 1:
        return None, None, f"PREHEADER_COUNT_{len(preheaders)}"

    hdr_blk = next(b for b in fn.blocks if b.name == loop_header)
    hdr_term = hdr_blk.instructions[-1]
    exit_targets = [t for t in hdr_term.targets if t not in loop.blocks]
    unique_exits = list(dict.fromkeys(exit_targets))
    if not unique_exits:
        return None, None, "NO_HEADER_EXIT"
    if len(unique_exits) == 1:
        return preheaders[0], unique_exits[0], None

    by_name = {b.name: b for b in fn.blocks}
    resolved: set[str] = set()
    for ex in unique_exits:
        ex_blk = by_name[ex]
        if len(ex_blk.instructions) == 1 and ex_blk.instructions[0].opcode is IROpcode.JUMP:
            resolved.add(ex_blk.instructions[0].targets[0])
        else:
            resolved.add(ex)
    if len(resolved) == 1:
        return preheaders[0], next(iter(resolved)), None
    return None, None, "AMBIGUOUS_LOOP_EXITS"


def _emit_compute_steps_and_cutoff(
    bldr: _IRFnBuilder,
    dispatch_blk: str,
    rec: RecognizerResult,
    fallback_blk: str,
    *,
    small_t_cutoff: int,
) -> tuple[int, int, str]:
    """Emit overflow-free trip count calculation and small_t_cutoff check.

    Returns (i0_reg, steps_reg, next_ok_block). Any negative/overflow/small-T
    case branches directly to `fallback_blk` (original unmodified loop header).
    """
    assert rec.induction_initial_expr is not None
    assert rec.trip_count_bound_expr is not None
    assert rec.induction_step is not None
    step = int(rec.induction_step)
    assert step > 0

    i0_reg = bldr.emit_param_expr(dispatch_blk, rec.induction_initial_expr)
    nb_reg = bldr.emit_param_expr(dispatch_blk, rec.trip_count_bound_expr)

    c0 = bldr.const_i64(dispatch_blk, 0)
    c1 = bldr.const_i64(dispatch_blk, 1)
    c_i64max = bldr.const_i64(dispatch_blk, I64_MAX)
    c_cut = bldr.const_i64(dispatch_blk, max(1, int(small_t_cutoff)))

    m_diff = bldr.new_mem(IRType.I64)
    bldr.store(dispatch_blk, m_diff, c0, init=True)

    pos_i0_blk = bldr.new_block("i0_nonneg")
    neg_i0_blk = bldr.new_block("i0_neg")
    neg_diff_ok = bldr.new_block("neg_diff_ok")
    steps_blk = bldr.new_block("steps")
    cutoff_blk = bldr.new_block("cutoff")
    ready_blk = bldr.new_block("ready")

    bldr.branch_cmp(dispatch_blk, 5, i0_reg, c0, pos_i0_blk, neg_i0_blk)  # i0 >= 0

    # Branch 1: i0 >= 0 -> check nb >= i0, then nb - i0 cannot overflow
    ge_check = bldr.new_block("pos_diff_ok")
    bldr.branch_cmp(pos_i0_blk, 5, nb_reg, i0_reg, ge_check, fallback_blk)
    d1 = bldr.sub(ge_check, nb_reg, i0_reg)
    bldr.store(ge_check, m_diff, d1)
    bldr.jump(ge_check, steps_blk)

    # Branch 2: i0 < 0 -> require nb >= i0 and nb <= I64_MAX + i0
    bldr.branch_cmp(neg_i0_blk, 5, nb_reg, i0_reg, neg_diff_ok, fallback_blk)
    lim_nb = bldr.add(neg_diff_ok, c_i64max, i0_reg)  # I64_MAX + i0 < I64_MAX
    d2_blk = bldr.new_block("neg_diff_compute")
    bldr.branch_cmp(neg_diff_ok, 3, nb_reg, lim_nb, d2_blk, fallback_blk)
    d2 = bldr.sub(d2_blk, nb_reg, i0_reg)
    bldr.store(d2_blk, m_diff, d2)
    bldr.jump(d2_blk, steps_blk)

    # Compute steps from diff safely
    m_steps = bldr.new_mem(IRType.I64)
    bldr.store(steps_blk, m_steps, c0, init=True)
    diff_val = bldr.load(steps_blk, m_diff)

    if step == 1 and not rec.trip_count_inclusive:
        bldr.store(steps_blk, m_steps, diff_val)
        bldr.jump(steps_blk, cutoff_blk)
    elif rec.trip_count_inclusive:
        div_steps_blk = bldr.new_block("steps_div")
        c_max_inc = bldr.const_i64(steps_blk, I64_MAX - step)
        bldr.branch_cmp(steps_blk, 3, diff_val, c_max_inc, div_steps_blk, fallback_blk)
        dv = bldr.load(div_steps_blk, m_diff)
        if step == 1:
            st = bldr.add(div_steps_blk, dv, c1)
        else:
            cs = bldr.const_i64(div_steps_blk, step)
            q = bldr.div(div_steps_blk, dv, cs)
            st = bldr.add(div_steps_blk, q, c1)
        bldr.store(div_steps_blk, m_steps, st)
        bldr.jump(div_steps_blk, cutoff_blk)
    else:
        div_steps_blk = bldr.new_block("steps_div")
        c_max_exc = bldr.const_i64(steps_blk, I64_MAX - (step - 1))
        bldr.branch_cmp(steps_blk, 3, diff_val, c_max_exc, div_steps_blk, fallback_blk)
        dv = bldr.load(div_steps_blk, m_diff)
        c_sm1 = bldr.const_i64(div_steps_blk, step - 1)
        cs = bldr.const_i64(div_steps_blk, step)
        num = bldr.add(div_steps_blk, dv, c_sm1)
        st = bldr.div(div_steps_blk, num, cs)
        bldr.store(div_steps_blk, m_steps, st)
        bldr.jump(div_steps_blk, cutoff_blk)

    steps_val = bldr.load(cutoff_blk, m_steps)
    bldr.branch_cmp(cutoff_blk, 5, steps_val, c_cut, ready_blk, fallback_blk)
    return i0_reg, bldr.load(ready_blk, m_steps), ready_blk


def _emit_sync_and_finish(
    bldr: _IRFnBuilder,
    done_blk: str,
    rec: RecognizerResult,
    i0_reg: int,
    steps_reg: int,
    final_states: list[int],
    post_loop_blk: str,
    fallback_blk: str,
) -> None:
    """Store accelerated final states & updated induction counter, then jump to exit."""
    cur_blk = done_blk
    for mem_idx, val_reg in zip(rec.state_memories, final_states, strict=True):
        if bldr.mem_types.get(mem_idx) is IRType.TRYTE:
            c364 = bldr.const_i64(cur_blk, 364)
            cm364 = bldr.const_i64(cur_blk, -364)
            chk_hi = bldr.new_block("st_tryte_hi")
            chk_lo = bldr.new_block("st_tryte_lo")
            bldr.branch_cmp(cur_blk, 3, val_reg, c364, chk_hi, fallback_blk)
            bldr.branch_cmp(chk_hi, 5, val_reg, cm364, chk_lo, fallback_blk)
            bldr.store(chk_lo, mem_idx, bldr.convert(chk_lo, val_reg, IRType.TRYTE))
            cur_blk = chk_lo
        else:
            bldr.store(cur_blk, mem_idx, val_reg)
    if rec.induction_memory is not None and rec.induction_memory not in rec.state_memories:
        step = int(rec.induction_step or 1)
        c0 = bldr.const_i64(cur_blk, 0)
        c_max = bldr.const_i64(cur_blk, I64_MAX)
        c_step = bldr.const_i64(cur_blk, step)
        pos_blk = bldr.new_block("sync_pos")
        neg_blk = bldr.new_block("sync_neg")
        write_blk = bldr.new_block("sync_write")
        bldr.branch_cmp(cur_blk, 5, i0_reg, c0, pos_blk, neg_blk)

        avail_p = bldr.sub(pos_blk, c_max, i0_reg)
        max_stp = bldr.div(pos_blk, avail_p, c_step)
        bldr.branch_cmp(pos_blk, 3, steps_reg, max_stp, write_blk, fallback_blk)

        max_stn = bldr.div(neg_blk, c_max, c_step)
        bldr.branch_cmp(neg_blk, 3, steps_reg, max_stn, write_blk, fallback_blk)

        delta = bldr.mul(write_blk, steps_reg, c_step)
        i_end = bldr.add(write_blk, i0_reg, delta)
        if bldr.mem_types.get(rec.induction_memory) is IRType.TRYTE:
            c364 = bldr.const_i64(write_blk, 364)
            cm364 = bldr.const_i64(write_blk, -364)
            chk_hi = bldr.new_block("sync_tryte_hi")
            chk_lo = bldr.new_block("sync_tryte_lo")
            bldr.branch_cmp(write_blk, 3, i_end, c364, chk_hi, fallback_blk)
            bldr.branch_cmp(chk_hi, 5, i_end, cm364, chk_lo, fallback_blk)
            t_end = bldr.convert(chk_lo, i_end, IRType.TRYTE)
            bldr.store(chk_lo, rec.induction_memory, t_end)
            bldr.jump(chk_lo, post_loop_blk)
            return
        bldr.store(write_blk, rec.induction_memory, i_end)
        bldr.jump(write_blk, post_loop_blk)
        return
    bldr.jump(done_blk, post_loop_blk)


def _lower_scalar_modular(
    bldr: _IRFnBuilder,
    rec: RecognizerResult,
    ready_blk: str,
    i0_reg: int,
    steps_reg: int,
    fallback_blk: str,
    post_loop_blk: str,
) -> bool:
    """Lower x_{t+1} = (a*x_t + b) % m into O(log T) pure-IR binary exponentiation."""
    if len(rec.initial_state_exprs) != 1 or rec.modulus_expr is None:
        return False

    a_reg = bldr.emit_param_expr(ready_blk, rec.transition_matrix[0][0])
    b_reg = bldr.emit_param_expr(ready_blk, rec.affine_bias[0])
    x0_reg = bldr.emit_param_expr(ready_blk, rec.initial_state_exprs[0])
    m_reg = bldr.emit_param_expr(ready_blk, rec.modulus_expr)

    c0 = bldr.const_i64(ready_blk, 0)
    c1 = bldr.const_i64(ready_blk, 1)
    c_i64max = bldr.const_i64(ready_blk, I64_MAX)
    c_safe_peasant = bldr.const_i64(ready_blk, _SAFE_PEASANT_LIMIT)
    c_fast_lim = bldr.const_i64(ready_blk, _FAST_MULMOD_LIMIT)

    # Check m > 0, m <= SAFE_PEASANT_LIMIT, a >= 0, b >= 0, x0 >= 0
    chk_m_hi = bldr.new_block("chk_m_hi")
    chk_a = bldr.new_block("chk_a")
    chk_b = bldr.new_block("chk_b")
    chk_x0 = bldr.new_block("chk_x0")
    chk_num = bldr.new_block("chk_num")
    dispatch_path = bldr.new_block("mod_path")

    bldr.branch_cmp(ready_blk, 4, m_reg, c0, chk_m_hi, fallback_blk)
    bldr.branch_cmp(chk_m_hi, 3, m_reg, c_safe_peasant, chk_a, fallback_blk)
    bldr.branch_cmp(chk_a, 5, a_reg, c0, chk_b, fallback_blk)
    bldr.branch_cmp(chk_b, 5, b_reg, c0, chk_x0, fallback_blk)
    bldr.branch_cmp(chk_x0, 5, x0_reg, c0, chk_num, fallback_blk)

    # Original loop numerator safety: a * max(m - 1, x0) + b <= I64_MAX
    mm1 = bldr.sub(chk_num, m_reg, c1)
    m_maxx = bldr.new_mem(IRType.I64)
    bldr.store(chk_num, m_maxx, mm1, init=True)
    x_gt_mm1 = bldr.new_block("x_gt_mm1")
    chk_a_pos = bldr.new_block("chk_apos")
    chk_a_lim = bldr.new_block("chk_alim")
    bldr.branch_cmp(chk_num, 4, x0_reg, mm1, x_gt_mm1, chk_a_pos)
    bldr.store(x_gt_mm1, m_maxx, x0_reg)
    bldr.jump(x_gt_mm1, chk_a_pos)

    bldr.branch_cmp(chk_a_pos, 4, a_reg, c0, chk_a_lim, dispatch_path)
    rem_cap = bldr.sub(chk_a_lim, c_i64max, b_reg)
    max_x_allowed = bldr.div(chk_a_lim, rem_cap, a_reg)
    max_x_val = bldr.load(chk_a_lim, m_maxx)
    bldr.branch_cmp(chk_a_lim, 3, max_x_val, max_x_allowed, dispatch_path, fallback_blk)

    # Dispatch fast inline mulmod (m <= 3_037_000_499) vs Peasant helper (m > 3_037_000_499)
    fast_entry = bldr.new_block("mod_fast")
    slow_entry = bldr.new_block("mod_peasant")
    done_blk = bldr.new_block("mod_done")
    m_final_x = bldr.new_mem(IRType.I64)
    bldr.store(dispatch_path, m_final_x, c0, init=True)
    bldr.branch_cmp(dispatch_path, 3, m_reg, c_fast_lim, fast_entry, slow_entry)

    def _emit_exp_loop(loop_entry: str, *, use_peasant: bool) -> None:
        m_ra = bldr.new_mem(IRType.I64)
        m_rb = bldr.new_mem(IRType.I64)
        m_ca = bldr.new_mem(IRType.I64)
        m_cb = bldr.new_mem(IRType.I64)
        m_rem = bldr.new_mem(IRType.I64)

        bldr.store(loop_entry, m_ra, c1, init=True)
        bldr.store(loop_entry, m_rb, c0, init=True)
        bldr.store(loop_entry, m_ca, bldr.mod_nonneg(loop_entry, a_reg, m_reg), init=True)
        bldr.store(loop_entry, m_cb, bldr.mod_nonneg(loop_entry, b_reg, m_reg), init=True)
        bldr.store(loop_entry, m_rem, steps_reg, init=True)

        cond = bldr.new_block("exp_cond")
        body = bldr.new_block("exp_body")
        odd_blk = bldr.new_block("exp_odd")
        shift_blk = bldr.new_block("exp_shift")
        sq_blk = bldr.new_block("exp_sq")
        fin_blk = bldr.new_block("exp_fin")
        c2 = bldr.const_i64(loop_entry, 2)

        bldr.jump(loop_entry, cond)
        rem_v = bldr.load(cond, m_rem)
        bldr.branch_cmp(cond, 4, rem_v, c0, body, fin_blk)

        rem_b = bldr.load(body, m_rem)
        half = bldr.div(body, rem_b, c2)
        twice = bldr.mul(body, half, c2)
        bit = bldr.sub(body, rem_b, twice)
        bldr.store(body, m_rem, half)
        bldr.branch_cmp(body, 1, bit, c0, odd_blk, shift_blk)

        # if bit != 0: res_b = (cur_a * res_b + cur_b) % m; res_a = (cur_a * res_a) % m
        ca_o = bldr.load(odd_blk, m_ca)
        rb_o = bldr.load(odd_blk, m_rb)
        cb_o = bldr.load(odd_blk, m_cb)
        ra_o = bldr.load(odd_blk, m_ra)
        prod_rb = _emit_mulmod_step(bldr, odd_blk, ca_o, rb_o, m_reg, use_peasant_helper=use_peasant)
        new_ra = _emit_mulmod_step(bldr, odd_blk, ca_o, ra_o, m_reg, use_peasant_helper=use_peasant)
        bldr.store(odd_blk, m_ra, new_ra)
        new_rb, odd_blk2 = _emit_add_mod(bldr, odd_blk, prod_rb, cb_o, m_reg)
        bldr.store(odd_blk2, m_rb, new_rb)
        bldr.jump(odd_blk2, shift_blk)

        rem_s = bldr.load(shift_blk, m_rem)
        bldr.branch_cmp(shift_blk, 4, rem_s, c0, sq_blk, cond)

        ca_s = bldr.load(sq_blk, m_ca)
        cb_s = bldr.load(sq_blk, m_cb)
        prod_cb = _emit_mulmod_step(bldr, sq_blk, ca_s, cb_s, m_reg, use_peasant_helper=use_peasant)
        new_ca = _emit_mulmod_step(bldr, sq_blk, ca_s, ca_s, m_reg, use_peasant_helper=use_peasant)
        bldr.store(sq_blk, m_ca, new_ca)
        new_cb, sq_blk2 = _emit_add_mod(bldr, sq_blk, prod_cb, cb_s, m_reg)
        bldr.store(sq_blk2, m_cb, new_cb)
        bldr.jump(sq_blk2, cond)

        # Finalize: (res_a * (x0 % m) + res_b) % m
        x0_m = bldr.mod_nonneg(fin_blk, x0_reg, m_reg)
        ra_f = bldr.load(fin_blk, m_ra)
        rb_f = bldr.load(fin_blk, m_rb)
        term = _emit_mulmod_step(bldr, fin_blk, ra_f, x0_m, m_reg, use_peasant_helper=use_peasant)
        ans, fin_blk2 = _emit_add_mod(bldr, fin_blk, term, rb_f, m_reg)
        bldr.store(fin_blk2, m_final_x, ans)
        bldr.jump(fin_blk2, done_blk)

    _emit_exp_loop(fast_entry, use_peasant=False)
    _emit_exp_loop(slow_entry, use_peasant=True)

    final_x = bldr.load(done_blk, m_final_x)
    _emit_sync_and_finish(
        bldr, done_blk, rec, i0_reg, steps_reg, [final_x], post_loop_blk, fallback_blk
    )
    return True


def _lower_scalar_unit_slope(
    bldr: _IRFnBuilder,
    rec: RecognizerResult,
    ready_blk: str,
    i0_reg: int,
    steps_reg: int,
    fallback_blk: str,
    post_loop_blk: str,
) -> bool:
    """Lower unmodular x_{t+1} = x_t + b (a == 1) to checked O(1) closed form x0 + T*b."""
    if len(rec.initial_state_exprs) != 1 or rec.modulus_expr is not None:
        return False
    a_expr = rec.transition_matrix[0][0]
    if not (a_expr.is_constant() and a_expr.const == 1):
        return False

    x0_reg = bldr.emit_param_expr(ready_blk, rec.initial_state_exprs[0])
    b_reg = bldr.emit_param_expr(ready_blk, rec.affine_bias[0])
    c0 = bldr.const_i64(ready_blk, 0)
    c_i64max = bldr.const_i64(ready_blk, I64_MAX)

    m_ans = bldr.new_mem(IRType.I64)
    bldr.store(ready_blk, m_ans, x0_reg, init=True)

    b_eq0 = bldr.new_block("u_b0")
    b_nz = bldr.new_block("u_bnz")
    b_pos = bldr.new_block("u_bpos")
    b_neg = bldr.new_block("u_bneg")
    done_blk = bldr.new_block("u_done")

    bldr.branch_cmp(ready_blk, 0, b_reg, c0, b_eq0, b_nz)
    bldr.jump(b_eq0, done_blk)

    bldr.branch_cmp(b_nz, 4, b_reg, c0, b_pos, b_neg)

    # b > 0: if x0 >= 0 require steps <= (I64_MAX - x0) / b; if x0 < 0 require steps <= I64_MAX / b
    bp_x0ge = bldr.new_block("bp_ge")
    bp_x0lt = bldr.new_block("bp_lt")
    bp_ok = bldr.new_block("bp_ok")
    bldr.branch_cmp(b_pos, 5, x0_reg, c0, bp_x0ge, bp_x0lt)

    room_pos = bldr.sub(bp_x0ge, c_i64max, x0_reg)
    lim_pos = bldr.div(bp_x0ge, room_pos, b_reg)
    bldr.branch_cmp(bp_x0ge, 3, steps_reg, lim_pos, bp_ok, fallback_blk)

    lim_lt = bldr.div(bp_x0lt, c_i64max, b_reg)
    bldr.branch_cmp(bp_x0lt, 3, steps_reg, lim_lt, bp_ok, fallback_blk)

    delta_p = bldr.mul(bp_ok, steps_reg, b_reg)
    bldr.store(bp_ok, m_ans, bldr.add(bp_ok, x0_reg, delta_p))
    bldr.jump(bp_ok, done_blk)

    # b < 0: require b > I64_MIN so neg_b = -b fits i64, and conservative bound in [-I64_MAX, I64_MAX]
    c_i64min = bldr.const_i64(b_neg, I64_MIN)
    bn_safe = bldr.new_block("bn_safe")
    bn_x0gt = bldr.new_block("bn_gt")
    bn_x0le = bldr.new_block("bn_le")
    bn_ok = bldr.new_block("bn_ok")
    bldr.branch_cmp(b_neg, 4, b_reg, c_i64min, bn_safe, fallback_blk)
    neg_b = bldr.sub(bn_safe, c0, b_reg)
    bldr.branch_cmp(bn_safe, 4, x0_reg, c0, bn_x0gt, bn_x0le)

    lim_gt = bldr.div(bn_x0gt, c_i64max, neg_b)
    bldr.branch_cmp(bn_x0gt, 3, steps_reg, lim_gt, bn_ok, fallback_blk)

    room_le = bldr.add(bn_x0le, c_i64max, x0_reg)  # x0 <= 0 -> room_le in [-1, I64_MAX]
    bldr.branch_cmp(bn_x0le, 5, room_le, c0, bn_ok_pre := bldr.new_block("bn_le2"), fallback_blk)
    lim_le = bldr.div(bn_ok_pre, room_le, neg_b)
    bldr.branch_cmp(bn_ok_pre, 3, steps_reg, lim_le, bn_ok, fallback_blk)

    delta_n = bldr.mul(bn_ok, steps_reg, b_reg)
    bldr.store(bn_ok, m_ans, bldr.add(bn_ok, x0_reg, delta_n))
    bldr.jump(bn_ok, done_blk)

    _emit_sync_and_finish(
        bldr, done_blk, rec, i0_reg, steps_reg, [bldr.load(done_blk, m_ans)], post_loop_blk, fallback_blk
    )
    return True


def _lower_fibonacci_fast_doubling(
    bldr: _IRFnBuilder,
    rec: RecognizerResult,
    ready_blk: str,
    i0_reg: int,
    steps_reg: int,
    fallback_blk: str,
    post_loop_blk: str,
) -> bool:
    """Lower checked i64 Fibonacci recurrence into O(log T) top-down fast doubling."""
    if rec.specialization != "FIBONACCI_FAST_DOUBLING" or len(rec.initial_state_exprs) != 2:
        return False

    x0_r = bldr.emit_param_expr(ready_blk, rec.initial_state_exprs[0])
    x1_r = bldr.emit_param_expr(ready_blk, rec.initial_state_exprs[1])
    c0 = bldr.const_i64(ready_blk, 0)
    c1 = bldr.const_i64(ready_blk, 1)
    c2 = bldr.const_i64(ready_blk, 2)
    c91 = bldr.const_i64(ready_blk, 91)

    chk_x1 = bldr.new_block("fib_x1")
    init_mask = bldr.new_block("fib_mask")

    if rec.modulus_expr is not None:
        # Modular Fibonacci fast doubling up to 1e12+
        m_reg = bldr.emit_param_expr(ready_blk, rec.modulus_expr)
        c_safe = bldr.const_i64(ready_blk, _SAFE_PEASANT_LIMIT // 2)
        c_fast = bldr.const_i64(ready_blk, _FAST_MULMOD_LIMIT)
        chk_m0 = bldr.new_block("fib_m0")
        chk_m1 = bldr.new_block("fib_m1")
        bldr.branch_cmp(ready_blk, 0, x0_r, c0, chk_x1, fallback_blk)
        bldr.branch_cmp(chk_x1, 0, x1_r, c1, chk_m0, fallback_blk)
        bldr.branch_cmp(chk_m0, 4, m_reg, c1, chk_m1, fallback_blk)  # m >= 2 guarantees 0 <= a0, b0 < m even when a=b unreduced
        bldr.branch_cmp(chk_m1, 3, m_reg, c_safe, init_mask, fallback_blk)
    else:
        # Unmodular checked i64: safe for 0 <= n <= 91; n >= 92 falls back to trap cleanly
        chk_bound = bldr.new_block("fib_bound")
        bldr.branch_cmp(ready_blk, 0, x0_r, c0, chk_x1, fallback_blk)
        bldr.branch_cmp(chk_x1, 0, x1_r, c1, chk_bound, fallback_blk)
        bldr.branch_cmp(chk_bound, 3, steps_reg, c91, init_mask, fallback_blk)

    # Top-down binary fast doubling
    half_s = bldr.div(init_mask, steps_reg, c2)
    m_mask = bldr.new_mem(IRType.I64)
    m_rem = bldr.new_mem(IRType.I64)
    m_fa = bldr.new_mem(IRType.I64)
    m_fb = bldr.new_mem(IRType.I64)

    bldr.store(init_mask, m_mask, c1, init=True)
    bldr.store(init_mask, m_rem, steps_reg, init=True)
    bldr.store(init_mask, m_fa, c0, init=True)
    bldr.store(init_mask, m_fb, c1 if rec.modulus_expr is None else bldr.mod_nonneg(init_mask, c1, m_reg), init=True)

    mask_cond = bldr.new_block("fib_mcond")
    mask_dbl = bldr.new_block("fib_mdbl")
    fd_cond = bldr.new_block("fib_fdcond")
    fd_body = bldr.new_block("fib_fdbody")
    done_blk = bldr.new_block("fib_done")

    bldr.jump(init_mask, mask_cond)
    mv = bldr.load(mask_cond, m_mask)
    bldr.branch_cmp(mask_cond, 3, mv, half_s, mask_dbl, fd_cond)
    bldr.store(mask_dbl, m_mask, bldr.mul(mask_dbl, bldr.load(mask_dbl, m_mask), c2))
    bldr.jump(mask_dbl, mask_cond)

    cur_mask = bldr.load(fd_cond, m_mask)
    bldr.branch_cmp(fd_cond, 4, cur_mask, c0, fd_body, done_blk)

    a_v = bldr.load(fd_body, m_fa)
    b_v = bldr.load(fd_body, m_fb)
    if rec.modulus_expr is None:
        two_b = bldr.add(fd_body, b_v, b_v)
        two_b_m_a = bldr.sub(fd_body, two_b, a_v)
        c_v = bldr.mul(fd_body, a_v, two_b_m_a)
        d_v = bldr.add(fd_body, bldr.mul(fd_body, a_v, a_v), bldr.mul(fd_body, b_v, b_v))
        step_blk = fd_body
    else:
        # Guard inline vs peasant mulmod cleanly via call to _MULMOD_HELPER_NAME when m > fast_lim,
        # or inline when m <= fast_lim. Here we check runtime fast path once.
        two_b, b_tb = _emit_add_mod(bldr, fd_body, b_v, b_v, m_reg)
        # two_b_m_a = (two_b - a_v) mod m = (two_b + (m - a_v)) mod m
        m_m_a = bldr.sub(b_tb, m_reg, a_v)
        two_b_m_a, b_tma = _emit_add_mod(bldr, b_tb, two_b, m_m_a, m_reg)
        m_cv = bldr.new_mem(IRType.I64)
        m_dv = bldr.new_mem(IRType.I64)
        bldr.store(b_tma, m_cv, c0, init=True)
        bldr.store(b_tma, m_dv, c0, init=True)

        f_path = bldr.new_block("fibm_fast")
        p_path = bldr.new_block("fibm_peasant")
        j_path = bldr.new_block("fibm_join")
        bldr.branch_cmp(b_tma, 3, m_reg, c_fast, f_path, p_path)
        for pb, use_p in ((f_path, False), (p_path, True)):
            cv = _emit_mulmod_step(bldr, pb, a_v, two_b_m_a, m_reg, use_peasant_helper=use_p)
            aa = _emit_mulmod_step(bldr, pb, a_v, a_v, m_reg, use_peasant_helper=use_p)
            bb = _emit_mulmod_step(bldr, pb, b_v, b_v, m_reg, use_peasant_helper=use_p)
            dv, pb2 = _emit_add_mod(bldr, pb, aa, bb, m_reg)
            bldr.store(pb2, m_cv, cv)
            bldr.store(pb2, m_dv, dv)
            bldr.jump(pb2, j_path)
        c_v = bldr.load(j_path, m_cv)
        d_v = bldr.load(j_path, m_dv)
        step_blk = j_path

    bit1_blk = bldr.new_block("fib_bit1")
    bit0_blk = bldr.new_block("fib_bit0")
    shift_blk = bldr.new_block("fib_shift")
    rem_now = bldr.load(step_blk, m_rem)
    mask_now = bldr.load(step_blk, m_mask)
    bldr.branch_cmp(step_blk, 5, rem_now, mask_now, bit1_blk, bit0_blk)

    bldr.store(bit1_blk, m_rem, bldr.sub(bit1_blk, rem_now, mask_now))
    bldr.store(bit1_blk, m_fa, d_v)
    if rec.modulus_expr is None:
        bldr.store(bit1_blk, m_fb, bldr.add(bit1_blk, c_v, d_v))
        bldr.jump(bit1_blk, shift_blk)
    else:
        cd_v, bit1_b2 = _emit_add_mod(bldr, bit1_blk, c_v, d_v, m_reg)
        bldr.store(bit1_b2, m_fb, cd_v)
        bldr.jump(bit1_b2, shift_blk)

    bldr.store(bit0_blk, m_fa, c_v)
    bldr.store(bit0_blk, m_fb, d_v)
    bldr.jump(bit0_blk, shift_blk)

    bldr.store(shift_blk, m_mask, bldr.div(shift_blk, bldr.load(shift_blk, m_mask), c2))
    bldr.jump(shift_blk, fd_cond)

    final_a = bldr.load(done_blk, m_fa)
    final_b = bldr.load(done_blk, m_fb)
    _emit_sync_and_finish(
        bldr, done_blk, rec, i0_reg, steps_reg, [final_a, final_b], post_loop_blk, fallback_blk
    )
    return True


def _lower_triangular_2x2_unmodular(
    bldr: _IRFnBuilder,
    rec: RecognizerResult,
    ready_blk: str,
    i0_reg: int,
    steps_reg: int,
    fallback_blk: str,
    post_loop_blk: str,
) -> bool:
    """Lower O(1) arithmetic-series 2D recurrence s += c*i + b0, i += b1 (supporting dynamic s0, i0, b0)."""
    if len(rec.initial_state_exprs) != 2 or rec.modulus_expr is not None:
        return False
    a00, a01 = rec.transition_matrix[0]
    a10, a11 = rec.transition_matrix[1]
    b0_e, b1_e = rec.affine_bias
    if not (
        a00.is_constant() and a00.const == 1
        and a01.is_constant()
        and a10.is_constant() and a10.const == 0
        and a11.is_constant() and a11.const == 1
        and b1_e.is_constant()
    ):
        return False

    c = a01.const
    b1 = b1_e.const
    quad_coeff = c * b1
    if quad_coeff < 0 or b1 < 0:
        return False

    s0_reg = bldr.emit_param_expr(ready_blk, rec.initial_state_exprs[0])
    i_init_reg = bldr.emit_param_expr(ready_blk, rec.initial_state_exprs[1])
    b0_reg = bldr.emit_param_expr(ready_blk, b0_e)

    c0 = bldr.const_i64(ready_blk, 0)
    c1 = bldr.const_i64(ready_blk, 1)
    c2 = bldr.const_i64(ready_blk, 2)
    c_i64max = bldr.const_i64(ready_blk, I64_MAX)
    half_max = I64_MAX // 2

    # Guard s0 >= 0 and safe magnitude for c * i_init + b0 without intermediate overflow
    cur = ready_blk
    chk_s0 = bldr.new_block("tri_s0")
    bldr.branch_cmp(cur, 5, s0_reg, c0, chk_s0, fallback_blk)
    cur = chk_s0

    if abs(c) > 0:
        lim_i = bldr.const_i64(cur, half_max // abs(c))
        chk_i_hi = bldr.new_block("tri_ihi")
        chk_i_lo = bldr.new_block("tri_ilo")
        bldr.branch_cmp(cur, 3, i_init_reg, lim_i, chk_i_hi, fallback_blk)
        lim_i_lo = bldr.const_i64(chk_i_hi, -(half_max // abs(c)))
        bldr.branch_cmp(chk_i_hi, 5, i_init_reg, lim_i_lo, chk_i_lo, fallback_blk)
        cur = chk_i_lo

    lim_b0_hi = bldr.const_i64(cur, half_max)
    lim_b0_lo = bldr.const_i64(cur, -half_max)
    chk_b_hi = bldr.new_block("tri_bhi")
    chk_b_lo = bldr.new_block("tri_blo")
    bldr.branch_cmp(cur, 3, b0_reg, lim_b0_hi, chk_b_hi, fallback_blk)
    bldr.branch_cmp(chk_b_hi, 5, b0_reg, lim_b0_lo, chk_b_lo, fallback_blk)
    cur = chk_b_lo

    if c == 0:
        lin_reg = b0_reg
    else:
        c_c = bldr.const_i64(cur, c)
        lin_reg = bldr.add(cur, bldr.mul(cur, c_c, i_init_reg), b0_reg)

    # Require lin_coeff >= 0, and guard i_final = i_init + steps * b1 <= I64_MAX and steps <= quad ceiling
    chk_lin = bldr.new_block("tri_lin_ok")
    bldr.branch_cmp(cur, 5, lin_reg, c0, chk_lin, fallback_blk)
    cur = chk_lin

    t_quad_cap = (
        4_000_000_000
        if quad_coeff <= 1
        else min(4_000_000_000, max(1, int((2 * I64_MAX // quad_coeff) ** 0.5) - 10))
    )
    c_safe_t = bldr.const_i64(cur, t_quad_cap)
    ok_q = bldr.new_block("tri_okq")
    bldr.branch_cmp(cur, 3, steps_reg, c_safe_t, ok_q, fallback_blk)
    cur = ok_q

    if b1 > 0:
        chk_i_neg = bldr.new_block("tri_ineg")
        chk_i_pos = bldr.new_block("tri_ipos")
        ok_ind = bldr.new_block("tri_ok_ind")
        c_b1 = bldr.const_i64(cur, b1)
        bldr.branch_cmp(cur, 5, i_init_reg, c0, chk_i_pos, chk_i_neg)
        max_stp_p = bldr.div(chk_i_pos, bldr.sub(chk_i_pos, c_i64max, i_init_reg), c_b1)
        bldr.branch_cmp(chk_i_pos, 3, steps_reg, max_stp_p, ok_ind, fallback_blk)
        max_stp_n = bldr.div(chk_i_neg, c_i64max, c_b1)
        bldr.branch_cmp(chk_i_neg, 3, steps_reg, max_stp_n, ok_ind, fallback_blk)
        cur = ok_ind

    # Guard term_lin = steps * lin_coeff <= I64_MAX - s0 before multiplying
    m_lin = bldr.new_mem(IRType.I64)
    bldr.store(cur, m_lin, c0, init=True)
    lin_zero = bldr.new_block("tri_lz")
    lin_pos = bldr.new_block("tri_lp")
    lin_ok = bldr.new_block("tri_lok")
    after_lin = bldr.new_block("tri_after_lin")
    bldr.branch_cmp(cur, 4, lin_reg, c0, lin_pos, lin_zero)
    bldr.jump(lin_zero, after_lin)
    avail_lin = bldr.sub(lin_pos, c_i64max, s0_reg)
    lim_lin = bldr.div(lin_pos, avail_lin, lin_reg)
    bldr.branch_cmp(lin_pos, 3, steps_reg, lim_lin, lin_ok, fallback_blk)
    bldr.store(lin_ok, m_lin, bldr.mul(lin_ok, steps_reg, lin_reg))
    bldr.jump(lin_ok, after_lin)

    # Compute tri = T*(T-1)/2 using parity without overflowing T*T
    m_tri = bldr.new_mem(IRType.I64)
    bldr.store(after_lin, m_tri, c0, init=True)
    tm1 = bldr.sub(after_lin, steps_reg, c1)
    half_t = bldr.div(after_lin, steps_reg, c2)
    rem_t = bldr.sub(after_lin, steps_reg, bldr.mul(after_lin, half_t, c2))
    even_blk = bldr.new_block("tri_even")
    odd_blk = bldr.new_block("tri_odd")
    fin_blk = bldr.new_block("tri_fin")
    bldr.branch_cmp(after_lin, 0, rem_t, c0, even_blk, odd_blk)
    bldr.store(even_blk, m_tri, bldr.mul(even_blk, half_t, tm1))
    bldr.jump(even_blk, fin_blk)
    bldr.store(odd_blk, m_tri, bldr.mul(odd_blk, steps_reg, bldr.div(odd_blk, tm1, c2)))
    bldr.jump(odd_blk, fin_blk)

    tri_v = bldr.load(fin_blk, m_tri)
    term_lin = bldr.load(fin_blk, m_lin)
    c_b1_f = bldr.const_i64(fin_blk, b1)
    c_qc = bldr.const_i64(fin_blk, quad_coeff)
    avail2 = bldr.sub(fin_blk, bldr.sub(fin_blk, c_i64max, s0_reg), term_lin)

    if quad_coeff > 0:
        max_tri_allow = bldr.div(fin_blk, avail2, c_qc)
        chk_add = bldr.new_block("tri_done")
        bldr.branch_cmp(fin_blk, 3, tri_v, max_tri_allow, chk_add, fallback_blk)
        term_quad = bldr.mul(chk_add, tri_v, c_qc)
        s_final = bldr.add(chk_add, bldr.add(chk_add, s0_reg, term_lin), term_quad)
    else:
        chk_add = fin_blk
        s_final = bldr.add(chk_add, s0_reg, term_lin)

    i_final = bldr.add(chk_add, i_init_reg, bldr.mul(chk_add, steps_reg, c_b1_f))
    _emit_sync_and_finish(
        bldr, chk_add, rec, i0_reg, steps_reg, [s_final, i_final], post_loop_blk, fallback_blk
    )
    return True


def _lower_modular_2x2_affine(
    bldr: _IRFnBuilder,
    rec: RecognizerResult,
    ready_blk: str,
    i0_reg: int,
    steps_reg: int,
    fallback_blk: str,
    post_loop_blk: str,
) -> bool:
    """Lower 2-variable modular affine x_{t+1} = (A x_t + b) % m to O(log T) IR matpow."""
    if len(rec.initial_state_exprs) != 2 or rec.modulus_expr is None:
        return False

    a_regs = [
        [bldr.emit_param_expr(ready_blk, rec.transition_matrix[i][j]) for j in range(2)]
        for i in range(2)
    ]
    b_regs = [bldr.emit_param_expr(ready_blk, rec.affine_bias[i]) for i in range(2)]
    x_regs = [bldr.emit_param_expr(ready_blk, rec.initial_state_exprs[i]) for i in range(2)]
    m_reg = bldr.emit_param_expr(ready_blk, rec.modulus_expr)

    c0 = bldr.const_i64(ready_blk, 0)
    c1 = bldr.const_i64(ready_blk, 1)
    c2 = bldr.const_i64(ready_blk, 2)
    c_i64max = bldr.const_i64(ready_blk, I64_MAX)
    c_safe_peasant = bldr.const_i64(ready_blk, _SAFE_PEASANT_LIMIT)
    c_fast_lim = bldr.const_i64(ready_blk, _FAST_MULMOD_LIMIT)

    # Guard m > 0, m <= SAFE_PEASANT_LIMIT, all coeffs >= 0, and row sums <= I64_MAX
    cur_chk = ready_blk
    for val_r in [m_reg, a_regs[0][0], a_regs[0][1], a_regs[1][0], a_regs[1][1], b_regs[0], b_regs[1], x_regs[0], x_regs[1]]:
        nxt = bldr.new_block("m2_chk")
        rel = 4 if val_r == m_reg else 5
        bldr.branch_cmp(cur_chk, rel, val_r, c0, nxt, fallback_blk)
        cur_chk = nxt
    chk_m_hi = cur_chk
    chk_row0 = bldr.new_block("m2_row0")
    bldr.branch_cmp(chk_m_hi, 3, m_reg, c_safe_peasant, chk_row0, fallback_blk)

    # Find max_x = max(m - 1, x0, x1) for checking original numerator A_i0*max_x + A_i1*max_x + b_i <= I64_MAX
    mm1 = bldr.sub(chk_row0, m_reg, c1)
    m_max_x = bldr.new_mem(IRType.I64)
    bldr.store(chk_row0, m_max_x, mm1, init=True)
    for xv in x_regs:
        up_b = bldr.new_block("m2_upx")
        cont_b = bldr.new_block("m2_contx")
        cur_mx = bldr.load(chk_row0, m_max_x)
        bldr.branch_cmp(chk_row0, 4, xv, cur_mx, up_b, cont_b)
        bldr.store(up_b, m_max_x, xv)
        bldr.jump(up_b, cont_b)
        chk_row0 = cont_b

    max_x_v = bldr.load(chk_row0, m_max_x)
    for i in range(2):
        row_a_sum = bldr.add(chk_row0, a_regs[i][0], a_regs[i][1])
        nxt_r = bldr.new_block(f"m2_ra{i}")
        after_r = bldr.new_block(f"m2_after{i}")
        bldr.branch_cmp(chk_row0, 4, row_a_sum, c0, nxt_r, after_r)
        rem_cap = bldr.sub(nxt_r, c_i64max, b_regs[i])
        max_allow = bldr.div(nxt_r, rem_cap, row_a_sum)
        bldr.branch_cmp(nxt_r, 3, max_x_v, max_allow, after_r, fallback_blk)
        chk_row0 = after_r

    # Build composition loop twice (fast inline vs peasant helper)
    m_out0 = bldr.new_mem(IRType.I64)
    m_out1 = bldr.new_mem(IRType.I64)
    bldr.store(chk_row0, m_out0, c0, init=True)
    bldr.store(chk_row0, m_out1, c0, init=True)
    fast_entry = bldr.new_block("m2_fast")
    slow_entry = bldr.new_block("m2_peasant")
    done_blk = bldr.new_block("m2_done")
    bldr.branch_cmp(chk_row0, 3, m_reg, c_fast_lim, fast_entry, slow_entry)

    def _emit_compose_mm(blk: str, p_m: tuple[int, ...], q_m: tuple[int, ...], *, use_peasant: bool) -> tuple[list[int], str]:
        # p_m, q_m = (00, 01, 10, 11, v0, v1); computes p o q
        p00, p01, p10, p11, pv0, pv1 = p_m
        q00, q01, q10, q11, qv0, qv1 = q_m

        def mm2_dot(a0: int, b0: int, a1: int, b1: int, cur_b: str) -> tuple[int, str]:
            t0 = _emit_mulmod_step(bldr, cur_b, a0, b0, m_reg, use_peasant_helper=use_peasant)
            t1 = _emit_mulmod_step(bldr, cur_b, a1, b1, m_reg, use_peasant_helper=use_peasant)
            return _emit_add_mod(bldr, cur_b, t0, t1, m_reg)

        n00, blk = mm2_dot(p00, q00, p01, q10, blk)
        n01, blk = mm2_dot(p00, q01, p01, q11, blk)
        n10, blk = mm2_dot(p10, q00, p11, q10, blk)
        n11, blk = mm2_dot(p10, q01, p11, q11, blk)
        t_v0, blk = mm2_dot(p00, qv0, p01, qv1, blk)
        nv0, blk = _emit_add_mod(bldr, blk, t_v0, pv0, m_reg)
        t_v1, blk = mm2_dot(p10, qv0, p11, qv1, blk)
        nv1, blk = _emit_add_mod(bldr, blk, t_v1, pv1, m_reg)
        return [n00, n01, n10, n11, nv0, nv1], blk

    def _emit_2x2_loop(loop_entry: str, *, use_peasant: bool) -> None:
        r_mems = [bldr.new_mem(IRType.I64) for _ in range(6)]
        c_mems = [bldr.new_mem(IRType.I64) for _ in range(6)]
        m_rem = bldr.new_mem(IRType.I64)

        for mem, val in zip(r_mems, (c1, c0, c0, c1, c0, c0), strict=True):
            bldr.store(loop_entry, mem, val, init=True)
        init_cs = (
            bldr.mod_nonneg(loop_entry, a_regs[0][0], m_reg),
            bldr.mod_nonneg(loop_entry, a_regs[0][1], m_reg),
            bldr.mod_nonneg(loop_entry, a_regs[1][0], m_reg),
            bldr.mod_nonneg(loop_entry, a_regs[1][1], m_reg),
            bldr.mod_nonneg(loop_entry, b_regs[0], m_reg),
            bldr.mod_nonneg(loop_entry, b_regs[1], m_reg),
        )
        for mem, val in zip(c_mems, init_cs, strict=True):
            bldr.store(loop_entry, mem, val, init=True)
        bldr.store(loop_entry, m_rem, steps_reg, init=True)

        cond = bldr.new_block("m2_cond")
        body = bldr.new_block("m2_body")
        odd_b = bldr.new_block("m2_odd")
        shift_b = bldr.new_block("m2_shift")
        sq_b = bldr.new_block("m2_sq")
        fin_b = bldr.new_block("m2_fin")
        bldr.jump(loop_entry, cond)
        bldr.branch_cmp(cond, 4, bldr.load(cond, m_rem), c0, body, fin_b)

        rv = bldr.load(body, m_rem)
        half = bldr.div(body, rv, c2)
        bit = bldr.sub(body, rv, bldr.mul(body, half, c2))
        bldr.store(body, m_rem, half)
        bldr.branch_cmp(body, 1, bit, c0, odd_b, shift_b)

        c_vals = tuple(bldr.load(odd_b, cm) for cm in c_mems)
        r_vals = tuple(bldr.load(odd_b, rm) for rm in r_mems)
        new_r, odd_b2 = _emit_compose_mm(odd_b, c_vals, r_vals, use_peasant=use_peasant)
        for rm, nv in zip(r_mems, new_r, strict=True):
            bldr.store(odd_b2, rm, nv)
        bldr.jump(odd_b2, shift_b)

        bldr.branch_cmp(shift_b, 4, bldr.load(shift_b, m_rem), c0, sq_b, cond)
        cs_vals = tuple(bldr.load(sq_b, cm) for cm in c_mems)
        new_c, sq_b2 = _emit_compose_mm(sq_b, cs_vals, cs_vals, use_peasant=use_peasant)
        for cm, nv in zip(c_mems, new_c, strict=True):
            bldr.store(sq_b2, cm, nv)
        bldr.jump(sq_b2, cond)

        x0_m = bldr.mod_nonneg(fin_b, x_regs[0], m_reg)
        x1_m = bldr.mod_nonneg(fin_b, x_regs[1], m_reg)
        fr00, fr01, fr10, fr11, frv0, frv1 = [bldr.load(fin_b, rm) for rm in r_mems]
        p0a = _emit_mulmod_step(bldr, fin_b, fr00, x0_m, m_reg, use_peasant_helper=use_peasant)
        p0b = _emit_mulmod_step(bldr, fin_b, fr01, x1_m, m_reg, use_peasant_helper=use_peasant)
        s0_t, fin_b = _emit_add_mod(bldr, fin_b, p0a, p0b, m_reg)
        out0, fin_b = _emit_add_mod(bldr, fin_b, s0_t, frv0, m_reg)
        p1a = _emit_mulmod_step(bldr, fin_b, fr10, x0_m, m_reg, use_peasant_helper=use_peasant)
        p1b = _emit_mulmod_step(bldr, fin_b, fr11, x1_m, m_reg, use_peasant_helper=use_peasant)
        s1_t, fin_b = _emit_add_mod(bldr, fin_b, p1a, p1b, m_reg)
        out1, fin_b = _emit_add_mod(bldr, fin_b, s1_t, frv1, m_reg)
        bldr.store(fin_b, m_out0, out0)
        bldr.store(fin_b, m_out1, out1)
        bldr.jump(fin_b, done_blk)

    _emit_2x2_loop(fast_entry, use_peasant=False)
    _emit_2x2_loop(slow_entry, use_peasant=True)

    _emit_sync_and_finish(
        bldr,
        done_blk,
        rec,
        i0_reg,
        steps_reg,
        [bldr.load(done_blk, m_out0), bldr.load(done_blk, m_out1)],
        post_loop_blk,
        fallback_blk,
    )
    return True


@dataclass(frozen=True, slots=True)
class _CachedLoweringEntry:
    source_fn_sha: str
    target_fn_sha: str
    new_fn: IRFunction
    ok: bool
    certificate: TransformationCertificate | None
    verdict: CheckerVerdict | None
    skip_reason: str | None
    needs_mulmod: bool


class PredictiveLoweringCache:
    """Thread-safe invalidating cache for predictive IR lowering per function."""

    def __init__(
        self,
        *,
        max_entries: int = 256,
        disk_dir: str | Path | None = None,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _CachedLoweringEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.stores = 0
        self.corruptions = 0

    @staticmethod
    def build_key(
        *,
        fn_name: str,
        fn_ir_sha: str,
        source_sha: str,
        small_t_cutoff: int | None,
        verify_with_checker: bool,
        use_selector: bool,
        costs: CostModelParams | None,
        allow_fp_reassociation: bool,
        extra_flags: Mapping[str, Any] | None = None,
    ) -> str:
        payload = {
            "ir_schema_version": IR_SCHEMA_VERSION,
            "lowering_abi": "v5_scev_cr1",
            "compiler_version": COMPILER_VERSION,
            "checker_version": CHECKER_VERSION,
            "fn_name": fn_name,
            "fn_ir_sha": fn_ir_sha,
            "source_sha": source_sha,
            "small_t_cutoff": small_t_cutoff,
            "verify_with_checker": bool(verify_with_checker),
            "use_selector": bool(use_selector),
            "costs": asdict(costs or CostModelParams()),
            "allow_fp_reassociation": bool(allow_fp_reassociation),
            "extra_flags": dict(sorted(extra_flags.items())) if extra_flags else {},
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(
        self,
        key: str,
        expected_src_fn_sha: str,
        orig_fn: IRFunction | None = None,
    ) -> _CachedLoweringEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                if (
                    entry.source_fn_sha == expected_src_fn_sha
                    and hash_ir_function(entry.new_fn) == entry.target_fn_sha
                ):
                    self._entries.move_to_end(key)
                    self.hits += 1
                    return entry
                del self._entries[key]
                self.corruptions += 1

            if self.disk_dir is not None:
                path = self.disk_dir / f"{key}.json"
                if path.exists():
                    from .ir_serialization import IRSerializationError, deserialize_ir
                    from .verifier import IRVerificationError

                    try:
                        record = json.loads(path.read_text(encoding="utf-8"))
                        if (
                            not isinstance(record, dict)
                            or record.get("format_version") != 1
                            or record.get("cache_key") != key
                            or not isinstance(record.get("payload"), dict)
                        ):
                            raise ValueError("invalid lowering cache envelope")
                        payload = record["payload"]
                        payload_raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
                        if hashlib.sha256(payload_raw).hexdigest() != record.get("payload_sha256"):
                            raise ValueError("lowering cache checksum mismatch")
                        if payload.get("source_fn_sha") != expected_src_fn_sha:
                            raise ValueError("source fn sha mismatch")
                        ok_flag = bool(payload["ok"])
                        target_fn_sha = str(payload["target_fn_sha"])
                        if not ok_flag and payload.get("ir_json") is None:
                            if orig_fn is None or target_fn_sha != expected_src_fn_sha:
                                raise ValueError("missing original fn for skipped lowering cache entry")
                            rebuilt_fn = orig_fn
                        else:
                            mod = deserialize_ir(payload["ir_json"])
                            expected_len = 2 if bool(payload.get("needs_mulmod", False)) else 1
                            if len(mod.functions) != expected_len:
                                raise ValueError("unexpected function count in cached IR")
                            rebuilt_fn = replace(
                                mod.functions[0],
                                exported=bool(payload.get("exported", False)),
                                external=bool(payload.get("external", False)),
                            )
                            if hash_ir_function(rebuilt_fn) != target_fn_sha:
                                raise ValueError("deserialized target IR sha mismatch")
                        verdict_raw = payload.get("verdict")
                        verdict = _deserialize_verdict(verdict_raw) if isinstance(verdict_raw, dict) else None
                        cert_raw = payload.get("certificate")
                        if verdict is not None:
                            cert = verdict.updated_certificate
                        elif isinstance(cert_raw, dict):
                            cert = _deserialize_verdict({"accepted": True, "verified_class": cert_raw["correctness_class"], "checker_result": cert_raw.get("checker_result", "UNCHECKED"), "updated_certificate": cert_raw}).updated_certificate
                        else:
                            cert = None
                        entry = _CachedLoweringEntry(
                            source_fn_sha=expected_src_fn_sha,
                            target_fn_sha=target_fn_sha,
                            new_fn=rebuilt_fn,
                            ok=ok_flag,
                            certificate=cert,
                            verdict=verdict,
                            skip_reason=payload.get("skip_reason"),
                            needs_mulmod=bool(payload.get("needs_mulmod", False)),
                        )
                        self._entries[key] = entry
                        self._entries.move_to_end(key)
                        while len(self._entries) > self.max_entries:
                            self._entries.popitem(last=False)
                        self.hits += 1
                        return entry
                    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, IRVerificationError, IRSerializationError):
                        self.corruptions += 1
                        try:
                            path.unlink(missing_ok=True)
                        except OSError:
                            pass

            self.misses += 1
            return None

    def put(self, key: str, entry: _CachedLoweringEntry) -> None:
        if entry.verdict is not None and not entry.verdict.accepted:
            return
        with self._lock:
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            self.stores += 1
            if self.disk_dir is not None:
                from .ir_serialization import _module_to_data

                if entry.ok:
                    funcs = (entry.new_fn, build_mulmod_helper_function()) if entry.needs_mulmod else (entry.new_fn,)
                    single_mod = IRModule(functions=funcs)
                    mod_json: str | None = json.dumps(_module_to_data(single_mod), sort_keys=True, separators=(",", ":"))
                else:
                    mod_json = None
                verdict_dict = _serialize_verdict(entry.verdict) if entry.verdict is not None else None
                cert_dict = (
                    verdict_dict["updated_certificate"]
                    if verdict_dict is not None
                    else (
                        _serialize_verdict(
                            CheckerVerdict(
                                accepted=False,
                                verified_class=entry.certificate.correctness_class,
                                checker_result=entry.certificate.checker_result,
                                updated_certificate=entry.certificate,
                            )
                        )["updated_certificate"]
                        if entry.certificate is not None
                        else None
                    )
                )
                payload = {
                    "source_fn_sha": entry.source_fn_sha,
                    "target_fn_sha": entry.target_fn_sha,
                    "exported": bool(entry.new_fn.exported),
                    "external": bool(entry.new_fn.external),
                    "ok": bool(entry.ok),
                    "skip_reason": entry.skip_reason,
                    "needs_mulmod": bool(entry.needs_mulmod),
                    "ir_json": mod_json,
                    "verdict": verdict_dict,
                    "certificate": cert_dict,
                }
                payload_raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
                payload_sha = hashlib.sha256(payload_raw).hexdigest()
                envelope = {
                    "format_version": 1,
                    "cache_key": key,
                    "payload_sha256": payload_sha,
                    "payload": payload,
                }
                self.disk_dir.mkdir(parents=True, exist_ok=True)
                target = self.disk_dir / f"{key}.json"
                fd, tmp_name = tempfile.mkstemp(
                    dir=str(self.disk_dir),
                    prefix=f".{key[:12]}_",
                    suffix=".tmp",
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        json.dump(envelope, handle, sort_keys=True, separators=(",", ":"))
                    os.replace(tmp_name, target)
                except OSError:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass

    def clear(self, *, include_disk: bool = False) -> None:
        with self._lock:
            self._entries.clear()
            if include_disk and self.disk_dir is not None and self.disk_dir.exists():
                for item in self.disk_dir.glob("*.json"):
                    try:
                        item.unlink(missing_ok=True)
                    except OSError:
                        pass

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "stores": self.stores,
                "corruptions": self.corruptions,
                "entries": len(self._entries),
            }


_DEFAULT_LOWERING_CACHE = PredictiveLoweringCache()


def get_default_lowering_cache() -> PredictiveLoweringCache:
    return _DEFAULT_LOWERING_CACHE


def clear_all_predictive_caches(*, include_disk: bool = False) -> None:
    _DEFAULT_LOWERING_CACHE.clear(include_disk=include_disk)
    _clear_verification_cache()


def _lower_scalar_unmodular_affine(
    bldr: _IRFnBuilder,
    rec: RecognizerResult,
    ready_blk: str,
    i0_reg: int,
    steps_reg: int,
    fallback_blk: str,
    post_loop_blk: str,
) -> bool:
    """Lower unmodular x_{t+1} = a*x_t + b for a != 1 (constant-0, parity a=-1, checked power a>=2)."""
    if len(rec.initial_state_exprs) != 1 or rec.modulus_expr is not None:
        return False

    a_reg = bldr.emit_param_expr(ready_blk, rec.transition_matrix[0][0])
    b_reg = bldr.emit_param_expr(ready_blk, rec.affine_bias[0])
    x0_reg = bldr.emit_param_expr(ready_blk, rec.initial_state_exprs[0])

    c0 = bldr.const_i64(ready_blk, 0)
    c1 = bldr.const_i64(ready_blk, 1)
    c2 = bldr.const_i64(ready_blk, 2)
    cm1 = bldr.const_i64(ready_blk, -1)
    c_i64max = bldr.const_i64(ready_blk, I64_MAX)
    c_halfmax = bldr.const_i64(ready_blk, I64_MAX // 2)
    c_mhalfmax = bldr.const_i64(ready_blk, -(I64_MAX // 2))

    m_ans = bldr.new_mem(IRType.I64)
    bldr.store(ready_blk, m_ans, x0_reg, init=True)

    a_eq0 = bldr.new_block("sa_a0")
    chk_am1 = bldr.new_block("sa_chkm1")
    a_eqm1 = bldr.new_block("sa_am1")
    a_chk_pos = bldr.new_block("sa_pos")
    done_blk = bldr.new_block("sa_done")

    # a == 0: for steps >= 1, x_T = b
    bldr.branch_cmp(ready_blk, 0, a_reg, c0, a_eq0, chk_am1)
    bldr.store(a_eq0, m_ans, b_reg)
    bldr.jump(a_eq0, done_blk)

    # a == -1: x_{t+1} = -x_t + b; safe if |x0|, |b| <= I64_MAX // 2
    bldr.branch_cmp(chk_am1, 0, a_reg, cm1, a_eqm1, a_chk_pos)
    am1_xhi = bldr.new_block("sa_m1xhi")
    am1_bhi = bldr.new_block("sa_m1bhi")
    am1_blo = bldr.new_block("sa_m1blo")
    am1_par = bldr.new_block("sa_m1par")
    am1_odd = bldr.new_block("sa_m1odd")
    bldr.branch_cmp(a_eqm1, 3, x0_reg, c_halfmax, am1_xhi, fallback_blk)
    bldr.branch_cmp(am1_xhi, 5, x0_reg, c_mhalfmax, am1_bhi, fallback_blk)
    bldr.branch_cmp(am1_bhi, 3, b_reg, c_halfmax, am1_blo, fallback_blk)
    bldr.branch_cmp(am1_blo, 5, b_reg, c_mhalfmax, am1_par, fallback_blk)
    half_s = bldr.div(am1_par, steps_reg, c2)
    bit_s = bldr.sub(am1_par, steps_reg, bldr.mul(am1_par, half_s, c2))
    bldr.branch_cmp(am1_par, 1, bit_s, c0, am1_odd, done_blk)
    bldr.store(am1_odd, m_ans, bldr.sub(am1_odd, b_reg, x0_reg))
    bldr.jump(am1_odd, done_blk)

    # a >= 2: handle zero fixed point (x0==0 and b==0), else binary exp for steps <= 62
    chk_x0_nn = bldr.new_block("sa_x0nn")
    chk_b_nn = bldr.new_block("sa_bnn")
    chk_zero_fp = bldr.new_block("sa_zfp")
    chk_xb0 = bldr.new_block("sa_xb0")
    chk_steps = bldr.new_block("sa_stp")
    bldr.branch_cmp(a_chk_pos, 5, a_reg, c2, chk_x0_nn, fallback_blk)
    bldr.branch_cmp(chk_x0_nn, 5, x0_reg, c0, chk_b_nn, fallback_blk)
    bldr.branch_cmp(chk_b_nn, 5, b_reg, c0, chk_zero_fp, fallback_blk)

    bldr.branch_cmp(chk_zero_fp, 0, x0_reg, c0, chk_xb0, chk_steps)
    zfp_out = bldr.new_block("sa_zfp_out")
    bldr.branch_cmp(chk_xb0, 0, b_reg, c0, zfp_out, chk_steps)
    bldr.store(zfp_out, m_ans, c0)
    bldr.jump(zfp_out, done_blk)

    c62 = bldr.const_i64(chk_steps, 62)
    exp_init = bldr.new_block("sa_exp_init")
    bldr.branch_cmp(chk_steps, 3, steps_reg, c62, exp_init, fallback_blk)

    m_ra = bldr.new_mem(IRType.I64)
    m_rb = bldr.new_mem(IRType.I64)
    m_ca = bldr.new_mem(IRType.I64)
    m_cb = bldr.new_mem(IRType.I64)
    m_rem = bldr.new_mem(IRType.I64)
    bldr.store(exp_init, m_ra, c1, init=True)
    bldr.store(exp_init, m_rb, c0, init=True)
    bldr.store(exp_init, m_ca, a_reg, init=True)
    bldr.store(exp_init, m_cb, b_reg, init=True)
    bldr.store(exp_init, m_rem, steps_reg, init=True)

    exp_cond = bldr.new_block("sa_cond")
    exp_body = bldr.new_block("sa_body")
    exp_odd = bldr.new_block("sa_odd")
    exp_odd_ok = bldr.new_block("sa_odd_ok")
    exp_odd_ok2 = bldr.new_block("sa_odd_ok2")
    exp_shift = bldr.new_block("sa_shift")
    exp_sq = bldr.new_block("sa_sq")
    exp_sq_ok = bldr.new_block("sa_sq_ok")
    exp_sq_ok2 = bldr.new_block("sa_sq_ok2")
    exp_fin = bldr.new_block("sa_fin")
    exp_fin_ok = bldr.new_block("sa_fin_ok")

    bldr.jump(exp_init, exp_cond)
    bldr.branch_cmp(exp_cond, 4, bldr.load(exp_cond, m_rem), c0, exp_body, exp_fin)

    rem_b = bldr.load(exp_body, m_rem)
    half = bldr.div(exp_body, rem_b, c2)
    bit = bldr.sub(exp_body, rem_b, bldr.mul(exp_body, half, c2))
    bldr.store(exp_body, m_rem, half)
    bldr.branch_cmp(exp_body, 1, bit, c0, exp_odd, exp_shift)

    # res := cur o res -> ra' = ca*ra, rb' = ca*rb + cb (guarded against overflow)
    ca_o = bldr.load(exp_odd, m_ca)
    ra_o = bldr.load(exp_odd, m_ra)
    rb_o = bldr.load(exp_odd, m_rb)
    cb_o = bldr.load(exp_odd, m_cb)
    max_ra = bldr.div(exp_odd, c_i64max, ca_o)
    bldr.branch_cmp(exp_odd, 3, ra_o, max_ra, exp_odd_ok, fallback_blk)
    max_rb = bldr.div(exp_odd_ok, bldr.sub(exp_odd_ok, c_i64max, cb_o), ca_o)
    bldr.branch_cmp(exp_odd_ok, 3, rb_o, max_rb, exp_odd_ok2, fallback_blk)
    bldr.store(exp_odd_ok2, m_ra, bldr.mul(exp_odd_ok2, ca_o, ra_o))
    bldr.store(exp_odd_ok2, m_rb, bldr.add(exp_odd_ok2, bldr.mul(exp_odd_ok2, ca_o, rb_o), cb_o))
    bldr.jump(exp_odd_ok2, exp_shift)

    bldr.branch_cmp(exp_shift, 4, bldr.load(exp_shift, m_rem), c0, exp_sq, exp_cond)

    # cur := cur o cur -> ca' = ca*ca, cb' = ca*cb + cb
    ca_s = bldr.load(exp_sq, m_ca)
    cb_s = bldr.load(exp_sq, m_cb)
    max_ca = bldr.div(exp_sq, c_i64max, ca_s)
    bldr.branch_cmp(exp_sq, 3, ca_s, max_ca, exp_sq_ok, fallback_blk)
    max_cb = bldr.div(exp_sq_ok, bldr.sub(exp_sq_ok, c_i64max, cb_s), ca_s)
    bldr.branch_cmp(exp_sq_ok, 3, cb_s, max_cb, exp_sq_ok2, fallback_blk)
    bldr.store(exp_sq_ok2, m_ca, bldr.mul(exp_sq_ok2, ca_s, ca_s))
    bldr.store(exp_sq_ok2, m_cb, bldr.add(exp_sq_ok2, bldr.mul(exp_sq_ok2, ca_s, cb_s), cb_s))
    bldr.jump(exp_sq_ok2, exp_cond)

    # Final: ra * x0 + rb
    ra_f = bldr.load(exp_fin, m_ra)
    rb_f = bldr.load(exp_fin, m_rb)
    max_x0 = bldr.div(exp_fin, bldr.sub(exp_fin, c_i64max, rb_f), ra_f)
    bldr.branch_cmp(exp_fin, 3, x0_reg, max_x0, exp_fin_ok, fallback_blk)
    bldr.store(exp_fin_ok, m_ans, bldr.add(exp_fin_ok, bldr.mul(exp_fin_ok, ra_f, x0_reg), rb_f))
    bldr.jump(exp_fin_ok, done_blk)

    _emit_sync_and_finish(
        bldr, done_blk, rec, i0_reg, steps_reg, [bldr.load(done_blk, m_ans)], post_loop_blk, fallback_blk
    )
    return True


def _lower_modular_kxk_affine(
    bldr: _IRFnBuilder,
    rec: RecognizerResult,
    ready_blk: str,
    i0_reg: int,
    steps_reg: int,
    fallback_blk: str,
    post_loop_blk: str,
) -> bool:
    """Lower arbitrary d-dimensional (2 <= d <= 6) modular affine/companion/induction systems via O(d^3 log T) IR."""
    d = len(rec.initial_state_exprs)
    if d < 2 or d > 6 or rec.modulus_expr is None:
        return False

    unred_idx = rec.unreduced_induction_state_index
    has_bias = any(b.const != 0 or b.param_coeffs for b in rec.affine_bias) or (unred_idx is not None)
    dim = d + 1 if has_bias else d
    total = dim * dim

    a_regs = [
        [bldr.emit_param_expr(ready_blk, rec.transition_matrix[i][j]) for j in range(d)]
        for i in range(d)
    ]
    b_regs = [bldr.emit_param_expr(ready_blk, rec.affine_bias[i]) for i in range(d)]
    x_regs = [bldr.emit_param_expr(ready_blk, rec.initial_state_exprs[i]) for i in range(d)]
    m_reg = bldr.emit_param_expr(ready_blk, rec.modulus_expr)

    c0 = bldr.const_i64(ready_blk, 0)
    c1 = bldr.const_i64(ready_blk, 1)
    c2 = bldr.const_i64(ready_blk, 2)
    c_dim = bldr.const_i64(ready_blk, dim)
    c_d = bldr.const_i64(ready_blk, d)
    c_tot = bldr.const_i64(ready_blk, total)
    c_i64max = bldr.const_i64(ready_blk, I64_MAX)
    c_safe_peasant = bldr.const_i64(ready_blk, _SAFE_PEASANT_LIMIT)
    c_fast_lim = bldr.const_i64(ready_blk, _FAST_MULMOD_LIMIT)

    # 1) Guard m > 0, m <= _SAFE_PEASANT_LIMIT, and nonnegativity of A, b, x0
    cur_chk = ready_blk
    nxt_m = bldr.new_block("kxk_m_pos")
    bldr.branch_cmp(cur_chk, 4, m_reg, c0, nxt_m, fallback_blk)
    cur_chk = bldr.new_block("kxk_m_hi")
    bldr.branch_cmp(nxt_m, 3, m_reg, c_safe_peasant, cur_chk, fallback_blk)

    for i in range(d):
        nxt_x = bldr.new_block(f"kxk_x{i}")
        bldr.branch_cmp(cur_chk, 5, x_regs[i], c0, nxt_x, fallback_blk)
        cur_chk = nxt_x
        nxt_b = bldr.new_block(f"kxk_b{i}")
        bldr.branch_cmp(cur_chk, 5, b_regs[i], c0, nxt_b, fallback_blk)
        cur_chk = nxt_b
        for j in range(d):
            if not (rec.transition_matrix[i][j].is_constant() and rec.transition_matrix[i][j].const >= 0):
                nxt_a = bldr.new_block(f"kxk_a{i}_{j}")
                bldr.branch_cmp(cur_chk, 5, a_regs[i][j], c0, nxt_a, fallback_blk)
                cur_chk = nxt_a

    # 2) Guard 0 <= x0[k] < m for any state variable participating in pure unreduced shift updates
    shift_involved: set[int] = set()
    for i in range(d):
        if unred_idx is not None and i == unred_idx:
            continue
        b_e = rec.affine_bias[i]
        if not (b_e.is_constant() and b_e.const == 0):
            continue
        row = rec.transition_matrix[i]
        if all(c.is_constant() and c.const in (0, 1) for c in row) and sum(c.const for c in row) == 1:
            src_j = next(idx for idx, c in enumerate(row) if c.const == 1)
            shift_involved.add(i)
            shift_involved.add(src_j)
    for k in sorted(shift_involved):
        nxt_sh = bldr.new_block(f"kxk_sh{k}")
        bldr.branch_cmp(cur_chk, 2, x_regs[k], m_reg, nxt_sh, fallback_blk)
        cur_chk = nxt_sh

    # 3) If unreduced induction driver present, guard i_end and compute max_ind = x0 + (steps-1)*step
    max_ind_reg: int | None = None
    i_end_reg: int | None = None
    if unred_idx is not None:
        istep_reg = b_regs[unred_idx]
        ix0_reg = x_regs[unred_idx]
        max_steps_allowed = bldr.div(cur_chk, bldr.sub(cur_chk, c_i64max, ix0_reg), istep_reg)
        chk_iend = bldr.new_block("kxk_iend_ok")
        bldr.branch_cmp(cur_chk, 3, steps_reg, max_steps_allowed, chk_iend, fallback_blk)
        i_end_reg = bldr.add(chk_iend, ix0_reg, bldr.mul(chk_iend, steps_reg, istep_reg))
        max_ind_reg = bldr.sub(chk_iend, i_end_reg, istep_reg)
        cur_chk = chk_iend

    # 4) Compute max_mod_x = max(m - 1, x0[j] for j != unred_idx) and check original numerator bounds
    mm1 = bldr.sub(cur_chk, m_reg, c1)
    m_max_x = bldr.new_mem(IRType.I64)
    bldr.store(cur_chk, m_max_x, mm1, init=True)
    for j in range(d):
        if unred_idx is not None and j == unred_idx:
            continue
        up_b = bldr.new_block(f"kxk_upx{j}")
        cont_b = bldr.new_block(f"kxk_cx{j}")
        cur_mx = bldr.load(cur_chk, m_max_x)
        bldr.branch_cmp(cur_chk, 4, x_regs[j], cur_mx, up_b, cont_b)
        bldr.store(up_b, m_max_x, x_regs[j])
        bldr.jump(up_b, cont_b)
        cur_chk = cont_b
    max_x_v = bldr.load(cur_chk, m_max_x)

    for i in range(d):
        if unred_idx is not None and i == unred_idx:
            continue
        m_avail = bldr.new_mem(IRType.I64)
        bldr.store(cur_chk, m_avail, bldr.sub(cur_chk, c_i64max, b_regs[i]), init=True)
        if unred_idx is not None and max_ind_reg is not None:
            a_u = a_regs[i][unred_idx]
            u_pos = bldr.new_block(f"kxk_upos{i}")
            u_ok = bldr.new_block(f"kxk_uok{i}")
            u_done = bldr.new_block(f"kxk_udone{i}")
            bldr.branch_cmp(cur_chk, 4, a_u, c0, u_pos, u_done)
            av_cur = bldr.load(u_pos, m_avail)
            u_lim = bldr.div(u_pos, av_cur, a_u)
            bldr.branch_cmp(u_pos, 3, max_ind_reg, u_lim, u_ok, fallback_blk)
            bldr.store(u_ok, m_avail, bldr.sub(u_ok, av_cur, bldr.mul(u_ok, a_u, max_ind_reg)))
            bldr.jump(u_ok, u_done)
            cur_chk = u_done

        # Safely sum non-induction coefficients against remaining headroom
        m_rsum = bldr.new_mem(IRType.I64)
        bldr.store(cur_chk, m_rsum, c0, init=True)
        for j in range(d):
            if unred_idx is not None and j == unred_idx:
                continue
            rsum_now = bldr.load(cur_chk, m_rsum)
            a_ij = a_regs[i][j]
            cap_left = bldr.sub(cur_chk, c_i64max, rsum_now)
            sum_ok = bldr.new_block(f"kxk_sumok{i}_{j}")
            bldr.branch_cmp(cur_chk, 3, a_ij, cap_left, sum_ok, fallback_blk)
            bldr.store(sum_ok, m_rsum, bldr.add(sum_ok, rsum_now, a_ij))
            cur_chk = sum_ok

        rsum_fin = bldr.load(cur_chk, m_rsum)
        av_fin = bldr.load(cur_chk, m_avail)
        r_nz = bldr.new_block(f"kxk_rnz{i}")
        r_after = bldr.new_block(f"kxk_rafter{i}")
        bldr.branch_cmp(cur_chk, 4, rsum_fin, c0, r_nz, r_after)
        bldr.branch_cmp(r_nz, 3, max_x_v, bldr.div(r_nz, av_fin, rsum_fin), r_after, fallback_blk)
        cur_chk = r_after

    mat_init = cur_chk

    # 5) Allocate matrix and scalar state storage
    m_R = bldr.new_mem(IRType.I64, length=total)
    m_B = bldr.new_mem(IRType.I64, length=total)
    m_T = bldr.new_mem(IRType.I64, length=total)
    m_vec = bldr.new_mem(IRType.I64, length=dim)
    m_out = bldr.new_mem(IRType.I64, length=d)

    m_rem = bldr.new_mem(IRType.I64)
    m_phase = bldr.new_mem(IRType.I64)
    m_i = bldr.new_mem(IRType.I64)
    m_j = bldr.new_mem(IRType.I64)
    m_p = bldr.new_mem(IRType.I64)
    m_k = bldr.new_mem(IRType.I64)
    m_acc = bldr.new_mem(IRType.I64)
    m_lhs = bldr.new_mem(IRType.I64)
    m_rhs = bldr.new_mem(IRType.I64)
    m_prod = bldr.new_mem(IRType.I64)

    c_one_m = bldr.mod_nonneg(mat_init, c1, m_reg)
    c_slots = [bldr.const_tryte(mat_init, idx) for idx in range(total)]

    for r in range(dim):
        for c in range(dim):
            idx = r * dim + c
            slot_idx = c_slots[idx]
            r_val = c_one_m if r == c else c0
            bldr.store(mat_init, m_R, r_val, init=True, idx_reg=slot_idx)
            bldr.store(mat_init, m_T, c0, init=True, idx_reg=slot_idx)
            if r < d and c < d:
                raw_entry = a_regs[r][c]
                b_val = bldr.mod_nonneg(mat_init, raw_entry, m_reg)
            elif has_bias and r < d and c == d:
                b_val = bldr.mod_nonneg(mat_init, b_regs[r], m_reg)
            elif has_bias and r == d and c == d:
                b_val = c_one_m
            else:
                b_val = c0
            bldr.store(mat_init, m_B, b_val, init=True, idx_reg=slot_idx)

    for r in range(dim):
        slot_idx = c_slots[r]
        v_val = bldr.mod_nonneg(mat_init, x_regs[r], m_reg) if r < d else c_one_m
        bldr.store(mat_init, m_vec, v_val, init=True, idx_reg=slot_idx)
    for r in range(d):
        bldr.store(mat_init, m_out, c0, init=True, idx_reg=c_slots[r])

    bldr.store(mat_init, m_rem, steps_reg, init=True)
    bldr.store(mat_init, m_phase, c0, init=True)
    bldr.store(mat_init, m_i, c0, init=True)
    bldr.store(mat_init, m_j, c0, init=True)
    bldr.store(mat_init, m_p, c0, init=True)
    bldr.store(mat_init, m_k, c0, init=True)
    bldr.store(mat_init, m_acc, c0, init=True)
    bldr.store(mat_init, m_lhs, c0, init=True)
    bldr.store(mat_init, m_rhs, c0, init=True)
    bldr.store(mat_init, m_prod, c0, init=True)

    # 6) Binary matrix exponentiation using one shared triple-loop matmul subroutine
    exp_cond = bldr.new_block("kxk_exp_cond")
    exp_step = bldr.new_block("kxk_exp_step")
    set_ph0 = bldr.new_block("kxk_ph0")
    chk_sq = bldr.new_block("kxk_chksq")
    set_ph1 = bldr.new_block("kxk_ph1")

    mm_start = bldr.new_block("kxk_mm_start")
    mm_i_cond = bldr.new_block("kxk_mm_ic")
    mm_i_body = bldr.new_block("kxk_mm_ib")
    mm_j_cond = bldr.new_block("kxk_mm_jc")
    mm_j_body = bldr.new_block("kxk_mm_jb")
    mm_p_cond = bldr.new_block("kxk_mm_pc")
    mm_p_pick = bldr.new_block("kxk_mm_pp")
    ph0_read = bldr.new_block("kxk_ph0r")
    ph1_read = bldr.new_block("kxk_ph1r")
    dot_mul = bldr.new_block("kxk_dotm")
    dot_fast = bldr.new_block("kxk_dotf")
    dot_slow = bldr.new_block("kxk_dots")
    dot_add = bldr.new_block("kxk_dota")
    mm_j_done = bldr.new_block("kxk_mm_jd")
    mm_i_next = bldr.new_block("kxk_mm_in")

    mm_cp_init = bldr.new_block("kxk_cpi")
    mm_cp_cond = bldr.new_block("kxk_cpc")
    mm_cp_body = bldr.new_block("kxk_cpb")
    cp_to_r = bldr.new_block("kxk_cpr")
    cp_to_b = bldr.new_block("kxk_cpb2")
    mm_cp_next = bldr.new_block("kxk_cpn")
    mm_after_cp = bldr.new_block("kxk_after_cp")
    after_ph0 = bldr.new_block("kxk_after_ph0")

    exp_fin = bldr.new_block("kxk_fin")
    fin_i_cond = bldr.new_block("kxk_fic")
    fin_i_init = bldr.new_block("kxk_fii")
    fin_j_cond = bldr.new_block("kxk_fjc")
    fin_j_body = bldr.new_block("kxk_fjb")
    fin_fast = bldr.new_block("kxk_fjf")
    fin_slow = bldr.new_block("kxk_fjs")
    fin_add = bldr.new_block("kxk_fja")
    fin_i_done = bldr.new_block("kxk_fid")
    fin_sync = bldr.new_block("kxk_sync")

    bldr.jump(mat_init, exp_cond)
    bldr.branch_cmp(exp_cond, 4, bldr.load(exp_cond, m_rem), c0, exp_step, exp_fin)

    rem_s = bldr.load(exp_step, m_rem)
    half_s = bldr.div(exp_step, rem_s, c2)
    bit_s = bldr.sub(exp_step, rem_s, bldr.mul(exp_step, half_s, c2))
    bldr.store(exp_step, m_rem, half_s)
    bldr.branch_cmp(exp_step, 1, bit_s, c0, set_ph0, chk_sq)

    bldr.store(set_ph0, m_phase, c0)
    bldr.jump(set_ph0, mm_start)

    bldr.branch_cmp(chk_sq, 4, bldr.load(chk_sq, m_rem), c0, set_ph1, exp_cond)
    bldr.store(set_ph1, m_phase, c1)
    bldr.jump(set_ph1, mm_start)

    # Triple loop T = (R if phase==0 else B) * B mod m
    bldr.store(mm_start, m_i, c0)
    bldr.jump(mm_start, mm_i_cond)
    bldr.branch_cmp(mm_i_cond, 2, bldr.load(mm_i_cond, m_i), c_dim, mm_i_body, mm_cp_init)

    bldr.store(mm_i_body, m_j, c0)
    bldr.jump(mm_i_body, mm_j_cond)
    bldr.branch_cmp(mm_j_cond, 2, bldr.load(mm_j_cond, m_j), c_dim, mm_j_body, mm_i_next)

    bldr.store(mm_j_body, m_acc, c0)
    bldr.store(mm_j_body, m_p, c0)
    bldr.jump(mm_j_body, mm_p_cond)

    bldr.branch_cmp(mm_p_cond, 2, bldr.load(mm_p_cond, m_p), c_dim, mm_p_pick, mm_j_done)

    bldr.branch_cmp(mm_p_pick, 0, bldr.load(mm_p_pick, m_phase), c0, ph0_read, ph1_read)
    for rblk, src_mat in ((ph0_read, m_R), (ph1_read, m_B)):
        ri = bldr.load(rblk, m_i)
        rj = bldr.load(rblk, m_j)
        rp = bldr.load(rblk, m_p)
        idx_a = bldr.add(rblk, bldr.mul(rblk, ri, c_dim), rp)
        idx_b = bldr.add(rblk, bldr.mul(rblk, rp, c_dim), rj)
        bldr.store(rblk, m_lhs, bldr.load(rblk, src_mat, idx_reg=idx_a))
        bldr.store(rblk, m_rhs, bldr.load(rblk, m_B, idx_reg=idx_b))
        bldr.jump(rblk, dot_mul)

    bldr.branch_cmp(dot_mul, 3, m_reg, c_fast_lim, dot_fast, dot_slow)
    l_f = bldr.load(dot_fast, m_lhs)
    r_f = bldr.load(dot_fast, m_rhs)
    bldr.store(dot_fast, m_prod, bldr.mod_nonneg(dot_fast, bldr.mul(dot_fast, l_f, r_f), m_reg))
    bldr.jump(dot_fast, dot_add)

    l_s = bldr.load(dot_slow, m_lhs)
    r_s = bldr.load(dot_slow, m_rhs)
    bldr.store(dot_slow, m_prod, _emit_mulmod_step(bldr, dot_slow, l_s, r_s, m_reg, use_peasant_helper=True))
    bldr.jump(dot_slow, dot_add)

    acc_cur = bldr.load(dot_add, m_acc)
    prod_cur = bldr.load(dot_add, m_prod)
    acc_new, dot_add2 = _emit_add_mod(bldr, dot_add, acc_cur, prod_cur, m_reg)
    bldr.store(dot_add2, m_acc, acc_new)
    bldr.store(dot_add2, m_p, bldr.add(dot_add2, bldr.load(dot_add2, m_p), c1))
    bldr.jump(dot_add2, mm_p_cond)

    jd_i = bldr.load(mm_j_done, m_i)
    jd_j = bldr.load(mm_j_done, m_j)
    idx_t = bldr.add(mm_j_done, bldr.mul(mm_j_done, jd_i, c_dim), jd_j)
    bldr.store(mm_j_done, m_T, bldr.load(mm_j_done, m_acc), idx_reg=idx_t)
    bldr.store(mm_j_done, m_j, bldr.add(mm_j_done, jd_j, c1))
    bldr.jump(mm_j_done, mm_j_cond)

    bldr.store(mm_i_next, m_i, bldr.add(mm_i_next, bldr.load(mm_i_next, m_i), c1))
    bldr.jump(mm_i_next, mm_i_cond)

    # Copy m_T -> m_R or m_B
    bldr.store(mm_cp_init, m_k, c0)
    bldr.jump(mm_cp_init, mm_cp_cond)
    bldr.branch_cmp(mm_cp_cond, 2, bldr.load(mm_cp_cond, m_k), c_tot, mm_cp_body, mm_after_cp)
    bldr.branch_cmp(mm_cp_body, 0, bldr.load(mm_cp_body, m_phase), c0, cp_to_r, cp_to_b)
    for cblk, dst_mat in ((cp_to_r, m_R), (cp_to_b, m_B)):
        ck = bldr.load(cblk, m_k)
        bldr.store(cblk, dst_mat, bldr.load(cblk, m_T, idx_reg=ck), idx_reg=ck)
        bldr.jump(cblk, mm_cp_next)
    bldr.store(mm_cp_next, m_k, bldr.add(mm_cp_next, bldr.load(mm_cp_next, m_k), c1))
    bldr.jump(mm_cp_next, mm_cp_cond)

    bldr.branch_cmp(mm_after_cp, 0, bldr.load(mm_after_cp, m_phase), c0, after_ph0, exp_cond)
    bldr.branch_cmp(after_ph0, 4, bldr.load(after_ph0, m_rem), c0, set_ph1, exp_fin)

    # 7) Final matrix-vector product: out[0..d-1] = R * v mod m
    bldr.store(exp_fin, m_i, c0)
    bldr.jump(exp_fin, fin_i_cond)
    bldr.branch_cmp(fin_i_cond, 2, bldr.load(fin_i_cond, m_i), c_d, fin_i_init, fin_sync)

    bldr.store(fin_i_init, m_acc, c0)
    bldr.store(fin_i_init, m_j, c0)
    bldr.jump(fin_i_init, fin_j_cond)
    bldr.branch_cmp(fin_j_cond, 2, bldr.load(fin_j_cond, m_j), c_dim, fin_j_body, fin_i_done)

    fi = bldr.load(fin_j_body, m_i)
    fj = bldr.load(fin_j_body, m_j)
    idx_r = bldr.add(fin_j_body, bldr.mul(fin_j_body, fi, c_dim), fj)
    bldr.store(fin_j_body, m_lhs, bldr.load(fin_j_body, m_R, idx_reg=idx_r))
    bldr.store(fin_j_body, m_rhs, bldr.load(fin_j_body, m_vec, idx_reg=fj))
    bldr.branch_cmp(fin_j_body, 3, m_reg, c_fast_lim, fin_fast, fin_slow)

    bldr.store(
        fin_fast,
        m_prod,
        bldr.mod_nonneg(fin_fast, bldr.mul(fin_fast, bldr.load(fin_fast, m_lhs), bldr.load(fin_fast, m_rhs)), m_reg),
    )
    bldr.jump(fin_fast, fin_add)
    bldr.store(
        fin_slow,
        m_prod,
        _emit_mulmod_step(bldr, fin_slow, bldr.load(fin_slow, m_lhs), bldr.load(fin_slow, m_rhs), m_reg, use_peasant_helper=True),
    )
    bldr.jump(fin_slow, fin_add)

    fa_new, fin_add2 = _emit_add_mod(bldr, fin_add, bldr.load(fin_add, m_acc), bldr.load(fin_add, m_prod), m_reg)
    bldr.store(fin_add2, m_acc, fa_new)
    bldr.store(fin_add2, m_j, bldr.add(fin_add2, bldr.load(fin_add2, m_j), c1))
    bldr.jump(fin_add2, fin_j_cond)

    fi_d = bldr.load(fin_i_done, m_i)
    bldr.store(fin_i_done, m_out, bldr.load(fin_i_done, m_acc), idx_reg=fi_d)
    bldr.store(fin_i_done, m_i, bldr.add(fin_i_done, fi_d, c1))
    bldr.jump(fin_i_done, fin_i_cond)

    out_regs = [bldr.load(fin_sync, m_out, idx_reg=c_slots[i]) for i in range(d)]
    if unred_idx is not None and i_end_reg is not None:
        out_regs[unred_idx] = i_end_reg

    _emit_sync_and_finish(
        bldr, fin_sync, rec, i0_reg, steps_reg, out_regs, post_loop_blk, fallback_blk
    )
    return True


def _static_const_trip_count(chosen: RecognizerResult) -> int | None:
    """Return constant trip count if bounds depend on zero runtime parameters, else None."""
    if (
        not chosen.recognized
        or chosen.induction_initial_expr is None
        or chosen.trip_count_bound_expr is None
        or chosen.induction_step is None
        or chosen.induction_step <= 0
    ):
        return None
    if not chosen.induction_initial_expr.is_constant() or not chosen.trip_count_bound_expr.is_constant():
        return None
    i0 = int(chosen.induction_initial_expr.const)
    n_bound = int(chosen.trip_count_bound_expr.const)
    diff = n_bound - i0
    if chosen.trip_count_inclusive:
        return 0 if diff < 0 else (diff // chosen.induction_step + 1)
    return 0 if diff <= 0 else ((diff + chosen.induction_step - 1) // chosen.induction_step)


def _build_differential_probes(fn: IRFunction, effective_cutoff: int) -> list[list[int]]:
    """Build deterministic differential probes covering T=0, T=1, cutoff, negative args, & 0 modulus."""
    scalar_params = [p for p in fn.parameters if not p.reference_is_slice]

    def _clamp_for_param(idx: int, val: int) -> int:
        if idx < len(scalar_params):
            pt = scalar_params[idx].type
            if pt is IRType.TRIT:
                return max(-1, min(1, val))
            if pt is IRType.TRYTE:
                return max(-364, min(364, val))
        return val

    probes: list[list[int]] = []
    n_p = len(scalar_params)
    if n_p == 0:
        probes.append([])
    elif n_p == 1:
        seen_n: set[int] = set()
        for raw_n in (-3, 0, 1, 2, max(10, effective_cutoff), max(20, effective_cutoff + 4)):
            nv = _clamp_for_param(0, raw_n)
            if nv not in seen_n:
                seen_n.add(nv)
                probes.append([nv])
    elif n_p == 2:
        for raw_n in (-2, 0, 1, max(10, effective_cutoff), max(15, effective_cutoff + 4)):
            nv = _clamp_for_param(0, raw_n)
            probes.append([nv, _clamp_for_param(1, 7)])
        probes.append([_clamp_for_param(0, 5), _clamp_for_param(1, 0)])
        probes.append([_clamp_for_param(0, 5), _clamp_for_param(1, 1)])
    elif n_p == 3:
        for raw_n in (-2, 0, 1, max(10, effective_cutoff), max(12, effective_cutoff + 4)):
            nv = _clamp_for_param(0, raw_n)
            probes.append([nv, _clamp_for_param(1, 7), _clamp_for_param(2, 1_000_000_007)])
            probes.append([nv, _clamp_for_param(1, -1), _clamp_for_param(2, 97)])
        probes.append([_clamp_for_param(0, 0), _clamp_for_param(1, 7), _clamp_for_param(2, 0)])
        probes.append([_clamp_for_param(0, 5), _clamp_for_param(1, 7), _clamp_for_param(2, 0)])
    elif n_p == 4:
        for raw_n in (-2, 0, 1, max(10, effective_cutoff)):
            nv = _clamp_for_param(0, raw_n)
            probes.append([nv, _clamp_for_param(1, 1), _clamp_for_param(2, 3), _clamp_for_param(3, 1_000_000_007)])
        probes.append([_clamp_for_param(0, 5), _clamp_for_param(1, 1), _clamp_for_param(2, 3), _clamp_for_param(3, 0)])
    else:
        for raw_n in (-2, 0, 1, max(10, effective_cutoff), max(12, effective_cutoff + 4)):
            nv = _clamp_for_param(0, raw_n)
            mid_pos = [_clamp_for_param(k, k + 1) for k in range(1, n_p - 1)]
            probes.append([nv, *mid_pos, _clamp_for_param(n_p - 1, 97)])
        mid_neg = [_clamp_for_param(k, -1 if k == 1 else k) for k in range(1, n_p - 1)]
        probes.append([_clamp_for_param(0, max(10, effective_cutoff)), *mid_neg, _clamp_for_param(n_p - 1, 97)])
        probes.append([_clamp_for_param(0, 5), *[_clamp_for_param(k, k + 1) for k in range(1, n_p - 1)], _clamp_for_param(n_p - 1, 0)])
    return probes


_SCEV_PRIME_FACTORS: dict[int, tuple[int, ...]] = {
    2: (2,),
    3: (3,),
    4: (2, 2),
    5: (5,),
    6: (2, 3),
}


def _emit_checked_add(
    bldr: _IRFnBuilder,
    cur_blk: str,
    a_reg: int,
    b_reg: int,
    fallback_blk: str,
) -> tuple[int, str]:
    c0 = bldr.const_i64(cur_blk, 0)
    c_max = bldr.const_i64(cur_blk, I64_MAX)
    c_min = bldr.const_i64(cur_blk, I64_MIN)
    m_out = bldr.new_mem(IRType.I64)
    bldr.store(cur_blk, m_out, c0, init=True)

    pos_blk = bldr.new_block("cadd_pos")
    neg_blk = bldr.new_block("cadd_neg")
    ok_pos = bldr.new_block("cadd_okp")
    ok_neg = bldr.new_block("cadd_okn")
    done_blk = bldr.new_block("cadd_done")

    bldr.branch_cmp(cur_blk, 5, b_reg, c0, pos_blk, neg_blk)

    lim_p = bldr.sub(pos_blk, c_max, b_reg)
    bldr.branch_cmp(pos_blk, 3, a_reg, lim_p, ok_pos, fallback_blk)
    bldr.store(ok_pos, m_out, bldr.add(ok_pos, a_reg, b_reg))
    bldr.jump(ok_pos, done_blk)

    lim_n = bldr.sub(neg_blk, c_min, b_reg)
    bldr.branch_cmp(neg_blk, 5, a_reg, lim_n, ok_neg, fallback_blk)
    bldr.store(ok_neg, m_out, bldr.add(ok_neg, a_reg, b_reg))
    bldr.jump(ok_neg, done_blk)

    return bldr.load(done_blk, m_out), done_blk


def _emit_checked_sub(
    bldr: _IRFnBuilder,
    cur_blk: str,
    a_reg: int,
    b_reg: int,
    fallback_blk: str,
) -> tuple[int, str]:
    c0 = bldr.const_i64(cur_blk, 0)
    c_max = bldr.const_i64(cur_blk, I64_MAX)
    c_min = bldr.const_i64(cur_blk, I64_MIN)
    m_out = bldr.new_mem(IRType.I64)
    bldr.store(cur_blk, m_out, c0, init=True)

    pos_blk = bldr.new_block("csub_pos")
    neg_blk = bldr.new_block("csub_neg")
    ok_pos = bldr.new_block("csub_okp")
    ok_neg = bldr.new_block("csub_okn")
    done_blk = bldr.new_block("csub_done")

    bldr.branch_cmp(cur_blk, 5, b_reg, c0, pos_blk, neg_blk)

    lim_n = bldr.add(pos_blk, c_min, b_reg)
    bldr.branch_cmp(pos_blk, 5, a_reg, lim_n, ok_pos, fallback_blk)
    bldr.store(ok_pos, m_out, bldr.sub(ok_pos, a_reg, b_reg))
    bldr.jump(ok_pos, done_blk)

    lim_p = bldr.add(neg_blk, c_max, b_reg)
    bldr.branch_cmp(neg_blk, 3, a_reg, lim_p, ok_neg, fallback_blk)
    bldr.store(ok_neg, m_out, bldr.sub(ok_neg, a_reg, b_reg))
    bldr.jump(ok_neg, done_blk)

    return bldr.load(done_blk, m_out), done_blk


def _emit_checked_abs_non_min(
    bldr: _IRFnBuilder,
    cur_blk: str,
    val_reg: int,
    fallback_blk: str,
) -> tuple[int, str]:
    c0 = bldr.const_i64(cur_blk, 0)
    c_min = bldr.const_i64(cur_blk, I64_MIN)
    m_abs = bldr.new_mem(IRType.I64)
    bldr.store(cur_blk, m_abs, c0, init=True)

    safe_blk = bldr.new_block("cabs_safe")
    pos_blk = bldr.new_block("cabs_pos")
    neg_blk = bldr.new_block("cabs_neg")
    done_blk = bldr.new_block("cabs_done")

    bldr.branch_cmp(cur_blk, 0, val_reg, c_min, fallback_blk, safe_blk)
    bldr.branch_cmp(safe_blk, 5, val_reg, bldr.const_i64(safe_blk, 0), pos_blk, neg_blk)
    bldr.store(pos_blk, m_abs, val_reg)
    bldr.jump(pos_blk, done_blk)
    bldr.store(neg_blk, m_abs, bldr.sub(neg_blk, bldr.const_i64(neg_blk, 0), val_reg))
    bldr.jump(neg_blk, done_blk)
    return bldr.load(done_blk, m_abs), done_blk


def _emit_checked_mul_const(
    bldr: _IRFnBuilder,
    cur_blk: str,
    val_reg: int,
    k: int,
    fallback_blk: str,
) -> tuple[int, str]:
    if k == 0:
        return bldr.const_i64(cur_blk, 0), cur_blk
    if k == 1:
        return val_reg, cur_blk
    if k == -1:
        ok_blk = bldr.new_block("cmulk_neg1")
        bldr.branch_cmp(cur_blk, 0, val_reg, bldr.const_i64(cur_blk, I64_MIN), fallback_blk, ok_blk)
        return bldr.sub(ok_blk, bldr.const_i64(ok_blk, 0), val_reg), ok_blk
    lim = I64_MAX // abs(k)
    hi_blk = bldr.new_block("cmulk_hi")
    ok_blk = bldr.new_block("cmulk_ok")
    bldr.branch_cmp(cur_blk, 3, val_reg, bldr.const_i64(cur_blk, lim), hi_blk, fallback_blk)
    bldr.branch_cmp(hi_blk, 5, val_reg, bldr.const_i64(hi_blk, -lim), ok_blk, fallback_blk)
    return bldr.mul(ok_blk, val_reg, bldr.const_i64(ok_blk, k)), ok_blk


def _emit_checked_mul(
    bldr: _IRFnBuilder,
    cur_blk: str,
    a_reg: int,
    b_reg: int,
    fallback_blk: str,
) -> tuple[int, str]:
    c0 = bldr.const_i64(cur_blk, 0)
    m_out = bldr.new_mem(IRType.I64)
    bldr.store(cur_blk, m_out, c0, init=True)

    chk_b0 = bldr.new_block("cmul_b0")
    nz_ab = bldr.new_block("cmul_nz")
    mul_ok = bldr.new_block("cmul_ok")
    done_blk = bldr.new_block("cmul_done")

    bldr.branch_cmp(cur_blk, 0, a_reg, c0, done_blk, chk_b0)
    bldr.branch_cmp(chk_b0, 0, b_reg, bldr.const_i64(chk_b0, 0), done_blk, nz_ab)

    abs_a, cur2 = _emit_checked_abs_non_min(bldr, nz_ab, a_reg, fallback_blk)
    abs_b, cur3 = _emit_checked_abs_non_min(bldr, cur2, b_reg, fallback_blk)
    lim = bldr.div(cur3, bldr.const_i64(cur3, I64_MAX), abs_b)
    bldr.branch_cmp(cur3, 3, abs_a, lim, mul_ok, fallback_blk)
    bldr.store(mul_ok, m_out, bldr.mul(mul_ok, a_reg, b_reg))
    bldr.jump(mul_ok, done_blk)
    return bldr.load(done_blk, m_out), done_blk


def _sym_poly_consts_safe(poly: SymPoly) -> bool:
    return all(-I64_MAX <= int(c) <= I64_MAX for c in poly.values())


def _emit_sym_poly_checked(
    bldr: _IRFnBuilder,
    cur_blk: str,
    poly: SymPoly,
    param_i64_regs: dict[int, int],
    fallback_blk: str,
) -> tuple[int | None, str]:
    if not _sym_poly_consts_safe(poly):
        return None, cur_blk
    if not poly:
        return bldr.const_i64(cur_blk, 0), cur_blk
    if len(poly) == 1 and () in poly:
        return bldr.const_i64(cur_blk, int(poly[()])), cur_blk

    acc_reg: int | None = None
    for mono, raw_coeff in sorted(poly.items(), key=lambda kv: (len(kv[0]), kv[0])):
        coeff = int(raw_coeff)
        if coeff == 0:
            continue
        if not mono:
            term_reg = bldr.const_i64(cur_blk, coeff)
        else:
            for r in mono:
                if r not in param_i64_regs:
                    return None, cur_blk
            term_reg = param_i64_regs[mono[0]]
            for r in mono[1:]:
                term_reg, cur_blk = _emit_checked_mul(bldr, cur_blk, term_reg, param_i64_regs[r], fallback_blk)
            if coeff != 1:
                term_reg, cur_blk = _emit_checked_mul_const(bldr, cur_blk, term_reg, coeff, fallback_blk)
        if acc_reg is None:
            acc_reg = term_reg
        else:
            acc_reg, cur_blk = _emit_checked_add(bldr, cur_blk, acc_reg, term_reg, fallback_blk)
    if acc_reg is None:
        return bldr.const_i64(cur_blk, 0), cur_blk
    return acc_reg, cur_blk


def _emit_scev_compute_steps_and_cutoff(
    bldr: _IRFnBuilder,
    dispatch_blk: str,
    i0_poly: SymPoly,
    bound_poly: SymPoly,
    step: int,
    is_inclusive: bool,
    param_i64_regs: dict[int, int],
    fallback_blk: str,
    *,
    small_t_cutoff: int,
) -> tuple[int, int, str] | None:
    i0_reg, cur_blk = _emit_sym_poly_checked(bldr, dispatch_blk, i0_poly, param_i64_regs, fallback_blk)
    if i0_reg is None:
        return None
    nb_reg, cur_blk = _emit_sym_poly_checked(bldr, cur_blk, bound_poly, param_i64_regs, fallback_blk)
    if nb_reg is None:
        return None

    pos_blk = bldr.new_block("scev_diff_pos")
    cmp_rel = 5 if is_inclusive else 4  # >= if inclusive else >
    bldr.branch_cmp(cur_blk, cmp_rel, nb_reg, i0_reg, pos_blk, fallback_blk)

    diff_reg, cur_blk = _emit_checked_sub(bldr, pos_blk, nb_reg, i0_reg, fallback_blk)
    if not is_inclusive:
        if step == 1:
            steps_reg = diff_reg
        else:
            dm1 = bldr.sub(cur_blk, diff_reg, bldr.const_i64(cur_blk, 1))
            q = bldr.div(cur_blk, dm1, bldr.const_i64(cur_blk, step))
            steps_reg = bldr.add(cur_blk, q, bldr.const_i64(cur_blk, 1))
    else:
        if step == 1:
            inc_ok = bldr.new_block("scev_inc_ok")
            bldr.branch_cmp(cur_blk, 3, diff_reg, bldr.const_i64(cur_blk, I64_MAX - 1), inc_ok, fallback_blk)
            steps_reg = bldr.add(inc_ok, diff_reg, bldr.const_i64(inc_ok, 1))
            cur_blk = inc_ok
        else:
            q = bldr.div(cur_blk, diff_reg, bldr.const_i64(cur_blk, step))
            steps_reg = bldr.add(cur_blk, q, bldr.const_i64(cur_blk, 1))

    ready_blk = bldr.new_block("scev_ready")
    c_cut = bldr.const_i64(cur_blk, max(1, int(small_t_cutoff)))
    bldr.branch_cmp(cur_blk, 5, steps_reg, c_cut, ready_blk, fallback_blk)
    return i0_reg, steps_reg, ready_blk


def _emit_binomial_table(
    bldr: _IRFnBuilder,
    cur_blk: str,
    steps_reg: int,
    max_deg: int,
    fallback_blk: str,
) -> tuple[list[int], str]:
    """Emit checked binomials B_j = comb(steps_reg, j) for 0 <= j <= max_deg (1 <= max_deg <= 6)."""
    m_b: dict[int, int] = {}
    for j in range(2, max_deg + 1):
        m_bj = bldr.new_mem(IRType.I64)
        bldr.store(cur_blk, m_bj, bldr.const_i64(cur_blk, 0), init=True)
        m_b[j] = m_bj

    for j in range(2, max_deg + 1):
        prev_bj = steps_reg if j == 2 else bldr.load(cur_blk, m_b[j - 1])
        ge_blk = bldr.new_block(f"binom_j{j}_ge")
        after_blk = bldr.new_block(f"binom_j{j}_after")
        bldr.branch_cmp(cur_blk, 5, steps_reg, bldr.const_i64(cur_blk, j), ge_blk, after_blk)

        t_val = bldr.sub(ge_blk, steps_reg, bldr.const_i64(ge_blk, j - 1))
        m_u = bldr.new_mem(IRType.I64)
        m_v = bldr.new_mem(IRType.I64)
        bldr.store(ge_blk, m_u, prev_bj, init=True)
        bldr.store(ge_blk, m_v, t_val, init=True)

        p_blk = ge_blk
        for p_idx, prime in enumerate(_SCEV_PRIME_FACTORS[j]):
            u_cur = bldr.load(p_blk, m_u)
            c_p = bldr.const_i64(p_blk, prime)
            rem = bldr.mod_nonneg(p_blk, u_cur, c_p)
            du_blk = bldr.new_block(f"binom_j{j}_du{p_idx}")
            dv_blk = bldr.new_block(f"binom_j{j}_dv{p_idx}")
            np_blk = bldr.new_block(f"binom_j{j}_np{p_idx}")
            bldr.branch_cmp(p_blk, 0, rem, bldr.const_i64(p_blk, 0), du_blk, dv_blk)

            bldr.store(du_blk, m_u, bldr.div(du_blk, u_cur, bldr.const_i64(du_blk, prime)))
            bldr.jump(du_blk, np_blk)

            v_cur = bldr.load(dv_blk, m_v)
            bldr.store(dv_blk, m_v, bldr.div(dv_blk, v_cur, bldr.const_i64(dv_blk, prime)))
            bldr.jump(dv_blk, np_blk)
            p_blk = np_blk

        u_fin = bldr.load(p_blk, m_u)
        v_fin = bldr.load(p_blk, m_v)
        lim = bldr.div(p_blk, bldr.const_i64(p_blk, I64_MAX), v_fin)
        mul_ok = bldr.new_block(f"binom_j{j}_mulok")
        bldr.branch_cmp(p_blk, 3, u_fin, lim, mul_ok, fallback_blk)
        bldr.store(mul_ok, m_b[j], bldr.mul(mul_ok, u_fin, v_fin))
        bldr.jump(mul_ok, after_blk)
        cur_blk = after_blk

    b_regs = [bldr.const_i64(cur_blk, 1), steps_reg]
    for j in range(2, max_deg + 1):
        b_regs.append(bldr.load(cur_blk, m_b[j]))
    return b_regs, cur_blk


def _collect_scev_loop_body_chains(
    fn: IRFunction,
    tel: SCEVLoopTelemetry,
    preheader: str,
    cond_blocks: set[str],
    scratch_mem: int | None,
    pre_regs: dict[int, SymPoly],
    pre_mems: dict[int, SymPoly],
) -> tuple[CRChain, ...] | None:
    """Validate pure single-body loop structure and collect all intermediate/final CRChains."""
    blocks = {b.name: b for b in fn.blocks}
    reg_types = {r.index: r.type for r in fn.registers}
    mem_types = {m.index: m.element_type for m in fn.memory_objects}

    loop = next((lp for lp in discover_loop_info(fn) if lp.header == tel.loop_header), None)
    if loop is None or len(loop.preheaders) != 1 or len(loop.backedges) != 1:
        return None
    if cond_blocks != {tel.loop_header}:
        return None

    body_blocks = [b for b in loop.blocks if b not in cond_blocks]
    if len(body_blocks) != 1:
        return None
    body_blk = blocks[body_blocks[0]]
    if (
        not body_blk.instructions
        or body_blk.instructions[-1].opcode is not IROpcode.JUMP
        or body_blk.instructions[-1].targets != (tel.loop_header,)
    ):
        return None

    # Validate loop header condition only contains pure integer condition ops
    hdr_blk = blocks[tel.loop_header]
    for ins in hdr_blk.instructions:
        if ins.opcode not in {
            IROpcode.CONST,
            IROpcode.MOVE,
            IROpcode.CONVERT,
            IROpcode.LOAD,
            IROpcode.RELATE,
            IROpcode.COMPARE,
            IROpcode.BRANCH3,
        }:
            return None

    # Check any memory written inside the loop outside tel.state_chains is dead outside loop.blocks
    written_in_loop: set[int] = set()
    for bname in loop.blocks:
        for ins in blocks[bname].instructions:
            if ins.opcode is IROpcode.STORE and ins.memory is not None:
                written_in_loop.add(ins.memory)

    extra_written = {m for m in written_in_loop if m not in tel.state_chains and m != scratch_mem}
    if extra_written:
        for bname, blk in blocks.items():
            if bname in loop.blocks:
                continue
            for ins in blk.instructions:
                if ins.memory is not None and ins.memory in extra_written:
                    return None

    # Symbolically trace every instruction in body_blk to capture intermediate CRChain overflow risks
    cur_regs: dict[int, _DeltaExpr] = {r: _DeltaExpr(cr=cr_const(p)) for r, p in pre_regs.items()}
    cur_mems: dict[int, _DeltaExpr] = {m: _DeltaExpr(cr=cr.trimmed()) for m, cr in tel.state_chains.items()}
    for m, poly in pre_mems.items():
        if m not in written_in_loop and m not in cur_mems:
            cur_mems[m] = _DeltaExpr(cr=cr_const(poly))

    chains: list[CRChain] = [tel.state_chains[m].trimmed() for m in sorted(tel.state_chains)]

    def _record_chain(expr: _DeltaExpr) -> None:
        if expr.mem_lin:
            return
        cr = expr.cr.trimmed()
        if cr.degree == 0:
            c0 = sym_as_const(cr.terms[0])
            if c0 is not None and -I64_MAX <= c0 <= I64_MAX:
                return
        chains.append(cr)

    for ins in body_blk.instructions[:-1]:
        op = ins.opcode
        if ins.result is not None and reg_types.get(ins.result) is not IRType.I64:
            return None
        if op is IROpcode.CONST and ins.result is not None and isinstance(ins.immediate, int):
            val = int(ins.immediate)
            if val < -I64_MAX or val > I64_MAX:
                return None
            expr = _DeltaExpr(cr=cr_const(sym_const(val)))
            cur_regs[ins.result] = expr
        elif op in {IROpcode.MOVE, IROpcode.CONVERT} and ins.result is not None and len(ins.operands) == 1:
            src = ins.operands[0]
            if src not in cur_regs:
                return None
            if op is IROpcode.CONVERT and reg_types.get(src) not in {IRType.I64, IRType.TRYTE, IRType.TRIT}:
                return None
            cur_regs[ins.result] = cur_regs[src]
        elif op is IROpcode.INVERT and ins.result is not None and len(ins.operands) == 1:
            src = ins.operands[0]
            if src not in cur_regs:
                return None
            res_expr = _de_neg(cur_regs[src])
            cur_regs[ins.result] = res_expr
            _record_chain(res_expr)
        elif op in {IROpcode.ADD, IROpcode.NUMERIC_DIFFERENCE, IROpcode.MULTIPLY} and ins.result is not None and len(ins.operands) == 2:
            a = cur_regs.get(ins.operands[0])
            b = cur_regs.get(ins.operands[1])
            if a is None or b is None:
                return None
            if op is IROpcode.ADD:
                res_expr = _de_add(a, b)
            elif op is IROpcode.NUMERIC_DIFFERENCE:
                res_expr = _de_sub(a, b)
            else:
                res_expr = _de_mul(a, b)
                if res_expr is None:
                    return None
            cur_regs[ins.result] = res_expr
            _record_chain(res_expr)
        elif op is IROpcode.LOAD and ins.result is not None and ins.memory is not None and len(ins.operands) == 1:
            m = ins.memory
            if m not in cur_mems or mem_types.get(m) is not IRType.I64:
                return None
            cur_regs[ins.result] = cur_mems[m]
        elif op is IROpcode.STORE and ins.memory is not None and len(ins.operands) == 2:
            m = ins.memory
            if m == scratch_mem:
                continue
            if mem_types.get(m) is not IRType.I64:
                return None
            rhs = cur_regs.get(ins.operands[1])
            if rhs is None or rhs.mem_lin:
                return None
            cur_mems[m] = rhs
            _record_chain(rhs)
        else:
            return None

    deduped: list[CRChain] = []
    seen_keys: set[tuple[tuple[tuple[tuple[int, ...], int], ...], ...]] = set()
    for cr in chains:
        trimmed = cr.trimmed()
        if trimmed.degree > 6:
            return None
        for poly in trimmed.terms:
            if not _sym_poly_consts_safe(poly):
                return None
        key = tuple(tuple(sorted(poly.items())) for poly in trimmed.terms)
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(trimmed)
    return tuple(deduped)


def _lower_scev_cr_chains(
    bldr: _IRFnBuilder,
    tel: SCEVLoopTelemetry,
    all_chains: tuple[CRChain, ...],
    ready_blk: str,
    b_regs: list[int],
    param_i64_regs: dict[int, int],
    fallback_blk: str,
    post_loop_blk: str,
) -> bool:
    """Guard all intermediate/output CRChains for overflow and emit closed-form updates."""
    cur_blk = ready_blk
    state_coeff_regs: dict[int, list[int | None]] = {}
    state_chain_objs = {m: tel.state_chains[m].trimmed() for m in sorted(tel.state_chains)}
    chain_by_key: dict[tuple[tuple[tuple[tuple[int, ...], int], ...], ...], list[int | None]] = {}

    for cr_idx, cr in enumerate(all_chains):
        trimmed = cr.trimmed()
        key = tuple(tuple(sorted(poly.items())) for poly in trimmed.terms)
        c_regs: list[int | None] = []
        for poly in trimmed.terms:
            if not poly:
                c_regs.append(None)
                continue
            c_reg, cur_blk = _emit_sym_poly_checked(bldr, cur_blk, poly, param_i64_regs, fallback_blk)
            if c_reg is None:
                return False
            c_regs.append(c_reg)
        chain_by_key[key] = c_regs

        # Skip magnitude guard for trivial degree-0 safe constants
        if trimmed.degree == 0:
            c0 = sym_as_const(trimmed.terms[0])
            if c0 is not None and -I64_MAX <= c0 <= I64_MAX:
                continue

        m_mag = bldr.new_mem(IRType.I64)
        bldr.store(cur_blk, m_mag, bldr.const_i64(cur_blk, 0), init=True)

        for j, poly in enumerate(trimmed.terms):
            if not poly:
                continue
            c_const = sym_as_const(poly)
            if c_const is not None:
                abs_c = abs(int(c_const))
                if abs_c == 0:
                    continue
                if abs_c > I64_MAX:
                    return False
                if j == 0:
                    term_mag = bldr.const_i64(cur_blk, abs_c)
                else:
                    lim_b = I64_MAX // abs_c
                    ok_blk = bldr.new_block(f"cr{cr_idx}_j{j}_cmok")
                    bldr.branch_cmp(cur_blk, 3, b_regs[j], bldr.const_i64(cur_blk, lim_b), ok_blk, fallback_blk)
                    cur_blk = ok_blk
                    term_mag = b_regs[j] if abs_c == 1 else bldr.mul(cur_blk, bldr.const_i64(cur_blk, abs_c), b_regs[j])
            else:
                c_reg = c_regs[j]
                assert c_reg is not None
                abs_c_reg, cur_blk = _emit_checked_abs_non_min(bldr, cur_blk, c_reg, fallback_blk)
                if j == 0:
                    term_mag = abs_c_reg
                else:
                    m_tm = bldr.new_mem(IRType.I64)
                    bldr.store(cur_blk, m_tm, bldr.const_i64(cur_blk, 0), init=True)
                    nz_b = bldr.new_block(f"cr{cr_idx}_j{j}_nzb")
                    mul_b = bldr.new_block(f"cr{cr_idx}_j{j}_mulb")
                    dtm_b = bldr.new_block(f"cr{cr_idx}_j{j}_dtm")
                    bldr.branch_cmp(cur_blk, 0, b_regs[j], bldr.const_i64(cur_blk, 0), dtm_b, nz_b)
                    lim_c = bldr.div(nz_b, bldr.const_i64(nz_b, I64_MAX), b_regs[j])
                    bldr.branch_cmp(nz_b, 3, abs_c_reg, lim_c, mul_b, fallback_blk)
                    bldr.store(mul_b, m_tm, bldr.mul(mul_b, abs_c_reg, b_regs[j]))
                    bldr.jump(mul_b, dtm_b)
                    cur_blk = dtm_b
                    term_mag = bldr.load(cur_blk, m_tm)

            cur_mag = bldr.load(cur_blk, m_mag)
            avail = bldr.sub(cur_blk, bldr.const_i64(cur_blk, I64_MAX), cur_mag)
            add_ok = bldr.new_block(f"cr{cr_idx}_j{j}_addok")
            bldr.branch_cmp(cur_blk, 3, term_mag, avail, add_ok, fallback_blk)
            bldr.store(add_ok, m_mag, bldr.add(add_ok, cur_mag, term_mag))
            cur_blk = add_ok

    for m, cr in state_chain_objs.items():
        key = tuple(tuple(sorted(poly.items())) for poly in cr.terms)
        state_coeff_regs[m] = chain_by_key[key]

    # Triangle inequality holds: |partial_sum| <= sum |c_j| B_j <= I64_MAX -> evaluate & store safely
    for m, cr in state_chain_objs.items():
        c_regs = state_coeff_regs[m]
        acc: int | None = None
        for j, poly in enumerate(cr.terms):
            if not poly:
                continue
            c_reg = c_regs[j]
            assert c_reg is not None
            if j == 0:
                term = c_reg
            elif sym_as_const(poly) == 1:
                term = b_regs[j]
            else:
                term = bldr.mul(cur_blk, c_reg, b_regs[j])
            acc = term if acc is None else bldr.add(cur_blk, acc, term)
        if acc is None:
            acc = bldr.const_i64(cur_blk, 0)
        bldr.store(cur_blk, m, acc)

    bldr.jump(cur_blk, post_loop_blk)
    return True


def _attempt_lower_scev_function(
    module: IRModule,
    fn: IRFunction,
    *,
    source_text: str | None = None,
    small_t_cutoff: int | None = None,
    verify_with_checker: bool = True,
    costs: CostModelParams | None = None,
    use_selector: bool = True,
    use_cache: bool = True,
    verification_cache: PredictiveVerificationCache | None = None,
    allow_fp_reassociation: bool = False,
    extra_cache_flags: Mapping[str, Any] | None = None,
) -> tuple[IRFunction, bool, TransformationCertificate | None, CheckerVerdict | None, str | None] | None:
    """Lower an eligible polynomial SCEV/CRChain loop into O(d) checked S3 IR when affine recognizer skips."""
    if any(p.reference_is_slice for p in fn.parameters):
        return None
    if any(p.type not in (IRType.I64, IRType.TRYTE, IRType.TRIT) for p in fn.parameters):
        return None

    scev_report = analyze_scev_function(fn)
    tel = next((lp for lp in scev_report.loops if lp.eligible), None)
    if tel is None:
        return None
    if (
        tel.induction_memory is None
        or tel.induction_step is None
        or tel.induction_step <= 0
        or tel.output_memory is None
        or tel.output_memory not in tel.state_chains
        or not (1 <= tel.max_degree <= 6)
    ):
        return None

    mems_by_idx = {m.index: m for m in fn.memory_objects}
    if any(mems_by_idx.get(m) is None or mems_by_idx[m].element_type is not IRType.I64 for m in tel.state_chains):
        return None

    blocks = {b.name: b for b in fn.blocks}
    loop = next((lp for lp in discover_loop_info(fn) if lp.header == tel.loop_header), None)
    if loop is None:
        return None
    ind_mem, bound_reg, is_inclusive, cond_blocks, scratch_mem, cond_err = _extract_condition(fn, loop, blocks)
    if cond_err is not None or ind_mem != tel.induction_memory or bound_reg is None or cond_blocks != {tel.loop_header}:
        return None

    preheader, post_loop, cfg_err = _find_single_preheader_and_exit(fn, tel.loop_header)
    if preheader is None or post_loop is None:
        return None

    pre_regs, pre_mems = _evaluate_preheader_polys(fn, preheader, blocks)
    if bound_reg not in pre_regs or ind_mem not in pre_mems:
        return None
    i0_poly = pre_mems[ind_mem]
    bound_poly = pre_regs[bound_reg]
    if not _sym_poly_consts_safe(i0_poly) or not _sym_poly_consts_safe(bound_poly):
        return None

    all_chains = _collect_scev_loop_body_chains(fn, tel, preheader, cond_blocks, scratch_mem, pre_regs, pre_mems)
    if all_chains is None:
        return None
    table_deg = max([tel.max_degree] + [cr.degree for cr in all_chains])
    if table_deg > 6:
        return None

    default_cutoff = max(select_native_small_t_cutoff(None, costs=costs), int(tel.estimated_break_even_steps or 16))
    effective_cutoff = max(1, int(small_t_cutoff)) if small_t_cutoff is not None else default_cutoff
    if use_selector:
        c_i0 = sym_as_const(i0_poly)
        c_b = sym_as_const(bound_poly)
        if c_i0 is not None and c_b is not None:
            diff = c_b - c_i0
            if is_inclusive:
                const_steps = 0 if diff < 0 else (diff // tel.induction_step + 1)
            else:
                const_steps = 0 if diff <= 0 else ((diff - 1) // tel.induction_step + 1)
            if const_steps < effective_cutoff:
                return fn, False, None, None, f"SELECTOR_{SelectorDecision.USE_CONVENTIONAL}_STATIC_SMALL_T"

    src_sub = extract_callee_submodule(module, fn.name)
    bldr = _IRFnBuilder(fn)
    dispatch_blk = bldr.new_block("scev_dispatch")
    bldr.init_tryte_zero(dispatch_blk)

    pre_instrs = bldr.block_instrs(preheader)
    pre_instrs[-1] = IRInstruction(opcode=IROpcode.JUMP, targets=(dispatch_blk,))

    param_i64_regs: dict[int, int] = {}
    for p in fn.parameters:
        if p.type in (IRType.TRYTE, IRType.TRIT):
            param_i64_regs[p.register] = bldr.convert(dispatch_blk, p.register, IRType.I64)
        else:
            param_i64_regs[p.register] = p.register

    steps_res = _emit_scev_compute_steps_and_cutoff(
        bldr,
        dispatch_blk,
        i0_poly,
        bound_poly,
        int(tel.induction_step),
        bool(is_inclusive),
        param_i64_regs,
        tel.loop_header,
        small_t_cutoff=effective_cutoff,
    )
    if steps_res is None:
        return None
    _i0_reg, steps_reg, ready_blk = steps_res

    b_regs, tbl_blk = _emit_binomial_table(bldr, ready_blk, steps_reg, table_deg, tel.loop_header)
    lowered_ok = _lower_scev_cr_chains(
        bldr,
        tel,
        all_chains,
        tbl_blk,
        b_regs,
        param_i64_regs,
        tel.loop_header,
        post_loop,
    )
    if not lowered_ok:
        return None

    new_fn = bldr.build()
    new_sub = replace(
        src_sub,
        functions=tuple(new_fn if f.name == fn.name else f for f in src_sub.functions),
    )

    src_ir_sha = hash_ir_function(fn)
    tgt_ir_sha = hash_ir_function(new_fn)
    src_sha = hash_source(source_text)
    tx_id = f"predictive_native_ir_{fn.name}_scev_v5"
    obligations = (
        ProofObligation(
            name="SCEV_CRCHAIN_POLYNOMIAL_RECOGNITION",
            family="SCEV_CRCHAIN_POLYNOMIAL",
            status="PROVED",
            checker_method="discrete_newton_binomial_crchain_v5",
            witness={
                "pattern_kind": tel.pattern_kind,
                "max_degree": table_deg,
                "state_memories": sorted(tel.state_chains.keys()),
                "intermediate_chain_count": len(all_chains),
            },
        ),
        ProofObligation(
            name="SIGNED_I64_MAGNITUDE_GUARD_ALL_CHAINS",
            family="SCEV_CRCHAIN_POLYNOMIAL",
            status="STATIC_GUARDED",
            checker_method="triangle_inequality_binom_bound_check",
            assumption="runtime_fallback_to_original_loop_on_i64_overflow",
            witness={"bound": f"[-{I64_MAX}, {I64_MAX}]"},
        ),
    )
    sym_cert = TransformationCertificate(
        certificate_id=make_certificate_id({
            "fn": fn.name,
            "tx_id": tx_id,
            "src_ir_sha": src_ir_sha,
            "tgt_ir_sha": tgt_ir_sha,
            "cutoff": effective_cutoff,
            "degree": table_deg,
        }),
        method_used=f"scev_crchain_binomial_deg{table_deg}_native_ir",
        correctness_class=CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED,
        known_literature_basis="Chains of Recurrences (Bachmann-Wang-Zima) + Newton Binomial Interpolation",
        novelty_classification="KNOWN_COMBINATION",
        arithmetic_domain=ArithmeticDomain.SIGNED_I64_CHECKED,
        obligations=obligations,
        assumptions=("signed_i64_checked_with_fallback_on_overflow",),
        verification_scope="static_precondition_and_differential_ir_equivalence",
        details={
            "pattern_kind": tel.pattern_kind,
            "max_degree": table_deg,
            "trip_count_formula": tel.trip_count_formula,
            "state_memories": sorted(tel.state_chains.keys()),
        },
        source_sha=src_sha,
        source_ir_sha=src_ir_sha,
        target_ir_sha=tgt_ir_sha,
        compiler_version=COMPILER_VERSION,
        transformation_id=tx_id,
        preconditions=(f"selector_small_T_cutoff={effective_cutoff}", f"crchain_max_degree={table_deg}"),
        checker_version=CHECKER_VERSION,
        checker_result="UNCHECKED",
    )

    if not verify_with_checker:
        verify_ir(new_sub)
        analyze_initialization(new_sub, verify=False)
        return new_fn, True, sym_cert, None, None

    probes = _build_differential_probes(fn, effective_cutoff)
    verdict = verify_translation_certificate(
        src_sub,
        fn.name,
        sym_cert,
        target_ir=new_sub,
        source_text=source_text,
        differential_probes=probes,
        allow_static_guarded=True,
        use_cache=use_cache,
        cache=verification_cache,
        allow_fp_reassociation=allow_fp_reassociation,
        small_t_cutoff=effective_cutoff,
        extra_cache_flags=extra_cache_flags,
    )
    if not verdict.accepted:
        return fn, False, verdict.updated_certificate, verdict, verdict.rejection_reason or "CHECKER_REJECTED"
    return new_fn, True, verdict.updated_certificate, verdict, None


def _attempt_lower_discovered_function(
    module: IRModule,
    fn: IRFunction,
    *,
    source_text: str | None = None,
    small_t_cutoff: int | None = None,
    verify_with_checker: bool = True,
    costs: CostModelParams | None = None,
    use_selector: bool = True,
    use_cache: bool = True,
    verification_cache: PredictiveVerificationCache | None = None,
    allow_fp_reassociation: bool = False,
    extra_cache_flags: Mapping[str, Any] | None = None,
) -> tuple[IRFunction, bool, TransformationCertificate | None, CheckerVerdict | None, str | None] | None:
    """Lower deductively proved Stage-2 discovered patterns beyond hardcoded SCEV templates."""
    allow_parity = bool((extra_cache_flags or {}).get("allow_quasi_polynomial_parity", False))
    allow_general_quasi = bool((extra_cache_flags or {}).get("allow_general_quasi_polynomials", False))
    allow_arbitrary_quasi = bool((extra_cache_flags or {}).get("allow_arbitrary_quasi_polynomials", False))
    report = discover_ir_patterns(
        module,
        fn.name,
        run_empirical_probes=False,
        allow_quasi_polynomial_parity=allow_parity,
        allow_general_quasi_polynomials=allow_general_quasi,
        allow_arbitrary_quasi_polynomials=allow_arbitrary_quasi,
    )
    pat = next(
        (
            p
            for p in report.patterns
            if p.verification_status == DiscoveryStatus.PROVED_EXACT and p.eligible_for_lowering
        ),
        None,
    )
    if pat is None:
        return None
    if (
        pat.induction_memory is None
        or pat.induction_initial_poly is None
        or pat.induction_step is None
        or pat.induction_step <= 0
        or pat.bound_poly is None
        or pat.output_memory is None
        or pat.output_memory not in pat.resolved_cr_chains
    ):
        return None

    is_general_quasi = (
        pat.quasi_modulus is not None
        and pat.quasi_modulus >= 2
        and pat.quasi_block_cr_chain is not None
        and len(pat.quasi_prefix_cr_chains) == pat.quasi_modulus
    )
    is_parity_quasi = (
        pat.parity_pair_cr_chain is not None and pat.parity_rem_cr_chain is not None
    )
    is_quasi = is_general_quasi or is_parity_quasi
    if is_quasi:
        if is_general_quasi:
            assert pat.quasi_modulus is not None and pat.quasi_block_cr_chain is not None
            quasi_mod = int(pat.quasi_modulus)
            quasi_block_cr = pat.quasi_block_cr_chain
            quasi_prefix_crs = pat.quasi_prefix_cr_chains
        else:
            assert pat.parity_pair_cr_chain is not None and pat.parity_rem_cr_chain is not None
            quasi_mod = 2
            quasi_block_cr = pat.parity_pair_cr_chain
            quasi_prefix_crs = (cr_const(sym_zero()), pat.parity_rem_cr_chain)
        sum_block_rem = [cr_add(quasi_block_cr, pref) for pref in quasi_prefix_crs[1:]]
        raw_all = [
            quasi_block_cr,
            *quasi_prefix_crs[1:],
            *sum_block_rem,
            *pat.auxiliary_bound_chains,
        ]
    else:
        quasi_mod = 1
        quasi_block_cr = pat.resolved_cr_chains[pat.output_memory]
        quasi_prefix_crs = ()
        state_chains = {
            pat.induction_memory: pat.resolved_cr_chains[pat.induction_memory],
            pat.output_memory: pat.resolved_cr_chains[pat.output_memory],
        }
        raw_all = list(state_chains.values()) + list(pat.auxiliary_bound_chains)
    all_chains: list[CRChain] = []
    seen_keys: set[tuple[tuple[tuple[tuple[int, ...], int], ...], ...]] = set()
    for cr in raw_all:
        trimmed = cr.trimmed()
        if trimmed.degree > 6 or not all(_sym_poly_consts_safe(poly) for poly in trimmed.terms):
            return None
        key = tuple(tuple(sorted(poly.items())) for poly in trimmed.terms)
        if key not in seen_keys:
            seen_keys.add(key)
            all_chains.append(trimmed)

    table_deg = max((cr.degree for cr in all_chains), default=0)
    if not (1 <= table_deg <= 6):
        return None

    preheader, post_loop, cfg_err = _find_single_preheader_and_exit(fn, pat.loop_header)
    if preheader is None or post_loop is None:
        return None

    effective_cutoff = max(1, int(small_t_cutoff)) if small_t_cutoff is not None else max(
        select_native_discovery_cutoff(
            degree=table_deg,
            quasi_modulus=quasi_mod,
            costs=costs,
        ),
        12,
    )
    if use_selector:
        c_i0 = sym_as_const(pat.induction_initial_poly)
        c_b = sym_as_const(pat.bound_poly)
        if c_i0 is not None and c_b is not None:
            diff = c_b - c_i0
            if pat.is_inclusive:
                const_steps = 0 if diff < 0 else (diff // pat.induction_step + 1)
            else:
                const_steps = 0 if diff <= 0 else ((diff - 1) // pat.induction_step + 1)
            if const_steps < effective_cutoff:
                return fn, False, None, None, f"SELECTOR_{SelectorDecision.USE_CONVENTIONAL}_STATIC_SMALL_T"

    src_sub = extract_callee_submodule(module, fn.name)
    bldr = _IRFnBuilder(fn)
    dispatch_blk = bldr.new_block("disc_dispatch")
    bldr.init_tryte_zero(dispatch_blk)
    pre_instrs = bldr.block_instrs(preheader)
    pre_instrs[-1] = IRInstruction(opcode=IROpcode.JUMP, targets=(dispatch_blk,))

    param_i64_regs: dict[int, int] = {}
    for p in fn.parameters:
        if p.type in (IRType.TRYTE, IRType.TRIT):
            param_i64_regs[p.register] = bldr.convert(dispatch_blk, p.register, IRType.I64)
        else:
            param_i64_regs[p.register] = p.register

    steps_res = _emit_scev_compute_steps_and_cutoff(
        bldr,
        dispatch_blk,
        pat.induction_initial_poly,
        pat.bound_poly,
        int(pat.induction_step),
        bool(pat.is_inclusive),
        param_i64_regs,
        pat.loop_header,
        small_t_cutoff=effective_cutoff,
    )
    if steps_res is None:
        return None
    i0_reg, steps_reg, ready_blk = steps_res

    if is_quasi:
        c0_i0 = int(sym_as_const(pat.induction_initial_poly) or 0)
        step_val = int(pat.induction_step)
        max_steps_ind = (I64_MAX - max(0, c0_i0)) // step_val
        ind_ok_blk = bldr.new_block("quasi_ind_ok")
        bldr.branch_cmp(
            ready_blk,
            3,
            steps_reg,
            bldr.const_i64(ready_blk, max_steps_ind),
            ind_ok_blk,
            pat.loop_header,
        )
        c_mod = bldr.const_i64(ind_ok_blk, quasi_mod)
        q_reg = bldr.div(ind_ok_blk, steps_reg, c_mod)
        r_reg = bldr.sub(ind_ok_blk, steps_reg, bldr.mul(ind_ok_blk, q_reg, c_mod))
        b_regs, tbl_blk = _emit_binomial_table(bldr, ind_ok_blk, q_reg, table_deg, pat.loop_header)
        rem_mems = [bldr.new_mem(IRType.I64) for _ in range(1, quasi_mod)]
        state_chains = {pat.output_memory: quasi_block_cr}
        for rem_idx, m_rem in enumerate(rem_mems, start=1):
            bldr.store(tbl_blk, m_rem, bldr.const_i64(tbl_blk, 0), init=True)
            state_chains[m_rem] = quasi_prefix_crs[rem_idx]
        quasi_post_blk = bldr.new_block("quasi_post")
        target_post_blk = quasi_post_blk
    else:
        b_regs, tbl_blk = _emit_binomial_table(bldr, ready_blk, steps_reg, table_deg, pat.loop_header)
        target_post_blk = post_loop

    tel = SCEVLoopTelemetry(
        function_name=fn.name,
        loop_header=pat.loop_header,
        eligible=True,
        pattern_kind=pat.pattern_class,
        max_degree=table_deg,
        induction_memory=pat.induction_memory,
        induction_step=pat.induction_step,
        trip_count_inclusive=pat.is_inclusive,
        trip_count_formula="discovered_closed_form",
        output_memory=pat.output_memory,
        state_chains=state_chains,
        rejection_reason=None,
        overflow_safety="SIGNED_I64_OVERFLOW_GUARD_REQUIRED",
        loop_body_ops=4,
        closed_form_ops=2 * table_deg,
        estimated_break_even_steps=effective_cutoff,
    )
    if not _lower_scev_cr_chains(
        bldr,
        tel,
        tuple(all_chains),
        tbl_blk,
        b_regs,
        param_i64_regs,
        pat.loop_header,
        target_post_blk,
    ):
        return None

    if is_quasi:
        if quasi_mod == 2:
            pair_val = bldr.load(quasi_post_blk, pat.output_memory)
            rem_val = bldr.load(quasi_post_blk, rem_mems[0])
            r_term = bldr.mul(quasi_post_blk, r_reg, rem_val)
            bldr.store(
                quasi_post_blk,
                pat.output_memory,
                bldr.add(quasi_post_blk, pair_val, r_term),
            )
            fin_blk = quasi_post_blk
        else:
            m_sel = bldr.new_mem(IRType.I64)
            bldr.store(quasi_post_blk, m_sel, bldr.const_i64(quasi_post_blk, 0), init=True)
            cur_chk = quasi_post_blk
            merge_blk = bldr.new_block("quasi_merge")
            for rem_idx, m_rem in enumerate(rem_mems, start=1):
                hit_blk = bldr.new_block(f"quasi_r{rem_idx}_hit")
                miss_blk = (
                    bldr.new_block(f"quasi_r{rem_idx}_miss")
                    if rem_idx < len(rem_mems)
                    else merge_blk
                )
                bldr.branch_cmp(
                    cur_chk,
                    0,
                    r_reg,
                    bldr.const_i64(cur_chk, rem_idx),
                    hit_blk,
                    miss_blk,
                )
                bldr.store(hit_blk, m_sel, bldr.load(hit_blk, m_rem))
                bldr.jump(hit_blk, merge_blk)
                cur_chk = miss_blk
            pair_val = bldr.load(merge_blk, pat.output_memory)
            sel_val = bldr.load(merge_blk, m_sel)
            bldr.store(merge_blk, pat.output_memory, bldr.add(merge_blk, pair_val, sel_val))
            fin_blk = merge_blk
        step_val = int(pat.induction_step)
        delta_ind = (
            steps_reg
            if step_val == 1
            else bldr.mul(fin_blk, steps_reg, bldr.const_i64(fin_blk, step_val))
        )
        bldr.store(fin_blk, pat.induction_memory, bldr.add(fin_blk, i0_reg, delta_ind))
        bldr.jump(fin_blk, post_loop)

    new_fn = bldr.build()
    new_sub = replace(
        src_sub,
        functions=tuple(new_fn if f.name == fn.name else f for f in src_sub.functions),
    )
    src_ir_sha = hash_ir_function(fn)
    tgt_ir_sha = hash_ir_function(new_fn)
    tx_id = f"predictive_native_ir_{fn.name}_discovery_v55"
    obligations = (
        ProofObligation(
            name="DEDUCTIVE_PATTERN_DISCOVERY_VERIFICATION",
            family=pat.pattern_class,
            status="PROVED",
            checker_method=pat.deductive_proof_method,
            witness={
                "pattern_class": pat.pattern_class,
                "max_degree": table_deg,
                "conserved_invariant": pat.conserved_invariant_formula,
                "auxiliary_guard_count": len(pat.auxiliary_bound_chains),
            },
        ),
        ProofObligation(
            name="SIGNED_I64_INTERMEDIATE_AND_FINAL_OVERFLOW_GUARD",
            family=pat.pattern_class,
            status="STATIC_GUARDED",
            checker_method="triangle_inequality_binom_bound_check",
            assumption="runtime_fallback_to_original_loop_on_i64_overflow",
            witness={"bound": f"[-{I64_MAX}, {I64_MAX}]"},
        ),
    )
    sym_cert = TransformationCertificate(
        certificate_id=make_certificate_id({
            "fn": fn.name,
            "tx_id": tx_id,
            "src_ir_sha": src_ir_sha,
            "tgt_ir_sha": tgt_ir_sha,
            "cutoff": effective_cutoff,
            "pattern_class": pat.pattern_class,
        }),
        method_used=f"discovered_{pat.pattern_class.lower()}_deg{table_deg}_native_ir",
        correctness_class=CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED,
        known_literature_basis="Modular Polynomial Divisibility + Invariant Nullspace Decoupling + Chains of Recurrences",
        novelty_classification="KNOWN_COMBINATION",
        arithmetic_domain=ArithmeticDomain.SIGNED_I64_CHECKED,
        obligations=obligations,
        assumptions=("signed_i64_checked_with_fallback_on_overflow",),
        verification_scope="static_precondition_and_differential_ir_equivalence",
        details=pat.to_dict(),
        source_sha=hash_source(source_text),
        source_ir_sha=src_ir_sha,
        target_ir_sha=tgt_ir_sha,
        compiler_version=COMPILER_VERSION,
        transformation_id=tx_id,
        preconditions=(f"selector_small_T_cutoff={effective_cutoff}", f"discovery_status={pat.verification_status}"),
        checker_version=CHECKER_VERSION,
        checker_result="UNCHECKED",
    )

    if not verify_with_checker:
        verify_ir(new_sub)
        analyze_initialization(new_sub, verify=False)
        return new_fn, True, sym_cert, None, None

    probes = _build_differential_probes(fn, effective_cutoff)
    if is_general_quasi and quasi_mod > 2 and len([p for p in fn.parameters if not p.reference_is_slice]) == 1:
        for delta in (1, min(quasi_mod - 1, 3)):
            cand = [effective_cutoff + delta]
            if cand not in probes:
                probes.append(cand)
    verdict = verify_translation_certificate(
        src_sub,
        fn.name,
        sym_cert,
        target_ir=new_sub,
        source_text=source_text,
        differential_probes=probes,
        allow_static_guarded=True,
        use_cache=use_cache,
        cache=verification_cache,
        allow_fp_reassociation=allow_fp_reassociation,
        small_t_cutoff=effective_cutoff,
        extra_cache_flags=extra_cache_flags,
    )
    if not verdict.accepted:
        return fn, False, verdict.updated_certificate, verdict, verdict.rejection_reason or "CHECKER_REJECTED"
    return new_fn, True, verdict.updated_certificate, verdict, None


def _attempt_lower_function(
    module: IRModule,
    fn: IRFunction,
    *,
    source_text: str | None = None,
    small_t_cutoff: int | None = None,
    verify_with_checker: bool = True,
    costs: CostModelParams | None = None,
    use_selector: bool = True,
    use_cache: bool = True,
    verification_cache: PredictiveVerificationCache | None = None,
    allow_fp_reassociation: bool = False,
    extra_cache_flags: Mapping[str, Any] | None = None,
) -> tuple[IRFunction, bool, TransformationCertificate | None, CheckerVerdict | None, str | None]:
    if allow_fp_reassociation:
        pass
    src_sub = extract_callee_submodule(module, fn.name)
    recs = analyze_ir_function(fn)
    if not recs:
        return fn, False, None, None, "NO_LOOPS"
    chosen = next((r for r in recs if r.recognized), recs[0])
    if not chosen.recognized:
        scev_res = _attempt_lower_scev_function(
            module,
            fn,
            source_text=source_text,
            small_t_cutoff=small_t_cutoff,
            verify_with_checker=verify_with_checker,
            costs=costs,
            use_selector=use_selector,
            use_cache=use_cache,
            verification_cache=verification_cache,
            allow_fp_reassociation=allow_fp_reassociation,
            extra_cache_flags=extra_cache_flags,
        )
        if scev_res is not None:
            return scev_res
        disc_res = _attempt_lower_discovered_function(
            module,
            fn,
            source_text=source_text,
            small_t_cutoff=small_t_cutoff,
            verify_with_checker=verify_with_checker,
            costs=costs,
            use_selector=use_selector,
            use_cache=use_cache,
            verification_cache=verification_cache,
            allow_fp_reassociation=allow_fp_reassociation,
            extra_cache_flags=extra_cache_flags,
        )
        if disc_res is not None:
            return disc_res
    effective_cutoff = (
        max(1, int(small_t_cutoff))
        if small_t_cutoff is not None
        else select_native_small_t_cutoff(chosen, costs=costs)
    )
    if use_selector:
        const_steps = _static_const_trip_count(chosen)
        if const_steps is not None:
            native_costs = replace(
                costs or CostModelParams(),
                ir_step_us=(costs or CostModelParams()).ir_native_step_ns / 1000.0,
                ir_discovery_verify_us=(costs or CostModelParams()).ir_native_fastpath_overhead_ns / 1000.0,
                ir_matmul_per_bit_us=0.01,
            )
            sel = select_ir_strategy(chosen, const_steps, costs=native_costs)
            if const_steps < effective_cutoff or sel.decision in (
                SelectorDecision.USE_CONVENTIONAL,
                SelectorDecision.RESOURCE_BUDGET_EXCEEDED,
            ):
                return fn, False, None, None, f"SELECTOR_{sel.decision}_STATIC_SMALL_T"

    sym_cert = verify_ir_recurrence(
        module,
        fn.name,
        chosen,
        concrete_arguments=None,
        source_text=source_text,
        transformation_id=f"predictive_native_ir_{fn.name}_v3",
    )
    if not sym_cert.allows_execution(allow_static_guarded=True):
        return fn, False, sym_cert, None, chosen.rejection_reason or sym_cert.correctness_class

    preheader, post_loop, cfg_err = _find_single_preheader_and_exit(fn, chosen.loop_header)
    if preheader is None or post_loop is None:
        return fn, False, sym_cert, None, cfg_err or "CFG_SHAPE_UNSUPPORTED"

    bldr = _IRFnBuilder(fn)
    dispatch_blk = bldr.new_block("dispatch")
    bldr.init_tryte_zero(dispatch_blk)

    # Redirect preheader's trailing JUMP -> dispatch_blk
    pre_instrs = bldr.block_instrs(preheader)
    pre_instrs[-1] = IRInstruction(opcode=IROpcode.JUMP, targets=(dispatch_blk,))

    i0_reg, steps_reg, ready_blk = _emit_compute_steps_and_cutoff(
        bldr,
        dispatch_blk,
        chosen,
        chosen.loop_header,
        small_t_cutoff=effective_cutoff,
    )

    lowered_ok = False
    used_mulmod_helper = False
    if chosen.specialization == "FIBONACCI_FAST_DOUBLING":
        lowered_ok = _lower_fibonacci_fast_doubling(
            bldr, chosen, ready_blk, i0_reg, steps_reg, chosen.loop_header, post_loop
        )
        used_mulmod_helper = lowered_ok and chosen.modulus_expr is not None
    elif len(chosen.initial_state_exprs) == 1 and chosen.modulus_expr is not None:
        lowered_ok = _lower_scalar_modular(
            bldr, chosen, ready_blk, i0_reg, steps_reg, chosen.loop_header, post_loop
        )
        used_mulmod_helper = lowered_ok
    elif len(chosen.initial_state_exprs) == 1 and chosen.modulus_expr is None:
        lowered_ok = _lower_scalar_unit_slope(
            bldr, chosen, ready_blk, i0_reg, steps_reg, chosen.loop_header, post_loop
        )
        if not lowered_ok:
            lowered_ok = _lower_scalar_unmodular_affine(
                bldr, chosen, ready_blk, i0_reg, steps_reg, chosen.loop_header, post_loop
            )
    elif (
        len(chosen.initial_state_exprs) == 2
        and chosen.modulus_expr is not None
        and chosen.unreduced_induction_state_index is None
    ):
        lowered_ok = _lower_modular_2x2_affine(
            bldr, chosen, ready_blk, i0_reg, steps_reg, chosen.loop_header, post_loop
        )
        used_mulmod_helper = lowered_ok
    elif 2 <= len(chosen.initial_state_exprs) <= 6 and chosen.modulus_expr is not None:
        lowered_ok = _lower_modular_kxk_affine(
            bldr, chosen, ready_blk, i0_reg, steps_reg, chosen.loop_header, post_loop
        )
        used_mulmod_helper = lowered_ok
    elif len(chosen.initial_state_exprs) == 2 and chosen.modulus_expr is None:
        lowered_ok = _lower_triangular_2x2_unmodular(
            bldr, chosen, ready_blk, i0_reg, steps_reg, chosen.loop_header, post_loop
        )

    if not lowered_ok:
        disc_res = _attempt_lower_discovered_function(
            module,
            fn,
            source_text=source_text,
            small_t_cutoff=small_t_cutoff,
            verify_with_checker=verify_with_checker,
            costs=costs,
            use_selector=use_selector,
            use_cache=use_cache,
            verification_cache=verification_cache,
            allow_fp_reassociation=allow_fp_reassociation,
            extra_cache_flags=extra_cache_flags,
        )
        if disc_res is not None:
            return disc_res
        return fn, False, sym_cert, None, "UNSUPPORTED_NATIVE_PATTERN_SHAPE"

    new_fn = bldr.build()
    extra_funcs: list[IRFunction] = []
    if used_mulmod_helper and not any(f.name == _MULMOD_HELPER_NAME for f in src_sub.functions):
        extra_funcs.append(build_mulmod_helper_function())

    new_sub = replace(
        src_sub,
        functions=tuple(new_fn if f.name == fn.name else f for f in src_sub.functions) + tuple(extra_funcs),
    )

    plan_precond = (
        (f"math_opt_ir_sha={chosen.math_opt_plan.plan_sha256()}",)
        if chosen.math_opt_plan is not None
        else ()
    )
    bound_cert = replace(
        sym_cert,
        target_ir_sha=hash_ir_function(new_fn),
        preconditions=sym_cert.preconditions + (f"selector_small_T_cutoff={effective_cutoff}",) + plan_precond,
    )
    if not verify_with_checker:
        verify_ir(new_sub)
        analyze_initialization(new_sub, verify=False)
        return new_fn, True, bound_cert, None, None

    # Build small differential probes covering T=0, T=1, T>=cutoff, negative n, & zero modulus
    probes = _build_differential_probes(fn, effective_cutoff)

    verdict = verify_translation_certificate(
        src_sub,
        fn.name,
        bound_cert,
        target_ir=new_sub,
        source_text=source_text,
        differential_probes=probes,
        allow_static_guarded=True,
        use_cache=use_cache,
        cache=verification_cache,
        allow_fp_reassociation=allow_fp_reassociation,
        small_t_cutoff=effective_cutoff,
        extra_cache_flags=extra_cache_flags,
    )
    if not verdict.accepted:
        return fn, False, verdict.updated_certificate, verdict, verdict.rejection_reason or "CHECKER_REJECTED"
    return new_fn, True, verdict.updated_certificate, verdict, None


def apply_predictive_native_lowering(
    module: IRModule,
    *,
    source_text: str | None = None,
    small_t_cutoff: int | None = None,
    verify_with_checker: bool = True,
    costs: CostModelParams | None = None,
    use_selector: bool = True,
    use_cache: bool = True,
    cache: PredictiveLoweringCache | None = None,
    verification_cache: PredictiveVerificationCache | None = None,
    allow_fp_reassociation: bool = False,
    allow_quasi_polynomial_parity: bool = False,
    allow_general_quasi_polynomials: bool = False,
    allow_arbitrary_quasi_polynomials: bool = False,
    extra_cache_flags: Mapping[str, Any] | None = None,
) -> PredictiveLoweringResult:
    """Opt-in V3/V4 pass lowering certified IR recurrences into standalone native S3 IR."""
    if allow_quasi_polynomial_parity or allow_general_quasi_polynomials or allow_arbitrary_quasi_polynomials:
        merged_flags = dict(extra_cache_flags or {})
        if allow_quasi_polynomial_parity:
            merged_flags["allow_quasi_polynomial_parity"] = True
        if allow_general_quasi_polynomials:
            merged_flags["allow_general_quasi_polynomials"] = True
        if allow_arbitrary_quasi_polynomials:
            merged_flags["allow_arbitrary_quasi_polynomials"] = True
        extra_cache_flags = merged_flags
    cur_module = module
    certs: list[TransformationCertificate] = []
    verdicts: list[CheckerVerdict] = []
    lowered: list[str] = []
    skipped: dict[str, str] = {}
    need_mulmod = False
    any_cache_miss = False

    active_cache = (cache or _DEFAULT_LOWERING_CACHE) if use_cache else None
    src_sha = hash_source(source_text)

    orig_functions = list(module.functions)
    for fn in orig_functions:
        if fn.external or fn.name.startswith("__s3_pred_"):
            continue
        fn_sha = hash_ir_function(fn)
        cached_entry: _CachedLoweringEntry | None = None
        cache_key: str | None = None
        if active_cache is not None:
            cache_key = active_cache.build_key(
                fn_name=fn.name,
                fn_ir_sha=fn_sha,
                source_sha=src_sha,
                small_t_cutoff=small_t_cutoff,
                verify_with_checker=verify_with_checker,
                use_selector=use_selector,
                costs=costs,
                allow_fp_reassociation=allow_fp_reassociation,
                extra_flags=extra_cache_flags,
            )
            cached_entry = active_cache.get(cache_key, fn_sha, orig_fn=fn)

        if cached_entry is not None:
            new_fn = cached_entry.new_fn
            ok = cached_entry.ok
            cert = cached_entry.certificate
            verdict = cached_entry.verdict
            skip_reason = cached_entry.skip_reason
        else:
            any_cache_miss = True
            new_fn, ok, cert, verdict, skip_reason = _attempt_lower_function(
                cur_module,
                fn,
                source_text=source_text,
                small_t_cutoff=small_t_cutoff,
                verify_with_checker=verify_with_checker,
                costs=costs,
                use_selector=use_selector,
                use_cache=use_cache,
                verification_cache=verification_cache,
                allow_fp_reassociation=allow_fp_reassociation,
                extra_cache_flags=extra_cache_flags,
            )
            if active_cache is not None and cache_key is not None:
                needs_mm = any(
                    ins.opcode is IROpcode.CALL and ins.callee == _MULMOD_HELPER_NAME
                    for b in new_fn.blocks
                    for ins in b.instructions
                )
                active_cache.put(
                    cache_key,
                    _CachedLoweringEntry(
                        source_fn_sha=fn_sha,
                        target_fn_sha=hash_ir_function(new_fn),
                        new_fn=new_fn,
                        ok=ok,
                        certificate=cert,
                        verdict=verdict,
                        skip_reason=skip_reason,
                        needs_mulmod=needs_mm,
                    ),
                )

        if cert is not None:
            certs.append(cert)
        if verdict is not None:
            verdicts.append(verdict)
        if ok:
            lowered.append(fn.name)
            fn_needs_mulmod = any(
                ins.opcode is IROpcode.CALL and ins.callee == _MULMOD_HELPER_NAME
                for b in new_fn.blocks
                for ins in b.instructions
            )
            extra: tuple[IRFunction, ...] = ()
            if fn_needs_mulmod and not any(f.name == _MULMOD_HELPER_NAME for f in cur_module.functions):
                extra = (build_mulmod_helper_function(),)
                need_mulmod = True
            cur_module = replace(
                cur_module,
                functions=tuple(new_fn if f.name == fn.name else f for f in cur_module.functions) + extra,
            )
        elif skip_reason:
            skipped[fn.name] = skip_reason

    if any_cache_miss and (lowered or need_mulmod):
        verify_ir(cur_module)
        analyze_initialization(cur_module, verify=False)

    return PredictiveLoweringResult(
        module=cur_module,
        certificates=tuple(certs),
        verdicts=tuple(verdicts),
        lowered_functions=tuple(lowered),
        skipped_functions=skipped,
    )
