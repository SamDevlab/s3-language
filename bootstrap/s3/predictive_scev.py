"""Verified Chains of Recurrences (CR) & Scalar Evolution (SCEV) prototype for S3 IR.

Analyzes S3 natural loops using Zima/van Engelen Chains of Recurrences in the exact
falling-binomial basis:
    Phi(k) = {c_0, +, c_1, +, ..., +, c_d}_k = sum_{j=0..d} c_j * C(k, j)

Supports polynomial recurrences of arbitrary degree, cascaded triangular chains
(e.g., s1 += i*i; s2 += s1), symbolic function-parameter coefficients, strict
negative controls (impure calls, slice/alias mutations, non-polynomial / exponential
self-updates, non-constant induction steps, multi-exit control flow), and exact
i64 overflow checking / counterexample parity against S3 IR execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from typing import Any

from .ir import IRBasicBlock, IRFunction, IRInstruction, IRModule, IROpcode, IRType
from .ir_emulator import execute_ir
from .predictive_recognizer import _extract_condition
from .predictive_verifier import I64_MAX, I64_MIN
from .ssa_optimizer.loops import LoopInfo, discover_loop_info

# SymPoly maps a sorted tuple of parameter register indices () -> const, (p0,) -> p0, (p0, p0) -> p0^2
SymPoly = dict[tuple[int, ...], int]

_ALLOWED_INT_TYPES = frozenset({IRType.I64, IRType.TRYTE})


def sym_zero() -> SymPoly:
    return {}


def sym_const(val: int) -> SymPoly:
    return {(): val} if val != 0 else {}


def sym_param(reg: int) -> SymPoly:
    return {(reg,): 1}


def sym_add(a: SymPoly, b: SymPoly) -> SymPoly:
    out = dict(a)
    for mono, coeff in b.items():
        merged = out.get(mono, 0) + coeff
        if merged == 0:
            out.pop(mono, None)
        else:
            out[mono] = merged
    return out


def sym_neg(a: SymPoly) -> SymPoly:
    return {mono: -coeff for mono, coeff in a.items() if coeff != 0}


def sym_sub(a: SymPoly, b: SymPoly) -> SymPoly:
    return sym_add(a, sym_neg(b))


def sym_scale(k: int, a: SymPoly) -> SymPoly:
    if k == 0 or not a:
        return {}
    return {mono: k * coeff for mono, coeff in a.items()}


def sym_mul(a: SymPoly, b: SymPoly) -> SymPoly:
    if not a or not b:
        return {}
    out: SymPoly = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            mono = tuple(sorted(m1 + m2))
            merged = out.get(mono, 0) + c1 * c2
            if merged == 0:
                out.pop(mono, None)
            else:
                out[mono] = merged
    return out


def sym_as_const(a: SymPoly) -> int | None:
    if not a:
        return 0
    if len(a) == 1 and () in a:
        return a[()]
    return None


def sym_eval(a: SymPoly, param_values: dict[int, int]) -> int:
    total = 0
    for mono, coeff in a.items():
        prod = coeff
        for r in mono:
            prod *= param_values[r]
        total += prod
    return total


def sym_format(a: SymPoly, param_names: dict[int, str] | None = None) -> str:
    if not a:
        return "0"
    names = param_names or {}
    parts: list[str] = []
    for mono in sorted(a.keys(), key=lambda m: (len(m), m)):
        coeff = a[mono]
        factors = [names.get(r, f"r{r}") for r in mono]
        if not factors:
            parts.append(str(coeff))
        elif coeff == 1:
            parts.append("*".join(factors))
        elif coeff == -1:
            parts.append("-" + "*".join(factors))
        else:
            parts.append(f"{coeff}*" + "*".join(factors))
    return " + ".join(parts).replace("+ -", "- ")


@dataclass(frozen=True, slots=True)
class CRChain:
    """Polynomial Chain of Recurrences Phi(k) = sum_{j=0..d} terms[j] * C(k, j)."""

    terms: tuple[SymPoly, ...]

    @property
    def degree(self) -> int:
        idx = len(self.terms) - 1
        while idx > 0 and not self.terms[idx]:
            idx -= 1
        return max(0, idx)

    def trimmed(self) -> "CRChain":
        end = len(self.terms)
        while end > 1 and not self.terms[end - 1]:
            end -= 1
        if end == 0:
            return CRChain(terms=(sym_zero(),))
        return CRChain(terms=self.terms[:end])

    def evaluate(self, k: int, param_values: dict[int, int] | None = None) -> int:
        if k < 0:
            raise ValueError(f"CR evaluation requires k >= 0, got {k}")
        pvals = param_values or {}
        total = 0
        for j, coeff_poly in enumerate(self.terms):
            if j > k:
                break
            c = sym_eval(coeff_poly, pvals)
            if c != 0:
                total += c * comb(k, j)
        return total

    def format(self, param_names: dict[int, str] | None = None) -> str:
        trimmed = self.trimmed()
        inner = ", +, ".join(sym_format(t, param_names) for t in trimmed.terms)
        return "{" + inner + "}_k"

    def to_dict(self, param_names: dict[int, str] | None = None) -> dict[str, Any]:
        return {
            "degree": self.degree,
            "notation": self.format(param_names),
            "terms": [sym_format(t, param_names) for t in self.trimmed().terms],
        }


def cr_const(val: SymPoly) -> CRChain:
    return CRChain(terms=(val,))


def cr_linear(init: SymPoly, step: SymPoly) -> CRChain:
    return CRChain(terms=(init, step)).trimmed()


def cr_add(a: CRChain, b: CRChain) -> CRChain:
    n = max(len(a.terms), len(b.terms))
    terms = []
    for i in range(n):
        ta = a.terms[i] if i < len(a.terms) else sym_zero()
        tb = b.terms[i] if i < len(b.terms) else sym_zero()
        terms.append(sym_add(ta, tb))
    return CRChain(terms=tuple(terms)).trimmed()


def cr_sub(a: CRChain, b: CRChain) -> CRChain:
    n = max(len(a.terms), len(b.terms))
    terms = []
    for i in range(n):
        ta = a.terms[i] if i < len(a.terms) else sym_zero()
        tb = b.terms[i] if i < len(b.terms) else sym_zero()
        terms.append(sym_sub(ta, tb))
    return CRChain(terms=tuple(terms)).trimmed()


def cr_neg(a: CRChain) -> CRChain:
    return CRChain(terms=tuple(sym_neg(t) for t in a.terms)).trimmed()


def cr_mul(a: CRChain, b: CRChain) -> CRChain:
    """Multiply two CR chains exactly via Chu-Vandermonde binomial product rule."""
    da = a.trimmed()
    db = b.trimmed()
    max_d = len(da.terms) + len(db.terms) - 2
    out = [sym_zero() for _ in range(max_d + 1)]
    for i, ua in enumerate(da.terms):
        if not ua:
            continue
        for j, vb in enumerate(db.terms):
            if not vb:
                continue
            uv = sym_mul(ua, vb)
            for d in range(max(i, j), i + j + 1):
                w = comb(d, i) * comb(i, i + j - d)
                if w:
                    out[d] = sym_add(out[d], sym_scale(w, uv))
    return CRChain(terms=tuple(out)).trimmed()


def cr_shift(a: CRChain) -> CRChain:
    """Compute Psi(k) = Phi(k + 1) by shifting binomial basis coefficients left."""
    t = a.trimmed().terms
    out = []
    for j in range(len(t)):
        nxt = t[j + 1] if j + 1 < len(t) else sym_zero()
        out.append(sym_add(t[j], nxt))
    return CRChain(terms=tuple(out)).trimmed()


def cr_integrate(init: SymPoly, delta_per_iter: CRChain) -> CRChain:
    """Closed form s(t) = init + sum_{k=0}^{t-1} delta(k) via binomial right-shift."""
    return CRChain(terms=(init, *delta_per_iter.trimmed().terms)).trimmed()


@dataclass
class _DeltaExpr:
    """Symbolic loop-body value: sum_{m in mems} mem_lin[m] * m_entry + polynomial_cr(k)."""

    cr: CRChain
    mem_lin: dict[int, int] = field(default_factory=dict)

    @property
    def is_pure_cr(self) -> bool:
        return not self.mem_lin


def _de_add(a: _DeltaExpr, b: _DeltaExpr) -> _DeltaExpr:
    mems = dict(a.mem_lin)
    for m, c in b.mem_lin.items():
        merged = mems.get(m, 0) + c
        if merged == 0:
            mems.pop(m, None)
        else:
            mems[m] = merged
    return _DeltaExpr(cr=cr_add(a.cr, b.cr), mem_lin=mems)


def _de_sub(a: _DeltaExpr, b: _DeltaExpr) -> _DeltaExpr:
    neg_b = _DeltaExpr(cr=cr_neg(b.cr), mem_lin={m: -c for m, c in b.mem_lin.items()})
    return _de_add(a, neg_b)


def _de_neg(a: _DeltaExpr) -> _DeltaExpr:
    return _DeltaExpr(cr=cr_neg(a.cr), mem_lin={m: -c for m, c in a.mem_lin.items()})


def _de_mul(a: _DeltaExpr, b: _DeltaExpr) -> _DeltaExpr | None:
    if a.is_pure_cr and b.is_pure_cr:
        return _DeltaExpr(cr=cr_mul(a.cr, b.cr), mem_lin={})
    if a.is_pure_cr:
        c = sym_as_const(a.cr.terms[0]) if len(a.cr.trimmed().terms) == 1 else None
        if c is not None:
            return _DeltaExpr(
                cr=cr_mul(a.cr, b.cr),
                mem_lin={m: c * k for m, k in b.mem_lin.items() if c * k != 0},
            )
    if b.is_pure_cr:
        c = sym_as_const(b.cr.terms[0]) if len(b.cr.trimmed().terms) == 1 else None
        if c is not None:
            return _DeltaExpr(
                cr=cr_mul(a.cr, b.cr),
                mem_lin={m: c * k for m, k in a.mem_lin.items() if c * k != 0},
            )
    return None


@dataclass(frozen=True, slots=True)
class SCEVLoopTelemetry:
    """Telemetry record for one loop analyzed by the SCEV / CR prototype."""

    function_name: str
    loop_header: str
    eligible: bool
    pattern_kind: str
    max_degree: int
    induction_memory: int | None
    induction_step: int | None
    trip_count_inclusive: bool
    trip_count_formula: str | None
    output_memory: int | None
    state_chains: dict[int, CRChain]
    rejection_reason: str | None
    overflow_safety: str
    loop_body_ops: int
    closed_form_ops: int
    estimated_break_even_steps: int | None
    param_names: dict[int, str] = field(default_factory=dict)

    def evaluate_output(self, trip_count: int, param_values: dict[int, int] | None = None) -> int:
        if self.output_memory is None or self.output_memory not in self.state_chains:
            raise ValueError("no output CR chain available for evaluation")
        return self.state_chains[self.output_memory].evaluate(trip_count, param_values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_name": self.function_name,
            "loop_header": self.loop_header,
            "eligible": self.eligible,
            "pattern_kind": self.pattern_kind,
            "max_degree": self.max_degree,
            "induction_memory": self.induction_memory,
            "induction_step": self.induction_step,
            "trip_count_inclusive": self.trip_count_inclusive,
            "trip_count_formula": self.trip_count_formula,
            "output_memory": self.output_memory,
            "state_chains": {
                f"m{m}": cr.to_dict(self.param_names) for m, cr in sorted(self.state_chains.items())
            },
            "rejection_reason": self.rejection_reason,
            "overflow_safety": self.overflow_safety,
            "loop_body_ops": self.loop_body_ops,
            "closed_form_ops": self.closed_form_ops,
            "estimated_break_even_steps": self.estimated_break_even_steps,
        }


@dataclass(frozen=True, slots=True)
class SCEVFunctionReport:
    """Per-function SCEV / Chains of Recurrences report."""

    function_name: str
    loop_count: int
    eligible_loops: int
    max_degree: int
    loops: tuple[SCEVLoopTelemetry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_name": self.function_name,
            "loop_count": self.loop_count,
            "eligible_loops": self.eligible_loops,
            "max_degree": self.max_degree,
            "loops": [loop.to_dict() for loop in self.loops],
        }


def _evaluate_preheader_polys(
    function: IRFunction,
    preheader_name: str,
    blocks: dict[str, IRBasicBlock],
) -> tuple[dict[int, SymPoly], dict[int, SymPoly]]:
    """Symbolically evaluate integer registers and scalar memories reaching preheader."""
    reg_env: dict[int, SymPoly] = {
        p.register: sym_param(p.register)
        for p in function.parameters
        if p.type in _ALLOWED_INT_TYPES
    }
    mem_env: dict[int, SymPoly] = {}
    reachable_path = _find_single_path(function.blocks[0].name, preheader_name, blocks)
    if reachable_path is None:
        return reg_env, mem_env
    for bname in reachable_path:
        for ins in blocks[bname].instructions:
            if ins.opcode is IROpcode.CONST and ins.result is not None and isinstance(ins.immediate, int):
                reg_env[ins.result] = sym_const(int(ins.immediate))
            elif ins.opcode is IROpcode.MOVE and ins.result is not None and ins.operands:
                if ins.operands[0] in reg_env:
                    reg_env[ins.result] = reg_env[ins.operands[0]]
            elif ins.opcode is IROpcode.CONVERT and ins.result is not None and ins.operands:
                if ins.operands[0] in reg_env:
                    reg_env[ins.result] = reg_env[ins.operands[0]]
            elif ins.opcode is IROpcode.INVERT and ins.result is not None and ins.operands:
                if ins.operands[0] in reg_env:
                    reg_env[ins.result] = sym_neg(reg_env[ins.operands[0]])
            elif ins.opcode is IROpcode.ADD and ins.result is not None and len(ins.operands) == 2:
                a, b = reg_env.get(ins.operands[0]), reg_env.get(ins.operands[1])
                if a is not None and b is not None:
                    reg_env[ins.result] = sym_add(a, b)
            elif ins.opcode is IROpcode.NUMERIC_DIFFERENCE and ins.result is not None and len(ins.operands) == 2:
                a, b = reg_env.get(ins.operands[0]), reg_env.get(ins.operands[1])
                if a is not None and b is not None:
                    reg_env[ins.result] = sym_sub(a, b)
            elif ins.opcode is IROpcode.MULTIPLY and ins.result is not None and len(ins.operands) == 2:
                a, b = reg_env.get(ins.operands[0]), reg_env.get(ins.operands[1])
                if a is not None and b is not None:
                    reg_env[ins.result] = sym_mul(a, b)
            elif ins.opcode is IROpcode.LOAD and ins.result is not None and ins.memory is not None:
                if ins.memory in mem_env:
                    reg_env[ins.result] = mem_env[ins.memory]
            elif ins.opcode is IROpcode.STORE and ins.memory is not None and len(ins.operands) == 2:
                if ins.operands[1] in reg_env:
                    mem_env[ins.memory] = reg_env[ins.operands[1]]
    return reg_env, mem_env


def _find_single_path(start: str, target: str, blocks: dict[str, IRBasicBlock]) -> list[str] | None:
    if start == target:
        return [start]
    visited: set[str] = set()
    parent: dict[str, str | None] = {start: None}
    queue = [start]
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        blk = blocks.get(cur)
        if blk is None or not blk.instructions:
            continue
        term = blk.instructions[-1]
        for nxt in term.targets:
            if nxt not in parent:
                parent[nxt] = cur
                if nxt == target:
                    path = [target]
                    while parent[path[-1]] is not None:
                        path.append(parent[path[-1]])  # type: ignore[arg-type]
                    return list(reversed(path))
                queue.append(nxt)
    return None


def _reject_scev(
    fn: IRFunction,
    loop: LoopInfo,
    reason: str,
    param_names: dict[int, str],
    body_ops: int = 0,
    ind_mem: int | None = None,
) -> SCEVLoopTelemetry:
    return SCEVLoopTelemetry(
        function_name=fn.name,
        loop_header=loop.header,
        eligible=False,
        pattern_kind="REJECTED",
        max_degree=0,
        induction_memory=ind_mem,
        induction_step=None,
        trip_count_inclusive=False,
        trip_count_formula=None,
        output_memory=None,
        state_chains={},
        rejection_reason=reason,
        overflow_safety="UNKNOWN",
        loop_body_ops=body_ops,
        closed_form_ops=0,
        estimated_break_even_steps=None,
        param_names=param_names,
    )


def _infer_return_memory(fn: IRFunction, blocks: dict[str, IRBasicBlock]) -> int | None:
    for blk in fn.blocks:
        for idx, ins in enumerate(blk.instructions):
            if ins.opcode is IROpcode.RETURN and ins.operands:
                ret_reg = ins.operands[0]
                for prev in reversed(blk.instructions[:idx]):
                    if prev.result == ret_reg and prev.opcode is IROpcode.LOAD and prev.memory is not None:
                        return prev.memory
    return None


def _analyze_loop_scev(fn: IRFunction, loop: LoopInfo) -> SCEVLoopTelemetry:
    blocks = {b.name: b for b in fn.blocks}
    param_names = {p.register: p.name for p in fn.parameters}
    mems_by_idx = {m.index: m for m in fn.memory_objects}

    ind_mem, bound_reg, is_inclusive, cond_blocks, scratch_mem, cond_err = _extract_condition(
        fn, loop, blocks
    )
    if cond_err is not None or ind_mem < 0 or bound_reg is None:
        return _reject_scev(fn, loop, "NEGATIVE_CONTROL_UNRECOGNIZED_HEADER_CONDITION", param_names)

    if len(loop.preheaders) != 1 or len(loop.backedges) != 1:
        return _reject_scev(fn, loop, "NEGATIVE_CONTROL_NON_SINGLE_ENTRY_BACKEDGE", param_names, ind_mem=ind_mem)

    body_blocks = [bname for bname in loop.blocks if bname not in cond_blocks]
    if len(body_blocks) != 1:
        return _reject_scev(fn, loop, "NEGATIVE_CONTROL_NON_DETERMINISTIC_EXIT", param_names, ind_mem=ind_mem)

    body = blocks[body_blocks[0]]
    body_ops = max(1, len(body.instructions) - 1)
    if not body.instructions or body.instructions[-1].opcode is not IROpcode.JUMP:
        return _reject_scev(fn, loop, "NEGATIVE_CONTROL_EARLY_EXIT_IN_BODY", param_names, body_ops, ind_mem)

    # Purity & control negative controls
    for ins in body.instructions[:-1]:
        if ins.opcode is IROpcode.CALL:
            return _reject_scev(fn, loop, "NEGATIVE_CONTROL_IMPURE_CALL", param_names, body_ops, ind_mem)
        if ins.opcode in {IROpcode.SLICE_STORE, IROpcode.REFERENCE_STORE}:
            return _reject_scev(fn, loop, "NEGATIVE_CONTROL_MEMORY_SIDE_EFFECT", param_names, body_ops, ind_mem)
        if ins.opcode is IROpcode.DIVIDE:
            return _reject_scev(fn, loop, "NEGATIVE_CONTROL_NON_POLYNOMIAL_RECURRENCE", param_names, body_ops, ind_mem)

    pre_regs, pre_mems = _evaluate_preheader_polys(fn, loop.preheaders[0], blocks)
    if bound_reg not in pre_regs or ind_mem not in pre_mems:
        return _reject_scev(fn, loop, "NEGATIVE_CONTROL_UNRESOLVED_PREHEADER_STATE", param_names, body_ops, ind_mem)
    if mems_by_idx.get(ind_mem) is None or mems_by_idx[ind_mem].element_type not in _ALLOWED_INT_TYPES:
        return _reject_scev(fn, loop, "NEGATIVE_CONTROL_NON_INTEGER_STATE", param_names, body_ops, ind_mem)

    bound_poly = pre_regs[bound_reg]
    i_0_poly = pre_mems[ind_mem]

    # Step 1: check induction step is constant nonzero integer
    reg_exprs: dict[int, _DeltaExpr] = {r: _DeltaExpr(cr=cr_const(p)) for r, p in pre_regs.items()}
    mem_reads_order: list[int] = []
    # Track post-store updates symbolically first
    mem_deltas: dict[int, _DeltaExpr] = {}
    stores_in_order: list[tuple[int, int]] = []  # (memory_idx, rhs_reg)

    written_any = {
        ins.memory
        for ins in body.instructions[:-1]
        if ins.opcode is IROpcode.STORE and ins.memory is not None and ins.memory != scratch_mem
    }

    # First identify pure induction update linearly in body
    def _eval_ins_chain(
        cur_mem_exprs: dict[int, _DeltaExpr],
        stop_at_stores: set[int] | None = None,
    ) -> tuple[dict[int, _DeltaExpr], str | None]:
        cur_regs = dict(reg_exprs)
        cur_mems = dict(cur_mem_exprs)
        written: set[int] = set()
        for ins in body.instructions[:-1]:
            op = ins.opcode
            if op is IROpcode.CONST and ins.result is not None and isinstance(ins.immediate, int):
                cur_regs[ins.result] = _DeltaExpr(cr=cr_const(sym_const(int(ins.immediate))))
            elif op in {IROpcode.MOVE, IROpcode.CONVERT} and ins.result is not None and ins.operands:
                if ins.operands[0] in cur_regs:
                    cur_regs[ins.result] = cur_regs[ins.operands[0]]
                else:
                    return cur_mems, "NEGATIVE_CONTROL_UNSUPPORTED_OP"
            elif op is IROpcode.INVERT and ins.result is not None and ins.operands:
                if ins.operands[0] in cur_regs:
                    cur_regs[ins.result] = _de_neg(cur_regs[ins.operands[0]])
                else:
                    return cur_mems, "NEGATIVE_CONTROL_UNSUPPORTED_OP"
            elif op is IROpcode.ADD and ins.result is not None and len(ins.operands) == 2:
                a, b = cur_regs.get(ins.operands[0]), cur_regs.get(ins.operands[1])
                if a is None or b is None:
                    return cur_mems, "NEGATIVE_CONTROL_UNSUPPORTED_OP"
                cur_regs[ins.result] = _de_add(a, b)
            elif op is IROpcode.NUMERIC_DIFFERENCE and ins.result is not None and len(ins.operands) == 2:
                a, b = cur_regs.get(ins.operands[0]), cur_regs.get(ins.operands[1])
                if a is None or b is None:
                    return cur_mems, "NEGATIVE_CONTROL_UNSUPPORTED_OP"
                cur_regs[ins.result] = _de_sub(a, b)
            elif op is IROpcode.MULTIPLY and ins.result is not None and len(ins.operands) == 2:
                a, b = cur_regs.get(ins.operands[0]), cur_regs.get(ins.operands[1])
                if a is None or b is None:
                    return cur_mems, "NEGATIVE_CONTROL_UNSUPPORTED_OP"
                prod = _de_mul(a, b)
                if prod is None:
                    return cur_mems, "NEGATIVE_CONTROL_NON_POLYNOMIAL_RECURRENCE"
                cur_regs[ins.result] = prod
            elif op is IROpcode.LOAD and ins.result is not None and ins.memory is not None:
                m = ins.memory
                if m in cur_mems:
                    cur_regs[ins.result] = cur_mems[m]
                elif m in pre_mems and m not in written_any:
                    cur_regs[ins.result] = _DeltaExpr(cr=cr_const(pre_mems[m]))
                elif m in pre_mems and m not in written:
                    cur_regs[ins.result] = _DeltaExpr(cr=cr_const(sym_zero()), mem_lin={m: 1})
                else:
                    return cur_mems, "NEGATIVE_CONTROL_UNRESOLVED_PREHEADER_STATE"
            elif op is IROpcode.STORE and ins.memory is not None and len(ins.operands) == 2:
                m = ins.memory
                if m == scratch_mem:
                    continue
                rhs = cur_regs.get(ins.operands[1])
                if rhs is None:
                    return cur_mems, "NEGATIVE_CONTROL_UNSUPPORTED_OP"
                cur_mems[m] = rhs
                written.add(m)
            else:
                return cur_mems, "NEGATIVE_CONTROL_NON_POLYNOMIAL_RECURRENCE"
        return cur_mems, None

    def _extract_induction_step() -> int | None:
        aff_regs: dict[int, _DeltaExpr] = {r: _DeltaExpr(cr=cr_const(p)) for r, p in pre_regs.items()}
        aff_mems: dict[int, _DeltaExpr] = {}
        written_lin: set[int] = set()
        for ins in body.instructions[:-1]:
            op = ins.opcode
            if op is IROpcode.CONST and ins.result is not None and isinstance(ins.immediate, int):
                aff_regs[ins.result] = _DeltaExpr(cr=cr_const(sym_const(int(ins.immediate))))
            elif op in {IROpcode.MOVE, IROpcode.CONVERT} and ins.result is not None and ins.operands:
                if ins.operands[0] in aff_regs:
                    aff_regs[ins.result] = aff_regs[ins.operands[0]]
            elif op is IROpcode.INVERT and ins.result is not None and ins.operands:
                if ins.operands[0] in aff_regs:
                    aff_regs[ins.result] = _de_neg(aff_regs[ins.operands[0]])
            elif op is IROpcode.ADD and ins.result is not None and len(ins.operands) == 2:
                a, b = aff_regs.get(ins.operands[0]), aff_regs.get(ins.operands[1])
                if a is not None and b is not None:
                    aff_regs[ins.result] = _de_add(a, b)
            elif op is IROpcode.NUMERIC_DIFFERENCE and ins.result is not None and len(ins.operands) == 2:
                a, b = aff_regs.get(ins.operands[0]), aff_regs.get(ins.operands[1])
                if a is not None and b is not None:
                    aff_regs[ins.result] = _de_sub(a, b)
            elif op is IROpcode.LOAD and ins.result is not None and ins.memory is not None:
                m = ins.memory
                if m in aff_mems:
                    aff_regs[ins.result] = aff_mems[m]
                elif m in pre_mems and m not in written_lin:
                    aff_regs[ins.result] = _DeltaExpr(cr=cr_const(sym_zero()), mem_lin={m: 1})
            elif op is IROpcode.STORE and ins.memory is not None and len(ins.operands) == 2:
                m = ins.memory
                if m == scratch_mem:
                    continue
                rhs = aff_regs.get(ins.operands[1])
                if rhs is None:
                    if m == ind_mem:
                        return None
                else:
                    aff_mems[m] = rhs
                written_lin.add(m)
        ind_expr = aff_mems.get(ind_mem)
        if ind_expr is None or ind_expr.mem_lin != {ind_mem: 1} or ind_expr.cr.degree != 0:
            return None
        return sym_as_const(ind_expr.cr.terms[0])

    step_const = _extract_induction_step()
    if step_const is None or step_const <= 0:
        return _reject_scev(
            fn,
            loop,
            "NEGATIVE_CONTROL_NON_CONSTANT_INDUCTION_STEP" if step_const is None else "NEGATIVE_CONTROL_NON_POSITIVE_INDUCTION_STEP",
            param_names,
            body_ops,
            ind_mem,
        )

    # Resolve induction variable in iteration index k and iteratively resolve dependent accumulators
    resolved_cr: dict[int, CRChain] = {ind_mem: cr_linear(i_0_poly, sym_const(step_const))}
    sym_mems, err = _eval_ins_chain({ind_mem: _DeltaExpr(cr=resolved_cr[ind_mem])})
    if err is not None:
        return _reject_scev(fn, loop, err, param_names, body_ops, ind_mem)
    written_mems = [m for m in sym_mems if m != scratch_mem]
    for m in written_mems:
        if mems_by_idx.get(m) is None or mems_by_idx[m].element_type not in _ALLOWED_INT_TYPES:
            return _reject_scev(fn, loop, "NEGATIVE_CONTROL_NON_INTEGER_STATE", param_names, body_ops, ind_mem)
        if m not in pre_mems and sym_mems[m].mem_lin:
            return _reject_scev(fn, loop, "NEGATIVE_CONTROL_UNRESOLVED_PREHEADER_STATE", param_names, body_ops, ind_mem)

    # Propagate resolved CRs across remaining memories in sequential passes (acyclic triangular chains)
    remaining = [m for m in written_mems if m != ind_mem]
    pure_temporaries: dict[int, CRChain] = {}
    for _ in range(len(remaining) + 1):
        if not remaining:
            break
        progress = False
        mems_in_body_state: dict[int, _DeltaExpr] = {
            m: _DeltaExpr(cr=resolved_cr[m]) for m in resolved_cr
        }
        sym2, err2 = _eval_ins_chain(mems_in_body_state)
        if err2 is not None:
            return _reject_scev(fn, loop, err2, param_names, body_ops, ind_mem)

        next_remaining: list[int] = []
        for m in remaining:
            expr_m = sym2[m]
            if not expr_m.mem_lin:
                pure_temporaries[m] = expr_m.cr
                progress = True
                continue
            if expr_m.mem_lin != {m: 1}:
                if m in expr_m.mem_lin and expr_m.mem_lin[m] != 1:
                    return _reject_scev(
                        fn,
                        loop,
                        "NEGATIVE_CONTROL_NON_POLYNOMIAL_RECURRENCE",
                        param_names,
                        body_ops,
                        ind_mem,
                    )
                next_remaining.append(m)
                continue
            # Self-integration: m_{k+1} = m_k + expr_m.cr(k) -> exact CRChain!
            resolved_cr[m] = cr_integrate(pre_mems[m], expr_m.cr)
            progress = True
        remaining = next_remaining
        if not progress:
            break

    if remaining:
        return _reject_scev(
            fn,
            loop,
            "NEGATIVE_CONTROL_CYCLIC_SELF_MULTIPLY_OR_MUTUAL_DEPENDENCE",
            param_names,
            body_ops,
            ind_mem,
        )

    out_mem = _infer_return_memory(fn, blocks)
    if out_mem not in resolved_cr and out_mem not in pure_temporaries:
        non_ind = [m for m in written_mems if m != ind_mem and m not in pure_temporaries]
        out_mem = non_ind[0] if len(non_ind) == 1 else (ind_mem if written_mems else None)
    if out_mem in pure_temporaries:
        return _reject_scev(
            fn,
            loop,
            "NEGATIVE_CONTROL_RETURNED_LOOP_TEMPORARY_PIECEWISE",
            param_names,
            body_ops,
            ind_mem,
        )
    max_deg = max((cr.degree for cr in resolved_cr.values()), default=0)

    i0_str = sym_format(i_0_poly, param_names)
    b_str = sym_format(bound_poly, param_names)
    adj = "+ 1" if is_inclusive else ""
    trip_formula = f"max(0, ({b_str} - ({i0_str}){adj}) // {step_const})" if step_const != 1 else (
        f"max(0, ({b_str}) - ({i0_str}) + 1)" if is_inclusive else f"max(0, ({b_str}) - ({i0_str}))"
    )

    closed_ops = max(1, sum(max(1, 2 * cr.degree) for cr in resolved_cr.values()))
    break_even = max(2, (closed_ops + body_ops - 1) // max(1, body_ops) + 1)

    # Check static overflow risk if bound is constant and no parameter terms exist
    overflow_safety = "SIGNED_I64_OVERFLOW_GUARD_REQUIRED"
    const_bound = sym_as_const(bound_poly)
    const_i0 = sym_as_const(i_0_poly)
    if const_bound is not None and const_i0 is not None and out_mem in resolved_cr:
        diff = (const_bound - const_i0 + (1 if is_inclusive else 0))
        t_static = max(0, (diff + step_const - 1) // step_const) if diff > 0 else 0
        out_cr = resolved_cr[out_mem]
        if all(all(r == () for r in poly.keys()) for poly in out_cr.terms):
            val_t = out_cr.evaluate(t_static)
            if val_t < I64_MIN or val_t > I64_MAX:
                overflow_safety = "NEGATIVE_CONTROL_SIGNED_I64_OVERFLOW_AT_BOUND"
                return SCEVLoopTelemetry(
                    function_name=fn.name,
                    loop_header=loop.header,
                    eligible=False,
                    pattern_kind=f"CHAIN_OF_RECURRENCES_DEG_{max_deg}",
                    max_degree=max_deg,
                    induction_memory=ind_mem,
                    induction_step=step_const,
                    trip_count_inclusive=is_inclusive,
                    trip_count_formula=trip_formula,
                    output_memory=out_mem,
                    state_chains=resolved_cr,
                    rejection_reason="NEGATIVE_CONTROL_SIGNED_I64_OVERFLOW_AT_BOUND",
                    overflow_safety=overflow_safety,
                    loop_body_ops=body_ops,
                    closed_form_ops=closed_ops,
                    estimated_break_even_steps=break_even,
                    param_names=param_names,
                )
            overflow_safety = "STATIC_BOUND_I64_SAFE"

    pattern_kind = f"CHAIN_OF_RECURRENCES_DEG_{max_deg}"
    return SCEVLoopTelemetry(
        function_name=fn.name,
        loop_header=loop.header,
        eligible=True,
        pattern_kind=pattern_kind,
        max_degree=max_deg,
        induction_memory=ind_mem,
        induction_step=step_const,
        trip_count_inclusive=is_inclusive,
        trip_count_formula=trip_formula,
        output_memory=out_mem,
        state_chains=resolved_cr,
        rejection_reason=None,
        overflow_safety=overflow_safety,
        loop_body_ops=body_ops,
        closed_form_ops=closed_ops,
        estimated_break_even_steps=break_even,
        param_names=param_names,
    )


def analyze_scev_function(fn: IRFunction) -> SCEVFunctionReport:
    """Analyze all natural loops in one S3 IRFunction with Chains of Recurrences."""
    loops = discover_loop_info(fn)
    telemetry = tuple(_analyze_loop_scev(fn, loop) for loop in loops)
    eligible = sum(1 for item in telemetry if item.eligible)
    max_deg = max((item.max_degree for item in telemetry if item.eligible), default=0)
    return SCEVFunctionReport(
        function_name=fn.name,
        loop_count=len(telemetry),
        eligible_loops=eligible,
        max_degree=max_deg,
        loops=telemetry,
    )


def analyze_scev_module(module: IRModule) -> dict[str, SCEVFunctionReport]:
    """Analyze every function containing loops inside an S3 IRModule."""
    reports: dict[str, SCEVFunctionReport] = {}
    for fn in module.functions:
        rep = analyze_scev_function(fn)
        if rep.loop_count > 0:
            reports[fn.name] = rep
    return reports


def verify_scev_against_ir(
    module: IRModule,
    fn_name: str,
    sample_args_list: list[list[int]],
) -> dict[str, Any]:
    """Cross-verify SCEV closed-form CR evaluations against exact S3 IR execution."""
    target_fn = next((f for f in module.functions if f.name == fn_name), None)
    if target_fn is None:
        raise KeyError(f"function '{fn_name}' not found")
    report = analyze_scev_function(target_fn)
    if report.loop_count != 1 or not report.loops[0].eligible:
        reason = report.loops[0].rejection_reason if report.loops else "NO_LOOPS_FOUND"
        return {"verified": False, "reason": reason, "checked_cases": 0, "mismatches": []}

    loop = report.loops[0]
    blocks = {b.name: b for b in target_fn.blocks}
    pre_regs, pre_mems = _evaluate_preheader_polys(target_fn, discover_loop_info(target_fn)[0].preheaders[0], blocks)
    _, bound_reg, is_inc, _, _, _ = _extract_condition(target_fn, discover_loop_info(target_fn)[0], blocks)
    assert loop.induction_memory is not None and loop.induction_step is not None and bound_reg is not None
    i0_poly = pre_mems[loop.induction_memory]
    bound_poly = pre_regs[bound_reg]

    mismatches: list[dict[str, Any]] = []
    for args in sample_args_list:
        pvals = {p.register: int(val) for p, val in zip(target_fn.parameters, args)}
        i0 = sym_eval(i0_poly, pvals)
        bound = sym_eval(bound_poly, pvals)
        diff = bound - i0 + (1 if is_inc else 0)
        trips = max(0, (diff + loop.induction_step - 1) // loop.induction_step) if diff > 0 else 0
        pred = loop.evaluate_output(trips, pvals)
        expected = execute_ir(module, entry=fn_name, arguments=args)
        if pred != expected:
            mismatches.append({"args": args, "trips": trips, "scev": pred, "ir": expected})

    return {
        "verified": len(mismatches) == 0,
        "checked_cases": len(sample_args_list),
        "mismatches": mismatches,
        "max_degree": loop.max_degree,
        "output_cr": loop.state_chains[loop.output_memory].to_dict(loop.param_names) if loop.output_memory in loop.state_chains else None,
    }
