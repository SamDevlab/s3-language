"""Automatic Mathematical Pattern Discovery Engine for S3 IR (V5.5).

Two-stage scientific pattern discovery beyond syntactic SCEV/CRChain templates:
  Stage 1 (Empirical Hypothesis): bounded IR trace probing, finite-difference
    stabilization checks, and periodic orbit detection. Empirical candidates are
    explicitly tagged EMPIRICAL_CANDIDATE_ONLY and never promoted directly to
    native lowering without a deductive proof.
  Stage 2 (Deductive Verification): symbolic multivariate polynomial + exact
    modular-divisibility residue prover + exact Fraction nullspace / invariant
    solver over loop bodies. Only transformations proved across arbitrary step
    counts (guarded by signed i64 intermediate & final overflow bounds) earn
    PROVED_EXACT and become eligible for opt-in native IR lowering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
from math import comb
from typing import Any

from .ir import IRBasicBlock, IRFunction, IRInstruction, IRModule, IROpcode, IRType
from .ir_emulator import IRExecutionError, execute_ir
from .numeric import I64_MAX, NumericError
from .predictive_recognizer import ArithmeticDomain, _extract_condition
from .predictive_scev import (
    CRChain,
    SymPoly,
    cr_add,
    cr_const,
    cr_integrate,
    cr_linear,
    cr_mul,
    cr_neg,
    cr_shift,
    cr_sub,
    sym_add,
    sym_as_const,
    sym_const,
    sym_eval,
    sym_format,
    sym_mul,
    sym_neg,
    sym_scale,
    sym_zero,
    _evaluate_preheader_polys,
)
from .ssa_optimizer.loops import LoopInfo, discover_loop_info

_ALLOWED_INT_TYPES = frozenset({IRType.I64, IRType.TRYTE})


class DiscoveryStatus:
    """Strict epistemic status separating empirical candidates from deductive proofs."""

    PROVED_EXACT = "PROVED_EXACT"
    EMPIRICAL_CANDIDATE_ONLY = "EMPIRICAL_CANDIDATE_ONLY"
    DISCOVERY_REJECTED_UNVERIFIED = "DISCOVERY_REJECTED_UNVERIFIED"


class DiscoveryPatternClass:
    """Classification of discovered loop mathematical structure."""

    DISCOVERED_EXACT_DIVISIBLE_POLYNOMIAL = "DISCOVERED_EXACT_DIVISIBLE_POLYNOMIAL"
    DISCOVERED_QUASI_POLYNOMIAL_PARITY = "DISCOVERED_QUASI_POLYNOMIAL_PARITY"
    DISCOVERED_QUASI_POLYNOMIAL_MOD_K = "DISCOVERED_QUASI_POLYNOMIAL_MOD_K"
    DISCOVERED_CONSERVED_AFFINE_SYSTEM = "DISCOVERED_CONSERVED_AFFINE_SYSTEM"
    DISCOVERED_MODULAR_PERIODIC_ORBIT = "DISCOVERED_MODULAR_PERIODIC_ORBIT"
    REJECTED_NON_EXACT_DIVISION = "REJECTED_NON_EXACT_DIVISION"
    REJECTED_CHAOTIC_OR_NONLINEAR = "REJECTED_CHAOTIC_OR_NONLINEAR"
    REJECTED_SIDE_EFFECTS_OR_FLOAT = "REJECTED_SIDE_EFFECTS_OR_FLOAT"
    REJECTED_UNPROVED_STRUCTURE = "REJECTED_UNPROVED_STRUCTURE"


class SequenceConfidenceClass:
    """Epistemic classification for observation-only vs source-verified sequence discovery (V6)."""

    EXACT_PROVEN = "EXACT_PROVEN"
    APPROXIMATE_FORECAST = "APPROXIMATE_FORECAST"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    UNIDENTIFIABLE = "UNIDENTIFIABLE"
    REJECTED = "REJECTED"


@dataclass(frozen=True, slots=True)
class _SymOpaque:
    """Symbolic AST expression combining CR polynomial, state linear form, and opaque atoms."""

    cr: CRChain
    mem_lin: dict[int, int] = field(default_factory=dict)
    opaque: dict[str, int] = field(default_factory=dict)
    max_abs_chains: tuple[CRChain, ...] = ()

    @property
    def is_pure_cr(self) -> bool:
        return not self.mem_lin and not self.opaque

    @property
    def is_linear_state(self) -> bool:
        return not self.opaque


def _so_add(a: _SymOpaque, b: _SymOpaque, *, sign: int = 1) -> _SymOpaque:
    cr_b = b.cr if sign >= 0 else cr_neg(b.cr)
    mem_lin = dict(a.mem_lin)
    for m, c in b.mem_lin.items():
        merged = mem_lin.get(m, 0) + sign * c
        if merged == 0:
            mem_lin.pop(m, None)
        else:
            mem_lin[m] = merged
    opaque = dict(a.opaque)
    for k, c in b.opaque.items():
        merged = opaque.get(k, 0) + sign * c
        if merged == 0:
            opaque.pop(k, None)
        else:
            opaque[k] = merged
    return _SymOpaque(
        cr=cr_add(a.cr, cr_b),
        mem_lin=mem_lin,
        opaque=opaque,
        max_abs_chains=a.max_abs_chains + b.max_abs_chains,
    )


def _so_neg(a: _SymOpaque) -> _SymOpaque:
    return _SymOpaque(
        cr=cr_neg(a.cr),
        mem_lin={m: -c for m, c in a.mem_lin.items()},
        opaque={k: -c for k, c in a.opaque.items()},
        max_abs_chains=a.max_abs_chains,
    )


def _so_mul(a: _SymOpaque, b: _SymOpaque) -> _SymOpaque | None:
    if a.is_pure_cr and b.is_pure_cr:
        return _SymOpaque(
            cr=cr_mul(a.cr, b.cr),
            max_abs_chains=a.max_abs_chains + b.max_abs_chains,
        )
    if a.is_pure_cr and a.cr.degree == 0:
        c = sym_as_const(a.cr.terms[0])
        if c is not None:
            if c == 0:
                return _SymOpaque(cr=cr_const(sym_zero()))
            return _SymOpaque(
                cr=cr_mul(a.cr, b.cr),
                mem_lin={m: c * v for m, v in b.mem_lin.items()},
                opaque={k: c * v for k, v in b.opaque.items()},
                max_abs_chains=a.max_abs_chains + b.max_abs_chains,
            )
    if b.is_pure_cr and b.cr.degree == 0:
        c = sym_as_const(b.cr.terms[0])
        if c is not None:
            if c == 0:
                return _SymOpaque(cr=cr_const(sym_zero()))
            return _SymOpaque(
                cr=cr_mul(a.cr, b.cr),
                mem_lin={m: c * v for m, v in a.mem_lin.items()},
                opaque={k: c * v for k, v in a.opaque.items()},
                max_abs_chains=a.max_abs_chains + b.max_abs_chains,
            )
    return None


def _cr_div_exact_const(cr: CRChain, d: int) -> tuple[CRChain | None, str | None]:
    """Verify P(k) is divisible by constant nonzero d for all integers k and parameters."""
    if d == 0:
        return None, "DIVISION_BY_ZERO"
    if abs(d) == 1:
        out = cr if d == 1 else cr_neg(cr)
        return out, None
    trimmed = cr.trimmed()
    # By finite-difference inversion (p_j = Delta^j P(0)), an integer-coefficient
    # CRChain divides d identically for all integers k iff every SymPoly term p_j
    # evaluates to 0 mod |d| at all integer parameter tuples.
    # Sufficient & necessary for free monomials: every integer coefficient divides d;
    # for univariate/low-arity degree-0 constant terms in parameters, test residues.
    mod_d = abs(d)
    quot_terms: list[SymPoly] = []
    for j, poly in enumerate(trimmed.terms):
        if not poly:
            quot_terms.append(sym_zero())
            continue
        if all(coeff % d == 0 for coeff in poly.values()):
            quot_terms.append({mono: coeff // d for mono, coeff in poly.items()})
            continue
        # Check if residue vanishes universally over Z/mod_d Z (e.g. a*(a+1) mod 2)
        params = sorted({r for mono in poly for r in mono})
        if j == 0 and len(params) == 1 and mod_d <= 64:
            # Verify universal divisibility mod d, but scalar integer SymPoly cannot
            # represent rational parameter quotient unless evaluated via IR div.
            p_reg = params[0]
            all_zero = all(sym_eval(poly, {p_reg: rv}) % mod_d == 0 for rv in range(mod_d))
            if all_zero:
                return None, "EXACT_DIVISIBLE_REQUIRES_PREHEADER_DIV_OP"
        return None, f"NON_EXACT_POLYNOMIAL_DIVISION_MOD_{mod_d}"
    return CRChain(terms=tuple(quot_terms)).trimmed(), None


def _eval_cr_const_terms_at(c_terms: list[int], k: int) -> int:
    return sum(c * comb(k, j) for j, c in enumerate(c_terms))


def _cr_nonnegative_for_nonneg_k(c_terms: list[int | None]) -> bool:
    """Deductively check P(k) >= 0 for all integers k >= 0."""
    if any(c is None for c in c_terms):
        return False
    int_terms = [int(c) for c in c_terms if c is not None]
    if all(c >= 0 for c in int_terms):
        return True
    if len(int_terms) <= 2:
        return len(int_terms) == 0 or (int_terms[0] >= 0 and (len(int_terms) < 2 or int_terms[1] >= 0))
    if len(int_terms) == 3:
        c0, c1, c2 = int_terms
        if c2 < 0:
            return False
        if c2 == 0:
            return c0 >= 0 and c1 >= 0
        k_fl = (c2 - 2 * c1) // (2 * c2)
        check_ks = {0, 1, max(0, k_fl), max(0, k_fl + 1)}
        return all(_eval_cr_const_terms_at(int_terms, kv) >= 0 for kv in check_ks)
    return False


def _probe_empirical_trace(fn: IRFunction, module: IRModule, *, max_k: int = 8) -> dict[str, Any]:
    """Stage 1: probe finite differences & periodicity empirically (never used as proof)."""
    scalar_params = [p for p in fn.parameters if not p.reference_is_slice]
    if any(p.type not in (IRType.I64, IRType.TRYTE, IRType.TRIT) for p in scalar_params):
        return {"probed": False, "reason": "NON_INTEGER_OR_SLICE_SIGNATURE"}
    if not scalar_params:
        return {"probed": False, "reason": "ZERO_ARG_SIGNATURE"}

    sub = IRModule(
        functions=tuple(f for f in module.functions if not f.external),
        static_strings=module.static_strings,
    )
    tail_args = [3 if i == 1 else (7 if i == 2 else 1) for i in range(1, len(scalar_params))]
    seq: list[int] = []
    for k in range(max_k + 1):
        try:
            res = execute_ir(sub, entry=fn.name, arguments=[k, *tail_args])
            if not isinstance(res, int):
                return {"probed": False, "reason": "NON_INT_RESULT"}
            seq.append(int(res))
        except (IRExecutionError, NumericError, Exception) as exc:
            return {"probed": False, "reason": f"PROBE_EXEC_ERROR:{type(exc).__name__}"}

    # Finite difference table
    diffs: list[list[int]] = [list(seq)]
    stabilized_deg: int | None = None
    for order in range(1, min(7, len(seq))):
        prev = diffs[-1]
        cur = [prev[idx + 1] - prev[idx] for idx in range(len(prev) - 1)]
        diffs.append(cur)
        if cur and all(v == 0 for v in cur):
            stabilized_deg = order - 1
            break

    # Periodic tail check
    periodic_period: int | None = None
    for period in range(1, len(seq) // 2 + 1):
        if seq[-period:] == seq[-2 * period : -period]:
            periodic_period = period
            break

    return {
        "probed": True,
        "status": DiscoveryStatus.EMPIRICAL_CANDIDATE_ONLY,
        "probe_args_tail": tail_args,
        "outputs": seq,
        "stabilized_difference_degree": stabilized_deg,
        "empirical_periodic_tail": periodic_period,
    }


def _find_exit_roots(loop: LoopInfo) -> tuple[str, ...]:
    exits = tuple(e for e in loop.exits if e not in loop.blocks)
    return exits


def _post_loop_live_reads(
    fn: IRFunction,
    loop: LoopInfo,
    exit_roots: tuple[str, ...],
    blocks: dict[str, IRBasicBlock],
) -> set[int]:
    """Return memory slot indices loaded anywhere reachable after exiting the loop."""
    visited: set[str] = set()
    stack: list[str] = list(exit_roots)
    reads: set[int] = set()
    while stack:
        bname = stack.pop()
        if bname in visited or bname not in blocks:
            continue
        visited.add(bname)
        for ins in blocks[bname].instructions:
            if ins.opcode is IROpcode.LOAD and ins.memory is not None:
                reads.add(ins.memory)
            for tgt in ins.targets:
                if tgt not in loop.blocks and tgt not in visited:
                    stack.append(tgt)
    return reads


def _infer_return_expr_memories(fn: IRFunction, blocks: dict[str, IRBasicBlock]) -> tuple[set[int], bool]:
    """Find memory slots feeding function return expressions linearly."""
    loaded: set[int] = set()
    saw_return = False
    for blk in fn.blocks:
        for idx, ins in enumerate(blk.instructions):
            if ins.opcode is IROpcode.RETURN and ins.operands:
                saw_return = True
                work = [ins.operands[0]]
                seen_r: set[int] = set()
                while work:
                    r = work.pop()
                    if r in seen_r:
                        continue
                    seen_r.add(r)
                    for prev in reversed(blk.instructions[:idx]):
                        if prev.result == r:
                            if prev.opcode is IROpcode.LOAD and prev.memory is not None:
                                loaded.add(prev.memory)
                            elif prev.opcode in {
                                IROpcode.ADD,
                                IROpcode.NUMERIC_DIFFERENCE,
                                IROpcode.MOVE,
                                IROpcode.CONVERT,
                                IROpcode.INVERT,
                            }:
                                work.extend(prev.operands)
                            else:
                                return set(), False
                            break
    return loaded, saw_return


@dataclass(frozen=True, slots=True)
class DiscoveredPattern:
    """Structured stage-1 + stage-2 discovery record for one S3 IR loop."""

    function_name: str
    loop_header: str
    pattern_class: str
    verification_status: str
    deductive_proof_method: str
    empirical_hypothesis: dict[str, Any]
    induction_memory: int | None = None
    induction_initial_poly: SymPoly | None = None
    induction_step: int | None = None
    bound_poly: SymPoly | None = None
    is_inclusive: bool = False
    output_memory: int | None = None
    resolved_cr_chains: dict[int, CRChain] = field(default_factory=dict)
    parity_pair_cr_chain: CRChain | None = None
    parity_rem_cr_chain: CRChain | None = None
    quasi_modulus: int | None = None
    quasi_block_cr_chain: CRChain | None = None
    quasi_prefix_cr_chains: tuple[CRChain, ...] = ()
    auxiliary_bound_chains: tuple[CRChain, ...] = ()
    conserved_invariant_formula: str | None = None
    dead_loop_memories: tuple[int, ...] = ()
    coupled_norm_bound: int | None = None
    coupled_init_mems: tuple[int, ...] = ()
    coupled_shift_chains: tuple[CRChain, ...] = ()
    eligible_for_lowering: bool = False
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {
            "function_name": self.function_name,
            "loop_header": self.loop_header,
            "pattern_class": self.pattern_class,
            "verification_status": self.verification_status,
            "deductive_proof_method": self.deductive_proof_method,
            "empirical_hypothesis": self.empirical_hypothesis,
            "output_memory": self.output_memory,
            "conserved_invariant_formula": self.conserved_invariant_formula,
            "resolved_cr_chains": {
                f"m{m}": cr.to_dict() for m, cr in sorted(self.resolved_cr_chains.items())
            },
            "auxiliary_bound_chain_count": len(self.auxiliary_bound_chains),
            "dead_loop_memories": [f"m{m}" for m in self.dead_loop_memories],
            "eligible_for_lowering": self.eligible_for_lowering,
            "rejection_reason": self.rejection_reason,
        }
        if self.parity_pair_cr_chain is not None:
            out["parity_pair_cr_chain"] = self.parity_pair_cr_chain.to_dict()
        if self.parity_rem_cr_chain is not None:
            out["parity_rem_cr_chain"] = self.parity_rem_cr_chain.to_dict()
        if self.quasi_modulus is not None:
            out["quasi_modulus"] = self.quasi_modulus
        if self.quasi_block_cr_chain is not None:
            out["quasi_block_cr_chain"] = self.quasi_block_cr_chain.to_dict()
        if self.quasi_prefix_cr_chains:
            out["quasi_prefix_cr_chains"] = [c.to_dict() for c in self.quasi_prefix_cr_chains]
        return out


@dataclass(frozen=True, slots=True)
class DiscoveryModuleReport:
    module_functions: tuple[str, ...]
    patterns: tuple[DiscoveredPattern, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_functions": list(self.module_functions),
            "patterns": [p.to_dict() for p in self.patterns],
        }


def _extract_induction_step_discovery(
    body: IRBasicBlock,
    ind_mem: int,
    pre_regs: dict[int, SymPoly],
    pre_mems: dict[int, SymPoly],
    scratch_mem: int | None,
) -> int | None:
    aff_regs: dict[int, _SymOpaque] = {
        r: _SymOpaque(cr=cr_const(p)) for r, p in pre_regs.items()
    }
    aff_mems: dict[int, _SymOpaque] = {}
    written_lin: set[int] = set()
    for ins in body.instructions[:-1]:
        op = ins.opcode
        if op is IROpcode.CONST and ins.result is not None and isinstance(ins.immediate, int):
            aff_regs[ins.result] = _SymOpaque(cr=cr_const(sym_const(int(ins.immediate))))
        elif op in {IROpcode.MOVE, IROpcode.CONVERT} and ins.result is not None and ins.operands:
            if ins.operands[0] in aff_regs:
                aff_regs[ins.result] = aff_regs[ins.operands[0]]
        elif op is IROpcode.INVERT and ins.result is not None and ins.operands:
            if ins.operands[0] in aff_regs:
                aff_regs[ins.result] = _so_neg(aff_regs[ins.operands[0]])
        elif op is IROpcode.ADD and ins.result is not None and len(ins.operands) == 2:
            a, b = aff_regs.get(ins.operands[0]), aff_regs.get(ins.operands[1])
            if a is not None and b is not None:
                aff_regs[ins.result] = _so_add(a, b, sign=1)
        elif op is IROpcode.NUMERIC_DIFFERENCE and ins.result is not None and len(ins.operands) == 2:
            a, b = aff_regs.get(ins.operands[0]), aff_regs.get(ins.operands[1])
            if a is not None and b is not None:
                aff_regs[ins.result] = _so_add(a, b, sign=-1)
        elif op is IROpcode.LOAD and ins.result is not None and ins.memory is not None:
            m = ins.memory
            if m in aff_mems:
                aff_regs[ins.result] = aff_mems[m]
            elif m in pre_mems and m not in written_lin:
                aff_regs[ins.result] = _SymOpaque(cr=cr_const(sym_zero()), mem_lin={m: 1})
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
    if ind_expr is None or not ind_expr.is_linear_state or ind_expr.mem_lin != {ind_mem: 1}:
        return None
    if ind_expr.cr.degree != 0:
        return None
    return sym_as_const(ind_expr.cr.terms[0])


def _discover_single_loop(
    fn: IRFunction,
    loop: LoopInfo,
    empirical: dict[str, Any],
    *,
    allow_quasi_polynomial_parity: bool = False,
    allow_general_quasi_polynomials: bool = False,
    allow_arbitrary_quasi_polynomials: bool = False,
) -> DiscoveredPattern:
    blocks = {b.name: b for b in fn.blocks}
    param_names = {p.register: p.name for p in fn.parameters}
    mems_by_idx = {m.index: m for m in fn.memory_objects}

    def _reject(pclass: str, reason: str, method: str = "deductive_ir_structural_check") -> DiscoveredPattern:
        return DiscoveredPattern(
            function_name=fn.name,
            loop_header=loop.header,
            pattern_class=pclass,
            verification_status=DiscoveryStatus.DISCOVERY_REJECTED_UNVERIFIED,
            deductive_proof_method=method,
            empirical_hypothesis=empirical,
            eligible_for_lowering=False,
            rejection_reason=reason,
        )

    if any(p.reference_is_slice for p in fn.parameters):
        return _reject(DiscoveryPatternClass.REJECTED_SIDE_EFFECTS_OR_FLOAT, "SLICE_PARAMETER_IN_SIGNATURE")
    if any(p.type not in (IRType.I64, IRType.TRYTE, IRType.TRIT) for p in fn.parameters):
        return _reject(DiscoveryPatternClass.REJECTED_SIDE_EFFECTS_OR_FLOAT, "NON_INTEGER_PARAMETER")

    ind_mem, bound_reg, is_inclusive, cond_blocks, scratch_mem, cond_err = _extract_condition(fn, loop, blocks)
    if cond_err is not None or ind_mem < 0 or bound_reg is None or cond_blocks != {loop.header}:
        return _reject(DiscoveryPatternClass.REJECTED_UNPROVED_STRUCTURE, cond_err or "UNSUPPORTED_HEADER_CONDITION")
    if len(loop.preheaders) != 1 or len(loop.backedges) != 1:
        return _reject(DiscoveryPatternClass.REJECTED_UNPROVED_STRUCTURE, "NON_SINGLE_PREHEADER_OR_BACKEDGE")

    body_blocks = [bname for bname in loop.blocks if bname not in cond_blocks]
    if len(body_blocks) != 1:
        return _reject(DiscoveryPatternClass.REJECTED_UNPROVED_STRUCTURE, "INTERNAL_BRANCHING_IN_LOOP")
    body = blocks[body_blocks[0]]
    if not body.instructions or body.instructions[-1].opcode is not IROpcode.JUMP:
        return _reject(DiscoveryPatternClass.REJECTED_UNPROVED_STRUCTURE, "EARLY_EXIT_IN_BODY")

    exit_roots = _find_exit_roots(loop)
    if not exit_roots:
        return _reject(DiscoveryPatternClass.REJECTED_UNPROVED_STRUCTURE, "MULTI_EXIT_LOOP")

    for ins in body.instructions[:-1]:
        if ins.opcode is IROpcode.CALL:
            return _reject(DiscoveryPatternClass.REJECTED_SIDE_EFFECTS_OR_FLOAT, "IMPURE_CALL_IN_BODY")
        if ins.opcode in {IROpcode.SLICE_STORE, IROpcode.REFERENCE_STORE, IROpcode.SLICE_LOAD, IROpcode.REFERENCE_LOAD}:
            return _reject(DiscoveryPatternClass.REJECTED_SIDE_EFFECTS_OR_FLOAT, "MEMORY_SIDE_EFFECT_OR_ALIAS")
        if ins.opcode.value.startswith("vec_"):
            return _reject(DiscoveryPatternClass.REJECTED_SIDE_EFFECTS_OR_FLOAT, "FLOAT_VECTOR_OP")

    pre_regs, pre_mems = _evaluate_preheader_polys(fn, loop.preheaders[0], blocks)
    if bound_reg not in pre_regs or ind_mem not in pre_mems:
        return _reject(DiscoveryPatternClass.REJECTED_UNPROVED_STRUCTURE, "UNRESOLVED_PREHEADER_STATE")
    if mems_by_idx.get(ind_mem) is None or mems_by_idx[ind_mem].element_type not in _ALLOWED_INT_TYPES:
        return _reject(DiscoveryPatternClass.REJECTED_SIDE_EFFECTS_OR_FLOAT, "NON_INTEGER_INDUCTION_MEM")

    step_const = _extract_induction_step_discovery(body, ind_mem, pre_regs, pre_mems, scratch_mem)
    if step_const is None or step_const <= 0:
        return _reject(DiscoveryPatternClass.REJECTED_UNPROVED_STRUCTURE, "NON_CONSTANT_POSITIVE_STEP")

    i0_poly = pre_mems[ind_mem]
    bound_poly = pre_regs[bound_reg]
    ind_cr = cr_linear(i0_poly, sym_const(step_const))

    written_any = {
        ins.memory
        for ins in body.instructions[:-1]
        if ins.opcode is IROpcode.STORE and ins.memory is not None and ins.memory != scratch_mem
    }
    live_post_loop = _post_loop_live_reads(fn, loop, exit_roots, blocks)
    for m in written_any:
        if mems_by_idx.get(m) is None or mems_by_idx[m].element_type not in _ALLOWED_INT_TYPES:
            return _reject(DiscoveryPatternClass.REJECTED_SIDE_EFFECTS_OR_FLOAT, "NON_INTEGER_STATE_SLOT")
        if m not in pre_mems and (m in live_post_loop or not allow_arbitrary_quasi_polynomials):
            return _reject(DiscoveryPatternClass.REJECTED_UNPROVED_STRUCTURE, "UNINITIALIZED_WRITTEN_MEM")

    # Symbolic evaluation of body supporting:
    # - exact divisible polynomial division P(k) / const_d (proven mod d across all k)
    # - tracking opaque nonlinear atoms (for structural cancellation check & honest rejection)
    # - intermediate numerator CRChains (so overflowing numerators fall back safely)
    aux_chains: list[CRChain] = []
    saw_exact_div = False

    def _eval_body(
        resolved: dict[int, CRChain],
        *,
        allow_mod2_quasi: bool = False,
        quasi_modulus: int | None = None,
    ) -> tuple[dict[int, _SymOpaque], str | None]:
        eff_quasi_mod = quasi_modulus if quasi_modulus is not None else (2 if allow_mod2_quasi else None)
        cur_regs: dict[int, _SymOpaque] = {r: _SymOpaque(cr=cr_const(p)) for r, p in pre_regs.items()}
        cur_mems: dict[int, _SymOpaque] = {m: _SymOpaque(cr=cr) for m, cr in resolved.items()}
        reg_key: dict[int, str] = {r: f"p{r}" for r in pre_regs}
        written: set[int] = set()
        nonlocal saw_exact_div

        for ins in body.instructions[:-1]:
            op = ins.opcode
            if op is IROpcode.CONST and ins.result is not None and isinstance(ins.immediate, int):
                val = int(ins.immediate)
                cur_regs[ins.result] = _SymOpaque(cr=cr_const(sym_const(val)))
                reg_key[ins.result] = str(val)
            elif op in {IROpcode.MOVE, IROpcode.CONVERT} and ins.result is not None and ins.operands:
                src = ins.operands[0]
                if src not in cur_regs:
                    return cur_mems, "UNSUPPORTED_MOVE_SRC"
                cur_regs[ins.result] = cur_regs[src]
                reg_key[ins.result] = reg_key.get(src, f"r{src}")
            elif op is IROpcode.INVERT and ins.result is not None and ins.operands:
                src = ins.operands[0]
                if src not in cur_regs:
                    return cur_mems, "UNSUPPORTED_INVERT_SRC"
                cur_regs[ins.result] = _so_neg(cur_regs[src])
                reg_key[ins.result] = f"(-{reg_key.get(src, src)})"
            elif op is IROpcode.ADD and ins.result is not None and len(ins.operands) == 2:
                a, b = cur_regs.get(ins.operands[0]), cur_regs.get(ins.operands[1])
                if a is None or b is None:
                    return cur_mems, "UNSUPPORTED_ADD"
                cur_regs[ins.result] = _so_add(a, b, sign=1)
                reg_key[ins.result] = f"({reg_key.get(ins.operands[0], '?')}+{reg_key.get(ins.operands[1], '?')})"
            elif op is IROpcode.NUMERIC_DIFFERENCE and ins.result is not None and len(ins.operands) == 2:
                a, b = cur_regs.get(ins.operands[0]), cur_regs.get(ins.operands[1])
                if a is None or b is None:
                    return cur_mems, "UNSUPPORTED_SUB"
                cur_regs[ins.result] = _so_add(a, b, sign=-1)
                reg_key[ins.result] = f"({reg_key.get(ins.operands[0], '?')}-{reg_key.get(ins.operands[1], '?')})"
            elif op is IROpcode.MULTIPLY and ins.result is not None and len(ins.operands) == 2:
                a, b = cur_regs.get(ins.operands[0]), cur_regs.get(ins.operands[1])
                if a is None or b is None:
                    return cur_mems, "UNSUPPORTED_MUL"
                prod = _so_mul(a, b)
                if prod is not None:
                    cur_regs[ins.result] = prod
                else:
                    # Nonlinear state*state or (state * nonconst): track as opaque AST atom
                    atom = f"mul({reg_key.get(ins.operands[0], '?')},{reg_key.get(ins.operands[1], '?')})"
                    cur_regs[ins.result] = _SymOpaque(
                        cr=cr_const(sym_zero()),
                        opaque={atom: 1},
                        max_abs_chains=a.max_abs_chains + b.max_abs_chains,
                    )
                reg_key[ins.result] = f"({reg_key.get(ins.operands[0], '?')}*{reg_key.get(ins.operands[1], '?')})"
            elif op is IROpcode.DIVIDE and ins.result is not None and len(ins.operands) == 2:
                a, b = cur_regs.get(ins.operands[0]), cur_regs.get(ins.operands[1])
                if a is None or b is None:
                    return cur_mems, "UNSUPPORTED_DIV"
                den_c = sym_as_const(b.cr.terms[0]) if b.is_pure_cr and b.cr.degree == 0 else None
                if den_c is not None and den_c != 0 and a.is_pure_cr:
                    quot, div_err = _cr_div_exact_const(a.cr, den_c)
                    if quot is not None:
                        saw_exact_div = True
                        cur_regs[ins.result] = _SymOpaque(
                            cr=quot,
                            max_abs_chains=a.max_abs_chains + (a.cr,),
                        )
                        reg_key[ins.result] = f"div_exact({reg_key.get(ins.operands[0], '?')},{den_c})"
                        continue
                    if eff_quasi_mod is not None and eff_quasi_mod % abs(den_c) == 0:
                        trimmed_a = a.cr.trimmed()
                        c_terms = [sym_as_const(poly) for poly in trimmed_a.terms]
                        abs_den = abs(den_c)
                        if den_c > 0 and _cr_nonnegative_for_nonneg_k(c_terms):
                            r_mod = int(c_terms[0] or 0) % abs_den
                            adj_cr = cr_sub(trimmed_a, cr_const(sym_const(r_mod)))
                            quot_q, _ = _cr_div_exact_const(adj_cr, den_c)
                            if quot_q is not None:
                                cur_regs[ins.result] = _SymOpaque(
                                    cr=quot_q,
                                    max_abs_chains=a.max_abs_chains + (trimmed_a,),
                                )
                                reg_key[ins.result] = f"div_quasi_mod{abs_den}({reg_key.get(ins.operands[0], '?')},{den_c})"
                                continue
                    return cur_mems, div_err or "NON_EXACT_POLYNOMIAL_DIVISION"
                # Track non-exact division as opaque (cannot lower unproved, caught cleanly below)
                return cur_mems, "NON_EXACT_OR_STATE_DEPENDENT_DIVISION"
            elif op is IROpcode.LOAD and ins.result is not None and ins.memory is not None:
                m = ins.memory
                if m in cur_mems:
                    cur_regs[ins.result] = cur_mems[m]
                elif m in pre_mems and m not in written_any:
                    cur_regs[ins.result] = _SymOpaque(cr=cr_const(pre_mems[m]))
                elif m in pre_mems and m not in written:
                    cur_regs[ins.result] = _SymOpaque(cr=cr_const(sym_zero()), mem_lin={m: 1})
                else:
                    return cur_mems, "UNRESOLVED_MEMORY_LOAD"
                reg_key[ins.result] = f"m{m}"
            elif op is IROpcode.STORE and ins.memory is not None and len(ins.operands) == 2:
                m = ins.memory
                if m == scratch_mem:
                    continue
                rhs = cur_regs.get(ins.operands[1])
                if rhs is None:
                    return cur_mems, "UNRESOLVED_STORE_RHS"
                cur_mems[m] = rhs
                written.add(m)
            else:
                return cur_mems, f"UNSUPPORTED_OPCODE_{op.value}"
        return cur_mems, None

    resolved_cr: dict[int, CRChain] = {ind_mem: ind_cr}
    remaining = sorted(m for m in written_any if m != ind_mem)
    live_post_loop = _post_loop_live_reads(fn, loop, exit_roots, blocks)

    # First pass: iteratively resolve triangular & exact-divisible polynomial CRChains
    for _ in range(len(remaining) + 1):
        if not remaining:
            break
        progress = False
        sym_mems, err = _eval_body(resolved_cr)
        if err is not None:
            max_q_mod = 32 if allow_arbitrary_quasi_polynomials else 8
            cand_queue: list[int] = []
            required_lcm = 1
            live_rems = [m for m in remaining if m in live_post_loop]
            acc_mem = live_rems[0] if len(live_rems) == 1 else (remaining[0] if len(remaining) == 1 else -1)
            dead_rems = tuple(m for m in remaining if m != acc_mem and m not in live_post_loop)
            all_other_dead = (
                acc_mem >= 0
                and acc_mem in pre_mems
                and len(dead_rems) == len(remaining) - 1
            )
            if (
                err.startswith("NON_EXACT_POLYNOMIAL_DIVISION_MOD_")
                and all_other_dead
                and (allow_arbitrary_quasi_polynomials or len(remaining) == 1)
                and step_const > 0
                and sym_as_const(i0_poly) is not None
                and int(sym_as_const(i0_poly) or 0) >= 0
            ):
                raw_mod_s = err.rsplit("_", 1)[-1]
                d_err = int(raw_mod_s) if raw_mod_s.isdigit() else 0
                if allow_arbitrary_quasi_polynomials:
                    if 2 <= d_err <= max_q_mod:
                        required_lcm = d_err
                        cand_queue.extend(range(d_err, max_q_mod + 1, d_err))
                elif allow_general_quasi_polynomials:
                    if d_err > 1:
                        cand_queue.extend(m for m in (2, 3, 4, 5, 8) if m % d_err == 0)
                elif allow_quasi_polynomial_parity and err == "NON_EXACT_POLYNOMIAL_DIVISION_MOD_2":
                    cand_queue.append(2)
            tried_q: set[int] = set()
            while cand_queue:
                cand_queue = sorted(set(m for m in cand_queue if m % required_lcm == 0))
                if not cand_queue:
                    break
                q_mod = cand_queue.pop(0)
                if q_mod in tried_q:
                    continue
                tried_q.add(q_mod)
                coset_deltas: list[CRChain] = []
                aux_quasi: list[CRChain] = []
                all_cosets_ok = True
                for j_rem in range(q_mod):
                    ind_cr_j = cr_linear(
                        sym_add(i0_poly, sym_const(j_rem * step_const)),
                        sym_const(q_mod * step_const),
                    )
                    sym_j, err_j = _eval_body({ind_mem: ind_cr_j}, quasi_modulus=q_mod)
                    ex_j = sym_j.get(acc_mem) if err_j is None else None
                    scratch_ok = err_j is None and all(
                        (
                            m in sym_j
                            and not sym_j[m].opaque
                            and not sym_j[m].mem_lin
                        )
                        for m in dead_rems
                    )
                    if (
                        err_j is not None
                        or ex_j is None
                        or ex_j.opaque
                        or ex_j.mem_lin != {acc_mem: 1}
                        or not scratch_ok
                    ):
                        if (
                            allow_arbitrary_quasi_polynomials
                            and err_j is not None
                            and err_j.startswith("NON_EXACT_POLYNOMIAL_DIVISION_MOD_")
                        ):
                            raw_d2 = err_j.rsplit("_", 1)[-1]
                            d2 = int(raw_d2) if raw_d2.isdigit() else 0
                            if d2 > 1:
                                required_lcm = math.lcm(required_lcm, d2)
                                if required_lcm <= max_q_mod and required_lcm not in tried_q:
                                    cand_queue.append(required_lcm)
                                cand_queue = [m for m in cand_queue if m % required_lcm == 0]
                        all_cosets_ok = False
                        break
                    coset_deltas.append(ex_j.cr.trimmed())
                    aux_quasi.extend(ex_j.max_abs_chains)
                    for dm in dead_rems:
                        if sym_j[dm].cr.degree > 0:
                            aux_quasi.append(sym_j[dm].cr.trimmed())
                        aux_quasi.extend(sym_j[dm].max_abs_chains)
                    if j_rem == 0:
                        aux_quasi.extend(cr_shift(c) for c in ex_j.max_abs_chains)
                if not all_cosets_ok:
                    if required_lcm > max_q_mod:
                        break
                    continue
                block_delta = cr_const(sym_zero())
                for d_cr in coset_deltas:
                    block_delta = cr_add(block_delta, d_cr)
                block_cr = cr_integrate(pre_mems[acc_mem], block_delta).trimmed()
                prefix_crs: list[CRChain] = [cr_const(sym_zero())]
                for r_idx in range(1, q_mod):
                    prefix_crs.append(cr_add(prefix_crs[-1], coset_deltas[r_idx - 1]).trimmed())
                aux_quasi.extend(prefix_crs[1:])
                aux_quasi.extend(cr_add(block_cr, p_cr) for p_cr in prefix_crs[1:])
                max_deg = max(
                    [block_cr.degree]
                    + [p_cr.degree for p_cr in prefix_crs]
                    + [c.degree for c in aux_quasi],
                    default=0,
                )
                eligible = 1 <= max_deg <= 6
                is_m2 = q_mod == 2
                return DiscoveredPattern(
                    function_name=fn.name,
                    loop_header=loop.header,
                    pattern_class=(
                        DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_PARITY
                        if is_m2
                        else DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_MOD_K
                    ),
                    verification_status=DiscoveryStatus.PROVED_EXACT,
                    deductive_proof_method=(
                        "parity_coset_binomial_exact_modular_divisibility_proof"
                        if is_m2
                        else f"residue_mod_{q_mod}_coset_binomial_exact_modular_divisibility_proof"
                    ),
                    empirical_hypothesis=empirical,
                    induction_memory=ind_mem,
                    induction_initial_poly=i0_poly,
                    induction_step=step_const,
                    bound_poly=bound_poly,
                    is_inclusive=is_inclusive,
                    output_memory=acc_mem,
                    resolved_cr_chains={ind_mem: ind_cr, acc_mem: block_cr},
                    parity_pair_cr_chain=block_cr if is_m2 else None,
                    parity_rem_cr_chain=prefix_crs[1] if is_m2 else None,
                    quasi_modulus=q_mod,
                    quasi_block_cr_chain=block_cr,
                    quasi_prefix_cr_chains=tuple(prefix_crs),
                    auxiliary_bound_chains=tuple(aux_quasi),
                    dead_loop_memories=dead_rems,
                    eligible_for_lowering=eligible,
                    rejection_reason=None if eligible else "DEGREE_OUT_OF_NATIVE_CR_BOUNDS",
                )
            pclass = (
                DiscoveryPatternClass.REJECTED_NON_EXACT_DIVISION
                if "DIVISION" in err
                else DiscoveryPatternClass.REJECTED_CHAOTIC_OR_NONLINEAR
            )
            return _reject(pclass, err)
        next_rem: list[int] = []
        for m in remaining:
            expr = sym_mems[m]
            if not expr.opaque and not expr.mem_lin:
                if allow_arbitrary_quasi_polynomials and m not in live_post_loop:
                    aux_chains.extend(expr.max_abs_chains)
                    if expr.cr.degree > 0:
                        aux_chains.append(expr.cr.trimmed())
                    progress = True
                    continue
                # Overwritten loop temporary; resolve only if unused after loop
                next_rem.append(m)
                continue
            if m in pre_mems and not expr.opaque and expr.mem_lin == {m: 1}:
                resolved_cr[m] = cr_integrate(pre_mems[m], expr.cr)
                aux_chains.extend(expr.max_abs_chains)
                progress = True
            else:
                next_rem.append(m)
        remaining = next_rem
        if not progress:
            break

    # Case A: All written variables resolved cleanly via exact divisible polynomial discovery
    if not remaining and saw_exact_div:
        max_deg = max(
            [cr.degree for cr in resolved_cr.values()] + [c.degree for c in aux_chains],
            default=0,
        )
        out_mems, _ = _infer_return_expr_memories(fn, blocks)
        cand_out = sorted(m for m in out_mems if m in resolved_cr and m != ind_mem)
        out_mem = cand_out[0] if len(cand_out) == 1 else next((m for m in resolved_cr if m != ind_mem), None)
        eligible = out_mem is not None and 1 <= max_deg <= 6
        return DiscoveredPattern(
            function_name=fn.name,
            loop_header=loop.header,
            pattern_class=DiscoveryPatternClass.DISCOVERED_EXACT_DIVISIBLE_POLYNOMIAL,
            verification_status=DiscoveryStatus.PROVED_EXACT,
            deductive_proof_method="binomial_finite_difference_exact_modular_divisibility_proof",
            empirical_hypothesis=empirical,
            induction_memory=ind_mem,
            induction_initial_poly=i0_poly,
            induction_step=step_const,
            bound_poly=bound_poly,
            is_inclusive=is_inclusive,
            output_memory=out_mem,
            resolved_cr_chains=resolved_cr,
            auxiliary_bound_chains=tuple(aux_chains),
            eligible_for_lowering=eligible,
            rejection_reason=None if eligible else "DEGREE_OUT_OF_NATIVE_CR_BOUNDS",
        )

    # Case B: Conserved Affine Invariant / Exchange Decoupling on remaining coupled variables
    if remaining:
        sym_mems, err = _eval_body(resolved_cr)
        if err is not None:
            return _reject(DiscoveryPatternClass.REJECTED_CHAOTIC_OR_NONLINEAR, err)

        # Look for an unresolved accumulator mem written linearly from remaining coupled slots
        # whose own state coefficient is 1 and remaining coupled variables are dead post-loop.
        for acc_cand in list(remaining):
            acc_expr = sym_mems[acc_cand]
            if acc_expr.opaque or acc_expr.mem_lin.get(acc_cand, 0) != 1:
                continue
            coupled_vars = sorted(m for m in remaining if m != acc_cand)
            if not coupled_vars:
                continue
            # Ensure coupled vars carry no opaque terms and do not escape post-loop live reads
            if any(m in live_post_loop for m in coupled_vars):
                continue
            if any(sym_mems[m].opaque or acc_cand in sym_mems[m].mem_lin for m in coupled_vars):
                continue

            # Extract entry-linear footprint w on coupled_vars appearing inside acc_expr delta
            w_weights = {m: acc_expr.mem_lin.get(m, 0) for m in coupled_vars}
            if all(v == 0 for v in w_weights.values()):
                continue

            # Check conservation / decoupling identity: sum_u w_u * (m_u)_{k+1}
            # In entry basis: new_coeff[v] = sum_u w_u * A[u, v], shift_cr = sum_u w_u * b_u(k).
            new_coeff: dict[int, int] = {v: 0 for v in coupled_vars}
            shift_cr = cr_const(sym_zero())
            row_l1_norms: list[int] = []
            max_abs_s = list(acc_expr.max_abs_chains)
            for u in coupled_vars:
                u_expr = sym_mems[u]
                row_norm = sum(abs(c) for v, c in u_expr.mem_lin.items() if v in coupled_vars)
                row_l1_norms.append(row_norm)
                max_abs_s.extend(u_expr.max_abs_chains)
                wu = w_weights[u]
                if wu == 0:
                    continue
                for v in coupled_vars:
                    new_coeff[v] += wu * u_expr.mem_lin.get(v, 0)
                if wu == 1:
                    shift_cr = cr_add(shift_cr, u_expr.cr)
                elif wu == -1:
                    shift_cr = cr_sub(shift_cr, u_expr.cr)
                else:
                    shift_cr = cr_add(shift_cr, cr_mul(cr_const(sym_const(wu)), u_expr.cr))

            # Conservation / exact affine decoupled subspace iff new_coeff == w_weights
            # AND row operator norm ||A||_inf <= 1 (linear intermediate growth guarantees safe overflow guard).
            if new_coeff != w_weights or max(row_l1_norms, default=0) > 1:
                continue

            # Compute initial invariant value w^T s_0 as SymPoly
            init_u = sym_zero()
            for m, wu in w_weights.items():
                if wu != 0:
                    init_u = sym_add(init_u, sym_scale(wu, pre_mems[m]))
            u_cr = cr_integrate(init_u, shift_cr)
            acc_delta_cr = cr_add(u_cr, acc_expr.cr)
            acc_cr = cr_integrate(pre_mems[acc_cand], acc_delta_cr)
            resolved_cr[acc_cand] = acc_cr
            resolved_cr.setdefault(ind_mem, ind_cr)

            # Collect shift & initial bounds for internal coupled states so lowered IR
            # guards intermediate overflow on |x_k|, |y_k|, |d_k|.
            shift_crs = tuple(sym_mems[u].cr for u in coupled_vars if sym_mems[u].cr.trimmed().terms != (sym_zero(),))
            safety_factor = 2 * (len(coupled_vars) + 1) * len(coupled_vars) + 2
            guard_scale = cr_const(sym_const(safety_factor))
            for u in coupled_vars:
                max_abs_s.append(cr_mul(guard_scale, cr_integrate(pre_mems[u], sym_mems[u].cr)))
            terms_str = " + ".join(
                f"{w_weights[m]}*m{m}" if w_weights[m] != 1 else f"m{m}"
                for m in coupled_vars
                if w_weights[m] != 0
            )
            inv_formula = f"({terms_str})_next = ({terms_str}) + {shift_cr.format(param_names)}"
            max_deg = max([cr.degree for cr in resolved_cr.values()] + [c.degree for c in max_abs_s], default=0)
            return DiscoveredPattern(
                function_name=fn.name,
                loop_header=loop.header,
                pattern_class=DiscoveryPatternClass.DISCOVERED_CONSERVED_AFFINE_SYSTEM,
                verification_status=DiscoveryStatus.PROVED_EXACT,
                deductive_proof_method="exact_linear_invariant_nullspace_and_l_inf_norm_bound",
                empirical_hypothesis=empirical,
                induction_memory=ind_mem,
                induction_initial_poly=i0_poly,
                induction_step=step_const,
                bound_poly=bound_poly,
                is_inclusive=is_inclusive,
                output_memory=acc_cand,
                resolved_cr_chains=resolved_cr,
                auxiliary_bound_chains=tuple(max_abs_s),
                conserved_invariant_formula=inv_formula,
                dead_loop_memories=tuple(coupled_vars),
                coupled_norm_bound=max(row_l1_norms, default=1),
                coupled_init_mems=tuple(coupled_vars),
                coupled_shift_chains=shift_crs,
                eligible_for_lowering=(1 <= max_deg <= 6 and not coupled_init_mems_has_gap(coupled_vars, pre_mems)),
                rejection_reason=None if 1 <= max_deg <= 6 else "DEGREE_OUT_OF_NATIVE_CR_BOUNDS",
            )

    # Otherwise check if empirical probe saw a periodic orbit (explicitly NOT promoted as proof)
    if empirical.get("empirical_periodic_tail") is not None:
        return DiscoveredPattern(
            function_name=fn.name,
            loop_header=loop.header,
            pattern_class=DiscoveryPatternClass.DISCOVERED_MODULAR_PERIODIC_ORBIT,
            verification_status=DiscoveryStatus.EMPIRICAL_CANDIDATE_ONLY,
            deductive_proof_method="periodic_trace_candidate_unproved_global_closed_form",
            empirical_hypothesis=empirical,
            eligible_for_lowering=False,
            rejection_reason="EMPIRICAL_ORBIT_ONLY_NOT_DEDUCTIVELY_PROVED",
        )

    return _reject(
        DiscoveryPatternClass.REJECTED_CHAOTIC_OR_NONLINEAR
        if remaining
        else DiscoveryPatternClass.REJECTED_UNPROVED_STRUCTURE,
        "NO_DEDUCTIVE_CLOSED_FORM_DISCOVERED",
    )


def coupled_init_mems_has_gap(coupled_vars: list[int], pre_mems: dict[int, SymPoly]) -> bool:
    return any(m not in pre_mems for m in coupled_vars)


def discover_ir_patterns(
    source_or_module: str | IRModule,
    function_name: str | None = None,
    *,
    optimization: str = "O1",
    run_empirical_probes: bool = True,
    allow_quasi_polynomial_parity: bool = False,
    allow_general_quasi_polynomials: bool = False,
    allow_arbitrary_quasi_polynomials: bool = False,
) -> DiscoveryModuleReport:
    """Analyze an S3 IR module or source for deductively verifiable discovered loop laws."""
    if isinstance(source_or_module, IRModule):
        module = source_or_module
    else:
        from .pipeline import OptimizationLevel, compile_source

        module = compile_source(
            source_or_module,
            optimization=OptimizationLevel.parse(optimization),
            predictive_exact=False,
        ).ir

    patterns: list[DiscoveredPattern] = []
    fn_names: list[str] = []
    for fn in module.functions:
        if fn.external:
            continue
        if function_name is not None and fn.name != function_name:
            continue
        fn_names.append(fn.name)
        loops = discover_loop_info(fn)
        if not loops:
            continue
        empirical = _probe_empirical_trace(fn, module) if run_empirical_probes else {"probed": False}
        for lp in loops:
            patterns.append(
                _discover_single_loop(
                    fn,
                    lp,
                    empirical,
                    allow_quasi_polynomial_parity=allow_quasi_polynomial_parity,
                    allow_general_quasi_polynomials=allow_general_quasi_polynomials,
                    allow_arbitrary_quasi_polynomials=allow_arbitrary_quasi_polynomials,
                )
            )
    return DiscoveryModuleReport(module_functions=tuple(fn_names), patterns=tuple(patterns))


@dataclass(frozen=True, slots=True)
class SequenceDiscoveryReport:
    """Observation-only vs source-verified numerical sequence structure report (V6)."""

    sequence_name: str
    length: int
    confidence_class: str
    discovered_family: str
    formula_description: str
    forecast_horizon: tuple[float, ...]
    validation_mae: float
    validation_max_abs_err: float
    source_aware_verified: bool
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_name": self.sequence_name,
            "length": self.length,
            "confidence_class": self.confidence_class,
            "discovered_family": self.discovered_family,
            "formula_description": self.formula_description,
            "forecast_horizon": list(self.forecast_horizon),
            "validation_mae": round(self.validation_mae, 8),
            "validation_max_abs_err": round(self.validation_max_abs_err, 8),
            "source_aware_verified": self.source_aware_verified,
            "rejection_reason": self.rejection_reason,
        }


def _fit_finite_diff_binom(seq: list[int], max_deg: int = 6) -> list[int] | None:
    """Return Newton binomial coefficients [c_0, ..., c_d] if finite differences vanish with margin >= 2."""
    if len(seq) < 4:
        return None
    diffs: list[list[int]] = [list(seq)]
    for order in range(1, min(max_deg + 2, len(seq))):
        prev = diffs[-1]
        cur = [prev[i + 1] - prev[i] for i in range(len(prev) - 1)]
        diffs.append(cur)
        if len(cur) >= 2 and all(v == 0 for v in cur):
            deg = order - 1
            return [diffs[j][0] for j in range(deg + 1)]
    return None


def _eval_binom_poly(coeffs: list[int], k: int) -> int:
    return sum(c * comb(k, j) for j, c in enumerate(coeffs))


def _fit_exact_linear_recurrence(seq: list[int], max_order: int = 4) -> list[Fraction] | None:
    """Find minimal exact linear recurrence s_k = sum_{j=1..r} a_j * s_{k-j} with >= 2 verification margin."""
    n = len(seq)
    for r in range(1, min(max_order, (n - 2) // 2) + 1):
        # Solve r x r system from rows k = r .. 2r - 1
        mat: list[list[Fraction]] = []
        rhs: list[Fraction] = []
        for k in range(r, 2 * r):
            mat.append([Fraction(seq[k - j]) for j in range(1, r + 1)])
            rhs.append(Fraction(seq[k]))
        # Gaussian elimination over Q
        aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
        ok = True
        for col in range(r):
            piv = next((row for row in range(col, r) if aug[row][col] != 0), None)
            if piv is None:
                ok = False
                break
            aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            for j in range(col, r + 1):
                aug[col][j] /= pv
            for row in range(r):
                if row != col and aug[row][col] != 0:
                    factor = aug[row][col]
                    for j in range(col, r + 1):
                        aug[row][j] -= factor * aug[col][j]
        if not ok:
            continue
        coeffs = [aug[i][r] for i in range(r)]
        # Verify across all remaining training terms k = 2r .. n - 1
        if all(
            sum(coeffs[j - 1] * seq[k - j] for j in range(1, r + 1)) == seq[k]
            for k in range(2 * r, n)
        ):
            return coeffs
    return None


def _fit_geometric_relaxation(seq: list[float]) -> tuple[float, float, float] | None:
    """Fit x_k = x_inf + A * rho^k strictly on training samples."""
    if len(seq) < 6 or not all(math.isfinite(x) for x in seq):
        return None
    diffs = [seq[k + 1] - seq[k] for k in range(len(seq) - 1)]
    scale = max(1.0, max(abs(x) for x in seq))
    if any(abs(d) <= 1e-12 * scale for d in diffs[:-1]):
        return None
    ratios = [diffs[k + 1] / diffs[k] for k in range(len(diffs) - 1)]
    rho = sum(ratios) / len(ratios)
    if not math.isfinite(rho) or abs(rho - 1.0) <= 1e-6:
        return None
    if max(abs(r - rho) for r in ratios) > 1e-5 * max(1.0, abs(rho)):
        return None
    amp = diffs[0] / (rho - 1.0)
    x_inf = seq[0] - amp
    try:
        train_errs = [abs(seq[k] - (x_inf + amp * (rho**k))) for k in range(len(seq))]
    except OverflowError:
        return None
    if max(train_errs, default=0.0) > 1e-6 * scale:
        return None
    return x_inf, amp, rho


def _fit_continuous_order2_recurrence(seq: list[float]) -> tuple[float, float] | None:
    """Fit exact continuous order-2 recurrence x_k = a1 * x_{k-1} + a2 * x_{k-2}."""
    if len(seq) < 6 or not all(math.isfinite(x) for x in seq):
        return None
    scale = max(1.0, max(abs(x) for x in seq))
    # Least-squares normal equations over k = 2 .. len(seq) - 1 for robustness against rounding
    s11 = s12 = s22 = b1 = b2 = 0.0
    for k in range(2, len(seq)):
        u, v, y = seq[k - 1], seq[k - 2], seq[k]
        s11 += u * u
        s12 += u * v
        s22 += v * v
        b1 += u * y
        b2 += v * y
    det = s11 * s22 - s12 * s12
    if abs(det) <= 1e-18 * (scale**4):
        return None
    a1 = (b1 * s22 - b2 * s12) / det
    a2 = (s11 * b2 - s12 * b1) / det
    if not (math.isfinite(a1) and math.isfinite(a2)):
        return None
    sim = list(seq[:2])
    try:
        for _ in range(2, len(seq)):
            sim.append(a1 * sim[-1] + a2 * sim[-2])
    except OverflowError:
        return None
    if not all(math.isfinite(v) for v in sim):
        return None
    if max(abs(a - b) for a, b in zip(seq, sim)) > 1e-6 * scale:
        return None
    return a1, a2


def discover_sequence_structure(
    sequence: list[int | float] | tuple[int | float, ...],
    *,
    sequence_name: str = "sequence",
    horizon: int = 4,
    source_pattern: DiscoveredPattern | None = None,
) -> SequenceDiscoveryReport:
    """Observation-only vs source-aware sequence pattern discovery with strict epistemic guards."""
    n = len(sequence)
    if n < 8:
        return SequenceDiscoveryReport(
            sequence_name=sequence_name,
            length=n,
            confidence_class=SequenceConfidenceClass.INSUFFICIENT_EVIDENCE,
            discovered_family="INSUFFICIENT_SAMPLE_LENGTH",
            formula_description="none (L < 8)",
            forecast_horizon=(),
            validation_mae=0.0,
            validation_max_abs_err=0.0,
            source_aware_verified=False,
            rejection_reason="SAMPLE_LENGTH_BELOW_MINIMUM_IDENTIFIABILITY_THRESHOLD",
        )

    is_int_seq = all(isinstance(x, int) or (isinstance(x, float) and x.is_integer()) for x in sequence)
    split = max(6, min(n - 2, (3 * n) // 4))
    val_actual = [float(x) for x in sequence[split:]]
    has_source_proof = (
        source_pattern is not None
        and source_pattern.verification_status == DiscoveryStatus.PROVED_EXACT
    )
    exact_conf = (
        SequenceConfidenceClass.EXACT_PROVEN
        if has_source_proof
        else SequenceConfidenceClass.APPROXIMATE_FORECAST
    )

    if is_int_seq:
        int_seq = [int(round(float(x))) for x in sequence]
        train_int = int_seq[:split]

        # 1. Check polynomial finite difference on train_int
        poly_coeffs = _fit_finite_diff_binom(train_int, max_deg=6)
        if poly_coeffs is not None:
            val_preds = [float(_eval_binom_poly(poly_coeffs, k)) for k in range(split, n)]
            errs = [abs(a - p) for a, p in zip(val_actual, val_preds)]
            max_err = max(errs, default=0.0)
            mae = sum(errs) / max(1, len(errs))
            if max_err == 0.0:
                fut = tuple(float(_eval_binom_poly(poly_coeffs, k)) for k in range(n, n + horizon))
                terms_s = " + ".join(f"{c}*C(k,{j})" for j, c in enumerate(poly_coeffs) if c != 0) or "0"
                return SequenceDiscoveryReport(
                    sequence_name=sequence_name,
                    length=n,
                    confidence_class=exact_conf,
                    discovered_family="POLYNOMIAL_FINITE_DIFFERENCE",
                    formula_description=f"P(k) = {terms_s}",
                    forecast_horizon=fut,
                    validation_mae=0.0,
                    validation_max_abs_err=0.0,
                    source_aware_verified=has_source_proof,
                )
            return SequenceDiscoveryReport(
                sequence_name=sequence_name,
                length=n,
                confidence_class=SequenceConfidenceClass.REJECTED,
                discovered_family="FALSIFIED_POLYNOMIAL_PREFIX_SPOOF",
                formula_description="prefix polynomial falsified on held-out validation tail",
                forecast_horizon=(),
                validation_mae=mae,
                validation_max_abs_err=max_err,
                source_aware_verified=False,
                rejection_reason="FALSIFIED_ON_HELD_OUT_VALIDATION_PREFIX_SPOOF",
            )

        # Check if an earlier sub-prefix of train_int looked polynomial but broke inside train_int
        if split >= 9:
            sub_coeffs = _fit_finite_diff_binom(train_int[: max(6, split - 2)], max_deg=4)
            if sub_coeffs is not None:
                tail_errs = [
                    abs(int_seq[k] - _eval_binom_poly(sub_coeffs, k))
                    for k in range(max(6, split - 2), n)
                ]
                if max(tail_errs, default=0) > 0:
                    return SequenceDiscoveryReport(
                        sequence_name=sequence_name,
                        length=n,
                        confidence_class=SequenceConfidenceClass.REJECTED,
                        discovered_family="FALSIFIED_POLYNOMIAL_PREFIX_SPOOF",
                        formula_description="prefix polynomial falsified on late training/validation tail",
                        forecast_horizon=(),
                        validation_mae=float(sum(tail_errs) / len(tail_errs)),
                        validation_max_abs_err=float(max(tail_errs)),
                        source_aware_verified=False,
                        rejection_reason="FALSIFIED_ON_HELD_OUT_VALIDATION_PREFIX_SPOOF",
                    )

        # 2. Parity / generalized residue-class quasi-polynomial (m in 2..16)
        falsified_quasi: SequenceDiscoveryReport | None = None
        for q_mod in range(2, 17):
            coset_trains = [train_int[r::q_mod] for r in range(q_mod)]
            if any(len(ct) < 4 for ct in coset_trains):
                continue
            coset_coeffs = [_fit_finite_diff_binom(ct, max_deg=4) for ct in coset_trains]
            if not all(cc is not None for cc in coset_coeffs):
                continue

            def _eval_quasi_mod(k: int, _m: int = q_mod, _ccs: list[list[int]] = coset_coeffs) -> int:  # type: ignore[assignment]
                return _eval_binom_poly(_ccs[k % _m], k // _m)

            val_preds = [float(_eval_quasi_mod(k)) for k in range(split, n)]
            errs = [abs(a - p) for a, p in zip(val_actual, val_preds)]
            max_err = max(errs, default=1.0)
            mae = sum(errs) / max(1, len(errs))
            if max_err == 0.0:
                fut = tuple(float(_eval_quasi_mod(k)) for k in range(n, n + horizon))
                if q_mod == 2:
                    return SequenceDiscoveryReport(
                        sequence_name=sequence_name,
                        length=n,
                        confidence_class=exact_conf,
                        discovered_family="QUASI_POLYNOMIAL_PARITY",
                        formula_description=f"Q_even(m)={coset_coeffs[0]}, Q_odd(m)={coset_coeffs[1]}",
                        forecast_horizon=fut,
                        validation_mae=0.0,
                        validation_max_abs_err=0.0,
                        source_aware_verified=has_source_proof,
                    )
                return SequenceDiscoveryReport(
                    sequence_name=sequence_name,
                    length=n,
                    confidence_class=exact_conf,
                    discovered_family=f"QUASI_POLYNOMIAL_MOD_{q_mod}",
                    formula_description=f"Q_mod{q_mod}(q,r) coset Newton bases={[cc for cc in coset_coeffs]}",
                    forecast_horizon=fut,
                    validation_mae=0.0,
                    validation_max_abs_err=0.0,
                    source_aware_verified=has_source_proof,
                )
            if falsified_quasi is None:
                falsified_quasi = SequenceDiscoveryReport(
                    sequence_name=sequence_name,
                    length=n,
                    confidence_class=SequenceConfidenceClass.REJECTED,
                    discovered_family=f"FALSIFIED_QUASI_POLYNOMIAL_MOD_{q_mod}_PREFIX_SPOOF",
                    formula_description=f"mod-{q_mod} quasi-polynomial falsified on held-out validation tail",
                    forecast_horizon=(),
                    validation_mae=mae,
                    validation_max_abs_err=max_err,
                    source_aware_verified=False,
                    rejection_reason="FALSIFIED_ON_HELD_OUT_VALIDATION_PREFIX_SPOOF",
                )
        if falsified_quasi is not None:
            return falsified_quasi

        # 3. Periodic orbit check (period 1 <= p <= split // 3)
        for p in range(1, split // 3 + 1):
            if train_int[split - 2 * p : split - p] == train_int[split - p : split]:
                val_preds = [float(train_int[split - p + ((k - split) % p)]) for k in range(split, n)]
                errs = [abs(a - p_v) for a, p_v in zip(val_actual, val_preds)]
                if max(errs, default=1.0) == 0.0:
                    fut = tuple(float(train_int[split - p + ((k - split) % p)]) for k in range(n, n + horizon))
                    return SequenceDiscoveryReport(
                        sequence_name=sequence_name,
                        length=n,
                        confidence_class=exact_conf,
                        discovered_family="PERIODIC_ORBIT",
                        formula_description=f"s[k + {p}] = s[k]",
                        forecast_horizon=fut,
                        validation_mae=0.0,
                        validation_max_abs_err=0.0,
                        source_aware_verified=has_source_proof,
                    )

        # 4. Exact rational linear recurrence (Hankel / Berlekamp-Massey over Q)
        rec_coeffs = _fit_exact_linear_recurrence(train_int, max_order=4)
        if rec_coeffs is not None:
            r_ord = len(rec_coeffs)
            sim = [Fraction(v) for v in train_int]
            for _ in range(split, n + horizon):
                nxt = sum(rec_coeffs[j - 1] * sim[-j] for j in range(1, r_ord + 1))
                sim.append(nxt)
            val_preds = [float(sim[k]) for k in range(split, n)]
            errs = [abs(a - p_v) for a, p_v in zip(val_actual, val_preds)]
            if max(errs, default=1.0) < 1e-9:
                fut = tuple(float(sim[k]) for k in range(n, n + horizon))
                c_str = ", ".join(str(c) for c in rec_coeffs)
                return SequenceDiscoveryReport(
                    sequence_name=sequence_name,
                    length=n,
                    confidence_class=exact_conf,
                    discovered_family="LINEAR_RECURRENCE",
                    formula_description=f"order-{r_ord} linear recurrence coeffs=[{c_str}]",
                    forecast_horizon=fut,
                    validation_mae=0.0,
                    validation_max_abs_err=0.0,
                    source_aware_verified=has_source_proof,
                )
    else:
        flt_seq = [float(x) for x in sequence]
        if all(math.isfinite(x) for x in flt_seq):
            train_flt = flt_seq[:split]
            scale = max(1.0, max(abs(x) for x in flt_seq))
            val_tol = 1e-5 * scale

            geom = _fit_geometric_relaxation(train_flt)
            if geom is not None:
                x_inf, amp, rho = geom
                try:
                    val_preds = [x_inf + amp * (rho**k) for k in range(split, n)]
                    fut = tuple(float(x_inf + amp * (rho**k)) for k in range(n, n + horizon))
                    valid_numbers = all(math.isfinite(v) for v in val_preds) and all(math.isfinite(v) for v in fut)
                except OverflowError:
                    valid_numbers = False
                    val_preds = []
                    fut = ()
                if valid_numbers:
                    errs = [abs(a - p) for a, p in zip(val_actual, val_preds)]
                    max_err = max(errs, default=0.0)
                    mae = sum(errs) / max(1, len(errs))
                    if max_err <= val_tol:
                        return SequenceDiscoveryReport(
                            sequence_name=sequence_name,
                            length=n,
                            confidence_class=exact_conf,
                            discovered_family="CONTINUOUS_GEOMETRIC_RELAXATION",
                            formula_description=f"x(k) = {x_inf:.8g} + ({amp:.8g}) * ({rho:.8g})^k",
                            forecast_horizon=fut,
                            validation_mae=mae,
                            validation_max_abs_err=max_err,
                            source_aware_verified=has_source_proof,
                        )
                    return SequenceDiscoveryReport(
                        sequence_name=sequence_name,
                        length=n,
                        confidence_class=SequenceConfidenceClass.REJECTED,
                        discovered_family="FALSIFIED_GEOMETRIC_PREFIX_SPOOF",
                        formula_description="continuous geometric law falsified on held-out validation tail",
                        forecast_horizon=(),
                        validation_mae=mae,
                        validation_max_abs_err=max_err,
                        source_aware_verified=False,
                        rejection_reason="FALSIFIED_ON_HELD_OUT_VALIDATION_PREFIX_SPOOF",
                    )

            rec2 = _fit_continuous_order2_recurrence(train_flt)
            if rec2 is not None:
                a1, a2 = rec2
                sim = list(train_flt)
                valid_rec = True
                try:
                    for _ in range(split, n + horizon):
                        nxt = a1 * sim[-1] + a2 * sim[-2]
                        if not math.isfinite(nxt):
                            valid_rec = False
                            break
                        sim.append(nxt)
                except OverflowError:
                    valid_rec = False
                if valid_rec:
                    val_preds = sim[split:n]
                    errs = [abs(a - p) for a, p in zip(val_actual, val_preds)]
                    max_err = max(errs, default=0.0)
                    mae = sum(errs) / max(1, len(errs))
                    if max_err <= val_tol:
                        return SequenceDiscoveryReport(
                            sequence_name=sequence_name,
                            length=n,
                            confidence_class=exact_conf,
                            discovered_family="CONTINUOUS_LINEAR_RECURRENCE_O2",
                            formula_description=f"x(k) = {a1:.8g}*x(k-1) + ({a2:.8g})*x(k-2)",
                            forecast_horizon=tuple(float(v) for v in sim[n : n + horizon]),
                            validation_mae=mae,
                            validation_max_abs_err=max_err,
                            source_aware_verified=has_source_proof,
                        )
                    return SequenceDiscoveryReport(
                        sequence_name=sequence_name,
                        length=n,
                        confidence_class=SequenceConfidenceClass.REJECTED,
                        discovered_family="FALSIFIED_CONTINUOUS_RECURRENCE_PREFIX_SPOOF",
                        formula_description="continuous order-2 recurrence falsified on held-out validation tail",
                        forecast_horizon=(),
                        validation_mae=mae,
                        validation_max_abs_err=max_err,
                        source_aware_verified=False,
                        rejection_reason="FALSIFIED_ON_HELD_OUT_VALIDATION_PREFIX_SPOOF",
                    )

    return SequenceDiscoveryReport(
        sequence_name=sequence_name,
        length=n,
        confidence_class=SequenceConfidenceClass.UNIDENTIFIABLE,
        discovered_family="CHAOTIC_OR_HIGH_ENTROPY",
        formula_description="no closed-form algebraic or periodic structure generalized to validation split",
        forecast_horizon=(),
        validation_mae=0.0,
        validation_max_abs_err=0.0,
        source_aware_verified=False,
        rejection_reason="NO_VALIDATED_ALGEBRAIC_OR_PERIODIC_LAW",
    )
