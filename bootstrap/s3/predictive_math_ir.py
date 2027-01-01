"""Verifiable Mathematical Optimization IR (MathOptIR) for S3 Predictive Compute V4.

Provides a first-class, hashable, domain-aware optimization plan representation:
  - STATE_VECTOR          (ordered loop state variables, roles, and storage types)
  - TRANSITION_OPERATOR   (symbolic ParamExpr matrix A and bias vector b, dimension k)
  - ARITHMETIC_DOMAIN     (strict mathematical/checked/modular/GF2/F64 domain separation)
  - INITIAL_STATE         (entry ParamExpr values reaching loop preheader)
  - ITERATION_COUNT       (induction variable, initial/bound ParamExprs, step, inclusivity)
  - PRECONDITIONS         (static and runtime overflow/domain/truncation guards)
  - VERIFICATION_EVIDENCE (proof obligations, purity/alias witnesses, target lowering info)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


class ArithmeticDomain:
    """Canonical V2/V3/V4 arithmetic domain tags with strict semantic separation."""

    # V2/V3 names (preserved for backward compatibility)
    INT_UNBOUNDED = "INT_UNBOUNDED"
    I64_CHECKED = "I64_CHECKED"
    I64_WRAPPING = "I64_WRAPPING"
    MODULAR = "MODULAR"
    GF2 = "GF2"
    F64 = "F64"
    MIXED_OR_UNKNOWN = "MIXED_OR_UNKNOWN"

    # V4 strict domain classifications
    MATHEMATICAL_INTEGER = "MATHEMATICAL_INTEGER"
    SIGNED_I64_CHECKED = "SIGNED_I64_CHECKED"
    UNSIGNED_FIXED_WIDTH = "UNSIGNED_FIXED_WIDTH"
    MODULAR_ARITHMETIC = "MODULAR_ARITHMETIC"
    STRICT_F64 = "STRICT_F64"
    RELAXED_F64 = "RELAXED_F64"


_CANONICAL_DOMAIN_MAP: dict[str, str] = {
    ArithmeticDomain.INT_UNBOUNDED: ArithmeticDomain.MATHEMATICAL_INTEGER,
    ArithmeticDomain.MATHEMATICAL_INTEGER: ArithmeticDomain.MATHEMATICAL_INTEGER,
    ArithmeticDomain.I64_CHECKED: ArithmeticDomain.SIGNED_I64_CHECKED,
    ArithmeticDomain.SIGNED_I64_CHECKED: ArithmeticDomain.SIGNED_I64_CHECKED,
    ArithmeticDomain.I64_WRAPPING: ArithmeticDomain.UNSIGNED_FIXED_WIDTH,
    ArithmeticDomain.UNSIGNED_FIXED_WIDTH: ArithmeticDomain.UNSIGNED_FIXED_WIDTH,
    ArithmeticDomain.MODULAR: ArithmeticDomain.MODULAR_ARITHMETIC,
    ArithmeticDomain.MODULAR_ARITHMETIC: ArithmeticDomain.MODULAR_ARITHMETIC,
    ArithmeticDomain.GF2: ArithmeticDomain.GF2,
    ArithmeticDomain.F64: ArithmeticDomain.STRICT_F64,
    ArithmeticDomain.STRICT_F64: ArithmeticDomain.STRICT_F64,
    ArithmeticDomain.RELAXED_F64: ArithmeticDomain.RELAXED_F64,
    ArithmeticDomain.MIXED_OR_UNKNOWN: ArithmeticDomain.MIXED_OR_UNKNOWN,
}


def canonicalize_arithmetic_domain(domain: str, *, allow_fp_reassociation: bool = False) -> str:
    """Normalize a legacy or V4 domain tag into its strict V4 domain identifier."""
    if domain in (ArithmeticDomain.F64, ArithmeticDomain.STRICT_F64) and allow_fp_reassociation:
        return ArithmeticDomain.RELAXED_F64
    return _CANONICAL_DOMAIN_MAP.get(domain, ArithmeticDomain.MIXED_OR_UNKNOWN)


@dataclass(frozen=True, slots=True)
class ParamExpr:
    """Exact integer linear expression over function parameters: const + sum(c_p * param_p)."""

    const: int = 0
    param_coeffs: tuple[tuple[int, int], ...] = ()

    @staticmethod
    def from_const(value: int) -> "ParamExpr":
        return ParamExpr(const=int(value), param_coeffs=())

    @staticmethod
    def from_param(param_reg: int) -> "ParamExpr":
        return ParamExpr(const=0, param_coeffs=((int(param_reg), 1),))

    def is_constant(self) -> bool:
        return len(self.param_coeffs) == 0

    def as_dict(self) -> dict[int, int]:
        return dict(self.param_coeffs)

    def add(self, other: "ParamExpr") -> "ParamExpr":
        merged = dict(self.param_coeffs)
        for k, v in other.param_coeffs:
            nv = merged.get(k, 0) + v
            if nv == 0:
                merged.pop(k, None)
            else:
                merged[k] = nv
        return ParamExpr(
            const=self.const + other.const,
            param_coeffs=tuple(sorted(merged.items())),
        )

    def neg(self) -> "ParamExpr":
        return ParamExpr(
            const=-self.const,
            param_coeffs=tuple((k, -v) for k, v in self.param_coeffs),
        )

    def sub(self, other: "ParamExpr") -> "ParamExpr":
        return self.add(other.neg())

    def scale_int(self, factor: int) -> "ParamExpr":
        if factor == 0:
            return ParamExpr(0, ())
        return ParamExpr(
            const=self.const * factor,
            param_coeffs=tuple((k, v * factor) for k, v in self.param_coeffs),
        )

    def evaluate(self, param_values: dict[int, int]) -> int:
        total = self.const
        for reg, coeff in self.param_coeffs:
            total += coeff * param_values[reg]
        return total

    def to_dict(self, param_names: dict[int, str] | None = None) -> dict[str, Any]:
        names = param_names or {}
        return {
            "const": self.const,
            "param_coeffs": {names.get(r, f"r{r}"): c for r, c in self.param_coeffs},
            "param_reg_coeffs": {str(r): c for r, c in self.param_coeffs},
        }


@dataclass(frozen=True, slots=True)
class StateVariableSpec:
    """One slot in the MathOptIR state vector."""

    memory_index: int
    name: str
    ir_type: str = "i64"
    role: str = "recurrence_state"  # recurrence_state | unreduced_induction_state

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_index": self.memory_index,
            "name": self.name,
            "ir_type": self.ir_type,
            "role": self.role,
        }


@dataclass(frozen=True, slots=True)
class TransitionOperatorSpec:
    """Symbolic affine transition x_{t+1} = A x_t + b (with optional per-step mod m)."""

    dimension: int
    matrix: tuple[tuple[ParamExpr, ...], ...]
    bias: tuple[ParamExpr, ...]
    operator_kind: str = "AFFINE_MATRIX"  # SCALAR_AFFINE | FIBONACCI_DOUBLING | COMPANION_KXK | AFFINE_MATRIX
    specialization: str | None = None
    modular: bool = False
    modulus_expr: ParamExpr | None = None
    has_unreduced_induction_row: bool = False
    unreduced_induction_state_index: int | None = None

    def to_dict(self, param_names: dict[int, str] | None = None) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "matrix": [
                [cell.to_dict(param_names) for cell in row]
                for row in self.matrix
            ],
            "bias": [expr.to_dict(param_names) for expr in self.bias],
            "operator_kind": self.operator_kind,
            "specialization": self.specialization,
            "modular": self.modular,
            "modulus_expr": self.modulus_expr.to_dict(param_names) if self.modulus_expr is not None else None,
            "has_unreduced_induction_row": self.has_unreduced_induction_row,
            "unreduced_induction_state_index": self.unreduced_induction_state_index,
        }


@dataclass(frozen=True, slots=True)
class ArithmeticDomainSpec:
    """Strict arithmetic domain specification binding lowered execution to source semantics."""

    domain: str
    canonical_domain: str
    overflow_semantics: str
    modulus_expr: ParamExpr | None = None
    truncation_toward_zero_guarded: bool = True
    allows_fp_reassociation: bool = False

    def to_dict(self, param_names: dict[int, str] | None = None) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "canonical_domain": self.canonical_domain,
            "overflow_semantics": self.overflow_semantics,
            "modulus_expr": self.modulus_expr.to_dict(param_names) if self.modulus_expr is not None else None,
            "truncation_toward_zero_guarded": self.truncation_toward_zero_guarded,
            "allows_fp_reassociation": self.allows_fp_reassociation,
        }


@dataclass(frozen=True, slots=True)
class InitialStateSpec:
    """Initial ParamExprs reaching the loop header."""

    exprs: tuple[ParamExpr, ...]

    def to_dict(self, param_names: dict[int, str] | None = None) -> dict[str, Any]:
        return {
            "exprs": [expr.to_dict(param_names) for expr in self.exprs],
        }


@dataclass(frozen=True, slots=True)
class IterationCountSpec:
    """Closed-form iteration count metadata extracted from header condition and induction update."""

    induction_memory: int
    initial_expr: ParamExpr
    bound_expr: ParamExpr
    step: int
    inclusive: bool
    formula: str
    loop_kind: str = "while"  # while | for

    def to_dict(self, param_names: dict[int, str] | None = None) -> dict[str, Any]:
        return {
            "induction_memory": self.induction_memory,
            "initial_expr": self.initial_expr.to_dict(param_names),
            "bound_expr": self.bound_expr.to_dict(param_names),
            "step": self.step,
            "inclusive": self.inclusive,
            "formula": self.formula,
            "loop_kind": self.loop_kind,
        }


@dataclass(frozen=True, slots=True)
class PreconditionSpec:
    """One verified static or runtime-enforced safety precondition."""

    code: str
    description: str
    runtime_guarded: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "description": self.description,
            "runtime_guarded": self.runtime_guarded,
        }


@dataclass(frozen=True, slots=True)
class VerificationEvidenceSpec:
    """Proof obligations, alias/purity summary, output projection, and verification binding."""

    obligations_required: tuple[str, ...]
    pure: bool
    alias_free: bool
    alias_pairs_checked: int
    output_memories: tuple[int, ...] = ()
    output_state_indices: tuple[int | None, ...] = ()
    lowering_strategy: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "obligations_required": list(self.obligations_required),
            "pure": self.pure,
            "alias_free": self.alias_free,
            "alias_pairs_checked": self.alias_pairs_checked,
            "output_memories": list(self.output_memories),
            "output_state_indices": list(self.output_state_indices),
            "lowering_strategy": self.lowering_strategy,
        }


@dataclass(frozen=True)
class MathematicalOptimizationPlan:
    """Complete verifiable MathOptIR object connecting recognition, proofs, and lowering."""

    function_name: str
    loop_header: str
    pattern_class: str
    state_vector: tuple[StateVariableSpec, ...]
    transition_operator: TransitionOperatorSpec
    arithmetic_domain: ArithmeticDomainSpec
    initial_state: InitialStateSpec
    iteration_count: IterationCountSpec
    preconditions: tuple[PreconditionSpec, ...]
    verification_evidence: VerificationEvidenceSpec
    param_register_names: dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        names = self.param_register_names
        return {
            "math_opt_ir_version": "s3-math-opt-ir-v4",
            "function_name": self.function_name,
            "loop_header": self.loop_header,
            "pattern_class": self.pattern_class,
            "STATE_VECTOR": [s.to_dict() for s in self.state_vector],
            "TRANSITION_OPERATOR": self.transition_operator.to_dict(names),
            "ARITHMETIC_DOMAIN": self.arithmetic_domain.to_dict(names),
            "INITIAL_STATE": self.initial_state.to_dict(names),
            "ITERATION_COUNT": self.iteration_count.to_dict(names),
            "PRECONDITIONS": [p.to_dict() for p in self.preconditions],
            "VERIFICATION_EVIDENCE": self.verification_evidence.to_dict(),
        }

    def plan_sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


MathOptIR = MathematicalOptimizationPlan


def _infer_lowering_strategy(
    *,
    d: int,
    specialization: str | None,
    modulus_expr: ParamExpr | None,
    has_unreduced_induction: bool,
) -> str:
    if specialization == "FIBONACCI_FAST_DOUBLING":
        return "FIBONACCI_FAST_DOUBLING_MOD" if modulus_expr is not None else "FIBONACCI_FAST_DOUBLING_CHECKED"
    if d == 1 and modulus_expr is not None:
        return "SCALAR_MODULAR_AFFINE_BINARY_EXP"
    if d == 1 and modulus_expr is None:
        return "SCALAR_UNMODULAR_AFFINE"
    if modulus_expr is not None:
        if has_unreduced_induction:
            return f"MODULAR_{d}X{d}_AFFINE_WITH_INDUCTION_MATPOW"
        if d == 2:
            return "MODULAR_2X2_AFFINE_MATPOW"
        return f"MODULAR_{d}X{d}_GENERAL_MATPOW"
    if d == 2:
        return "TRIANGULAR_2X2_CLOSED_FORM"
    return "INTERPRETED_OR_FALLBACK"


def build_math_opt_plan(
    *,
    function_name: str,
    loop_header: str,
    pattern_class: str,
    state_memories: tuple[int, ...],
    state_types: tuple[str, ...],
    transition_matrix: tuple[tuple[ParamExpr, ...], ...],
    affine_bias: tuple[ParamExpr, ...],
    initial_state_exprs: tuple[ParamExpr, ...],
    induction_memory: int,
    induction_initial_expr: ParamExpr,
    trip_count_bound_expr: ParamExpr,
    induction_step: int,
    trip_count_inclusive: bool,
    iteration_count_formula: str,
    arithmetic_domain: str,
    overflow_semantics: str,
    modulus_expr: ParamExpr | None,
    specialization: str | None,
    proof_obligations_required: tuple[str, ...],
    alias_pairs_checked: int,
    output_memories: tuple[int, ...],
    output_state_indices: tuple[int | None, ...],
    param_register_names: dict[int, str],
    unreduced_induction_state_index: int | None = None,
    loop_kind: str = "while",
) -> MathematicalOptimizationPlan:
    d = len(state_memories)
    state_specs = tuple(
        StateVariableSpec(
            memory_index=mem,
            name=f"m{mem}",
            ir_type=ty,
            role=(
                "unreduced_induction_state"
                if (unreduced_induction_state_index is not None and idx == unreduced_induction_state_index)
                else "recurrence_state"
            ),
        )
        for idx, (mem, ty) in enumerate(zip(state_memories, state_types, strict=True))
    )

    if specialization == "FIBONACCI_FAST_DOUBLING":
        op_kind = "FIBONACCI_DOUBLING"
    elif d == 1:
        op_kind = "SCALAR_AFFINE"
    elif specialization == "COMPANION_KXK":
        op_kind = f"COMPANION_{d}X{d}"
    else:
        op_kind = f"AFFINE_MATRIX_{d}X{d}"

    has_unred_ind = unreduced_induction_state_index is not None
    trans_op = TransitionOperatorSpec(
        dimension=d,
        matrix=transition_matrix,
        bias=affine_bias,
        operator_kind=op_kind,
        specialization=specialization,
        modular=modulus_expr is not None,
        modulus_expr=modulus_expr,
        has_unreduced_induction_row=has_unred_ind,
        unreduced_induction_state_index=unreduced_induction_state_index,
    )

    canon_dom = canonicalize_arithmetic_domain(arithmetic_domain, allow_fp_reassociation=False)
    dom_spec = ArithmeticDomainSpec(
        domain=arithmetic_domain,
        canonical_domain=canon_dom,
        overflow_semantics=overflow_semantics,
        modulus_expr=modulus_expr,
        truncation_toward_zero_guarded=True,
        allows_fp_reassociation=False,
    )

    iter_spec = IterationCountSpec(
        induction_memory=induction_memory,
        initial_expr=induction_initial_expr,
        bound_expr=trip_count_bound_expr,
        step=induction_step,
        inclusive=trip_count_inclusive,
        formula=iteration_count_formula,
        loop_kind=loop_kind,
    )

    preconditions: list[PreconditionSpec] = [
        PreconditionSpec("TRIP_COUNT_GE_CUTOFF", "Execute original loop if T < small_t_cutoff or T == 0", True),
        PreconditionSpec("NO_STEP_COUNT_OVERFLOW", "Ensure bound - i0 and i0 + T*step fit signed i64", True),
    ]
    if modulus_expr is not None:
        preconditions.extend([
            PreconditionSpec("POSITIVE_BOUNDED_MODULUS", "Require 0 < m <= SAFE_PEASANT_LIMIT", True),
            PreconditionSpec("NONNEGATIVE_TRUNCATION_PARITY", "Require all A_ij, b_i, x0_i >= 0 so S3 '/' matches Euclidean mod", True),
            PreconditionSpec("NO_MODULAR_NUMERATOR_OVERFLOW", "Ensure worst-case unreduced numerator <= I64_MAX at every step", True),
        ])
        if has_unred_ind:
            preconditions.append(
                PreconditionSpec("UNREDUCED_INDUCTION_RANGE", "Require i0 >= 0 and max i_t fits modular numerator bound", True)
            )
    else:
        preconditions.append(
            PreconditionSpec("NO_CHECKED_I64_OVERFLOW", "Ensure closed form and all intermediate products fit [I64_MIN, I64_MAX]", True)
        )

    strategy = _infer_lowering_strategy(
        d=d,
        specialization=specialization,
        modulus_expr=modulus_expr,
        has_unreduced_induction=has_unred_ind,
    )
    evid_spec = VerificationEvidenceSpec(
        obligations_required=proof_obligations_required,
        pure=True,
        alias_free=True,
        alias_pairs_checked=alias_pairs_checked,
        output_memories=output_memories,
        output_state_indices=output_state_indices,
        lowering_strategy=strategy,
    )

    return MathematicalOptimizationPlan(
        function_name=function_name,
        loop_header=loop_header,
        pattern_class=pattern_class,
        state_vector=state_specs,
        transition_operator=trans_op,
        arithmetic_domain=dom_spec,
        initial_state=InitialStateSpec(exprs=initial_state_exprs),
        iteration_count=iter_spec,
        preconditions=tuple(preconditions),
        verification_evidence=evid_spec,
        param_register_names=param_register_names,
    )

