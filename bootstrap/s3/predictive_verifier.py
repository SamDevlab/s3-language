"""Proof Obligation Engine & Independent Verifier for S3 Predictive Compute V2.

Strictly separates formal/algebraic correctness under declared assumptions
from empirical fits and exhaustively checked finite domains. Performs
pure-Python symbolic verification, signed i64 overflow/interval verification,
and differential probing against S3's unmodified IR interpreter (execute_ir).

Note: Local environment checks confirmed Z3 Python bindings are absent; all
formal checks here use exact rational/integer symbolic analysis, interval
bounds, exhaustive enumeration, and differential IR execution.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Sequence

from .ir import IRFunction, IRModule
from .ir_emulator import IRExecutionError, execute_ir
from .numeric import I64_MAX, I64_MIN, NumericError
from .predictive_math_ir import canonicalize_arithmetic_domain
from .predictive_recognizer import ArithmeticDomain, ParamExpr, RecognizerResult

COMPILER_VERSION = "s3-v3-autonomous-0.6"
CHECKER_VERSION = "s3-proof-checker-v3.0"


class CorrectnessClass:
    MACHINE_CHECKED_FORMAL_PROOF = "MACHINE_CHECKED_FORMAL_PROOF"
    MATHEMATICAL_PROOF_WITH_ASSUMPTIONS = "MATHEMATICAL_PROOF_WITH_ASSUMPTIONS"
    EXHAUSTIVE_FINITE_VERIFICATION = "EXHAUSTIVE_FINITE_VERIFICATION"
    STATIC_PRECONDITIONS_VERIFIED = "STATIC_PRECONDITIONS_VERIFIED"
    DIFFERENTIAL_TESTED = "DIFFERENTIAL_TESTED"
    EMPIRICALLY_SUPPORTED = "EMPIRICALLY_SUPPORTED"
    UNVERIFIED = "UNVERIFIED"
    COUNTEREXAMPLE_FOUND = "COUNTEREXAMPLE_FOUND"
    REJECTED = "REJECTED"


SAFE_TO_ACCELERATE_CLASSES = frozenset({
    CorrectnessClass.MACHINE_CHECKED_FORMAL_PROOF,
    CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS,
    CorrectnessClass.EXHAUSTIVE_FINITE_VERIFICATION,
})
GUARDED_IR_ACCELERATE_CLASSES = SAFE_TO_ACCELERATE_CLASSES | frozenset({
    CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED,
})


def hash_source(source_text: str | None) -> str:
    """Compute canonical SHA-256 hash of S3 source text when available."""
    if source_text is None:
        return "NO_SOURCE_TEXT"
    return hashlib.sha256(source_text.encode("utf-8")).hexdigest()


def hash_ir_function(fn: IRFunction) -> str:
    """Compute deterministic SHA-256 fingerprint of an IRFunction AST/CFG."""
    payload = fn.to_dict()
    payload["exported"] = bool(fn.exported)
    payload["external"] = bool(fn.external)
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class ProofObligation:
    """One atomic verification obligation attached to a TransformationCertificate."""

    name: str
    family: str
    status: str  # "PROVED" | "ASSUMPTION_REQUIRED" | "EXHAUSTIVE_VERIFIED" | "STATIC_GUARDED" | "FAILED" | "NOT_CHECKED"
    checker_method: str
    assumption: str | None = None
    witness: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "status": self.status,
            "checker_method": self.checker_method,
            "assumption": self.assumption,
            "witness": self.witness,
        }


@dataclass(frozen=True, slots=True)
class TransformationCertificate:
    """Artifact-bound verification certificate governing opt-in predictive acceleration."""

    certificate_id: str
    method_used: str
    correctness_class: str
    known_literature_basis: str
    novelty_classification: str
    arithmetic_domain: str
    obligations: tuple[ProofObligation, ...] = ()
    assumptions: tuple[str, ...] = ()
    verification_scope: str = ""
    counterexample: dict[str, Any] | None = None
    details: dict[str, Any] = field(default_factory=dict)
    source_sha: str = "NO_SOURCE_TEXT"
    source_ir_sha: str = ""
    target_ir_sha: str = "UNMODIFIED_INTERPRETED"
    compiler_version: str = COMPILER_VERSION
    transformation_id: str = ""
    preconditions: tuple[str, ...] = ()
    checker_version: str = CHECKER_VERSION
    checker_result: str = "UNCHECKED"

    def allows_execution(
        self,
        *,
        allow_empirical: bool = False,
        allow_static_guarded: bool = False,
    ) -> bool:
        if self.correctness_class in SAFE_TO_ACCELERATE_CLASSES:
            return True
        if allow_static_guarded and self.correctness_class == CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED:
            return True
        if allow_empirical and self.correctness_class == CorrectnessClass.EMPIRICALLY_SUPPORTED:
            return True
        return False

    def to_dict(self) -> dict[str, Any]:
        obligations_serialized = [o.to_dict() for o in self.obligations]
        return {
            "certificate_id": self.certificate_id,
            "method_used": self.method_used,
            "correctness_class": self.correctness_class,
            "known_literature_basis": self.known_literature_basis,
            "novelty_classification": self.novelty_classification,
            "arithmetic_domain": self.arithmetic_domain,
            "obligations": obligations_serialized,
            "assumptions": list(self.assumptions),
            "verification_scope": self.verification_scope,
            "counterexample": self.counterexample,
            "details": self.details,
            "source_sha": self.source_sha,
            "source_ir_sha": self.source_ir_sha,
            "target_ir_sha": self.target_ir_sha,
            "compiler_version": self.compiler_version,
            "transformation_id": self.transformation_id,
            "preconditions": list(self.preconditions),
            "checker_version": self.checker_version,
            "checker_result": self.checker_result,
            "CERTIFICATE_ID": self.certificate_id,
            "SOURCE_SHA": self.source_sha,
            "SOURCE_IR_SHA": self.source_ir_sha,
            "TARGET_IR_SHA": self.target_ir_sha,
            "SOURCE_IR_HASH": self.source_ir_sha,
            "TARGET_IR_HASH": self.target_ir_sha,
            "COMPILER_VERSION": self.compiler_version,
            "TRANSFORMATION_ID": self.transformation_id,
            "TRANSFORMATION_IDENTIFIER": self.transformation_id,
            "ARITHMETIC_DOMAIN": self.arithmetic_domain,
            "PRECONDITIONS": list(self.preconditions),
            "OVERFLOW_POLICY": self.details.get(
                "overflow_policy",
                "SIGNED_I64_CHECKED_WITH_ORIGINAL_LOOP_FALLBACK"
                if "fallback" in " ".join(self.assumptions).lower() or self.assumptions
                else "CHECKED_DOMAIN",
            ),
            "PROOF_OBLIGATIONS": obligations_serialized,
            "VERIFICATION_METHOD": self.details.get("verification_method", self.method_used),
            "CHECKER_VERSION": self.checker_version,
            "CHECKER_RESULT": self.checker_result,
            "VERIFICATION_STATUS": self.checker_result,
            "FALLBACK_STATUS": self.details.get(
                "fallback_status",
                "ORIGINAL_LOOP_FALLBACK_ACTIVE" if self.allows_execution(allow_static_guarded=True) else "REJECTED_USE_ORIGINAL_LOOP",
            ),
            "COUNTEREXAMPLE": self.counterexample,
            "CORRECTNESS_CLASS": self.correctness_class,
        }


def make_certificate_id(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def fast_doubling_fib(n: int, mod: int | None = None) -> tuple[int, int]:
    """Return exact (F(n), F(n+1)) in O(log n) using 3 multiplies per bit."""
    if n < 0:
        raise ValueError("Fibonacci index must be non-negative")
    a, b = 0, 1
    for bit_idx in range(n.bit_length() - 1, -1, -1):
        two_b_minus_a = 2 * b - a
        c = a * two_b_minus_a
        d = a * a + b * b
        if mod is not None:
            c %= mod
            d %= mod
        if (n >> bit_idx) & 1:
            a = d
            b = c + d
            if mod is not None:
                b %= mod
        else:
            a, b = c, d
    return a, b


def eval_scalar_affine(a: int, b: int, x0: int, steps: int, mod: int | None = None) -> int:
    """Compute F^steps(x0) for x_{t+1} = a*x_t + b via divide-and-conquer exponentiation.

    Composes (a_1, b_1) after (a_2, b_2) as x -> a_1*(a_2*x + b_2) + b_1 = (a_1*a_2)*x + (a_1*b_2 + b_1).
    Works identically for all a in Z (including a=0, a=1, negative a) and mod m without division!
    """
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if steps == 0:
        return x0 if mod is None else (x0 % mod)

    res_a, res_b = 1, 0
    cur_a, cur_b = (a % mod, b % mod) if mod is not None else (a, b)
    rem = steps
    while rem > 0:
        if rem & 1:
            # res := cur o res
            res_b = cur_a * res_b + cur_b
            res_a = cur_a * res_a
            if mod is not None:
                res_a %= mod
                res_b %= mod
        rem >>= 1
        if rem > 0:
            cur_b = cur_a * cur_b + cur_b
            cur_a = cur_a * cur_a
            if mod is not None:
                cur_a %= mod
                cur_b %= mod
    ans = res_a * x0 + res_b
    return ans if mod is None else (ans % mod)


def _mat_mul_exact(a: list[list[int]], b: list[list[int]], mod: int | None) -> list[list[int]]:
    n = len(a)
    m = len(b[0])
    k_len = len(b)
    out = [[0] * m for _ in range(n)]
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for k in range(k_len):
            aik = ai[k]
            if aik == 0:
                continue
            bk = b[k]
            for j in range(m):
                oi[j] += aik * bk[j]
        if mod is not None:
            for j in range(m):
                oi[j] %= mod
    return out


def eval_affine_matrix(
    mat_a: list[list[int]],
    vec_b: list[int],
    x0: list[int],
    steps: int,
    mod: int | None = None,
) -> list[int]:
    """Evaluate x_T for x_{t+1} = A x_t + b (mod m optional) via O(d^3 log T) binary exponentiation."""
    d = len(x0)
    if steps == 0:
        return [v % mod if mod is not None else v for v in x0]
    if d == 1:
        val = eval_scalar_affine(mat_a[0][0], vec_b[0], x0[0], steps, mod=mod)
        return [val]

    # Augmented (d+1) x (d+1) matrix
    dim = d + 1
    aug = [[0] * dim for _ in range(dim)]
    for i in range(d):
        for j in range(d):
            v = mat_a[i][j]
            aug[i][j] = v % mod if mod is not None else v
        bv = vec_b[i]
        aug[i][d] = bv % mod if mod is not None else bv
    aug[d][d] = 1

    res = [[1 if i == j else 0 for j in range(dim)] for i in range(dim)]
    base = aug
    e = steps
    while e > 0:
        if e & 1:
            res = _mat_mul_exact(res, base, mod)
        e >>= 1
        if e > 0:
            base = _mat_mul_exact(base, base, mod)

    vec = [v % mod if mod is not None else v for v in x0] + [1]
    out: list[int] = []
    for i in range(d):
        acc = sum(res[i][j] * vec[j] for j in range(dim))
        out.append(acc % mod if mod is not None else acc)
    return out


def _compute_trip_count(i0: int, n_bound: int, step: int, inclusive: bool) -> int:
    diff = n_bound - i0
    if inclusive:
        if diff < 0:
            return 0
        return diff // step + 1
    if diff <= 0:
        return 0
    return (diff + step - 1) // step


def _single_bound_param_index(bound_expr: ParamExpr, param_registers: list[int]) -> int | None:
    """If trip_count_bound_expr is purely `1 * param_p + 0`, return arg index of param_p."""
    if bound_expr.const == 0 and len(bound_expr.param_coeffs) == 1:
        reg, coeff = bound_expr.param_coeffs[0]
        if coeff == 1 and reg in param_registers:
            return param_registers.index(reg)
    return None


def _check_i64_safety(
    mat_a: list[list[int]],
    vec_b: list[int],
    x0: list[int],
    steps: int,
    mod: int | None,
    *,
    unreduced_ind_idx: int | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Independently check signed 64-bit safety across all steps [0, steps]."""
    d = len(x0)
    # Every initial value must fit i64
    for idx, val in enumerate(x0):
        if not (I64_MIN <= val <= I64_MAX):
            return False, f"initial_state_{idx}_outside_i64", {"value": val}

    if mod is None and steps >= 1:
        for j, val in enumerate(x0):
            if val == I64_MIN and any(mat_a[i][j] < 0 for i in range(d)):
                return (
                    False,
                    "i64_min_negation_overflow_hazard",
                    {"state_index": j, "initial_value": I64_MIN, "steps": steps},
                )

    if mod is not None:
        if mod <= 0 or not (I64_MIN <= mod <= I64_MAX):
            return False, "invalid_or_nonpositive_modulus", {"modulus": mod}
        # In S3 IR `checked_i64_div` truncates toward zero.
        # Exact equivalence to Euclidean mod m across ALL steps requires:
        #   1) non-negative A, b, initial states (so numerators >= 0 at every step)
        #   2) maximum unreduced value <= I64_MAX (no overflow in A*x + b before division by m)
        nonneg = (
            all(v >= 0 for v in x0)
            and all(cell >= 0 for row in mat_a for cell in row)
            and all(bv >= 0 for bv in vec_b)
        )
        if not nonneg:
            return (
                False,
                "signed_negative_modular_truncation_hazard",
                {"note": "S3 i64 '/' truncates toward zero; negative operands can diverge from Euclidean mod"},
            )
        if unreduced_ind_idx is not None:
            i_step = vec_b[unreduced_ind_idx]
            if i_step <= 0 or x0[unreduced_ind_idx] + steps * i_step > I64_MAX:
                return False, "unreduced_induction_i64_overflow", {"i0": x0[unreduced_ind_idx], "steps": steps, "step": i_step}
            max_ind = x0[unreduced_ind_idx] + max(0, steps - 1) * i_step
            max_mod_state = max([mod - 1] + [v for idx, v in enumerate(x0) if idx != unreduced_ind_idx])
            for i in range(d):
                if i == unreduced_ind_idx:
                    continue
                worst_num = (
                    sum(
                        mat_a[i][j] * (max_ind if j == unreduced_ind_idx else max_mod_state)
                        for j in range(d)
                    )
                    + vec_b[i]
                )
                if worst_num > I64_MAX:
                    return (
                        False,
                        "modular_intermediate_i64_overflow",
                        {"row": i, "worst_numerator": worst_num, "i64_max": I64_MAX},
                    )
            return True, "modular_nonnegative_with_bounded_induction_i64", {"max_ind": max_ind, "max_mod": max_mod_state}

        max_state = max([mod - 1] + [v for v in x0])
        for i in range(d):
            worst_num = sum(mat_a[i][j] * max_state for j in range(d)) + vec_b[i]
            if worst_num > I64_MAX:
                return (
                    False,
                    "modular_intermediate_i64_overflow",
                    {"row": i, "worst_numerator": worst_num, "i64_max": I64_MAX},
                )
        return True, "modular_nonnegative_i64_interval_invariant", {"max_possible_state": max_state}

    # Unmodular I64_CHECKED: compute exact final state and check monotonicity/norm bounds
    final_vec = eval_affine_matrix(mat_a, vec_b, x0, steps, mod=None)
    for idx, val in enumerate(final_vec):
        if not (I64_MIN <= val <= I64_MAX):
            return (
                False,
                "signed_i64_overflow_at_target_T",
                {"component": idx, "target_steps": steps, "exact_bit_length": abs(val).bit_length()},
            )

    # Check non-negative monotonicity: if all A >= 0, b >= 0, x0 >= 0, then all intermediate x_t <= final x_T <= I64_MAX
    nonneg = (
        all(v >= 0 for v in x0)
        and all(cell >= 0 for row in mat_a for cell in row)
        and all(bv >= 0 for bv in vec_b)
    )
    if nonneg:
        # Also verify each partial product and addition term stays within I64_MAX
        for i in range(d):
            row_sum = sum(mat_a[i][j] * final_vec[j] for j in range(d)) + vec_b[i]
            if steps > 0:
                # Check penultimate step bound using final_vec or max(x0, prev)
                prev_vec = eval_affine_matrix(mat_a, vec_b, x0, steps - 1, mod=None)
                for j in range(d):
                    prod = mat_a[i][j] * prev_vec[j]
                    if not (I64_MIN <= prod <= I64_MAX):
                        return False, "signed_i64_intermediate_mul_overflow", {"product_bit_len": prod.bit_length()}
        return True, "monotone_nonnegative_i64_interval_proved", {"final_max": max(final_vec)}

    # General signed small-step or oscillatory check: simulate if steps <= 256, else compute matrix l_inf growth bound
    if steps <= 256:
        cur = list(x0)
        for t in range(steps):
            nxt: list[int] = []
            for i in range(d):
                acc = vec_b[i]
                if not (I64_MIN <= acc <= I64_MAX):
                    return False, "signed_i64_overflow", {"step": t}
                for j in range(d):
                    prod = mat_a[i][j] * cur[j]
                    if not (I64_MIN <= prod <= I64_MAX):
                        return False, "signed_i64_mul_overflow", {"step": t}
                    acc += prod
                    if not (I64_MIN <= acc <= I64_MAX):
                        return False, "signed_i64_add_overflow", {"step": t}
                nxt.append(acc)
            cur = nxt
        return True, "exact_bounded_step_i64_simulation", {"steps_checked": steps}

    # Check spectral/infinity-norm contraction: ||A||_inf <= 1 and ||x_t|| bounded by ||x_0|| + T*||b||_inf
    row_l1 = max((sum(abs(c) for c in row) for row in mat_a), default=0)
    b_inf = max((abs(bv) for bv in vec_b), default=0)
    x_inf = max((abs(xv) for xv in x0), default=0)
    if row_l1 <= 1:
        upper = x_inf + steps * b_inf
        max_coeff = max((abs(c) for row in mat_a for c in row), default=0)
        if upper <= I64_MAX and max_coeff * upper <= I64_MAX:
            return True, "linf_norm_contractive_i64_bound", {"upper_bound": upper}

    return False, "unproved_signed_oscillatory_i64_intermediate_safety", {"steps": steps, "row_l1": row_l1}


def _minimize_failing_steps(
    mat_a: list[list[int]],
    vec_b: list[int],
    x0: list[int],
    failing_steps: int,
    mod: int | None,
    *,
    unreduced_ind_idx: int | None = None,
) -> int:
    """Binary-search the smallest step count k in [0, failing_steps] where _check_i64_safety fails."""
    if failing_steps <= 0:
        return 0
    ok0, _, _ = _check_i64_safety(mat_a, vec_b, x0, 0, mod, unreduced_ind_idx=unreduced_ind_idx)
    if not ok0:
        return 0
    lo, hi = 1, failing_steps
    best = failing_steps
    while lo <= hi:
        mid = (lo + hi) // 2
        ok_mid, _, _ = _check_i64_safety(mat_a, vec_b, x0, mid, mod, unreduced_ind_idx=unreduced_ind_idx)
        if not ok_mid:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return best


def verify_ir_recurrence(
    module: IRModule,
    function_name: str,
    rec: RecognizerResult,
    *,
    concrete_arguments: Sequence[int] | None = None,
    arithmetic_domain_override: str | None = None,
    allow_fp_reassociation: bool = False,
    source_text: str | None = None,
    transformation_id: str | None = None,
    target_ir_sha: str = "UNMODIFIED_INTERPRETED",
) -> TransformationCertificate:
    """Verify an IR recurrence candidate and produce an artifact-bound certificate."""
    functions = {fn.name: fn for fn in module.functions}
    fn = functions[function_name]
    src_sha = hash_source(source_text)
    src_ir_sha = hash_ir_function(fn)
    tx_id = transformation_id or (
        f"predictive_ir_concrete_{function_name}"
        if concrete_arguments is not None
        else f"predictive_ir_symbolic_{function_name}"
    )

    if not rec.recognized:
        return TransformationCertificate(
            certificate_id=make_certificate_id({
                "fn": function_name,
                "src_ir_sha": src_ir_sha,
                "rejected": rec.rejection_reason,
            }),
            method_used="ir_recognizer_rejected",
            correctness_class=CorrectnessClass.REJECTED,
            known_literature_basis="Static loop purity, alias, type, and affine legality checks",
            novelty_classification="KNOWN_COMBINATION",
            arithmetic_domain=rec.arithmetic_domain,
            obligations=(
                ProofObligation(
                    name="RECOGNIZER_ELIGIBILITY",
                    family="IR_AFFINE_RECURRENCE",
                    status="FAILED",
                    checker_method="static_ir_analysis",
                    witness={"rejection_reason": rec.rejection_reason},
                ),
            ),
            verification_scope="static_ir",
            counterexample={"rejection_reason": rec.rejection_reason},
            details={"recognizer": rec.to_dict()},
            source_sha=src_sha,
            source_ir_sha=src_ir_sha,
            target_ir_sha=src_ir_sha,
            compiler_version=COMPILER_VERSION,
            transformation_id=tx_id,
            preconditions=(),
            checker_version=CHECKER_VERSION,
            checker_result="REJECTED",
        )

    param_regs = [p.register for p in fn.parameters if not p.reference_is_slice]
    obligations: list[ProofObligation] = [
        ProofObligation(
            name="SINGLE_ENTRY_NATURAL_LOOP",
            family="IR_AFFINE_RECURRENCE",
            status="PROVED",
            checker_method="cfg_dominator_loop_info",
        ),
        ProofObligation(
            name="PURE_NO_SIDE_EFFECTS",
            family="IR_AFFINE_RECURRENCE",
            status="PROVED",
            checker_method="instruction_memory_effect_scan",
            witness=rec.side_effect_analysis,
        ),
        ProofObligation(
            name="MEMORY_DISJOINT_NO_ALIAS",
            family="IR_AFFINE_RECURRENCE",
            status="PROVED",
            checker_method="alias_analysis_stack_object_disjointness",
            witness=rec.alias_analysis,
        ),
    ]

    domain = arithmetic_domain_override or rec.arithmetic_domain
    canon_rec_domain = canonicalize_arithmetic_domain(
        rec.arithmetic_domain,
        allow_fp_reassociation=False,
    )
    canon_domain = canonicalize_arithmetic_domain(
        domain,
        allow_fp_reassociation=allow_fp_reassociation,
    )
    allowed_canon = (
        ArithmeticDomain.MATHEMATICAL_INTEGER,
        ArithmeticDomain.SIGNED_I64_CHECKED,
        ArithmeticDomain.MODULAR_ARITHMETIC,
    )
    domain_mismatch = (canon_rec_domain == ArithmeticDomain.MODULAR_ARITHMETIC) != (
        canon_domain == ArithmeticDomain.MODULAR_ARITHMETIC
    )
    if canon_domain not in allowed_canon or domain_mismatch:
        reject_reason = (
            "cross_domain_verification_mismatch"
            if domain_mismatch
            else f"non_integer_or_unsupported_domain:{canon_domain}"
        )
        obligations.append(
            ProofObligation(
                name="STRICT_ARITHMETIC_DOMAIN_SEPARATION",
                family="IR_AFFINE_RECURRENCE",
                status="FAILED",
                checker_method="canonical_domain_separation_v4",
                witness={
                    "recognizer_domain": rec.arithmetic_domain,
                    "recognizer_canonical_domain": canon_rec_domain,
                    "requested_domain": domain,
                    "requested_canonical_domain": canon_domain,
                },
            )
        )
        return TransformationCertificate(
            certificate_id=make_certificate_id({
                "fn": function_name,
                "src_ir_sha": src_ir_sha,
                "bad_domain": domain,
                "canon_domain": canon_domain,
            }),
            method_used="ir_domain_rejected",
            correctness_class=CorrectnessClass.REJECTED,
            known_literature_basis="Strict separation of integer, modular, checked i64, and IEEE-754 f64 domains",
            novelty_classification="KNOWN_COMBINATION",
            arithmetic_domain=domain,
            obligations=tuple(obligations),
            verification_scope="static_domain_gate",
            counterexample={
                "reason": reject_reason,
                "unsupported_domain": domain,
                "canonical_domain": canon_domain,
                "recognizer_domain": canon_rec_domain,
            },
            source_sha=src_sha,
            source_ir_sha=src_ir_sha,
            target_ir_sha=src_ir_sha,
            compiler_version=COMPILER_VERSION,
            transformation_id=tx_id,
            preconditions=(),
            checker_version=CHECKER_VERSION,
            checker_result="REJECTED",
        )

    obligations.append(
        ProofObligation(
            name="STRICT_ARITHMETIC_DOMAIN_SEPARATION",
            family="IR_AFFINE_RECURRENCE",
            status="PROVED",
            checker_method="canonical_domain_separation_v4",
            witness={"domain": domain, "canonical_domain": canon_domain},
        )
    )
    static_preconditions: list[str] = [
        "single_entry_natural_loop",
        "pure_loop_body_no_external_side_effects",
        "disjoint_stack_memory_slots",
        f"arithmetic_domain == {domain}",
        f"canonical_domain == {canon_domain}",
    ]

    if concrete_arguments is None:
        # Symbolic function-level verification (runtime-guarded parametric checks required before accelerating!)
        runtime_preconditions = list(static_preconditions) + [
            f"trip_count = {rec.iteration_count_formula} >= 0 (else zero-trip identity / fallback)",
        ]
        if canon_domain == ArithmeticDomain.SIGNED_I64_CHECKED:
            if rec.specialization == "FIBONACCI_FAST_DOUBLING":
                runtime_preconditions.append("runtime guard: 0 <= n <= 91 and initial=[0,1] (else fallback loop)")
            else:
                runtime_preconditions.append(
                    "runtime guard: no signed i64 overflow or I64_MIN negation across intermediate steps (else fallback)"
                )
        elif canon_domain == ArithmeticDomain.MODULAR_ARITHMETIC:
            runtime_preconditions.append(
                "runtime guard: mod > 0, initial_state >= 0, coeffs >= 0, worst_numerator <= I64_MAX (else fallback loop)"
            )
        obligations.append(
            ProofObligation(
                name="SYMBOLIC_STATIC_PRECONDITIONS",
                family="IR_AFFINE_RECURRENCE",
                status="STATIC_GUARDED",
                checker_method="symbolic_ir_extractor",
                assumption="; ".join(runtime_preconditions),
            )
        )
        c_id = make_certificate_id({
            "fn": function_name,
            "src_ir_sha": src_ir_sha,
            "target_ir_sha": target_ir_sha,
            "domain": domain,
            "spec": rec.to_dict(),
        })
        return TransformationCertificate(
            certificate_id=c_id,
            method_used=(
                "fibonacci_fast_doubling"
                if rec.specialization == "FIBONACCI_FAST_DOUBLING"
                else "ir_affine_matrix_exponentiation"
            ),
            correctness_class=CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED,
            known_literature_basis="Bachmann/Zima chains of recurrences + LLVM SCEV affine loops + runtime-guarded companion matrix lowering",
            novelty_classification="KNOWN_COMBINATION",
            arithmetic_domain=domain,
            obligations=tuple(obligations),
            assumptions=tuple(runtime_preconditions),
            verification_scope="symbolic_function_level_static_guarded",
            details={"recognizer": rec.to_dict()},
            source_sha=src_sha,
            source_ir_sha=src_ir_sha,
            target_ir_sha=target_ir_sha,
            compiler_version=COMPILER_VERSION,
            transformation_id=tx_id,
            preconditions=tuple(runtime_preconditions),
            checker_version=CHECKER_VERSION,
            checker_result="STATIC_PRECONDITIONS_OK",
        )

    if len(concrete_arguments) != len(param_regs):
        raise ValueError(f"{function_name} expects {len(param_regs)} arguments, got {len(concrete_arguments)}")
    param_map = dict(zip(param_regs, [int(a) for a in concrete_arguments], strict=True))

    assert rec.induction_initial_expr is not None and rec.trip_count_bound_expr is not None
    assert rec.induction_step is not None
    i0 = rec.induction_initial_expr.evaluate(param_map)
    n_bound = rec.trip_count_bound_expr.evaluate(param_map)
    steps = _compute_trip_count(i0, n_bound, rec.induction_step, rec.trip_count_inclusive)

    mat_a = [[cell.evaluate(param_map) for cell in row] for row in rec.transition_matrix]
    vec_b = [expr.evaluate(param_map) for expr in rec.affine_bias]
    x0 = [expr.evaluate(param_map) for expr in rec.initial_state_exprs]
    mod_val = rec.modulus_expr.evaluate(param_map) if rec.modulus_expr is not None else None

    if mod_val is not None and mod_val <= 0:
        obligations.append(
            ProofObligation(
                name="POSITIVE_MODULUS",
                family="IR_AFFINE_RECURRENCE",
                status="FAILED",
                checker_method="concrete_parameter_check",
                witness={"modulus": mod_val},
            )
        )
        return TransformationCertificate(
            certificate_id=make_certificate_id({"fn": function_name, "src_ir_sha": src_ir_sha, "args": concrete_arguments, "err": "mod<=0"}),
            method_used="ir_verifier_rejected",
            correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
            known_literature_basis="Modular reduction requires strictly positive modulus",
            novelty_classification="KNOWN_COMBINATION",
            arithmetic_domain=domain,
            obligations=tuple(obligations),
            counterexample={"modulus": mod_val},
            source_sha=src_sha,
            source_ir_sha=src_ir_sha,
            target_ir_sha=src_ir_sha,
            compiler_version=COMPILER_VERSION,
            transformation_id=tx_id,
            preconditions=tuple(static_preconditions + ["mod > 0"]),
            checker_version=CHECKER_VERSION,
            checker_result="COUNTEREXAMPLE_FOUND",
        )

    assumptions_list: list[str] = [
        "IR affine/induction recognizer extracted loop transition operator faithfully for concrete function IR",
    ]
    concrete_preconditions = list(static_preconditions) + [f"concrete_T={steps}"]
    if mod_val is not None:
        concrete_preconditions.append(f"mod={mod_val} > 0")

    if canon_domain in (ArithmeticDomain.SIGNED_I64_CHECKED, ArithmeticDomain.MODULAR_ARITHMETIC):
        ok_i64, i64_reason, i64_witness = _check_i64_safety(
            mat_a,
            vec_b,
            x0,
            steps,
            mod_val,
            unreduced_ind_idx=getattr(rec, "unreduced_induction_state_index", None),
        )
        obligations.append(
            ProofObligation(
                name="NO_SIGNED_I64_OVERFLOW",
                family="IR_AFFINE_RECURRENCE",
                status="PROVED" if ok_i64 else "FAILED",
                checker_method=i64_reason,
                witness=i64_witness,
            )
        )
        if not ok_i64:
            min_steps = _minimize_failing_steps(
                mat_a,
                vec_b,
                x0,
                steps,
                mod_val,
                unreduced_ind_idx=getattr(rec, "unreduced_induction_state_index", None),
            )
            return TransformationCertificate(
                certificate_id=make_certificate_id({"fn": function_name, "src_ir_sha": src_ir_sha, "args": concrete_arguments, "err": i64_reason}),
                method_used="ir_overflow_guard_rejected",
                correctness_class=CorrectnessClass.REJECTED,
                known_literature_basis="Signed i64 overflow preservation (Alive2 / checked integer contract)",
                novelty_classification="KNOWN_COMBINATION",
                arithmetic_domain=domain,
                obligations=tuple(obligations),
                verification_scope=f"concrete_T={steps}",
                counterexample={
                    "reason": i64_reason,
                    "minimal_failing_steps": min_steps,
                    "minimized_from_steps": steps,
                    **i64_witness,
                },
                source_sha=src_sha,
                source_ir_sha=src_ir_sha,
                target_ir_sha=src_ir_sha,
                compiler_version=COMPILER_VERSION,
                transformation_id=tx_id,
                preconditions=tuple(concrete_preconditions),
                checker_version=CHECKER_VERSION,
                checker_result="REJECTED",
            )
        concrete_preconditions.append(f"i64_safety_check={i64_reason}")
    else:
        assumptions_list.append(
            "INT_UNBOUNDED mathematical Z semantics selected explicitly (ignores hardware 64-bit wrap/overflow)"
        )
        obligations.append(
            ProofObligation(
                name="UNBOUNDED_INTEGER_SEMANTICS",
                family="IR_AFFINE_RECURRENCE",
                status="ASSUMPTION_REQUIRED",
                checker_method="explicit_domain_declaration",
                assumption=assumptions_list[-1],
            )
        )

    bound_arg_idx = _single_bound_param_index(rec.trip_count_bound_expr, param_regs)
    diff_probes_checked: list[int] = []
    out_indices = getattr(rec, "output_state_indices", ())
    if not out_indices and rec.output_state_index is not None:
        out_indices = (rec.output_state_index,)
    all_outputs_mapped = bool(out_indices) and all(idx is not None for idx in out_indices)
    if bound_arg_idx is not None and all_outputs_mapped:
        max_probe = min(steps, 4)
        probe_list = sorted({0, 1, 2, max_probe}) if steps >= 1 else [0]
        for k in probe_list:
            n_probe = i0 + k * rec.induction_step - (1 if rec.trip_count_inclusive else 0)
            probe_args = list(int(a) for a in concrete_arguments)
            probe_args[bound_arg_idx] = n_probe
            try:
                ir_val = execute_ir(module, entry=function_name, arguments=probe_args)
            except (IRExecutionError, NumericError) as err:
                obligations.append(
                    ProofObligation(
                        name="INDUCTION_BASE_AND_STEP_PARITY",
                        family="IR_AFFINE_RECURRENCE",
                        status="FAILED",
                        checker_method="differential_ir_emulator",
                        witness={"probe_steps": k, "ir_error": str(err)},
                    )
                )
                return TransformationCertificate(
                    certificate_id=make_certificate_id({"fn": function_name, "src_ir_sha": src_ir_sha, "args": probe_args, "err": "ir_exec_err"}),
                    method_used="ir_differential_rejected",
                    correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
                    known_literature_basis="Independent small-step differential parity check against execute_ir",
                    novelty_classification="KNOWN_COMBINATION",
                    arithmetic_domain=domain,
                    obligations=tuple(obligations),
                    counterexample={"probe_steps": k, "probe_args": probe_args, "ir_error": str(err)},
                    source_sha=src_sha,
                    source_ir_sha=src_ir_sha,
                    target_ir_sha=src_ir_sha,
                    compiler_version=COMPILER_VERSION,
                    transformation_id=tx_id,
                    preconditions=tuple(concrete_preconditions),
                    checker_version=CHECKER_VERSION,
                    checker_result="COUNTEREXAMPLE_FOUND",
                )
            pred_vec = eval_affine_matrix(mat_a, vec_b, x0, k, mod=mod_val)
            unred_idx = getattr(rec, "unreduced_induction_state_index", None)
            if unred_idx is not None:
                pred_vec[unred_idx] = x0[unred_idx] + k * vec_b[unred_idx]
            if len(out_indices) == 1:
                pred_val: Any = pred_vec[out_indices[0]]  # type: ignore[index]
            else:
                pred_val = tuple(pred_vec[idx] for idx in out_indices)  # type: ignore[index]
            if ir_val != pred_val:
                obligations.append(
                    ProofObligation(
                        name="INDUCTION_BASE_AND_STEP_PARITY",
                        family="IR_AFFINE_RECURRENCE",
                        status="FAILED",
                        checker_method="differential_ir_emulator",
                        witness={"probe_steps": k, "ir_val": ir_val, "pred_val": pred_val},
                    )
                )
                return TransformationCertificate(
                    certificate_id=make_certificate_id({"fn": function_name, "src_ir_sha": src_ir_sha, "args": probe_args, "err": "mismatch"}),
                    method_used="ir_differential_rejected",
                    correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
                    known_literature_basis="Independent small-step differential parity check against execute_ir",
                    novelty_classification="KNOWN_COMBINATION",
                    arithmetic_domain=domain,
                    obligations=tuple(obligations),
                    counterexample={"probe_steps": k, "probe_args": probe_args, "ir_val": ir_val, "pred_val": pred_val},
                    source_sha=src_sha,
                    source_ir_sha=src_ir_sha,
                    target_ir_sha=src_ir_sha,
                    compiler_version=COMPILER_VERSION,
                    transformation_id=tx_id,
                    preconditions=tuple(concrete_preconditions),
                    checker_version=CHECKER_VERSION,
                    checker_result="COUNTEREXAMPLE_FOUND",
                )
            diff_probes_checked.append(k)
        obligations.append(
            ProofObligation(
                name="INDUCTION_BASE_AND_STEP_PARITY",
                family="IR_AFFINE_RECURRENCE",
                status="PROVED",
                checker_method="differential_ir_emulator",
                witness={"probe_steps_verified": diff_probes_checked},
            )
        )

    # Honest V3 taxonomy: Z3 / full operational-semantics formal prover is absent,
    # so concrete interval + algebraic + bounded differential checks earn MATHEMATICAL_PROOF_WITH_ASSUMPTIONS,
    # NEVER MACHINE_CHECKED_FORMAL_PROOF or overstated FORMALLY_PROVED.
    c_cls = CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS
    method = (
        "fibonacci_fast_doubling"
        if rec.specialization == "FIBONACCI_FAST_DOUBLING" and (canon_domain == ArithmeticDomain.MATHEMATICAL_INTEGER or mod_val is not None or steps <= 92)
        else (
            "scalar_affine_closed_form"
            if len(x0) == 1
            else "affine_matrix_exponentiation"
        )
    )
    c_id = make_certificate_id({
        "fn": function_name,
        "src_ir_sha": src_ir_sha,
        "target_ir_sha": target_ir_sha,
        "domain": domain,
        "canon_domain": canon_domain,
        "args": list(concrete_arguments),
        "steps": steps,
        "method": method,
    })
    return TransformationCertificate(
        certificate_id=c_id,
        method_used=method,
        correctness_class=c_cls,
        known_literature_basis="Exact binary exponentiation of companion/augmented matrix & differential base-step IR proof under declared recognizer assumptions",
        novelty_classification="KNOWN_COMBINATION",
        arithmetic_domain=domain,
        obligations=tuple(obligations),
        assumptions=tuple(assumptions_list),
        verification_scope=f"concrete_T={steps}_probes={diff_probes_checked}",
        details={
            "steps": steps,
            "state_dimension": len(x0),
            "modulus": mod_val,
            "canonical_domain": canon_domain,
            "probes_checked": diff_probes_checked,
        },
        source_sha=src_sha,
        source_ir_sha=src_ir_sha,
        target_ir_sha=target_ir_sha,
        compiler_version=COMPILER_VERSION,
        transformation_id=tx_id,
        preconditions=tuple(concrete_preconditions),
        checker_version=CHECKER_VERSION,
        checker_result="VERIFIED_CONCRETE",
    )


def verify_c_backend_obligations(
    module: IRModule,
    c_source: str,
    exported: Sequence[str],
    *,
    c_header: str = "",
) -> tuple[ProofObligation, ...]:
    """Verify V4 S3-to-C backend obligations and return ProofObligation records."""
    from .c_backend import C_OBLIGATION_NAMES, check_c_obligations

    res = check_c_obligations(c_source, module, tuple(exported), c_header=c_header)
    statuses = res.get("obligations", {})
    ob_problems = res.get("obligation_problems", {})
    per_fn = res.get("per_function", {})
    out: list[ProofObligation] = []
    for ob_name in C_OBLIGATION_NAMES:
        status = statuses.get(ob_name, "FAILED")
        witness: dict[str, Any] = {"exported": list(exported)}
        if ob_name in ob_problems:
            witness["problems"] = list(ob_problems[ob_name])
        if ob_name in ("C_SIGNED_OVERFLOW_ABSENT", "C_DIVISION_EQUIVALENT", "C_RUNTIME_GUARDS_PRESENT"):
            witness["per_function_counts"] = per_fn
        out.append(
            ProofObligation(
                name=ob_name,
                family="C_BACKEND_EQUIVALENCE",
                status=status,
                checker_method="c_backend_obligation_checker_v4",
                witness=witness,
            )
        )
    return tuple(out)


