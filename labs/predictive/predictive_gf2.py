"""GF(2) Linear & Circulant Polynomial Cellular Automata Engine (Rules 60, 90, 102, 150).

Implements:
  - Exact O(W * (W/64) * log T) circulant polynomial exponentiation over
    GF(2)[x]/(x^W - 1) with O(W) Frobenius squaring for periodic linear 1D CAs
    (Rules 60, 90, 102, 150).
  - Exact O(W^2 log T) bit-packed matrix exponentiation over GF(2) for
    fixed-zero boundary linear 1D CAs (Martin, Odlyzko & Wolfram 1984).
  - Mathematical GF(2) linearity and cyclic shift-invariance verification that
    strictly rejects nonlinear rules such as Rule 30 / Rule 110 with counterexamples.
"""

from __future__ import annotations

import hashlib
import random
import time
from array import array
from typing import Callable, Sequence

from labs.predictive.predictive_compute import PredictiveCertificate, PredictiveExecutionResult
from bootstrap.s3.predictive_verifier import (
    CorrectnessClass,
    ProofObligation,
    TransformationCertificate,
    make_certificate_id,
)

# (left_coeff, center_coeff, right_coeff) for each linear Wolfram rule:
#   60  -> left ^ center
#   90  -> left ^ right
#   102 -> center ^ right
#   150 -> left ^ center ^ right
GF2_LINEAR_RULE_COEFFS: dict[int, tuple[int, int, int]] = {
    60: (1, 1, 0),
    90: (1, 0, 1),
    102: (0, 1, 1),
    150: (1, 1, 1),
}
SUPPORTED_GF2_CA_RULES = frozenset(GF2_LINEAR_RULE_COEFFS.keys())
SUPPORTED_BOUNDARIES = {"fixed_zero", "periodic"}


def _validate_rule_and_boundary(rule: int, boundary: str) -> tuple[int, int, int]:
    if rule not in SUPPORTED_GF2_CA_RULES:
        raise ValueError(f"Unsupported GF(2) linear CA rule: {rule}")
    if boundary not in SUPPORTED_BOUNDARIES:
        raise ValueError(f"Unsupported boundary mode: {boundary!r}")
    return GF2_LINEAR_RULE_COEFFS[rule]


def step_gf2_rule_direct(
    state: Sequence[int] | array,
    rule: int,
    *,
    boundary: str = "fixed_zero",
) -> array:
    """Single direct step reference for Rules 60, 90, 102, or 150 over GF(2)."""
    c_l, c_c, c_r = _validate_rule_and_boundary(rule, boundary)
    w = len(state)
    out = array("q", [0]) * w
    periodic = boundary == "periodic"
    for i in range(w):
        left = state[(i - 1) % w] if periodic else (state[i - 1] if i > 0 else 0)
        center = state[i]
        right = state[(i + 1) % w] if periodic else (state[i + 1] if i + 1 < w else 0)
        out[i] = ((c_l * left) ^ (c_c * center) ^ (c_r * right)) & 1
    return out


# ---------------------------------------------------------------------------
# Circulant Polynomial Ring Algebra over GF(2)[x] / (x^W - 1)
# ---------------------------------------------------------------------------

def build_gf2_circulant_poly(width: int, rule: int) -> int:
    """Return generator polynomial P_rule(x) in GF(2)[x]/(x^width - 1) as bitmask.

    Encoding S(x) = sum s_i x^i:
      - left neighbor s_{i-1} -> coefficient of x^i in x * S(x)
      - center cell   s_i     -> coefficient of x^i in 1 * S(x)
      - right neighbor s_{i+1}-> coefficient of x^i in x^{width-1} * S(x)
    Using XOR (^=) handles collisions automatically when width <= 2.
    """
    if width <= 0:
        raise ValueError("width must be positive")
    c_l, c_c, c_r = _validate_rule_and_boundary(rule, "periodic")
    poly = 0
    if c_l:
        poly ^= 1 << (1 % width)
    if c_c:
        poly ^= 1
    if c_r:
        poly ^= 1 << ((width - 1) % width)
    return poly


def gf2_circulant_polymul(a: int, b: int, width: int) -> int:
    """Multiply two polynomials a(x), b(x) modulo (x^width - 1) over GF(2)."""
    if width <= 0:
        raise ValueError("width must be positive")
    mask = (1 << width) - 1
    a &= mask
    b &= mask
    if a == 0 or b == 0:
        return 0
    if a.bit_count() > b.bit_count():
        a, b = b, a
    prod = 0
    rem = a
    while rem:
        lsb = rem & -rem
        prod ^= b << (lsb.bit_length() - 1)
        rem ^= lsb
    return (prod & mask) ^ (prod >> width)


def gf2_circulant_polysquare(a: int, width: int) -> int:
    """Frobenius squaring a(x)^2 = sum a_i x^(2i mod width) in GF(2)[x]/(x^width - 1)."""
    if width <= 0:
        raise ValueError("width must be positive")
    mask = (1 << width) - 1
    rem = a & mask
    res = 0
    while rem:
        lsb = rem & -rem
        deg = (lsb.bit_length() - 1) * 2
        if deg >= width:
            deg -= width
        res ^= 1 << deg
        rem ^= lsb
    return res


def gf2_circulant_polypow(poly: int, steps: int, width: int) -> int:
    """Compute poly(x)^steps mod (x^width - 1) over GF(2) via Frobenius squaring."""
    if width <= 0:
        raise ValueError("width must be positive")
    if steps < 0:
        raise ValueError("steps must be non-negative")
    mask = (1 << width) - 1
    if steps == 0:
        return 1 & mask
    res = 1 & mask
    base = poly & mask
    e = steps
    while e > 0:
        if e & 1:
            res = gf2_circulant_polymul(res, base, width)
        e >>= 1
        if e > 0:
            base = gf2_circulant_polysquare(base, width)
    return res


# ---------------------------------------------------------------------------
# General GF(2) Bit-Matrix Algebra (used for non-circulant fixed_zero boundaries)
# ---------------------------------------------------------------------------

def build_gf2_transition_columns(width: int, rule: int, *, boundary: str = "fixed_zero") -> list[int]:
    """Return column-packed GF(2) transition matrix cols[j] = bitmask of A * e_j."""
    if width <= 0:
        raise ValueError("width must be positive")
    c_l, c_c, c_r = _validate_rule_and_boundary(rule, boundary)
    periodic = boundary == "periodic"
    cols = [0] * width
    for j in range(width):
        col_mask = 0
        # e_j placed at position j acts as center at j, left at j+1, right at j-1
        if c_c:
            col_mask ^= 1 << j
        if c_l:
            if periodic:
                col_mask ^= 1 << ((j + 1) % width)
            elif j + 1 < width:
                col_mask ^= 1 << (j + 1)
        if c_r:
            if periodic:
                col_mask ^= 1 << ((j - 1) % width)
            elif j - 1 >= 0:
                col_mask ^= 1 << (j - 1)
        cols[j] = col_mask
    return cols


def gf2_matmul_cols(cols_a: list[int], cols_b: list[int]) -> list[int]:
    """Compute column-packed C = A * B over GF(2) where C[:, j] = XOR_{k in B[:, j]} A[:, k]."""
    w = len(cols_a)
    out = [0] * w
    for j in range(w):
        bits = cols_b[j]
        acc = 0
        while bits:
            lsb = bits & -bits
            k = lsb.bit_length() - 1
            acc ^= cols_a[k]
            bits ^= lsb
        out[j] = acc
    return out


def gf2_matpow_cols(cols: list[int], steps: int) -> list[int]:
    """Compute A^steps over GF(2) using binary matrix exponentiation."""
    w = len(cols)
    res = [1 << i for i in range(w)]
    base = list(cols)
    e = steps
    while e > 0:
        if e & 1:
            res = gf2_matmul_cols(res, base)
        e >>= 1
        if e > 0:
            base = gf2_matmul_cols(base, base)
    return res


def gf2_matvec_cols(cols: list[int], state_mask: int) -> int:
    """Apply column-packed GF(2) matrix to packed integer state bitmask."""
    acc = 0
    bits = state_mask
    while bits:
        lsb = bits & -bits
        j = lsb.bit_length() - 1
        acc ^= cols[j]
        bits ^= lsb
    return acc


def state_to_bitmask(state: Sequence[int] | array) -> int:
    mask = 0
    for idx, val in enumerate(state):
        if val & 1:
            mask |= 1 << idx
    return mask


def bitmask_to_state(mask: int, width: int) -> array:
    return array("q", ((mask >> i) & 1 for i in range(width)))


def _probe_binary_zero_homogeneity(
    step_fn: Callable[[Sequence[int]], Sequence[int]],
    width: int,
    obligations: list[ProofObligation],
) -> TransformationCertificate | None:
    zero_out = list(step_fn([0] * width))
    if len(zero_out) != width or any(v not in (0, 1) for v in zero_out):
        return TransformationCertificate(
            certificate_id=make_certificate_id({"gf2": "invalid_domain", "w": width}),
            method_used="gf2_linearity_check",
            correctness_class=CorrectnessClass.REJECTED,
            known_literature_basis="Binary F2 state space",
            novelty_classification="KNOWN_ALGORITHM",
            arithmetic_domain="GF2",
            obligations=(
                ProofObligation(
                    name="BINARY_VECTOR_RANGE",
                    family="GF2_LINEAR_CA",
                    status="FAILED",
                    checker_method="zero_probe",
                    witness={"zero_out": zero_out[:16]},
                ),
            ),
            counterexample={"reason": "NON_BINARY_OR_WRONG_WIDTH"},
        )
    if any(v != 0 for v in zero_out):
        return TransformationCertificate(
            certificate_id=make_certificate_id({"gf2": "nonzero_f0", "w": width}),
            method_used="gf2_linearity_check",
            correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
            known_literature_basis="Linear map requires F(0) = 0",
            novelty_classification="KNOWN_ALGORITHM",
            arithmetic_domain="GF2",
            obligations=(
                ProofObligation(
                    name="ZERO_HOMOGENEITY",
                    family="GF2_LINEAR_CA",
                    status="FAILED",
                    checker_method="zero_input_check",
                    witness={"F_0": zero_out[:16]},
                ),
            ),
            counterexample={"reason": "NONZERO_HOMOGENEITY", "output": zero_out},
        )
    obligations.append(
        ProofObligation(
            name="ZERO_HOMOGENEITY",
            family="GF2_LINEAR_CA",
            status="PROVED",
            checker_method="F(0)==0",
        )
    )
    return None


def _build_linearity_probes(width: int, *, random_probes: int, seed: int) -> list[int]:
    probes: list[int] = []
    for j in range(width):
        probes.append((1 << j) ^ (1 << ((j + 1) % width)))
        if width >= 3:
            probes.append((1 << j) ^ (1 << ((j + 2) % width)))
            probes.append((1 << j) ^ (1 << ((j + 1) % width)) ^ (1 << ((j + 2) % width)))
    rng = random.Random(seed)
    probes.append((1 << width) - 1)
    for _ in range(random_probes):
        probes.append(rng.getrandbits(width))
    return probes


def verify_gf2_linearity_and_extract_matrix(
    step_fn: Callable[[Sequence[int]], Sequence[int]],
    width: int,
    *,
    exhaustive_threshold: int = 10,
    random_probes: int = 16,
    seed: int = 20261113,
) -> tuple[list[int] | None, TransformationCertificate]:
    """Verify whether a black-box 1D binary CA step_fn is strictly linear over GF(2)^width."""
    obligations: list[ProofObligation] = []
    bad = _probe_binary_zero_homogeneity(step_fn, width, obligations)
    if bad is not None:
        return None, bad

    cols: list[int] = [0] * width
    for j in range(width):
        inp = [0] * width
        inp[j] = 1
        out_bits = list(step_fn(inp))
        if len(out_bits) != width or any(v not in (0, 1) for v in out_bits):
            return None, TransformationCertificate(
                certificate_id=make_certificate_id({"gf2": "nonbinary_basis", "j": j}),
                method_used="gf2_linearity_check",
                correctness_class=CorrectnessClass.REJECTED,
                known_literature_basis="Binary F2 state space",
                novelty_classification="KNOWN_ALGORITHM",
                arithmetic_domain="GF2",
                obligations=tuple(obligations),
                counterexample={"basis_index": j},
            )
        cols[j] = state_to_bitmask(out_bits)

    if width <= exhaustive_threshold:
        for state_int in range(1 << width):
            inp = [(state_int >> b) & 1 for b in range(width)]
            actual = state_to_bitmask(step_fn(inp))
            expected = gf2_matvec_cols(cols, state_int)
            if actual != expected:
                obligations.append(
                    ProofObligation(
                        name="EXHAUSTIVE_GF2_ADDITIVITY",
                        family="GF2_LINEAR_CA",
                        status="FAILED",
                        checker_method=f"exhaustive_2^{width}",
                        witness={"counterexample_mask": state_int, "actual": actual, "expected": expected},
                    )
                )
                return None, TransformationCertificate(
                    certificate_id=make_certificate_id({"gf2": "nonlin_exh", "mask": state_int}),
                    method_used="gf2_linearity_check",
                    correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
                    known_literature_basis="Exhaustive superposition F(x) == A * x over GF(2)^W",
                    novelty_classification="KNOWN_ALGORITHM",
                    arithmetic_domain="GF2",
                    obligations=tuple(obligations),
                    counterexample={"reason": "NONLINEAR_OVER_GF2", "input_bits": inp, "actual": actual, "expected": expected},
                )
        obligations.append(
            ProofObligation(
                name="EXHAUSTIVE_GF2_ADDITIVITY",
                family="GF2_LINEAR_CA",
                status="EXHAUSTIVE_VERIFIED",
                checker_method=f"exhaustive_all_{1 << width}_states",
            )
        )
        return cols, TransformationCertificate(
            certificate_id=make_certificate_id({"gf2": "exh_ok", "w": width, "cols_sha": hashlib.sha256(str(cols).encode()).hexdigest()[:12]}),
            method_used="gf2_bitmatrix_exponentiation",
            correctness_class=CorrectnessClass.EXHAUSTIVE_FINITE_VERIFICATION,
            known_literature_basis="Martin, Odlyzko & Wolfram (1984) linear CA over GF(2)",
            novelty_classification="KNOWN_ALGORITHM",
            arithmetic_domain="GF2",
            obligations=tuple(obligations),
            verification_scope=f"exhaustive_2^{width}_states",
            details={"width": width},
            transformation_id=f"gf2_exhaustive_check_w{width}",
            preconditions=(f"width == {width}", f"all_2^{width}_states_checked"),
            checker_result="VERIFIED_EXHAUSTIVE",
        )

    probes = _build_linearity_probes(width, random_probes=random_probes, seed=seed)
    for mask in probes:
        inp = [(mask >> b) & 1 for b in range(width)]
        actual = state_to_bitmask(step_fn(inp))
        expected = gf2_matvec_cols(cols, mask)
        if actual != expected:
            obligations.append(
                ProofObligation(
                    name="SUPERPOSITION_LINEARITY_PROBE",
                    family="GF2_LINEAR_CA",
                    status="FAILED",
                    checker_method="basis_pairs_and_random_superposition",
                    witness={"mask": mask, "actual": actual, "expected": expected},
                )
            )
            return None, TransformationCertificate(
                certificate_id=make_certificate_id({"gf2": "nonlin_probe", "w": width, "mask": mask}),
                method_used="gf2_linearity_check",
                correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
                known_literature_basis="Superposition identity F(u ^ v) == F(u) ^ F(v) over GF(2)",
                novelty_classification="KNOWN_ALGORITHM",
                arithmetic_domain="GF2",
                obligations=tuple(obligations),
                counterexample={"reason": "NONLINEAR_OVER_GF2", "probe_mask": mask, "actual": actual, "expected": expected},
            )

    obligations.append(
        ProofObligation(
            name="SUPERPOSITION_LINEARITY_PROBE",
            family="GF2_LINEAR_CA",
            status="PROVED",
            checker_method=f"basis_and_{len(probes)}_superposition_probes",
        )
    )
    return cols, TransformationCertificate(
        certificate_id=make_certificate_id({"gf2": "lin_ok", "w": width, "cols_sha": hashlib.sha256(str(cols).encode()).hexdigest()[:12]}),
        method_used="gf2_bitmatrix_exponentiation",
        correctness_class=CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS,
        known_literature_basis="Martin, Odlyzko & Wolfram (1984) linear CA over GF(2)",
        novelty_classification="KNOWN_ALGORITHM",
        arithmetic_domain="GF2",
        obligations=tuple(obligations),
        assumptions=("Local transition radius is bounded so basis + adjacent 3-cell neighborhood superposition determines global F2 linearity",),
        verification_scope=f"W={width}_basis_plus_{len(probes)}_probes",
        details={"width": width, "probes": len(probes)},
        transformation_id=f"gf2_superposition_check_w{width}",
        preconditions=(f"width == {width}", "bounded_local_ca_radius"),
        checker_result="VERIFIED_WITH_ASSUMPTIONS",
    )


def verify_gf2_circulant_and_extract_poly(
    step_fn: Callable[[Sequence[int]], Sequence[int]],
    width: int,
    *,
    exhaustive_threshold: int = 10,
    random_probes: int = 16,
    seed: int = 20261113,
) -> tuple[int | None, TransformationCertificate]:
    """Verify GF(2)[x]/(x^W - 1) circulant linearity & shift-invariance and extract P(x)."""
    obligations: list[ProofObligation] = []
    bad = _probe_binary_zero_homogeneity(step_fn, width, obligations)
    if bad is not None:
        return None, bad

    e0 = [0] * width
    e0[0] = 1
    out0 = list(step_fn(e0))
    if len(out0) != width or any(v not in (0, 1) for v in out0):
        return None, TransformationCertificate(
            certificate_id=make_certificate_id({"gf2_circ": "nonbinary_e0", "w": width}),
            method_used="gf2_circulant_check",
            correctness_class=CorrectnessClass.REJECTED,
            known_literature_basis="Binary F2 state space",
            novelty_classification="KNOWN_ALGORITHM",
            arithmetic_domain="GF2",
            obligations=tuple(obligations),
            counterexample={"basis_index": 0},
        )
    poly = state_to_bitmask(out0)

    # Check cyclic translation invariance on every unit vector e_j
    for j in range(1, width):
        inp = [0] * width
        inp[j] = 1
        actual = state_to_bitmask(step_fn(inp))
        expected = gf2_circulant_polymul(poly, 1 << j, width)
        if actual != expected:
            obligations.append(
                ProofObligation(
                    name="CIRCULANT_SHIFT_INVARIANCE",
                    family="GF2_CIRCULANT_CA",
                    status="FAILED",
                    checker_method="basis_cyclic_shift",
                    witness={"basis_index": j, "actual": actual, "expected": expected},
                )
            )
            return None, TransformationCertificate(
                certificate_id=make_certificate_id({"gf2_circ": "non_circulant", "w": width, "j": j}),
                method_used="gf2_circulant_check",
                correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
                known_literature_basis="Cyclic shift invariance F(rot_j(e_0)) == x^j P(x) mod (x^W - 1)",
                novelty_classification="KNOWN_ALGORITHM",
                arithmetic_domain="GF2",
                obligations=tuple(obligations),
                counterexample={"reason": "NON_CIRCULANT", "basis_index": j, "actual": actual, "expected": expected},
            )

    obligations.append(
        ProofObligation(
            name="CIRCULANT_SHIFT_INVARIANCE",
            family="GF2_CIRCULANT_CA",
            status="PROVED",
            checker_method=f"all_{width}_cyclic_basis_shifts",
        )
    )

    if width <= exhaustive_threshold:
        for state_int in range(1 << width):
            inp = [(state_int >> b) & 1 for b in range(width)]
            actual = state_to_bitmask(step_fn(inp))
            expected = gf2_circulant_polymul(poly, state_int, width)
            if actual != expected:
                obligations.append(
                    ProofObligation(
                        name="EXHAUSTIVE_CIRCULANT_POLYMUL",
                        family="GF2_CIRCULANT_CA",
                        status="FAILED",
                        checker_method=f"exhaustive_2^{width}",
                        witness={"counterexample_mask": state_int, "actual": actual, "expected": expected},
                    )
                )
                return None, TransformationCertificate(
                    certificate_id=make_certificate_id({"gf2_circ": "nonlin_exh", "w": width, "mask": state_int}),
                    method_used="gf2_circulant_check",
                    correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
                    known_literature_basis="GF(2)[x]/(x^W - 1) linearity S'(x) == P(x)S(x)",
                    novelty_classification="KNOWN_ALGORITHM",
                    arithmetic_domain="GF2",
                    obligations=tuple(obligations),
                    counterexample={"reason": "NONLINEAR_OVER_GF2", "input_bits": inp, "actual": actual, "expected": expected},
                )
        obligations.append(
            ProofObligation(
                name="EXHAUSTIVE_CIRCULANT_POLYMUL",
                family="GF2_CIRCULANT_CA",
                status="EXHAUSTIVE_VERIFIED",
                checker_method=f"exhaustive_all_{1 << width}_states",
            )
        )
        return poly, TransformationCertificate(
            certificate_id=make_certificate_id({"gf2_circ": "exh_ok", "w": width, "poly": poly}),
            method_used="gf2_circulant_polynomial_exponentiation",
            correctness_class=CorrectnessClass.EXHAUSTIVE_FINITE_VERIFICATION,
            known_literature_basis="Martin, Odlyzko & Wolfram (1984) F2[x]/(x^W - 1) circulant algebra",
            novelty_classification="KNOWN_ALGORITHM",
            arithmetic_domain="GF2",
            obligations=tuple(obligations),
            verification_scope=f"exhaustive_2^{width}_states",
            details={"width": width, "generator_poly": poly},
            transformation_id=f"gf2_circulant_exhaustive_w{width}",
            preconditions=(f"width == {width}", "periodic_boundary", f"all_2^{width}_states_checked"),
            checker_result="VERIFIED_EXHAUSTIVE",
        )

    probes = _build_linearity_probes(width, random_probes=random_probes, seed=seed)
    for mask in probes:
        inp = [(mask >> b) & 1 for b in range(width)]
        actual = state_to_bitmask(step_fn(inp))
        expected = gf2_circulant_polymul(poly, mask, width)
        if actual != expected:
            obligations.append(
                ProofObligation(
                    name="CIRCULANT_SUPERPOSITION_PROBE",
                    family="GF2_CIRCULANT_CA",
                    status="FAILED",
                    checker_method="basis_pairs_and_random_superposition",
                    witness={"mask": mask, "actual": actual, "expected": expected},
                )
            )
            return None, TransformationCertificate(
                certificate_id=make_certificate_id({"gf2_circ": "nonlin_probe", "w": width, "mask": mask}),
                method_used="gf2_circulant_check",
                correctness_class=CorrectnessClass.COUNTEREXAMPLE_FOUND,
                known_literature_basis="GF(2)[x]/(x^W - 1) superposition F(S) == P(x)S(x)",
                novelty_classification="KNOWN_ALGORITHM",
                arithmetic_domain="GF2",
                obligations=tuple(obligations),
                counterexample={"reason": "NONLINEAR_OVER_GF2", "probe_mask": mask, "actual": actual, "expected": expected},
            )

    obligations.append(
        ProofObligation(
            name="CIRCULANT_SUPERPOSITION_PROBE",
            family="GF2_CIRCULANT_CA",
            status="PROVED",
            checker_method=f"circulant_shift_plus_{len(probes)}_probes",
        )
    )
    return poly, TransformationCertificate(
        certificate_id=make_certificate_id({"gf2_circ": "ok", "w": width, "poly": poly}),
        method_used="gf2_circulant_polynomial_exponentiation",
        correctness_class=CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS,
        known_literature_basis="Martin, Odlyzko & Wolfram (1984) F2[x]/(x^W - 1) circulant polynomial algebra",
        novelty_classification="KNOWN_ALGORITHM",
        arithmetic_domain="GF2",
        obligations=tuple(obligations),
        assumptions=("Local periodic CA radius is bounded so cyclic shift invariance + adjacent neighborhood probes determine F2[x]/(x^W - 1) isomorphism",),
        verification_scope=f"W={width}_circulant_plus_{len(probes)}_probes",
        details={"width": width, "generator_poly": poly, "probes": len(probes)},
        transformation_id=f"gf2_circulant_check_w{width}",
        preconditions=(f"width == {width}", "periodic_boundary", "bounded_local_ca_radius"),
        checker_result="VERIFIED_WITH_ASSUMPTIONS",
    )


class GF2LinearCACache:
    """Reusable warm cache for GF(2) transition matrices and circulant polynomials."""

    def __init__(self) -> None:
        self._base_cols: dict[tuple[int, int, str], list[int]] = {}
        self._pow_cols: dict[tuple[int, int, str, int], list[int]] = {}
        self._circulant_base: dict[tuple[int, int], int] = {}
        self._circulant_pows: dict[tuple[int, int, int], int] = {}
        self.hits = 0
        self.misses = 0

    def get_pow_cols(self, width: int, rule: int, boundary: str, steps: int) -> list[int]:
        pow_key = (width, rule, boundary, steps)
        cached = self._pow_cols.get(pow_key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        base_key = (width, rule, boundary)
        base = self._base_cols.get(base_key)
        if base is None:
            base = build_gf2_transition_columns(width, rule, boundary=boundary)
            self._base_cols[base_key] = base
        res = gf2_matpow_cols(base, steps)
        self._pow_cols[pow_key] = res
        return res

    def get_circulant_pow_poly(self, width: int, rule: int, steps: int) -> int:
        pow_key = (width, rule, steps)
        cached = self._circulant_pows.get(pow_key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        base_key = (width, rule)
        poly = self._circulant_base.get(base_key)
        if poly is None:
            poly = build_gf2_circulant_poly(width, rule)
            self._circulant_base[base_key] = poly
        res = gf2_circulant_polypow(poly, steps, width)
        self._circulant_pows[pow_key] = res
        return res


def run_gf2_ca(
    initial_state: Sequence[int] | array,
    rule: int,
    steps: int,
    *,
    boundary: str = "fixed_zero",
    cache: GF2LinearCACache | None = None,
    verify_blackbox_step: bool = True,
) -> PredictiveExecutionResult:
    """Execute `steps` of linear CA rule {60, 90, 102, 150} over GF(2).

    Uses O(W * (W/64) * log T) circulant polynomial exponentiation in GF(2)[x]/(x^W - 1)
    for periodic boundaries, and O(W^2 log T) bit-packed matrix exponentiation for fixed-zero.
    """
    t0 = time.perf_counter_ns()
    if steps < 0:
        raise ValueError("steps must be non-negative")
    _validate_rule_and_boundary(rule, boundary)
    w = len(initial_state)
    x_mask = state_to_bitmask(initial_state)

    if boundary == "periodic":
        t_disc0 = time.perf_counter_ns()
        if cache is not None:
            poly = cache._circulant_base.get((w, rule))
            if poly is None:
                poly = build_gf2_circulant_poly(w, rule)
                cache._circulant_base[(w, rule)] = poly
        else:
            poly = build_gf2_circulant_poly(w, rule)
        t_disc1 = time.perf_counter_ns()

        t_ver0 = time.perf_counter_ns()
        obligations = [
            ProofObligation(
                name="ALGEBRAIC_GF2_CIRCULANT_RING",
                family="GF2_CIRCULANT_CA",
                status="PROVED",
                checker_method=f"rule_{rule}_f2_polynomial_ring_mod_x{w}_minus_1",
                witness={"rule": rule, "width": w, "generator_poly": poly},
            )
        ]
        if verify_blackbox_step:
            probe_mask = x_mask ^ (1 << (w // 2)) ^ (1 if w >= 1 else 0)
            probe_list = [(probe_mask >> b) & 1 for b in range(w)]
            direct_next = state_to_bitmask(step_gf2_rule_direct(probe_list, rule, boundary="periodic"))
            poly_next = gf2_circulant_polymul(poly, probe_mask, w)
            if direct_next != poly_next:
                raise AssertionError("GF(2)[x]/(x^W - 1) polynomial failed direct step parity check")
            obligations.append(
                ProofObligation(
                    name="DIFFERENTIAL_SINGLE_STEP_PARITY",
                    family="GF2_CIRCULANT_CA",
                    status="PROVED",
                    checker_method="direct_gf2_circulant_step_check",
                )
            )
        t_ver1 = time.perf_counter_ns()

        t_exec0 = time.perf_counter_ns()
        if steps == 0:
            out_mask = x_mask
        elif cache is not None:
            pow_poly = cache.get_circulant_pow_poly(w, rule, steps)
            out_mask = gf2_circulant_polymul(pow_poly, x_mask, w)
        else:
            pow_poly = gf2_circulant_polypow(poly, steps, w)
            out_mask = gf2_circulant_polymul(pow_poly, x_mask, w)
        out_arr = bitmask_to_state(out_mask, w)
        t_end = time.perf_counter_ns()

        return PredictiveExecutionResult(
            final_state=out_arr,
            steps_requested=steps,
            steps_executed_conventionally=0,
            accelerated=steps > 0,
            certificate=PredictiveCertificate(
                method_used="gf2_circulant_polynomial_exponentiation",
                known_literature_basis="Martin, Odlyzko & Wolfram (1984) F2[x]/(x^W - 1) circulant polynomial exponentiation P(x)^T S(x)",
                soundness_class=CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS,
                details={
                    "rule": rule,
                    "width": w,
                    "boundary": boundary,
                    "generator_poly": poly,
                    "poly_power_steps": steps,
                    "cache_used": cache is not None,
                    "assumptions": [
                        "Periodic 1D CA rule corresponds to multiplication by P_rule(x) in GF(2)[x]/(x^W - 1)",
                        "Finite black-box probe verified single-step polynomial convolution parity",
                    ],
                    "obligations": [o.to_dict() for o in obligations],
                },
            ),
            discovery_ns=t_disc1 - t_disc0,
            verification_ns=t_ver1 - t_ver0,
            execution_ns=t_end - t_exec0,
            total_ns=t_end - t0,
            fallback_reason=None,
        )

    # fixed_zero boundary -> GF(2)^W column-packed bitmatrix exponentiation
    t_disc0 = time.perf_counter_ns()
    if cache is not None:
        base_key = (w, rule, boundary)
        base = cache._base_cols.get(base_key)
        if base is None:
            base = build_gf2_transition_columns(w, rule, boundary=boundary)
            cache._base_cols[base_key] = base
    else:
        base = build_gf2_transition_columns(w, rule, boundary=boundary)
    t_disc1 = time.perf_counter_ns()

    t_ver0 = time.perf_counter_ns()
    obligations = [
        ProofObligation(
            name="ALGEBRAIC_GF2_LINEAR_RULE",
            family="GF2_LINEAR_CA",
            status="PROVED",
            checker_method=f"rule_{rule}_gf2_tridiagonal_construction",
            witness={"rule": rule, "width": w, "boundary": boundary},
        )
    ]
    if verify_blackbox_step:
        probe_mask = x_mask ^ (1 << (w // 2)) ^ (1 if w >= 1 else 0)
        probe_list = [(probe_mask >> b) & 1 for b in range(w)]
        direct_next = state_to_bitmask(step_gf2_rule_direct(probe_list, rule, boundary=boundary))
        mat_next = gf2_matvec_cols(base, probe_mask)
        if direct_next != mat_next:
            raise AssertionError("GF(2) transition matrix failed direct rule step parity check")
        obligations.append(
            ProofObligation(
                name="DIFFERENTIAL_SINGLE_STEP_PARITY",
                family="GF2_LINEAR_CA",
                status="PROVED",
                checker_method="direct_gf2_step_check",
            )
        )
    t_ver1 = time.perf_counter_ns()

    t_exec0 = time.perf_counter_ns()
    if steps == 0:
        out_mask = x_mask
    elif cache is not None:
        pow_cols = cache.get_pow_cols(w, rule, boundary, steps)
        out_mask = gf2_matvec_cols(pow_cols, x_mask)
    else:
        pow_cols = gf2_matpow_cols(base, steps)
        out_mask = gf2_matvec_cols(pow_cols, x_mask)
    out_arr = bitmask_to_state(out_mask, w)
    t_end = time.perf_counter_ns()

    return PredictiveExecutionResult(
        final_state=out_arr,
        steps_requested=steps,
        steps_executed_conventionally=0,
        accelerated=steps > 0,
        certificate=PredictiveCertificate(
            method_used="gf2_bitmatrix_exponentiation",
            known_literature_basis="Martin, Odlyzko & Wolfram (1984) algebraic GF(2) linear CA A^T x_0",
            soundness_class=CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS,
            details={
                "rule": rule,
                "width": w,
                "boundary": boundary,
                "matrix_power_steps": steps,
                "cache_used": cache is not None,
                "assumptions": [
                    "Rule defines an additive linear operator over GF(2)^W with the specified boundary condition",
                    "Finite black-box probe verified step matrix alignment on disturbed state",
                ],
                "obligations": [o.to_dict() for o in obligations],
            },
        ),
        discovery_ns=t_disc1 - t_disc0,
        verification_ns=t_ver1 - t_ver0,
        execution_ns=t_end - t_exec0,
        total_ns=t_end - t0,
        fallback_reason=None,
    )
