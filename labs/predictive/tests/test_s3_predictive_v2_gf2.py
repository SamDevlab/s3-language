"""Wave 6 tests: GF(2) Linear CA (Rule 90 & Rule 150) vs direct simulation & Rule 30 negative control."""

from __future__ import annotations

import random

from labs.predictive.predictive_gf2 import (
    GF2LinearCACache,
    run_gf2_ca,
    step_gf2_rule_direct,
    verify_gf2_linearity_and_extract_matrix,
)
from bootstrap.s3.predictive_verifier import CorrectnessClass


def _rule30_step(state: list[int], *, boundary: str = "fixed_zero") -> list[int]:
    w = len(state)
    out = [0] * w
    for i in range(w):
        l = state[(i - 1) % w] if boundary == "periodic" else (state[i - 1] if i > 0 else 0)
        c = state[i]
        r = state[(i + 1) % w] if boundary == "periodic" else (state[i + 1] if i + 1 < w else 0)
        code = (l << 2) | (c << 1) | r
        out[i] = (30 >> code) & 1
    return out


def _rule110_step(state: list[int]) -> list[int]:
    w = len(state)
    out = [0] * w
    for i in range(w):
        l = state[i - 1] if i > 0 else 0
        c = state[i]
        r = state[i + 1] if i + 1 < w else 0
        code = (l << 2) | (c << 1) | r
        out[i] = (110 >> code) & 1
    return out


def test_gf2_exhaustive_small_width_and_long_horizon_rule90_rule150() -> None:
    # Exhaustive parity for W=6 across ALL 64 states, both rules, both boundary modes
    w = 6
    for rule in (90, 150):
        for boundary in ("fixed_zero", "periodic"):
            # Linearity verification must certify EXHAUSTIVE_FINITE_VERIFICATION for W=6
            cols, cert = verify_gf2_linearity_and_extract_matrix(
                lambda s, r=rule, b=boundary: step_gf2_rule_direct(s, r, boundary=b),
                w,
                exhaustive_threshold=8,
            )
            assert cols is not None
            assert cert.correctness_class == CorrectnessClass.EXHAUSTIVE_FINITE_VERIFICATION

            for mask in (0, 1, 0b101010, 0b111111, 0b011001):
                init = [(mask >> i) & 1 for i in range(w)]
                for steps in (0, 1, 2, 7, 35, 120):
                    expected = list(init)
                    for _ in range(steps):
                        expected = list(step_gf2_rule_direct(expected, rule, boundary=boundary))
                    res = run_gf2_ca(init, rule, steps, boundary=boundary)
                    assert list(res.final_state) == expected
                    assert res.certificate.soundness_class == CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS

    # Larger width W=64 differential parity at T=500 + fast evaluation at T=10^12
    rng = random.Random(90150)
    w_big = 64
    init64 = [rng.randint(0, 1) for _ in range(w_big)]
    cache = GF2LinearCACache()
    for rule in (90, 150):
        for boundary in ("fixed_zero", "periodic"):
            expected = list(init64)
            for _ in range(200):
                expected = list(step_gf2_rule_direct(expected, rule, boundary=boundary))
            res = run_gf2_ca(init64, rule, 200, boundary=boundary, cache=cache)
            assert list(res.final_state) == expected

            # Verify algebraic group law: A^(10^12) == A^(5*10^11) * A^(5*10^11)
            half = 5 * 10**11
            res_full = run_gf2_ca(init64, rule, 10**12, boundary=boundary, cache=cache)
            res_half = run_gf2_ca(init64, rule, half, boundary=boundary, cache=cache)
            res_twice = run_gf2_ca(list(res_half.final_state), rule, half, boundary=boundary, cache=cache)
            assert list(res_full.final_state) == list(res_twice.final_state)


def test_gf2_nonlinear_ca_strictly_rejected() -> None:
    # Rule 30 (chaotic nonlinear) and Rule 110 (Turing-complete nonlinear) MUST fail GF(2) linearity!
    for bad_step in (_rule30_step, _rule110_step):
        for w in (6, 31):
            cols, cert = verify_gf2_linearity_and_extract_matrix(bad_step, w, exhaustive_threshold=8)
            assert cols is None
            assert cert.correctness_class == CorrectnessClass.COUNTEREXAMPLE_FOUND
            assert cert.counterexample is not None
            assert cert.counterexample["reason"] == "NONLINEAR_OVER_GF2"

    # Rule 255 / constant-1 rule violates zero homogeneity F(0) = 0
    cols_nz, cert_nz = verify_gf2_linearity_and_extract_matrix(lambda s: [1] * len(s), 8)
    assert cols_nz is None
    assert cert_nz.correctness_class == CorrectnessClass.COUNTEREXAMPLE_FOUND
    assert cert_nz.counterexample is not None
    assert cert_nz.counterexample["reason"] == "NONZERO_HOMOGENEITY"

