"""AV3-009: GF(2)[x]/(x^W - 1) circulant binary polynomial exponentiation tests."""

from __future__ import annotations

import random

from labs.predictive.predictive_compute_v2 import predictive_execute
from labs.predictive.predictive_gf2 import (
    GF2LinearCACache,
    build_gf2_circulant_poly,
    gf2_circulant_polymul,
    gf2_circulant_polypow,
    gf2_circulant_polysquare,
    run_gf2_ca,
    step_gf2_rule_direct,
    verify_gf2_circulant_and_extract_poly,
)
from labs.predictive.predictive_native import get_native_predictive_library
from bootstrap.s3.predictive_verifier import CorrectnessClass


def _nonlinear_ca_step(state: list[int], rule: int, *, periodic: bool = True) -> list[int]:
    w = len(state)
    out = [0] * w
    for i in range(w):
        l = state[(i - 1) % w] if periodic else (state[i - 1] if i > 0 else 0)
        c = state[i]
        r = state[(i + 1) % w] if periodic else (state[i + 1] if i + 1 < w else 0)
        out[i] = (rule >> ((l << 2) | (c << 1) | r)) & 1
    return out


def test_circulant_ring_laws_and_rules_60_90_102_150_parity() -> None:
    rng = random.Random(20261114)
    # Test even, odd, and tiny widths (including collision cases w=1, w=2, w=8, w=17)
    for w in (1, 2, 7, 8, 17):
        for rule in (60, 90, 102, 150):
            poly = build_gf2_circulant_poly(w, rule)
            # Frobenius law over GF(2)[x]/(x^W - 1): polysquare(a) == polymul(a, a)
            a = rng.getrandbits(w)
            b = rng.getrandbits(w)
            assert gf2_circulant_polysquare(a, w) == gf2_circulant_polymul(a, a, w)
            assert gf2_circulant_polymul(a, b, w) == gf2_circulant_polymul(b, a, w)

            init = [(a >> i) & 1 for i in range(w)]
            for steps in (0, 1, 2, 5, 19, 64):
                expected = list(init)
                for _ in range(steps):
                    expected = list(step_gf2_rule_direct(expected, rule, boundary="periodic"))
                res = run_gf2_ca(init, rule, steps, boundary="periodic")
                assert list(res.final_state) == expected
                assert res.certificate.method_used == "gf2_circulant_polynomial_exponentiation"
                assert res.certificate.soundness_class == CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS

                # Also verify fixed_zero works for new rules 60 and 102
                if rule in (60, 102):
                    exp_fz = list(init)
                    for _ in range(steps):
                        exp_fz = list(step_gf2_rule_direct(exp_fz, rule, boundary="fixed_zero"))
                    res_fz = run_gf2_ca(init, rule, steps, boundary="fixed_zero")
                    assert list(res_fz.final_state) == exp_fz


def test_circulant_w256_long_horizon_cache_and_c11_parity() -> None:
    rng = random.Random(256000)
    cache = GF2LinearCACache()
    native = get_native_predictive_library()

    # Large non-64-aligned and max C11 widths: W=130 and W=256
    for w in (64, 130, 256):
        init = [rng.randint(0, 1) for _ in range(w)]
        for rule in (60, 90, 102, 150):
            # Differential parity vs direct step simulation at T=120
            expected = list(init)
            for _ in range(120):
                expected = list(step_gf2_rule_direct(expected, rule, boundary="periodic"))
            res = run_gf2_ca(init, rule, 120, boundary="periodic", cache=cache)
            assert list(res.final_state) == expected

            # Ultra-long horizon T=10^12: semigroup consistency + C11 exact parity
            half = 5 * 10**11
            res_full = run_gf2_ca(init, rule, 10**12, boundary="periodic", cache=cache)
            res_half = run_gf2_ca(init, rule, half, boundary="periodic", cache=cache)
            res_twice = run_gf2_ca(list(res_half.final_state), rule, half, boundary="periodic", cache=cache)
            assert list(res_full.final_state) == list(res_twice.final_state)

            for t_probe in (0, 1, 120, 10**12):
                py_res = run_gf2_ca(init, rule, t_probe, boundary="periodic", cache=cache)
                c11_out, _ = native.run_gf2_circulant_fast_forward(init, rule, t_probe)
                assert list(c11_out) == list(py_res.final_state)

    assert cache.hits > 0
    assert len(cache._circulant_pows) > 0


def test_circulant_verifier_accepts_linear_and_rejects_rule30_rule110_and_fixed_zero() -> None:
    # Exhaustive acceptance for W=6 Rules 60 & 102
    for rule in (60, 102):
        poly, cert = verify_gf2_circulant_and_extract_poly(
            lambda s, r=rule: step_gf2_rule_direct(s, r, boundary="periodic"),
            6,
            exhaustive_threshold=8,
        )
        assert poly is not None
        assert cert.correctness_class == CorrectnessClass.EXHAUSTIVE_FINITE_VERIFICATION

    # Non-circulant rejection: periodic check rejects fixed_zero Rule 90 at shift j >= 1
    poly_fz, cert_fz = verify_gf2_circulant_and_extract_poly(
        lambda s: step_gf2_rule_direct(s, 90, boundary="fixed_zero"),
        8,
        exhaustive_threshold=8,
    )
    assert poly_fz is None
    assert cert_fz.correctness_class == CorrectnessClass.COUNTEREXAMPLE_FOUND
    assert cert_fz.counterexample is not None
    assert cert_fz.counterexample["reason"] == "NON_CIRCULANT"

    # Strict nonlinear rejection of periodic Rule 30 & Rule 110
    for nonlinear_rule in (30, 110):
        for w in (6, 33):
            poly_bad, cert_bad = verify_gf2_circulant_and_extract_poly(
                lambda s, r=nonlinear_rule: _nonlinear_ca_step(s, r, periodic=True),
                w,
                exhaustive_threshold=8,
            )
            assert poly_bad is None
            assert cert_bad.correctness_class == CorrectnessClass.COUNTEREXAMPLE_FOUND
            assert cert_bad.counterexample is not None
            assert cert_bad.counterexample["reason"] == "NONLINEAR_OVER_GF2"

    # Integration with predictive_execute for Rule 60 & Rule 102
    init32 = [1 if i % 5 == 0 else 0 for i in range(32)]
    res60 = predictive_execute("rule60", ca_initial_state=init32, width=32, height=1, steps=10**8, boundary="periodic")
    assert res60.accelerated is True
    assert res60.certificate.method_used == "gf2_circulant_polynomial_exponentiation"
    res102 = predictive_execute("rule102", ca_initial_state=init32, width=32, height=1, steps=10**8, boundary="periodic", backend="gf2")
    assert res102.accelerated is True
    assert res102.certificate.method_used == "gf2_circulant_polynomial_exponentiation"
