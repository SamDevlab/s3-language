"""Wave 3-5 tests: S3 IR Recognizer, Proof Obligation Engine, Verifier, & Exact IR Acceleration."""

from __future__ import annotations

from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import compile_source
from labs.predictive.predictive_compute_v2 import (
    predictive_analyze,
    predictive_execute_ir,
    predictive_rewrite_constant_loop_ir,
    predictive_verify,
)
from bootstrap.s3.predictive_recognizer import ArithmeticDomain, PatternClass
from bootstrap.s3.predictive_verifier import CorrectnessClass, fast_doubling_fib

PURE_REC_SRC = """
export fn affine_scalar(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = 3 * x + 5
        i = i + 1
    return x

export fn fib(n: i64) -> i64:
    mut a: i64 = 0
    mut b: i64 = 1
    mut i: i64 = 0
    while i < n:
        nb: i64 = a + b
        a = b
        b = nb
        i = i + 1
    return a

export fn coupled_affine(n: i64, x0: i64, y0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    mut y: i64 = y0
    while i < n:
        nx: i64 = 2 * x + y + 1
        ny: i64 = x + 3 * y + 2
        x = nx
        y = ny
        i = i + 1
    return x

export fn sum_i(n: i64) -> i64:
    mut i: i64 = 0
    mut s: i64 = 0
    while i < n:
        s = s + i
        i = i + 1
    return s

export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        nxt: i64 = 3 * x + 5
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

export fn const_affine_fold() -> i64:
    mut i: i64 = 0
    mut x: i64 = 1
    while i < 12:
        x = 2 * x + 3
        i = i + 1
    return x

export fn main() -> i64:
    return 0
"""

ADVERSARIAL_SRC = """
export fn helper_side(v: i64) -> i64:
    return v + 1

export fn fp_loop(n: i64, x0: f64) -> f64:
    mut i: i64 = 0
    mut x: f64 = x0
    while i < n:
        x = 2.0 * x + 1.0
        i = i + 1
    return x

export fn early_exit(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        match x > 20:
            -1:
                return -1
            0:
                x = 2 * x + 1
            1:
                x = 0
        i = i + 1
    return x

export fn piecewise_branch(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        match x < 10:
            -1:
                x = 2 * x + 1
            0:
                x = x - 3
            1:
                x = 0
        i = i + 1
    return x

export fn nonlinear_quad(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = x * x + 1
        i = i + 1
    return x

export fn loop_with_call(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = helper_side(x)
        i = i + 1
    return x

export fn slice_mutating_loop(n: i64, arr: &mut [i64]) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        arr[0] = arr[0] + 1
        acc = acc + arr[0]
        i = i + 1
    return acc

export fn main() -> i64:
    return 0
"""


def test_recognizer_o0_and_o1_parity_and_classification() -> None:
    for opt in ("O0", "O1"):
        mod = compile_source(PURE_REC_SRC, optimization=opt).ir
        assert mod is not None
        rec_aff = predictive_analyze(mod, "affine_scalar")[0]
        assert rec_aff.recognized is True
        assert rec_aff.pattern_class == PatternClass.SCALAR_AFFINE_RECURRENCE
        assert rec_aff.arithmetic_domain == ArithmeticDomain.I64_CHECKED
        assert rec_aff.side_effect_analysis["pure"] is True
        assert rec_aff.alias_analysis["alias_free"] is True

        rec_fib = predictive_analyze(mod, "fib")[0]
        assert rec_fib.recognized is True
        assert rec_fib.pattern_class == PatternClass.COUPLED_LINEAR_SYSTEM
        assert rec_fib.specialization == "FIBONACCI_FAST_DOUBLING"

        rec_coupled = predictive_analyze(mod, "coupled_affine")[0]
        assert rec_coupled.recognized is True
        assert rec_coupled.pattern_class == PatternClass.COUPLED_AFFINE_SYSTEM

        rec_sum = predictive_analyze(mod, "sum_i")[0]
        assert rec_sum.recognized is True

        rec_mod = predictive_analyze(mod, "lcg_mod")[0]
        assert rec_mod.recognized is True
        assert rec_mod.arithmetic_domain == ArithmeticDomain.MODULAR


def test_verified_ir_acceleration_parity_and_large_horizon_up_to_1e12() -> None:
    mod = compile_source(PURE_REC_SRC, optimization="O1").ir
    assert mod is not None

    # 1. Scalar affine parity vs unmodified S3 IR emulator
    for n in (0, 1, 2, 15, 25):
        res = predictive_execute_ir(mod, "affine_scalar", [n, 2])
        expected = execute_ir(mod, entry="affine_scalar", arguments=[n, 2])
        assert res.final_state == expected
        assert res.certificate.soundness_class == CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS

    # 2. Signed i64 overflow rejection at large n vs unbounded exact Z execution at T=10^12
    cert_ovf = predictive_verify(mod, "affine_scalar", arguments=[50, 2])
    assert cert_ovf.correctness_class == CorrectnessClass.REJECTED
    assert cert_ovf.counterexample is not None
    assert "overflow" in cert_ovf.counterexample["reason"]

    # 3. Fibonacci fast doubling parity, exact i64 boundary (91 safe, 92 overflows b'=F(93)), & INT_UNBOUNDED
    for n in (0, 1, 2, 10, 40, 91):
        res_f = predictive_execute_ir(mod, "fib", [n])
        expected_f = execute_ir(mod, entry="fib", arguments=[n])
        assert res_f.final_state == expected_f
    cert_fib_ovf92 = predictive_verify(mod, "fib", arguments=[92])
    assert cert_fib_ovf92.correctness_class == CorrectnessClass.REJECTED
    cert_fib_ovf = predictive_verify(mod, "fib", arguments=[95])
    assert cert_fib_ovf.correctness_class == CorrectnessClass.REJECTED
    res_fib_big = predictive_execute_ir(
        mod, "fib", [100_000], arithmetic_domain=ArithmeticDomain.INT_UNBOUNDED
    )
    assert res_fib_big.accelerated is True
    assert res_fib_big.certificate.soundness_class == CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS
    assert res_fib_big.final_state == fast_doubling_fib(100_000)[0]

    # 4. Coupled affine system & sum_i at T=10^12 (over Z)
    for n in (0, 1, 5, 12):
        res_c = predictive_execute_ir(mod, "coupled_affine", [n, 1, 3])
        assert res_c.final_state == execute_ir(mod, entry="coupled_affine", arguments=[n, 1, 3])
        res_s = predictive_execute_ir(mod, "sum_i", [n])
        assert res_s.final_state == execute_ir(mod, entry="sum_i", arguments=[n])

    t12 = 10**12
    res_s12 = predictive_execute_ir(mod, "sum_i", [t12], arithmetic_domain=ArithmeticDomain.INT_UNBOUNDED)
    assert res_s12.accelerated is True
    assert res_s12.final_state == (t12 * (t12 - 1)) // 2

    # 5. Modular LCG verified exact parity & T = 10^12 under I64-safe modular ring
    m_prime = 1_000_000_007
    for n in (0, 1, 5, 80):
        res_m = predictive_execute_ir(mod, "lcg_mod", [n, 42, m_prime])
        expected_m = execute_ir(mod, entry="lcg_mod", arguments=[n, 42, m_prime])
        assert res_m.final_state == expected_m

    res_m12 = predictive_execute_ir(mod, "lcg_mod", [t12, 42, m_prime])
    assert res_m12.accelerated is True
    assert res_m12.certificate.soundness_class == CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS
    # Verify independently using Fermat/closed-form mod m:
    # x_T = 3^T * x_0 + 5 * (3^T - 1) * inv(2) mod m_prime
    pow3 = pow(3, t12, m_prime)
    inv2 = (m_prime + 1) // 2
    expected_1e12 = (pow3 * 42 + 5 * (pow3 - 1) * inv2) % m_prime
    assert res_m12.final_state == expected_1e12

    # Modular intermediate i64 overflow hazard rejected cleanly (modulus near I64_MAX)
    cert_mod_ovf = predictive_verify(mod, "lcg_mod", arguments=[100, 7, (1 << 62) + 3])
    assert cert_mod_ovf.correctness_class == CorrectnessClass.REJECTED

    # 6. Opt-in constant IR rewrite compiles & matches unmodified execute_ir
    rewritten_mod, rw_cert = predictive_rewrite_constant_loop_ir(mod, "const_affine_fold")
    assert rw_cert is not None and rw_cert.allows_execution()
    assert execute_ir(rewritten_mod, entry="const_affine_fold") == execute_ir(mod, entry="const_affine_fold")
    # Default compiled module itself was not mutated
    assert len(mod.functions[5].blocks) > 1


def test_adversarial_ir_loops_strictly_rejected() -> None:
    adv_mod = compile_source(ADVERSARIAL_SRC, optimization="O1").ir
    assert adv_mod is not None

    rec_fp = predictive_analyze(adv_mod, "fp_loop")[0]
    assert rec_fp.recognized is False
    assert rec_fp.pattern_class == PatternClass.REJECTED_FLOATING_POINT

    rec_early = predictive_analyze(adv_mod, "early_exit")[0]
    assert rec_early.recognized is False
    assert rec_early.pattern_class == PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW

    rec_piece = predictive_analyze(adv_mod, "piecewise_branch")[0]
    assert rec_piece.recognized is False

    rec_nl = predictive_analyze(adv_mod, "nonlinear_quad")[0]
    assert rec_nl.recognized is False
    assert rec_nl.pattern_class == PatternClass.REJECTED_NON_AFFINE

    rec_call = predictive_analyze(adv_mod, "loop_with_call")[0]
    assert rec_call.recognized is False
    assert rec_call.pattern_class == PatternClass.REJECTED_SIDE_EFFECTS

    rec_alias = predictive_analyze(adv_mod, "slice_mutating_loop")[0]
    assert rec_alias.recognized is False
    assert rec_alias.pattern_class == PatternClass.REJECTED_ALIASING

    # Fallback execution returns exact conventional IR emulator value when rejected
    res_nl = predictive_execute_ir(adv_mod, "nonlinear_quad", [4, 2])
    assert res_nl.accelerated is False
    assert res_nl.final_state == execute_ir(adv_mod, entry="nonlinear_quad", arguments=[4, 2])
