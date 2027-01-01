"""Adversarial proof-checker, strict domain separation, and minimal counterexample tests (S3V4-005)."""

from __future__ import annotations

from dataclasses import replace

from bootstrap.s3.ir import (
    IRBasicBlock,
    IRFunction,
    IRInstruction,
    IROpcode,
    IRRegister,
    IRType,
)
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.numeric import I64_MIN, NumericError
from bootstrap.s3.pipeline import compile_source
from labs.predictive.predictive_compute_v2 import predictive_analyze, predictive_verify
from bootstrap.s3.predictive_math_ir import ArithmeticDomain
from bootstrap.s3.predictive_proof_checker import verify_translation_certificate
from bootstrap.s3.predictive_recognizer import PatternClass
from bootstrap.s3.predictive_verifier import CorrectnessClass, hash_ir_function

ADVERSARIAL_V4_SRC = """
foreign fn helper_ext(v: i64) -> i64

fn helper_pure(v: i64) -> i64:
    return v + 1

export fn almost_affine_div(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = 3 * x + 5 + (x / 1000)
        i = i + 1
    return x

export fn rare_branch_500(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        match i <=> 500:
            0:
                x = x + 100
            -1:
                x = x + 1
            1:
                x = x + 1
        i = i + 1
    return x

export fn prefix_exact_500(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = x + 1
        i = i + 1
    return x

export fn piecewise_match(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        match x <=> 10:
            -1:
                x = 2 * x + 1
            0:
                x = x - 3
            1:
                x = 0
        i = i + 1
    return x

export fn side_effect_call(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = helper_ext(x)
        i = i + 1
    return x

export fn internal_call_loop(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = helper_pure(x)
        i = i + 1
    return x

export fn escaped_alias_slice(n: i64, arr: &mut [i64]) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        arr[0] = arr[0] + 1
        acc = acc + arr[0]
        i = i + 1
    return acc

export fn neg_toggle(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = 0 - x
        i = i + 1
    return x

export fn affine_overflow(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = 3 * x + 5
        i = i + 1
    return x

export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        raw: i64 = 3 * x + 5
        x = raw - (raw / m) * m
        i = i + 1
    return x

export fn lcg_dyn(n: i64, a: i64, b: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        raw: i64 = a * x + b
        x = raw - (raw / m) * m
        i = i + 1
    return x

export fn main() -> i64:
    return lcg_mod(10, 7, 1000000007)
"""


def test_adversarial_loops_rejected_by_recognizer_verifier_and_native_lowering() -> None:
    base = compile_source(ADVERSARIAL_V4_SRC, optimization="O1", predictive_exact=False)
    opt = compile_source(ADVERSARIAL_V4_SRC, optimization="O1", predictive_exact=True)
    assert base.ir is not None and opt.ir is not None

    rejected_fns = (
        "almost_affine_div",
        "rare_branch_500",
        "piecewise_match",
        "side_effect_call",
        "internal_call_loop",
        "escaped_alias_slice",
    )
    for fname in rejected_fns:
        assert fname not in opt.predictive_lowered_functions
        recs = predictive_analyze(base.ir, fname)
        assert recs and recs[0].recognized is False
        cert = predictive_verify(base.ir, fname)
        assert cert.correctness_class == CorrectnessClass.REJECTED

    # Classification checks
    assert predictive_analyze(base.ir, "almost_affine_div")[0].pattern_class == PatternClass.REJECTED_NON_AFFINE
    assert predictive_analyze(base.ir, "rare_branch_500")[0].pattern_class == PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW
    assert predictive_analyze(base.ir, "piecewise_match")[0].pattern_class == PatternClass.REJECTED_UNBOUNDED_CONTROL_FLOW
    assert predictive_analyze(base.ir, "side_effect_call")[0].pattern_class == PatternClass.REJECTED_SIDE_EFFECTS
    assert predictive_analyze(base.ir, "escaped_alias_slice")[0].pattern_class == PatternClass.REJECTED_ALIASING

    # Negative-sign dynamic coeff and negative numerator/divisor truncation hazards
    cert_neg_coeff = predictive_verify(base.ir, "lcg_dyn", arguments=[10, -2, 5, 3, 97])
    assert cert_neg_coeff.correctness_class == CorrectnessClass.REJECTED
    assert cert_neg_coeff.counterexample is not None
    assert "truncation" in cert_neg_coeff.counterexample["reason"]

    cert_neg_x0 = predictive_verify(base.ir, "lcg_mod", arguments=[6, -15, 97])
    assert cert_neg_x0.correctness_class == CorrectnessClass.REJECTED
    assert cert_neg_x0.counterexample is not None
    assert "truncation" in cert_neg_x0.counterexample["reason"]

    cert_neg_mod = predictive_verify(base.ir, "lcg_mod", arguments=[6, 7, -97])
    assert cert_neg_mod.correctness_class == CorrectnessClass.COUNTEREXAMPLE_FOUND

    # Lowered native IR falls back identically to S3 truncating `/` for negative operands/divisors
    for fn_name, args in (
        ("lcg_dyn", [10, -2, 5, 3, 97]),
        ("lcg_mod", [6, -15, 97]),
        ("lcg_mod", [6, 7, -97]),
        ("rare_branch_500", [10, 7]),
        ("rare_branch_500", [505, 7]),
    ):
        assert execute_ir(opt.ir, entry=fn_name, arguments=args) == execute_ir(
            base.ir, entry=fn_name, arguments=args
        )

    # Intermediate i64 overflow hazard in modular loop
    cert_mod_ovf = predictive_verify(base.ir, "lcg_mod", arguments=[100, 7, (1 << 62) + 3])
    assert cert_mod_ovf.correctness_class == CorrectnessClass.REJECTED
    assert cert_mod_ovf.counterexample is not None
    assert "overflow" in cert_mod_ovf.counterexample["reason"]


def test_i64_min_negation_trap_and_minimal_overflow_step_shrinking() -> None:
    comp = compile_source(ADVERSARIAL_V4_SRC, optimization="O1", predictive_exact=True)
    base = compile_source(ADVERSARIAL_V4_SRC, optimization="O1", predictive_exact=False)
    assert comp.ir is not None and base.ir is not None

    # 1. Even step T=2 starting at I64_MIN traps on 0 - I64_MIN at step 1!
    cert_i64min = predictive_verify(base.ir, "neg_toggle", arguments=[2, I64_MIN])
    assert cert_i64min.correctness_class == CorrectnessClass.REJECTED
    assert cert_i64min.counterexample is not None
    assert cert_i64min.counterexample["reason"] == "i64_min_negation_overflow_hazard"
    assert cert_i64min.counterexample["minimal_failing_steps"] == 1

    # Lowered IR must fall back on I64_MIN and trap identically to baseline execute_ir
    for mod_ir in (base.ir, comp.ir):
        try:
            execute_ir(mod_ir, entry="neg_toggle", arguments=[2, I64_MIN])
            raise AssertionError("Expected NumericError overflow on neg_toggle(2, I64_MIN)")
        except NumericError:
            pass
    # T=0 with I64_MIN executes 0 steps and returns I64_MIN cleanly
    assert execute_ir(comp.ir, entry="neg_toggle", arguments=[0, I64_MIN]) == I64_MIN

    # 2. Minimizing first overflowing step on affine_overflow(100, 2)
    cert_ovf = predictive_verify(base.ir, "affine_overflow", arguments=[100, 2])
    assert cert_ovf.correctness_class == CorrectnessClass.REJECTED
    assert cert_ovf.counterexample is not None
    min_k = cert_ovf.counterexample["minimal_failing_steps"]
    assert cert_ovf.counterexample["minimized_from_steps"] == 100
    assert 1 <= min_k < 50
    # Verify min_k - 1 is actually safe and min_k rejects!
    assert predictive_verify(base.ir, "affine_overflow", arguments=[min_k - 1, 2]).allows_execution()
    assert not predictive_verify(base.ir, "affine_overflow", arguments=[min_k, 2]).allows_execution()


def test_strict_domain_separation_and_math_opt_ir_sha_tamper_rejection() -> None:
    comp = compile_source(ADVERSARIAL_V4_SRC, optimization="O1", predictive_exact=True)
    base = compile_source(ADVERSARIAL_V4_SRC, optimization="O1", predictive_exact=False)
    assert comp.ir is not None and base.ir is not None

    # 1. Cross-domain and FP-domain overrides strictly rejected by verifier
    c_mod_on_int = predictive_verify(
        base.ir, "affine_overflow", arguments=[5, 2], arithmetic_domain=ArithmeticDomain.MODULAR
    )
    assert c_mod_on_int.correctness_class == CorrectnessClass.REJECTED

    c_int_on_mod = predictive_verify(
        base.ir, "lcg_mod", arguments=[5, 7, 97], arithmetic_domain=ArithmeticDomain.INT_UNBOUNDED
    )
    assert c_int_on_mod.correctness_class == CorrectnessClass.REJECTED

    for fp_dom in (ArithmeticDomain.F64, ArithmeticDomain.STRICT_F64, ArithmeticDomain.RELAXED_F64, ArithmeticDomain.I64_WRAPPING):
        c_bad_dom = predictive_verify(base.ir, "affine_overflow", arguments=[5, 2], arithmetic_domain=fp_dom)
        assert c_bad_dom.correctness_class == CorrectnessClass.REJECTED

    # 2. Proof checker rejects RELAXED_F64 when unapproved, FLOAT opcodes under SIGNED_I64_CHECKED,
    #    and tampered math_opt_ir_sha preconditions!
    lcg_cert = next(
        c for c in comp.predictive_certificates if c.transformation_id == "predictive_native_ir_lcg_mod_v3"
    )
    # Sanity check: untampered certificate passes
    v_ok = verify_translation_certificate(
        base.ir,
        "lcg_mod",
        lcg_cert,
        target_ir=comp.ir,
        differential_probes=[[5, 7, 97]],
        use_cache=False,
    )
    assert v_ok.accepted is True

    # Tamper target_fn to inject a valid SSA F64X2 splat instruction under SIGNED_I64_CHECKED
    orig_lcg = next(f for f in base.ir.functions if f.name == "lcg_mod")
    n_p = len(orig_lcg.parameters)
    f_regs = tuple(IRRegister(index=p.register, type=p.type) for p in orig_lcg.parameters) + (
        IRRegister(index=n_p, type=IRType.I64),
        IRRegister(index=n_p + 1, type=IRType.F64),
        IRRegister(index=n_p + 2, type=IRType.F64X2),
    )
    bad_blk = IRBasicBlock(
        name="entry",
        instructions=(
            IRInstruction(opcode=IROpcode.CONST, result=n_p, immediate=0),
            IRInstruction(opcode=IROpcode.CONVERT, result=n_p + 1, operands=(n_p,)),
            IRInstruction(opcode=IROpcode.VEC_SPLAT_F64X2, result=n_p + 2, operands=(n_p + 1,)),
            IRInstruction(opcode=IROpcode.RETURN, operands=(n_p,)),
        ),
    )
    bad_f64_fn = replace(orig_lcg, blocks=(bad_blk,), registers=f_regs, memory_objects=())
    bad_f64_mod = replace(base.ir, functions=tuple(bad_f64_fn if f.name == "lcg_mod" else f for f in base.ir.functions))
    f64_inj_cert = replace(
        lcg_cert,
        arithmetic_domain=ArithmeticDomain.SIGNED_I64_CHECKED,
        target_ir_sha=hash_ir_function(bad_f64_fn),
        preconditions=(),
    )
    v_f64_inj = verify_translation_certificate(
        base.ir,
        "lcg_mod",
        f64_inj_cert,
        target_ir=bad_f64_mod,
        use_cache=False,
    )
    assert v_f64_inj.accepted is False
    assert "FLOAT_IN_INTEGER_DOMAIN" in (v_f64_inj.rejection_reason or "")

    # Tamper domain to RELAXED_F64
    v_relaxed = verify_translation_certificate(
        base.ir,
        "lcg_mod",
        replace(lcg_cert, arithmetic_domain=ArithmeticDomain.RELAXED_F64),
        target_ir=comp.ir,
        allow_fp_reassociation=False,
        use_cache=False,
    )
    assert v_relaxed.accepted is False
    assert v_relaxed.rejection_reason == "UNAPPROVED_RELAXED_F64_DOMAIN"

    # Even with allow_fp_reassociation=True, predictive_native_ir integer pass cannot claim F64
    v_fp_int = verify_translation_certificate(
        base.ir,
        "lcg_mod",
        replace(lcg_cert, arithmetic_domain=ArithmeticDomain.RELAXED_F64),
        target_ir=comp.ir,
        allow_fp_reassociation=True,
        use_cache=False,
    )
    assert v_fp_int.accepted is False
    assert "DISALLOWED_ARITHMETIC_DOMAIN" in (v_fp_int.rejection_reason or "")

    # Tamper math_opt_ir_sha precondition
    bad_preconds = tuple(
        "math_opt_ir_sha=" + ("0" * 64) if p.startswith("math_opt_ir_sha=") else p
        for p in lcg_cert.preconditions
    )
    v_sha_tamper = verify_translation_certificate(
        base.ir,
        "lcg_mod",
        replace(lcg_cert, preconditions=bad_preconds),
        target_ir=comp.ir,
        use_cache=False,
    )
    assert v_sha_tamper.accepted is False
    assert v_sha_tamper.rejection_reason == "MATH_OPT_IR_SHA_MISMATCH"


def test_differential_checker_minimizes_prefix_only_counterexample() -> None:
    base = compile_source(ADVERSARIAL_V4_SRC, optimization="O1", predictive_exact=False)
    assert base.ir is not None

    # Orig = rare_branch_500 (matches prefix_exact_500 on n = 0..500, diverges at n >= 501!)
    orig_rare = next(f for f in base.ir.functions if f.name == "rare_branch_500")
    forged_prefix = replace(
        next(f for f in base.ir.functions if f.name == "prefix_exact_500"),
        name="rare_branch_500",
    )
    forged_mod = replace(
        base.ir,
        functions=tuple(forged_prefix if f.name == "rare_branch_500" else f for f in base.ir.functions),
    )

    cert = predictive_verify(base.ir, "prefix_exact_500")
    forged_cert = replace(
        cert,
        transformation_id="predictive_native_ir_rare_branch_500_v3",
        source_ir_sha=hash_ir_function(orig_rare),
        target_ir_sha=hash_ir_function(forged_prefix),
        preconditions=(),
    )

    # Probe [1000, 42] matches for n <= 500, fails at n >= 501 -> shrinker must minimize down to [501, 0]!
    verdict = verify_translation_certificate(
        base.ir,
        "rare_branch_500",
        forged_cert,
        target_ir=forged_mod,
        differential_probes=[[10, 42], [1000, 42]],
        use_cache=False,
    )
    assert verdict.accepted is False
    assert verdict.verified_class == CorrectnessClass.COUNTEREXAMPLE_FOUND
    assert verdict.rejection_reason == "DIFFERENTIAL_TRANSLATION_MISMATCH"
    assert verdict.counterexample is not None
    assert verdict.counterexample["original_probe_args"] == [1000, 42]
    assert verdict.counterexample["minimized_probe_args"] == [501, 0]
    assert verdict.counterexample["probe_args"] == [501, 0]
    assert verdict.counterexample["minimization_evaluations"] > 0
    assert "execute_ir" in verdict.counterexample["reproducible_command"]
