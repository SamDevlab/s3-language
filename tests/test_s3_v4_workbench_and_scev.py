"""Tests for Scientific Workbench V9 compiler-explain CLI/API and verified SCEV/CR prototype."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WORKBENCH = REPO_ROOT / "tools" / "s3_science.py"

from labs.tooling.compiler_explain import explain_compilation
from bootstrap.s3.pipeline import OptimizationLevel, compile_source
from bootstrap.s3.predictive_scev import (
    analyze_scev_module,
    cr_add,
    cr_const,
    cr_integrate,
    cr_linear,
    cr_mul,
    cr_shift,
    sym_const,
    sym_param,
    verify_scev_against_ir,
)


def _run_cli(args: list[str]) -> dict:
    proc = subprocess.run(
        [sys.executable, str(WORKBENCH), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_cr_algebra_identities() -> None:
    # Phi(k) = 2*k + 3 = {3, +, 2}_k, Psi(k) = (a*k + b) = {b, +, a}_k
    k_chain = cr_linear(sym_const(0), sym_const(1))
    k_sq = cr_mul(k_chain, k_chain)
    k_cube = cr_mul(k_sq, k_chain)
    sum_cubes = cr_integrate(sym_const(0), k_cube)
    for n in range(0, 12):
        expected = sum(i**3 for i in range(n))
        assert sum_cubes.evaluate(n) == expected
        assert cr_shift(k_sq).evaluate(n) == (n + 1) ** 2

    lin_sym = cr_linear(sym_param(1), sym_param(0))  # a*k + b
    prod_sym = cr_mul(lin_sym, cr_add(k_chain, cr_const(sym_const(1))))  # (a*k + b)*(k + 1)
    integ_sym = cr_integrate(sym_const(7), prod_sym)
    for a, b, n in [(2, 5, 0), (2, 5, 6), (-3, 4, 9)]:
        expected = 7 + sum((a * k + b) * (k + 1) for k in range(n))
        assert integ_sym.evaluate(n, {0: a, 1: b}) == expected


def test_scev_polynomial_and_cascaded_chains_ir_parity() -> None:
    src = """
export fn poly_acc(n: i64) -> i64:
    mut acc: i64 = 5
    mut i: i64 = 0
    while i < n:
        acc = acc + i * i + 2 * i + 1
        i = i + 1
    return acc

export fn triangular_cubic(n: i64) -> i64:
    mut s1: i64 = 0
    mut s2: i64 = 0
    mut i: i64 = 0
    while i < n:
        s1 = s1 + i * i
        s2 = s2 + s1
        i = i + 1
    return s2

export fn strided_inclusive_temp(a: i64, n: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 1
    while i <= n:
        mut tmp: i64 = (a + i) * i
        acc = acc + tmp
        i = i + 3
    return acc

export fn main() -> i64:
    return poly_acc(4) + triangular_cubic(4) + strided_inclusive_temp(2, 10)
"""
    comp = compile_source(src, optimization=OptimizationLevel.O1)
    ir_mod, _ = comp.require_ordinary_artifacts()
    reports = analyze_scev_module(ir_mod)

    assert reports["poly_acc"].eligible_loops == 1
    assert reports["poly_acc"].max_degree == 3
    assert reports["triangular_cubic"].eligible_loops == 1
    assert reports["triangular_cubic"].max_degree == 4
    assert reports["strided_inclusive_temp"].eligible_loops == 1
    assert reports["strided_inclusive_temp"].max_degree == 3

    v1 = verify_scev_against_ir(ir_mod, "poly_acc", [[0], [1], [2], [7], [15], [30]])
    v2 = verify_scev_against_ir(ir_mod, "triangular_cubic", [[0], [1], [2], [6], [12], [25]])
    v3 = verify_scev_against_ir(ir_mod, "strided_inclusive_temp", [[2, 0], [2, 1], [3, 10], [-4, 17]])
    assert v1["verified"] is True and v1["mismatches"] == []
    assert v2["verified"] is True and v2["mismatches"] == []
    assert v3["verified"] is True and v3["mismatches"] == []


def test_scev_negative_controls_reject_soundly() -> None:
    src = """
export fn helper(v: i64) -> i64:
    return v + 3

export fn neg_impure(n: i64) -> i64:
    mut s: i64 = 0
    mut i: i64 = 0
    while i < n:
        s = s + helper(i)
        i = i + 1
    return s

export fn neg_exponential(n: i64) -> i64:
    mut s: i64 = 1
    mut i: i64 = 0
    while i < n:
        s = s * 2
        i = i + 1
    return s

export fn neg_divide(n: i64) -> i64:
    mut s: i64 = 0
    mut i: i64 = 1
    while i <= n:
        s = s + (n / i)
        i = i + 1
    return s

export fn neg_dynamic_step(n: i64) -> i64:
    mut s: i64 = 0
    mut step: i64 = 1
    mut i: i64 = 0
    while i < n:
        s = s + i
        step = step + 1
        i = i + step
    return s

export fn neg_early_return(n: i64) -> i64:
    mut s: i64 = 0
    mut i: i64 = 0
    while i < n:
        match i <=> 3:
            0:
                return s
            else:
                s = s + i
        i = i + 1
    return s

export fn neg_slice_store(xs: &mut [i64]) -> i64:
    n: i64 = len(xs)
    mut i: i64 = 0
    while i < n:
        xs[i] = i * i
        i = i + 1
    return xs[0]

export fn neg_static_overflow() -> i64:
    mut s: i64 = 0
    mut i: i64 = 0
    while i < 100000:
        mut p2: i64 = i * i
        s = s + p2 * p2
        i = i + 1
    return s

export fn main() -> i64:
    return neg_impure(3) + neg_exponential(3) + neg_divide(3) + neg_dynamic_step(5) + neg_early_return(5)
"""
    comp = compile_source(src, optimization=OptimizationLevel.O1)
    ir_mod, _ = comp.require_ordinary_artifacts()
    reports = analyze_scev_module(ir_mod)

    assert reports["neg_impure"].eligible_loops == 0
    assert reports["neg_impure"].loops[0].rejection_reason == "NEGATIVE_CONTROL_IMPURE_CALL"

    assert reports["neg_exponential"].eligible_loops == 0
    assert reports["neg_exponential"].loops[0].rejection_reason == "NEGATIVE_CONTROL_NON_POLYNOMIAL_RECURRENCE"

    assert reports["neg_divide"].eligible_loops == 0
    assert reports["neg_divide"].loops[0].rejection_reason == "NEGATIVE_CONTROL_NON_POLYNOMIAL_RECURRENCE"

    assert reports["neg_dynamic_step"].eligible_loops == 0
    assert reports["neg_dynamic_step"].loops[0].rejection_reason == "NEGATIVE_CONTROL_NON_CONSTANT_INDUCTION_STEP"

    assert reports["neg_early_return"].eligible_loops == 0
    assert "EXIT" in (reports["neg_early_return"].loops[0].rejection_reason or "")

    assert reports["neg_slice_store"].eligible_loops == 0
    assert reports["neg_slice_store"].loops[0].rejection_reason == "NEGATIVE_CONTROL_MEMORY_SIDE_EFFECT"

    assert reports["neg_static_overflow"].eligible_loops == 0
    assert reports["neg_static_overflow"].loops[0].rejection_reason == "NEGATIVE_CONTROL_SIGNED_I64_OVERFLOW_AT_BOUND"


def test_workbench_v9_compiler_explain_cli_and_flags(tmp_path: Path) -> None:
    out_dir = tmp_path / "explain_bundle"
    all_payload = _run_cli(["compiler-explain", "--preset", "all", "--out-dir", str(out_dir)])
    assert all_payload["workbench_version"] == "9.0"
    assert all_payload["command"] == "compiler-explain"
    assert all_payload["default_predictive_exact"] is False
    assert all_payload["default_allow_fp_reassociation"] is False
    assert set(all_payload["suites"].keys()) == {
        "predictive-affine",
        "scev-polynomial",
        "strict-fp-reduction",
        "poisson-kernel",
        "negative-control",
    }

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["explain_sha256"] == hashlib.sha256((out_dir / "explain.json").read_bytes()).hexdigest()

    pred_suite = all_payload["suites"]["predictive-affine"]
    assert pred_suite["summary"]["predictive_lowered_functions"] == ["lcg_mod"]
    pred_fns = {f["function_name"]: f for f in pred_suite["functions"]}
    assert pred_fns["lcg_mod"]["predictive_recurrence"]["decision_status"] == "APPLIED"
    assert pred_fns["lcg_mod"]["predictive_recurrence"]["proof_status"]["checker_accepted"] is True
    assert pred_fns["sum_small"]["predictive_recurrence"]["applied_or_rejected_reason"] == "SELECTOR_USE_CONVENTIONAL_STATIC_SMALL_T"

    fp_strict = all_payload["suites"]["strict-fp-reduction"]
    fp_fns = {f["function_name"]: f for f in fp_strict["functions"]}
    assert fp_fns["vec_scale_add"]["vectorization"]["applied"] == 1
    assert fp_fns["vec_scale_add"]["vectorization"]["vector_isa"] == "AVX2"
    assert fp_fns["vec_scale_add"]["vectorization"]["vector_width"] == 4
    assert fp_fns["dot_product"]["vectorization"]["applied"] == 0
    assert "STRICT_FP_REDUCTION_REASSOCIATION_FORBIDDEN" in fp_fns["dot_product"]["vectorization"]["reject_reasons"]
    assert fp_fns["dot_product"]["vectorization"]["strict_fp_reassoc_unlockable"] is True

    fp_reassoc = _run_cli(["compiler-explain", "--preset", "strict-fp-reduction", "--allow-fp-reassociation"])
    assert fp_reassoc["requested_allow_fp_reassociation"] is True
    fp_reassoc_fns = {f["function_name"]: f for f in fp_reassoc["functions"]}
    assert fp_reassoc_fns["dot_product"]["vectorization"]["applied"] == 1

    poisson_file = _run_cli(["compiler-explain", "--file", "examples/horizons_v4/s3_sci_numerics_v5.s3"])
    p_fns = {f["function_name"]: f for f in poisson_file["functions"]}
    cg = p_fns["cg_solve_csr_jacobi_chunk"]
    assert cg["vectorization"]["applied"] >= 3
    assert cg["vectorization"]["strict_fp_reassoc_unlockable"] is True
    assert "total_vregs" in cg["backend_cost_and_allocation"]
