"""V8 Discovery V4: arbitrary-modulus quasi-polynomials (m in 6,7,9,10,12,15,16),
dynamic LCM mixed-divisor loops, loop-local scratch temporaries, shifted quadratic
non-negativity proofs, and dual-backend (S3 Native + S3-to-GCC) execution parity.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess

from bootstrap.s3.c_backend import check_c_obligations, emit_c_module
from bootstrap.s3.ffi import build_shared_library
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import OptimizationLevel, compile_source
from bootstrap.s3.predictive_discovery import (
    DiscoveryPatternClass,
    DiscoveryStatus,
    SequenceConfidenceClass,
    discover_ir_patterns,
    discover_sequence_structure,
)

V8_DISCOVERY_V4_SRC = """
export fn quasi_m6(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 6)
        i = i + 1
    return acc

export fn quasi_m7(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 7)
        i = i + 1
    return acc

export fn quasi_m7_renamed_reordered(limit_val: i64) -> i64:
    mut total_sum: i64 = 0
    mut idx: i64 = 0
    while idx < limit_val:
        mut sq: i64 = idx * idx
        mut term: i64 = sq / 7
        idx = idx + 1
        total_sum = total_sum + term
    return total_sum

export fn quasi_m9(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 9)
        i = i + 1
    return acc

export fn quasi_m10(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 10)
        i = i + 1
    return acc

export fn quasi_m12(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 12)
        i = i + 1
    return acc

export fn quasi_m16(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 16)
        i = i + 1
    return acc

export fn quasi_lcm_6(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + (i / 2) + (i / 3)
        i = i + 1
    return acc

export fn quasi_lcm_15_rem(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i - ((i / 3) * 3)) * (i - ((i / 5) * 5)))
        i = i + 1
    return acc

export fn quasi_m6_with_locals(n: i64) -> i64:
    mut i: i64 = 0
    mut q: i64 = 0
    mut r: i64 = 0
    mut acc: i64 = 0
    while i < n:
        q = i / 6
        r = i - (q * 6)
        acc = acc + (r * r)
        i = i + 1
    return acc

export fn quasi_m6_shifted(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + (((i - 5) * (i - 5)) / 6)
        i = i + 1
    return acc

export fn neg_ctrl_div37(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 37)
        i = i + 1
    return acc

fn main() -> i64:
    return quasi_m7(20)
"""


def _bind_i64(lib: ctypes.CDLL, name: str, argc: int = 1):
    fn = getattr(lib, name)
    fn.argtypes = [ctypes.c_int64] * argc
    fn.restype = ctypes.c_int64
    return fn


def _ref_oracle(fn_name: str, n: int) -> int:
    if n <= 0:
        return 0
    if fn_name in ("quasi_m6",):
        return sum((i * i) // 6 for i in range(n))
    if fn_name in ("quasi_m7", "quasi_m7_renamed_reordered"):
        return sum((i * i) // 7 for i in range(n))
    if fn_name == "quasi_m9":
        return sum((i * i) // 9 for i in range(n))
    if fn_name == "quasi_m10":
        return sum((i * i) // 10 for i in range(n))
    if fn_name == "quasi_m12":
        return sum((i * i) // 12 for i in range(n))
    if fn_name == "quasi_m16":
        return sum((i * i) // 16 for i in range(n))
    if fn_name == "quasi_lcm_6":
        return sum((i // 2) + (i // 3) for i in range(n))
    if fn_name == "quasi_lcm_15_rem":
        return sum((i % 3) * (i % 5) for i in range(n))
    if fn_name == "quasi_m6_with_locals":
        return sum((i % 6) ** 2 for i in range(n))
    if fn_name == "quasi_m6_shifted":
        return sum(((i - 5) * (i - 5)) // 6 for i in range(n))
    if fn_name == "neg_ctrl_div37":
        return sum((i * i) // 37 for i in range(n))
    raise ValueError(fn_name)


def test_discovery_v4_general_moduli_lcm_scratch_and_invariance() -> None:
    base = compile_source(V8_DISCOVERY_V4_SRC, OptimizationLevel.O1, predictive_exact=False)
    assert base.ir is not None

    # V3 flags alone reject m=7, 6, 9, 10, 12, 16
    rep_v3 = discover_ir_patterns(
        base.ir,
        allow_quasi_polynomial_parity=True,
        allow_general_quasi_polynomials=True,
        allow_arbitrary_quasi_polynomials=False,
    )
    by_v3 = {p.function_name: p for p in rep_v3.patterns}
    assert by_v3["quasi_m7"].verification_status == DiscoveryStatus.DISCOVERY_REJECTED_UNVERIFIED

    # V4 flag discovers all m in {6, 7, 9, 10, 12, 15, 16}, LCM mixed divisors, scratch temps, and shifted quadratics
    rep_v4 = discover_ir_patterns(
        base.ir,
        allow_quasi_polynomial_parity=True,
        allow_general_quasi_polynomials=True,
        allow_arbitrary_quasi_polynomials=True,
    )
    by_v4 = {p.function_name: p for p in rep_v4.patterns}

    expected = {
        "quasi_m6": 6,
        "quasi_m7": 7,
        "quasi_m7_renamed_reordered": 7,
        "quasi_m9": 9,
        "quasi_m10": 10,
        "quasi_m12": 12,
        "quasi_m16": 16,
        "quasi_lcm_6": 6,
        "quasi_lcm_15_rem": 15,
        "quasi_m6_with_locals": 6,
        "quasi_m6_shifted": 6,
    }
    for fn_name, qmod in expected.items():
        pat = by_v4[fn_name]
        assert pat.verification_status == DiscoveryStatus.PROVED_EXACT, (fn_name, pat.rejection_reason)
        assert pat.pattern_class == DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_MOD_K
        assert pat.quasi_modulus == qmod
        assert pat.eligible_for_lowering

    # Syntactic invariance under variable renaming, statement reordering, and local intermediate variables
    p7 = by_v4["quasi_m7"]
    p7_alt = by_v4["quasi_m7_renamed_reordered"]
    assert p7.quasi_block_cr_chain == p7_alt.quasi_block_cr_chain
    assert p7.quasi_prefix_cr_chains == p7_alt.quasi_prefix_cr_chains

    # Out-of-budget modulus /37 > 32 remains strictly rejected
    p37 = by_v4["neg_ctrl_div37"]
    assert p37.verification_status == DiscoveryStatus.DISCOVERY_REJECTED_UNVERIFIED
    assert p37.pattern_class == DiscoveryPatternClass.REJECTED_NON_EXACT_DIVISION
    assert not p37.eligible_for_lowering


def test_discovery_v4_dual_backend_native_and_gcc_parity(tmp_path: Path) -> None:
    comp_pred = compile_source(V8_DISCOVERY_V4_SRC, OptimizationLevel.O1, predictive_exact=True)
    lowered_expected = {
        "quasi_m6",
        "quasi_m7",
        "quasi_m7_renamed_reordered",
        "quasi_m9",
        "quasi_m10",
        "quasi_m12",
        "quasi_m16",
        "quasi_lcm_6",
        "quasi_lcm_15_rem",
        "quasi_m6_with_locals",
        "quasi_m6_shifted",
    }
    assert lowered_expected <= set(comp_pred.predictive_lowered_functions)
    assert "neg_ctrl_div37" not in comp_pred.predictive_lowered_functions

    # 1. Build Native S3 .so from predictive source
    so_s3 = build_shared_library(
        V8_DISCOVERY_V4_SRC,
        tmp_path / "v4_s3_pred.so",
        optimization="O1",
        predictive_exact=True,
        max_instructions=50_000_000,
    )

    # 2. Emit C from the EXACT SAME transformed S3 IR and compile with GCC -O3
    c_res = emit_c_module(comp_pred.ir)
    chk = check_c_obligations(c_res.c_source, comp_pred.ir, c_res.exported_functions, c_header=c_res.c_header)
    assert chk["ok"], chk["problems"]

    c_path = tmp_path / "v4_gcc_pred.c"
    so_gcc = tmp_path / "v4_gcc_pred.so"
    c_path.write_text(c_res.c_source, encoding="utf-8")
    subprocess.run(
        ["gcc", "-O3", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(so_gcc)],
        check=True,
    )

    lib_s3 = ctypes.CDLL(str(so_s3))
    lib_gcc = ctypes.CDLL(str(so_gcc))

    all_fns = tuple(sorted(lowered_expected)) + ("neg_ctrl_div37",)
    sweep = (-3, -1, 0, 1, 2, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 31, 32, 33, 64, 100, 1000, 10000)

    for fn_name in all_fns:
        f_s3 = _bind_i64(lib_s3, fn_name, 1)
        f_gcc = _bind_i64(lib_gcc, fn_name, 1)
        for n in sweep:
            ref = _ref_oracle(fn_name, n)
            v_s3 = f_s3(n)
            v_gcc = f_gcc(n)
            assert v_s3 == ref, (fn_name, n, v_s3, ref)
            assert v_gcc == ref, (fn_name, n, v_gcc, ref)
            if n in (-1, 0, 1, 7, 16, 35, 100):
                assert execute_ir(comp_pred.ir, entry=fn_name, arguments=[n]) == ref


def test_discovery_v4_sequence_mod7_mod16_and_epistemic_separation() -> None:
    base = compile_source(V8_DISCOVERY_V4_SRC, OptimizationLevel.O1, predictive_exact=False)
    ir_rep = discover_ir_patterns(
        base.ir,
        "quasi_m7",
        allow_quasi_polynomial_parity=True,
        allow_general_quasi_polynomials=True,
        allow_arbitrary_quasi_polynomials=True,
    )
    pat_m7 = ir_rep.patterns[0]
    assert pat_m7.verification_status == DiscoveryStatus.PROVED_EXACT

    seq_m7 = [_ref_oracle("quasi_m7", k) for k in range(56)]
    obs_m7 = discover_sequence_structure(seq_m7, sequence_name="obs_m7", horizon=4)
    assert obs_m7.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert obs_m7.discovered_family == "QUASI_POLYNOMIAL_MOD_7"
    assert not obs_m7.source_aware_verified
    assert obs_m7.validation_max_abs_err == 0.0
    assert obs_m7.forecast_horizon == tuple(float(_ref_oracle("quasi_m7", k)) for k in range(56, 60))

    src_m7 = discover_sequence_structure(seq_m7, sequence_name="src_m7", horizon=4, source_pattern=pat_m7)
    assert src_m7.confidence_class == SequenceConfidenceClass.EXACT_PROVEN
    assert src_m7.source_aware_verified

    seq_m16 = [(k * k + k) // 16 for k in range(128)]
    obs_m16 = discover_sequence_structure(seq_m16, sequence_name="obs_m16", horizon=3)
    assert obs_m16.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert obs_m16.discovered_family == "QUASI_POLYNOMIAL_MOD_16"
    assert obs_m16.validation_max_abs_err == 0.0
    assert obs_m16.forecast_horizon == tuple(float((k * k + k) // 16) for k in range(128, 131))
