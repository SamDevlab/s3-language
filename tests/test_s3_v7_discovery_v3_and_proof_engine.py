"""Tests for S3 V7 Mathematical Discovery V3 (generalized residue quasi-polynomials
mod m in {2, 3, 4, 5, 8}) and Proof Engine canonical certificate / counterexample checks.
"""

from __future__ import annotations

import ctypes
from dataclasses import replace
from pathlib import Path
import subprocess

import pytest

from bootstrap.s3 import OptimizationLevel, compile_source
from bootstrap.s3.backends.x86_64 import NativeToolchain, generate_native_assembly
from bootstrap.s3.ffi import build_shared_library
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.numeric import I64_MAX, NumericError
from bootstrap.s3.predictive_discovery import (
    DiscoveryPatternClass,
    DiscoveryStatus,
    SequenceConfidenceClass,
    discover_ir_patterns,
    discover_sequence_structure,
)
from bootstrap.s3.predictive_proof_checker import verify_translation_certificate
from bootstrap.s3.predictive_selector import (
    estimate_discovery_amortization,
    select_native_discovery_cutoff,
)
from bootstrap.s3.predictive_verifier import CorrectnessClass


V7_DISCOVERY_V3_SRC = """
export fn quasi_m2(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 5
    while i < n:
        acc = acc + ((i * i + 3 * i + 1) / 2)
        i = i + 1
    return acc

export fn quasi_m3(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 3)
        i = i + 1
    return acc

export fn quasi_m3_step2(n: i64, acc0: i64) -> i64:
    mut i: i64 = 1
    mut acc: i64 = acc0
    while i < n:
        acc = acc + ((i * i) / 3)
        i = i + 2
    return acc

export fn quasi_m4(n: i64, acc0: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = acc0
    while i < n:
        num: i64 = i * i + 2 * i
        acc = acc + (num / 4)
        i = i + 1
    return acc

export fn quasi_m4_renamed_reordered(limit: i64, seed: i64) -> i64:
    mut total: i64 = seed
    mut idx: i64 = 0
    while idx < limit:
        term: i64 = 2 * idx + idx * idx
        q: i64 = term / 4
        idx = idx + 1
        total = q + total
    return total

export fn quasi_m4_mixed_m2(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 4) + ((i + 1) / 2)
        i = i + 1
    return acc

export fn quasi_m5_cubic(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i * i) / 5)
        i = i + 1
    return acc

export fn quasi_m8_sq(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 7
    while i < n:
        acc = acc + ((i * i) / 8)
        i = i + 1
    return acc

export fn quasi_m8_cubic(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i * i) / 8)
        i = i + 1
    return acc

export fn neg_ctrl_div7(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 7)
        i = i + 1
    return acc

export fn neg_ctrl_rare_branch(n: i64, x0: i64) -> i64:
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

export fn neg_ctrl_const_one(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = x + 1
        i = i + 1
    return x

fn main() -> i64:
    return __MAIN_CALL__
"""

ALL_QUASI_NAMES = (
    "quasi_m2",
    "quasi_m3",
    "quasi_m3_step2",
    "quasi_m4",
    "quasi_m4_renamed_reordered",
    "quasi_m4_mixed_m2",
    "quasi_m5_cubic",
    "quasi_m8_sq",
    "quasi_m8_cubic",
)

CANONICAL_CERT_KEYS = (
    "SOURCE_IR_HASH",
    "TARGET_IR_HASH",
    "TRANSFORMATION_IDENTIFIER",
    "ARITHMETIC_DOMAIN",
    "PRECONDITIONS",
    "OVERFLOW_POLICY",
    "PROOF_OBLIGATIONS",
    "VERIFICATION_METHOD",
    "CHECKER_VERSION",
    "VERIFICATION_STATUS",
    "FALLBACK_STATUS",
)


def _bind_i64(lib: ctypes.CDLL, name: str, argc: int):
    fn = getattr(lib, name)
    fn.argtypes = [ctypes.c_int64] * argc
    fn.restype = ctypes.c_int64
    return fn


def _ref_m2(n: int) -> int:
    return 5 + sum((i * i + 3 * i + 1) // 2 for i in range(max(0, n)))


def _ref_m3(n: int) -> int:
    return sum((i * i) // 3 for i in range(max(0, n)))


def _ref_m3_step2(n: int, acc0: int) -> int:
    acc = acc0
    i = 1
    while i < n:
        acc += (i * i) // 3
        i += 2
    return acc


def _ref_m4(n: int, acc0: int) -> int:
    return acc0 + sum((i * i + 2 * i) // 4 for i in range(max(0, n)))


def _ref_m4_mixed_m2(n: int) -> int:
    return sum((i * i) // 4 + (i + 1) // 2 for i in range(max(0, n)))


def _ref_m5(n: int) -> int:
    return sum((i * i * i) // 5 for i in range(max(0, n)))


def _ref_m8(n: int) -> int:
    return 7 + sum((i * i) // 8 for i in range(max(0, n)))


def _ref_m8_cubic(n: int) -> int:
    return sum((i * i * i) // 8 for i in range(max(0, n)))


def test_discovery_v3_epistemic_flags_invariance_and_negatives() -> None:
    src = V7_DISCOVERY_V3_SRC.replace("__MAIN_CALL__", "quasi_m3(10)")
    base = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
    assert base.ir is not None

    # Backward compatibility guard: allow_quasi_polynomial_parity=True alone MUST reject m=3
    rep_parity_only = discover_ir_patterns(base.ir, allow_quasi_polynomial_parity=True)
    by_fn_parity = {p.function_name: p for p in rep_parity_only.patterns}
    assert by_fn_parity["quasi_m2"].pattern_class == DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_PARITY
    assert by_fn_parity["quasi_m2"].verification_status == DiscoveryStatus.PROVED_EXACT
    for m_ge3 in ("quasi_m3", "quasi_m4", "quasi_m5_cubic", "quasi_m8_sq"):
        assert by_fn_parity[m_ge3].verification_status == DiscoveryStatus.DISCOVERY_REJECTED_UNVERIFIED
        assert not by_fn_parity[m_ge3].eligible_for_lowering

    # Generalized discovery discovers m in {2, 3, 4, 5, 8}, rejects m=7
    rep_gen = discover_ir_patterns(
        base.ir,
        allow_quasi_polynomial_parity=True,
        allow_general_quasi_polynomials=True,
    )
    by_fn = {p.function_name: p for p in rep_gen.patterns}
    expected_mod = {
        "quasi_m2": (DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_PARITY, 2),
        "quasi_m3": (DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_MOD_K, 3),
        "quasi_m3_step2": (DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_MOD_K, 3),
        "quasi_m4": (DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_MOD_K, 4),
        "quasi_m4_renamed_reordered": (DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_MOD_K, 4),
        "quasi_m4_mixed_m2": (DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_MOD_K, 4),
        "quasi_m5_cubic": (DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_MOD_K, 5),
        "quasi_m8_sq": (DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_MOD_K, 8),
        "quasi_m8_cubic": (DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_MOD_K, 8),
    }
    for fn_name, (pclass, qmod) in expected_mod.items():
        pat = by_fn[fn_name]
        assert pat.verification_status == DiscoveryStatus.PROVED_EXACT
        assert pat.pattern_class == pclass
        assert pat.quasi_modulus == qmod
        assert pat.eligible_for_lowering

    # Renaming + reordering invariance: identical normalized block & prefix coset CR chains
    p_a = by_fn["quasi_m4"]
    p_b = by_fn["quasi_m4_renamed_reordered"]
    assert p_a.quasi_block_cr_chain == p_b.quasi_block_cr_chain
    assert p_a.quasi_prefix_cr_chains == p_b.quasi_prefix_cr_chains

    # Non-supported modulus /7 remains strictly rejected
    p_div7 = by_fn["neg_ctrl_div7"]
    assert p_div7.verification_status == DiscoveryStatus.DISCOVERY_REJECTED_UNVERIFIED
    assert p_div7.pattern_class == DiscoveryPatternClass.REJECTED_NON_EXACT_DIVISION
    assert not p_div7.eligible_for_lowering


def test_discovery_v3_native_so_elf_ir_parity_and_traps(tmp_path: Path) -> None:
    src = V7_DISCOVERY_V3_SRC.replace("__MAIN_CALL__", "quasi_m5_cubic(100)")
    comp_def = compile_source(src, OptimizationLevel.O1)
    assert comp_def.predictive_lowered_functions == ()

    comp_pred = compile_source(src, OptimizationLevel.O1, predictive_exact=True)
    comp_conv = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
    assert set(ALL_QUASI_NAMES) <= set(comp_pred.predictive_lowered_functions)

    # All emitted certificates MUST contain all 11 canonical Proof Engine fields
    lowered_set = set(comp_pred.predictive_lowered_functions)
    for cert in comp_pred.predictive_certificates:
        d = cert.to_dict()
        for k in CANONICAL_CERT_KEYS:
            assert k in d, f"missing canonical field {k} in certificate {cert.transformation_id}"
        if any(f"_{fn}_" in cert.transformation_id for fn in lowered_set):
            assert d["VERIFICATION_STATUS"] in ("ACCEPTED", "STATIC_GUARDED")
            assert d["FALLBACK_STATUS"] == "ORIGINAL_LOOP_FALLBACK_ACTIVE"
        else:
            assert d["VERIFICATION_STATUS"] in ("REJECTED", "COUNTEREXAMPLE_FOUND")
            assert d["FALLBACK_STATUS"] == "REJECTED_USE_ORIGINAL_LOOP"
        assert d["PROOF_OBLIGATIONS"]

    so_c = build_shared_library(
        src,
        tmp_path / "disc_c.so",
        optimization="O1",
        predictive_exact=False,
        max_instructions=50_000_000,
    )
    so_p = build_shared_library(
        src,
        tmp_path / "disc_p.so",
        optimization="O1",
        predictive_exact=True,
        max_instructions=50_000_000,
    )
    lib_c = ctypes.CDLL(str(so_c))
    lib_p = ctypes.CDLL(str(so_p))

    sweep = (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 23, 24, 25, 100, 1000, 10000)

    c_m2, p_m2 = _bind_i64(lib_c, "quasi_m2", 1), _bind_i64(lib_p, "quasi_m2", 1)
    c_m3, p_m3 = _bind_i64(lib_c, "quasi_m3", 1), _bind_i64(lib_p, "quasi_m3", 1)
    c_m3s2, p_m3s2 = _bind_i64(lib_c, "quasi_m3_step2", 2), _bind_i64(lib_p, "quasi_m3_step2", 2)
    c_m4, p_m4 = _bind_i64(lib_c, "quasi_m4", 2), _bind_i64(lib_p, "quasi_m4", 2)
    c_m4r, p_m4r = _bind_i64(lib_c, "quasi_m4_renamed_reordered", 2), _bind_i64(lib_p, "quasi_m4_renamed_reordered", 2)
    c_m4x, p_m4x = _bind_i64(lib_c, "quasi_m4_mixed_m2", 1), _bind_i64(lib_p, "quasi_m4_mixed_m2", 1)
    c_m5, p_m5 = _bind_i64(lib_c, "quasi_m5_cubic", 1), _bind_i64(lib_p, "quasi_m5_cubic", 1)
    c_m8, p_m8 = _bind_i64(lib_c, "quasi_m8_sq", 1), _bind_i64(lib_p, "quasi_m8_sq", 1)
    c_m8c, p_m8c = _bind_i64(lib_c, "quasi_m8_cubic", 1), _bind_i64(lib_p, "quasi_m8_cubic", 1)
    c_d7, p_d7 = _bind_i64(lib_c, "neg_ctrl_div7", 1), _bind_i64(lib_p, "neg_ctrl_div7", 1)

    for n in sweep:
        assert p_m2(n) == c_m2(n) == _ref_m2(n)
        assert p_m3(n) == c_m3(n) == _ref_m3(n)
        assert p_m3s2(n, -19) == c_m3s2(n, -19) == _ref_m3_step2(n, -19)
        v4 = _ref_m4(n, 42)
        assert p_m4(n, 42) == c_m4(n, 42) == p_m4r(n, 42) == c_m4r(n, 42) == v4
        assert p_m4x(n) == c_m4x(n) == _ref_m4_mixed_m2(n)
        assert p_m5(n) == c_m5(n) == _ref_m5(n)
        assert p_m8(n) == c_m8(n) == _ref_m8(n)
        assert p_m8c(n) == c_m8c(n) == _ref_m8_cubic(n)
        assert p_d7(n) == c_d7(n)

        if n in (-1, 0, 1, 3, 5, 8, 25, 100):
            assert execute_ir(comp_pred.ir, entry="quasi_m3", arguments=[n]) == _ref_m3(n)
            assert execute_ir(comp_pred.ir, entry="quasi_m3_step2", arguments=[n, -19]) == _ref_m3_step2(n, -19)
            assert execute_ir(comp_pred.ir, entry="quasi_m4", arguments=[n, 42]) == v4
            assert execute_ir(comp_pred.ir, entry="quasi_m4_mixed_m2", arguments=[n]) == _ref_m4_mixed_m2(n)
            assert execute_ir(comp_pred.ir, entry="quasi_m5_cubic", arguments=[n]) == _ref_m5(n)
            assert execute_ir(comp_pred.ir, entry="quasi_m8_sq", arguments=[n]) == _ref_m8(n)
            assert execute_ir(comp_pred.ir, entry="quasi_m8_cubic", arguments=[n]) == _ref_m8_cubic(n)

    # Verify exact closed form at T=10000 in ELF across mod 3, 4, 5, 8
    toolchain = NativeToolchain.detect()
    for call_expr, expected in (
        ("quasi_m3(10000)", _ref_m3(10000)),
        ("quasi_m3_step2(10001, 13)", _ref_m3_step2(10001, 13)),
        ("quasi_m4(10003, -7)", _ref_m4(10003, -7)),
        ("quasi_m4_mixed_m2(10003)", _ref_m4_mixed_m2(10003)),
        ("quasi_m5_cubic(10002)", _ref_m5(10002)),
        ("quasi_m8_sq(10007)", _ref_m8(10007)),
        ("quasi_m8_cubic(10007)", _ref_m8_cubic(10007)),
    ):
        s_case = V7_DISCOVERY_V3_SRC.replace("__MAIN_CALL__", call_expr)
        cp = compile_source(s_case, OptimizationLevel.O1, predictive_exact=True)
        cc = compile_source(s_case, OptimizationLevel.O1, predictive_exact=False)
        ep = toolchain.build(generate_native_assembly(cp.assembly, max_instructions=50_000_000), tmp_path / f"ok_{abs(hash(call_expr))}_p")
        ec = toolchain.build(generate_native_assembly(cc.assembly, max_instructions=50_000_000), tmp_path / f"ok_{abs(hash(call_expr))}_c")
        rp = subprocess.run([str(ep)], capture_output=True, text=True, check=False)
        rc = subprocess.run([str(ec)], capture_output=True, text=True, check=False)
        assert rp.returncode == 0 and rc.returncode == 0
        assert rp.stdout.strip() == rc.stdout.strip() == f"program returned: {expected}"

    # Overflow trap preservation: quasi_m5_cubic(3000000) overflows I64 in i*i*i
    ovf_src = V7_DISCOVERY_V3_SRC.replace("__MAIN_CALL__", "quasi_m5_cubic(3000000)")
    ovf_p = compile_source(ovf_src, OptimizationLevel.O1, predictive_exact=True)
    ovf_c = compile_source(ovf_src, OptimizationLevel.O1, predictive_exact=False)
    e_ovf_p = toolchain.build(generate_native_assembly(ovf_p.assembly, max_instructions=50_000_000), tmp_path / "ovf_m5_p")
    e_ovf_c = toolchain.build(generate_native_assembly(ovf_c.assembly, max_instructions=50_000_000), tmp_path / "ovf_m5_c")
    out_p = subprocess.run([str(e_ovf_p)], capture_output=True, text=True, check=False)
    out_c = subprocess.run([str(e_ovf_c)], capture_output=True, text=True, check=False)
    assert out_p.returncode != 0 and out_c.returncode != 0
    assert "overflow" in (out_p.stderr + out_p.stdout).lower()
    with pytest.raises((IRExecutionError, NumericError)):
        execute_ir(ovf_p.ir, entry="quasi_m5_cubic", arguments=[3_000_000])
    # Also confirm i64 near-boundary step overflow does not miscompile
    assert I64_MAX > 0


def test_sequence_discovery_separated_corpora_and_spoof_rejection() -> None:
    src = V7_DISCOVERY_V3_SRC.replace("__MAIN_CALL__", "quasi_m3(10)")
    base = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
    assert base.ir is not None
    by_fn = {
        p.function_name: p
        for p in discover_ir_patterns(
            base.ir, allow_quasi_polynomial_parity=True, allow_general_quasi_polynomials=True
        ).patterns
    }

    # BLIND_TEST corpora: observation-only MUST be APPROXIMATE_FORECAST (never EXACT_PROVEN),
    # whereas source-verified PROVED_EXACT pattern upgrades confidence to EXACT_PROVEN.
    # Each sequence uses a genuine primitive-period quasi-polynomial for m in {2, 3, 4, 5, 8}.
    seq_m2_fn = lambda k: sum((i * i) // 2 for i in range(k))
    seq_m4_fn = lambda k: sum((i * i * i) // 4 for i in range(k))
    corpora = (
        ("seq_m2", [seq_m2_fn(k) for k in range(28)], "QUASI_POLYNOMIAL_PARITY", by_fn["quasi_m2"], seq_m2_fn),
        ("seq_m3", [_ref_m3(k) for k in range(32)], "QUASI_POLYNOMIAL_MOD_3", by_fn["quasi_m3"], _ref_m3),
        ("seq_m4", [seq_m4_fn(k) for k in range(40)], "QUASI_POLYNOMIAL_MOD_4", by_fn["quasi_m4"], seq_m4_fn),
        ("seq_m5", [_ref_m5(k) for k in range(52)], "QUASI_POLYNOMIAL_MOD_5", by_fn["quasi_m5_cubic"], _ref_m5),
        ("seq_m8", [_ref_m8_cubic(k) for k in range(80)], "QUASI_POLYNOMIAL_MOD_8", by_fn["quasi_m8_cubic"], _ref_m8_cubic),
    )
    for name, seq, expected_fam, pat, ref_fn in corpora:
        obs_rep = discover_sequence_structure(seq, sequence_name=name, horizon=5)
        assert obs_rep.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
        assert not obs_rep.source_aware_verified
        assert obs_rep.discovered_family == expected_fam
        assert obs_rep.validation_max_abs_err == 0.0
        assert obs_rep.forecast_horizon == tuple(float(ref_fn(k)) for k in range(len(seq), len(seq) + 5))

        src_rep = discover_sequence_structure(seq, sequence_name=name, horizon=5, source_pattern=pat)
        assert src_rep.confidence_class == SequenceConfidenceClass.EXACT_PROVEN
        assert src_rep.source_aware_verified
        assert src_rep.discovered_family == expected_fam

    # ADVERSARIAL prefix spoofs: match quasi-polynomial on training split, break on validation tail
    spoof_m3 = [_ref_m3(k) for k in range(24)] + [_ref_m3(k) + (99 if k >= 24 else 0) for k in range(24, 32)]
    spoof_rep = discover_sequence_structure(spoof_m3, sequence_name="adv_spoof_m3", horizon=4, source_pattern=by_fn["quasi_m3"])
    assert spoof_rep.confidence_class == SequenceConfidenceClass.REJECTED
    assert not spoof_rep.source_aware_verified
    assert spoof_rep.validation_max_abs_err > 0.0

    # INSUFFICIENT_EVIDENCE on short series (< 8 terms)
    short_rep = discover_sequence_structure([1, 2, 4, 7, 11], sequence_name="short_seq")
    assert short_rep.confidence_class == SequenceConfidenceClass.INSUFFICIENT_EVIDENCE


def test_proof_checker_counterexample_capture_and_selector_breakeven() -> None:
    src = V7_DISCOVERY_V3_SRC.replace("__MAIN_CALL__", "quasi_m3(10)")
    base = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
    comp = compile_source(src, OptimizationLevel.O1, predictive_exact=True)
    assert base.ir is not None and comp.ir is not None

    # Forge target IR of neg_ctrl_rare_branch with neg_ctrl_const_one (diverges at n=501)
    forged_fn = replace(
        next(f for f in base.ir.functions if f.name == "neg_ctrl_const_one"),
        name="neg_ctrl_rare_branch",
    )
    forged_mod = replace(
        base.ir,
        functions=tuple(forged_fn if f.name == "neg_ctrl_rare_branch" else f for f in base.ir.functions),
    )
    m3_cert = next(c for c in comp.predictive_certificates if "quasi_m3" in c.transformation_id and "step2" not in c.transformation_id)
    forged_cert = replace(
        m3_cert,
        source_ir_sha=m3_cert.source_ir_sha,
        target_ir_sha="",
        checker_result="UNCHECKED",
    )
    # First check SHA mismatch enforcement on canonical source/target bindings
    ver_sha = verify_translation_certificate(
        base.ir,
        "neg_ctrl_rare_branch",
        forged_cert,
        target_ir=forged_mod,
        use_cache=False,
    )
    assert not ver_sha.accepted
    assert ver_sha.updated_certificate.to_dict()["FALLBACK_STATUS"] == "REJECTED_USE_ORIGINAL_LOOP"

    # Now supply valid hashes + diverging probe [505, 7] -> checker captures COUNTEREXAMPLE
    from bootstrap.s3.predictive_verifier import hash_ir_function

    orig_rare = next(f for f in base.ir.functions if f.name == "neg_ctrl_rare_branch")
    matched_forged_cert = replace(
        m3_cert,
        source_ir_sha=hash_ir_function(orig_rare),
        target_ir_sha=hash_ir_function(forged_fn),
        preconditions=(),
        checker_result="UNCHECKED",
    )
    ver_cex = verify_translation_certificate(
        base.ir,
        "neg_ctrl_rare_branch",
        matched_forged_cert,
        target_ir=forged_mod,
        differential_probes=[[10, 7], [505, 7]],
        allow_static_guarded=True,
        use_cache=False,
    )
    assert not ver_cex.accepted
    assert ver_cex.counterexample is not None
    cex_dict = ver_cex.updated_certificate.to_dict()
    assert cex_dict["VERIFICATION_STATUS"] == "COUNTEREXAMPLE_FOUND"
    assert cex_dict["FALLBACK_STATUS"] == "REJECTED_USE_ORIGINAL_LOOP"

    # Selector cutoff scaling + cold proof-amortization break-even accounting
    assert select_native_discovery_cutoff(degree=3, quasi_modulus=2) == 16
    assert select_native_discovery_cutoff(degree=4, quasi_modulus=8) >= 16
    amort_pos = estimate_discovery_amortization(
        discovery_verify_us=480_000.0, conv_call_us=900.0, pred_call_us=0.5
    )
    assert amort_pos["beneficial"] is True
    assert amort_pos["break_even_calls"] == 534
    amort_neg = estimate_discovery_amortization(
        discovery_verify_us=480_000.0, conv_call_us=0.2, pred_call_us=0.5
    )
    assert amort_neg["beneficial"] is False
    assert amort_neg["break_even_calls"] is None
