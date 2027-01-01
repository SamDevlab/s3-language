"""Tests for S3 V6 Numerical Pattern Discovery V2, Parity Quasi-Polynomials & x86-64 ALU/Bitwise."""

from __future__ import annotations

import ctypes
from pathlib import Path

from bootstrap.s3 import OptimizationLevel, compile_source
from bootstrap.s3.backends.x86_64 import InstructionBudgetMode, X8664Backend
from bootstrap.s3.backends.x86_64.instruction_budget import plan_budget_segments
from bootstrap.s3.ffi import build_shared_library_from_compilation
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.predictive_discovery import (
    DiscoveryPatternClass,
    DiscoveryStatus,
    SequenceConfidenceClass,
    discover_ir_patterns,
    discover_sequence_structure,
)
from bootstrap.s3.predictive_native_lowering import apply_predictive_native_lowering


def _c_i64_call(so_path: Path, fn_name: str, argtypes: list[object], *args: int) -> int:
    lib = ctypes.CDLL(str(so_path))
    fn = getattr(lib, fn_name)
    fn.argtypes = argtypes
    fn.restype = ctypes.c_int64
    return int(fn(*args))


def test_v6_quasi_polynomial_parity_discovery_and_native_lowering(tmp_path: Path) -> None:
    source = """
export fn floor_half_sq(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        term: i64 = (i * i) / 2
        acc = acc + term
        i = i + 1
    return acc

export fn floor_half_quad(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 5
    while i < n:
        num: i64 = i * i + 3 * i + 1
        acc = acc + (num / 2)
        i = i + 1
    return acc

fn main() -> i64:
    return floor_half_sq(6) + floor_half_quad(6)
"""
    comp_default = compile_source(source, OptimizationLevel.O1)
    assert comp_default.predictive_lowered_functions == ()

    rep = discover_ir_patterns(
        comp_default.ir,
        allow_quasi_polynomial_parity=True,
    )
    by_name = {p.function_name: p for p in rep.patterns}
    for fn_name in ("floor_half_sq", "floor_half_quad"):
        pat = by_name[fn_name]
        assert pat.pattern_class == DiscoveryPatternClass.DISCOVERED_QUASI_POLYNOMIAL_PARITY
        assert pat.verification_status == DiscoveryStatus.PROVED_EXACT
        assert pat.eligible_for_lowering is True
        assert pat.parity_pair_cr_chain is not None
        assert pat.parity_rem_cr_chain is not None

    lowered = apply_predictive_native_lowering(
        comp_default.ir,
        source_text=source,
        small_t_cutoff=6,
        allow_quasi_polynomial_parity=True,
    )
    assert set(lowered.lowered_functions) == {"floor_half_sq", "floor_half_quad"}
    for cert in lowered.certificates:
        assert cert.checker_result in ("ACCEPTED", "STATIC_GUARDED")

    # Verify IR-level and native x86-64 parity across negative, zero, odd, even, and large n
    so_def = build_shared_library_from_compilation(comp_default, tmp_path / "def_parity.so")
    for fn_name in ("floor_half_sq", "floor_half_quad"):
        for n in (-3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 50, 51, 200, 201):
            ref = execute_ir(comp_default.ir, entry=fn_name, arguments=[n])
            low_val = execute_ir(lowered.module, entry=fn_name, arguments=[n])
            native_val = _c_i64_call(so_def, fn_name, [ctypes.c_int64], n)
            assert low_val == ref, f"{fn_name}({n}): lowered={low_val} != ref={ref}"
            assert native_val == ref


def test_v6_mod3_non_exact_division_still_rejected_under_parity_mode() -> None:
    source = """
export fn floor_third_sq(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 3)
        i = i + 1
    return acc

fn main() -> i64:
    return floor_third_sq(5)
"""
    comp = compile_source(source, OptimizationLevel.O1)
    rep = discover_ir_patterns(comp.ir, "floor_third_sq", allow_quasi_polynomial_parity=True)
    assert rep.patterns[0].verification_status == DiscoveryStatus.DISCOVERY_REJECTED_UNVERIFIED
    assert rep.patterns[0].eligible_for_lowering is False


def test_v6_observation_only_vs_source_aware_sequence_discovery() -> None:
    # 1. Insufficient evidence (L < 8)
    r_short = discover_sequence_structure([1, 4, 9, 16, 25], sequence_name="short_squares")
    assert r_short.confidence_class == SequenceConfidenceClass.INSUFFICIENT_EVIDENCE

    # 2. Observation-only polynomial -> APPROXIMATE_FORECAST (never claims EXACT_PROVEN without IR proof)
    seq_cubes = [k * k * k + 2 * k for k in range(16)]
    r_poly_obs = discover_sequence_structure(seq_cubes, sequence_name="obs_cubes", horizon=3)
    assert r_poly_obs.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_poly_obs.discovered_family == "POLYNOMIAL_FINITE_DIFFERENCE"
    assert r_poly_obs.validation_max_abs_err == 0.0
    assert r_poly_obs.forecast_horizon == tuple(float(k * k * k + 2 * k) for k in range(16, 19))

    # 3. Source-aware polynomial -> EXACT_PROVEN
    src = """
export fn sum_tri(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + (i * (i + 1)) / 2
        i = i + 1
    return acc
fn main() -> i64:
    return sum_tri(5)
"""
    ir_rep = discover_ir_patterns(src, "sum_tri")
    seq_tri = [k * (k - 1) * (k + 1) // 6 for k in range(16)]
    r_poly_src = discover_sequence_structure(
        seq_tri,
        sequence_name="src_tri",
        source_pattern=ir_rep.patterns[0],
    )
    assert r_poly_src.confidence_class == SequenceConfidenceClass.EXACT_PROVEN
    assert r_poly_src.source_aware_verified is True

    # 4. Observation-only parity quasi-polynomial: floor(k^2 / 2)
    seq_quasi = [(k * k) // 2 for k in range(20)]
    r_quasi = discover_sequence_structure(seq_quasi, sequence_name="floor_half_sq_seq", horizon=4)
    assert r_quasi.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_quasi.discovered_family == "QUASI_POLYNOMIAL_PARITY"
    assert r_quasi.forecast_horizon == tuple(float((k * k) // 2) for k in range(20, 24))

    # 5. Linear recurrence: Pell numbers P_0=0, P_1=1, P_k = 2*P_{k-1} + P_{k-2}
    pell = [0, 1]
    for _ in range(14):
        pell.append(2 * pell[-1] + pell[-2])
    r_rec = discover_sequence_structure(pell, sequence_name="pell_seq", horizon=2)
    assert r_rec.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_rec.discovered_family == "LINEAR_RECURRENCE"
    assert r_rec.forecast_horizon == (
        float(2 * pell[-1] + pell[-2]),
        float(2 * (2 * pell[-1] + pell[-2]) + pell[-1]),
    )

    # 6. Modular periodic orbit
    seq_per = [(3 * k + 1) % 5 for k in range(24)]
    r_per = discover_sequence_structure(seq_per, sequence_name="mod5_orbit", horizon=5)
    assert r_per.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
    assert r_per.discovered_family == "PERIODIC_ORBIT"
    assert r_per.forecast_horizon == tuple(float((3 * k + 1) % 5) for k in range(24, 29))

    # 7. Adversarial prefix spoof: matches k^2 for k < 12, then diverges for k >= 12 -> REJECTED
    seq_spoof = [k * k + (0 if k < 12 else (k - 11) ** 3) for k in range(16)]
    r_spoof = discover_sequence_structure(seq_spoof, sequence_name="adversarial_spoof")
    assert r_spoof.confidence_class == SequenceConfidenceClass.REJECTED
    assert r_spoof.rejection_reason == "FALSIFIED_ON_HELD_OUT_VALIDATION_PREFIX_SPOOF"

    # 8. Chaotic sequence -> UNIDENTIFIABLE
    x = 1234567
    seq_chaos = []
    for _ in range(20):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        seq_chaos.append(x % 997)
    r_chaos = discover_sequence_structure(seq_chaos, sequence_name="lcg_mod_997")
    assert r_chaos.confidence_class == SequenceConfidenceClass.UNIDENTIFIABLE


def test_v6_x86_64_bitwise_segment_fusion_and_direct_alu(tmp_path: Path) -> None:
    source = """
export fn xorshift_mix(seed: i64, n: i64) -> i64:
    mut rng: i64 = seed
    mut acc: i64 = 0
    mut i: i64 = 0
    while i < n:
        rng = i64_and(i64_xor(rng, i64_shl(rng, 13)), 2147483647)
        rng = i64_xor(rng, i64_shr(rng, 17))
        rng = i64_and(i64_xor(rng, i64_shl(rng, 5)), 2147483647)
        acc = acc + rng * 3 + 7
        i = i + 1
    return acc

fn main() -> i64:
    return xorshift_mix(246353424, 10)
"""
    comp = compile_source(source, OptimizationLevel.O1)
    _, asm_prog = comp.require_ordinary_artifacts()
    fn = next(f for f in asm_prog.functions if f.name == "xorshift_mix")

    # Verify bitwise intrinsics do not split basic block budget segments
    seg_plan = plan_budget_segments(fn)
    assert all(seg.barrier_type != "call" for seg in seg_plan.segments)

    backend = X8664Backend.scientific(max_instructions=5_000_000)
    asm_text = backend._generate_ffi(asm_prog)
    assert "shl " in asm_text and ", 13" in asm_text
    assert "shr " in asm_text and ", 17" in asm_text
    assert "imul " in asm_text and ", 3" in asm_text

    so_path = build_shared_library_from_compilation(comp, tmp_path / "xorshift_mix.so")
    for seed in (1, 246353424, 999999):
        for n in (0, 1, 10, 250):
            ref = execute_ir(comp.ir, entry="xorshift_mix", arguments=[seed, n])
            got = _c_i64_call(so_path, "xorshift_mix", [ctypes.c_int64, ctypes.c_int64], seed, n)
            assert got == ref
