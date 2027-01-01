"""Tests for S3 V5.5 Automatic Mathematical Pattern Discovery & Opt-In Lowering."""

from __future__ import annotations

import ctypes
from pathlib import Path

from bootstrap.s3 import OptimizationLevel, compile_source
from bootstrap.s3.ffi import build_shared_library_from_compilation
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.predictive_discovery import (
    DiscoveryPatternClass,
    DiscoveryStatus,
    discover_ir_patterns,
)
from bootstrap.s3.predictive_native_lowering import apply_predictive_native_lowering


def _c_i64_call(so_path: Path, fn_name: str, argtypes: list[object], *args: int) -> int:
    lib = ctypes.CDLL(str(so_path))
    fn = getattr(lib, fn_name)
    fn.argtypes = argtypes
    fn.restype = ctypes.c_int64
    return int(fn(*args))


def test_discovery_exact_divisible_polynomial_native_parity(tmp_path: Path) -> None:
    source = """
export fn sum_triangular(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        num: i64 = i * (i + 1)
        term: i64 = num / 2
        acc = acc + term
        i = i + 1
    return acc

fn main() -> i64:
    return sum_triangular(5)
"""
    comp_default = compile_source(source, OptimizationLevel.O1)
    assert not comp_default.predictive_lowered_functions
    assert comp_default.predictive_certificates == ()

    report = discover_ir_patterns(comp_default.ir, "sum_triangular")
    assert len(report.patterns) == 1
    pat = report.patterns[0]
    assert pat.pattern_class == DiscoveryPatternClass.DISCOVERED_EXACT_DIVISIBLE_POLYNOMIAL
    assert pat.verification_status == DiscoveryStatus.PROVED_EXACT
    assert pat.eligible_for_lowering is True
    assert pat.empirical_hypothesis["status"] == DiscoveryStatus.EMPIRICAL_CANDIDATE_ONLY
    assert pat.empirical_hypothesis["stabilized_difference_degree"] == 3

    comp_opt = compile_source(source, OptimizationLevel.O1, predictive_exact=True, predictive_small_t_cutoff=8)
    assert "sum_triangular" in comp_opt.predictive_lowered_functions
    assert comp_opt.predictive_certificates[0].checker_result in ("ACCEPTED", "STATIC_GUARDED")

    so_def = build_shared_library_from_compilation(comp_default, tmp_path / "def_tri.so")
    so_opt = build_shared_library_from_compilation(comp_opt, tmp_path / "opt_tri.so")
    for n in (-2, 0, 1, 5, 8, 50, 1000):
        ref = execute_ir(comp_default.ir, entry="sum_triangular", arguments=[n])
        got_def = _c_i64_call(so_def, "sum_triangular", [ctypes.c_int64], n)
        got_opt = _c_i64_call(so_opt, "sum_triangular", [ctypes.c_int64], n)
        assert got_def == ref
        assert got_opt == ref


def test_discovery_symbolic_param_divisible_polynomial(tmp_path: Path) -> None:
    source = """
export fn scaled_div_poly(n: i64, x: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        num: i64 = 3 * i * x + 6 * i * i
        term: i64 = num / 3
        acc = acc + term
        i = i + 1
    return acc

fn main() -> i64:
    return scaled_div_poly(4, 2)
"""
    comp_default = compile_source(source, OptimizationLevel.O1)
    report = discover_ir_patterns(comp_default.ir, "scaled_div_poly")
    assert report.patterns[0].verification_status == DiscoveryStatus.PROVED_EXACT
    assert report.patterns[0].eligible_for_lowering is True

    comp_opt = compile_source(source, OptimizationLevel.O1, predictive_exact=True, predictive_small_t_cutoff=6)
    assert "scaled_div_poly" in comp_opt.predictive_lowered_functions
    so_opt = build_shared_library_from_compilation(comp_opt, tmp_path / "opt_param.so")
    for n in (0, 3, 25):
        for x in (-4, 0, 7):
            ref = execute_ir(comp_default.ir, entry="scaled_div_poly", arguments=[n, x])
            got = _c_i64_call(so_opt, "scaled_div_poly", [ctypes.c_int64, ctypes.c_int64], n, x)
            assert got == ref


def test_discovery_conserved_coupled_exchange_system(tmp_path: Path) -> None:
    source = """
export fn coupled_exchange_sum(n: i64, x0: i64, y0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    mut y: i64 = y0
    mut total: i64 = 0
    while i < n:
        flux: i64 = x - y + i
        x = x - flux
        y = y + flux
        total = total + x + y
        i = i + 1
    return total

fn main() -> i64:
    return coupled_exchange_sum(5, 10, 20)
"""
    comp_default = compile_source(source, OptimizationLevel.O1)
    assert comp_default.predictive_lowered_functions == ()

    report = discover_ir_patterns(comp_default.ir, "coupled_exchange_sum")
    assert len(report.patterns) == 1
    pat = report.patterns[0]
    assert pat.pattern_class == DiscoveryPatternClass.DISCOVERED_CONSERVED_AFFINE_SYSTEM
    assert pat.verification_status == DiscoveryStatus.PROVED_EXACT
    assert pat.eligible_for_lowering is True
    assert pat.conserved_invariant_formula is not None

    comp_opt = compile_source(source, OptimizationLevel.O1, predictive_exact=True, predictive_small_t_cutoff=6)
    assert "coupled_exchange_sum" in comp_opt.predictive_lowered_functions
    assert comp_opt.predictive_certificates[0].checker_result in ("ACCEPTED", "STATIC_GUARDED")

    so_opt = build_shared_library_from_compilation(comp_opt, tmp_path / "opt_coupled.so")
    for n in (-1, 0, 1, 5, 20, 500):
        for x0, y0 in ((10, 20), (-7, 3), (0, 100)):
            ref = execute_ir(comp_default.ir, entry="coupled_exchange_sum", arguments=[n, x0, y0])
            got = _c_i64_call(
                so_opt,
                "coupled_exchange_sum",
                [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64],
                n,
                x0,
                y0,
            )
            assert got == ref


def test_discovery_negative_controls_strictly_rejected() -> None:
    non_exact_div = """
export fn floor_half_sq(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        term: i64 = (i * i) / 2
        acc = acc + term
        i = i + 1
    return acc

fn main() -> i64:
    return floor_half_sq(5)
"""
    chaotic_logistic = """
export fn logistic_map_steps(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = (39 * x * (1000 - x)) / 10000
        i = i + 1
    return x

fn main() -> i64:
    return logistic_map_steps(5, 250)
"""
    for src, fn_name in ((non_exact_div, "floor_half_sq"), (chaotic_logistic, "logistic_map_steps")):
        comp = compile_source(src, OptimizationLevel.O1)
        rep = discover_ir_patterns(comp.ir, fn_name)
        assert len(rep.patterns) == 1
        pat = rep.patterns[0]
        assert pat.verification_status == DiscoveryStatus.DISCOVERY_REJECTED_UNVERIFIED
        assert pat.eligible_for_lowering is False

        lowered = apply_predictive_native_lowering(comp.ir, source_text=src)
        assert fn_name not in lowered.lowered_functions
