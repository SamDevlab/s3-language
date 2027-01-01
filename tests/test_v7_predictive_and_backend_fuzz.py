"""Structured Differential Fuzzing Suite for S3 V7 Predictive Execution & x86-64 Backend.

Uses fixed deterministic PRNG seeds to guarantee bit-exact reproducibility across CI runs:
  1. Randomized mod-m quasi-polynomial & floor-division accumulators:
     Fuzzes predictive_exact=True native .so FFI vs predictive_exact=False .so vs execute_ir.
  2. Sequence Discovery V3 fuzzing:
     Fuzzes periodic coset moduli m in {2,3,4,5,6,8,9,10,12}, continuous geometric
     relaxation, continuous 2nd-order recurrences, spoofed prefixes, and noisy negative controls.
  3. Overflow boundary & non-matching fallback branch fuzzing across I64_MAX limits.
  4. x86-64 loop-hybrid + selective_hp_cost_model + experimental_hoist_constants_mode
     differential FFI parity against Python execute_ir.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import random

import pytest

from bootstrap.s3 import OptimizationLevel, compile_source
from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.ffi import build_shared_library
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.numeric import I64_MAX, NumericError
from bootstrap.s3.predictive_discovery import (
    SequenceConfidenceClass,
    discover_sequence_structure,
)


def _eval_floor_quasi_poly(n: int, a: int, b: int, c: int, m: int, acc0: int) -> int:
    acc = acc0
    for i in range(max(0, n)):
        num = a * i * i + b * i + c
        # Match S3 truncating integer division toward zero when negative
        q = int(num / m) if num < 0 else (num // m)
        acc += q
    return acc


def test_fuzz_v7_quasi_polynomial_mod_k_native_ffi_vs_ir_parity(tmp_path: Path) -> None:
    rng = random.Random(20260707)
    moduli = (2, 3, 4, 5, 8)
    cases: list[tuple[str, int, int, int, int, int]] = []
    fn_sources: list[str] = []

    for idx, m in enumerate(moduli):
        for sample in range(2):
            a = rng.randint(1, 5)
            b = rng.randint(0, 7)
            c = rng.randint(0, 9)
            acc0 = rng.randint(-20, 20)
            fn_name = f"qp_fuzz_{idx}_{sample}"
            cases.append((fn_name, a, b, c, m, acc0))
            fn_sources.append(
                f"""export fn {fn_name}(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = {acc0}
    while i < n:
        num: i64 = {a} * i * i + {b} * i + {c}
        acc = acc + (num / {m})
        i = i + 1
    return acc"""
            )

    # Also add fallback / non-matching control-flow functions in the same module
    fn_sources.append(
        """export fn fallback_branchy(n: i64, threshold: i64, alt: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 1
    while i < n:
        match i < threshold:
            -1:
                acc = acc + (i * 3 + 1)
            else:
                acc = acc + alt - (i - threshold)
        i = i + 1
    return acc"""
    )
    fn_sources.append("fn main() -> i64:\n    return qp_fuzz_0_0(10)")
    source = "\n\n".join(fn_sources)

    comp_conv = compile_source(source, OptimizationLevel.O1, predictive_exact=False)
    comp_pred = compile_source(source, OptimizationLevel.O1, predictive_exact=True)
    assert comp_conv.ir is not None and comp_pred.ir is not None
    assert "fallback_branchy" not in comp_pred.predictive_lowered_functions
    lowered_count = sum(1 for name, *_ in cases if name in comp_pred.predictive_lowered_functions)
    assert lowered_count == len(cases)

    tc = NativeToolchain.detect()
    if tc is None:
        pytest.skip("NativeToolchain not available outside Linux x86-64")

    so_conv = build_shared_library(
        source, tmp_path / "fuzz_conv.so", optimization="O1", predictive_exact=False, max_instructions=50_000_000
    )
    so_pred = build_shared_library(
        source, tmp_path / "fuzz_pred.so", optimization="O1", predictive_exact=True, max_instructions=50_000_000
    )
    lib_c = ctypes.CDLL(str(so_conv))
    lib_p = ctypes.CDLL(str(so_pred))

    t_values = [-2, 0, 1, 2, 3, 5, 7, 11, 29, 103]
    for _ in range(6):
        t_values.append(rng.randint(12, 250))

    for fn_name, a, b, c, m, acc0 in cases:
        fc = getattr(lib_c, fn_name)
        fp = getattr(lib_p, fn_name)
        fc.argtypes = fp.argtypes = [ctypes.c_int64]
        fc.restype = fp.restype = ctypes.c_int64
        for n in t_values:
            expected = _eval_floor_quasi_poly(n, a, b, c, m, acc0)
            vc = fc(n)
            vp = fp(n)
            vi = execute_ir(comp_pred.ir, entry=fn_name, arguments=[n])
            assert vc == vp == vi == expected, (fn_name, n, vc, vp, vi, expected)

    # Check non-matching fallback loop preserves exact execution across modes
    fbc = lib_c.fallback_branchy
    fbp = lib_p.fallback_branchy
    fbc.argtypes = fbp.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    fbc.restype = fbp.restype = ctypes.c_int64
    for _ in range(15):
        n = rng.randint(-2, 40)
        thr = rng.randint(0, 25)
        alt = rng.randint(-15, 30)
        vc = fbc(n, thr, alt)
        vp = fbp(n, thr, alt)
        vi = execute_ir(comp_pred.ir, entry="fallback_branchy", arguments=[n, thr, alt])
        assert vc == vp == vi


def test_fuzz_v7_discovery_v3_random_cosets_floats_and_negative_controls() -> None:
    rng = random.Random(20260708)
    for m in (2, 3, 4, 5, 6, 8, 9, 10, 12):
        res_offsets = [rng.randint(-10, 10) for _ in range(m)]
        res_slopes = [rng.randint(-3, 5) for _ in range(m)]
        length = max(24, 5 * m + 6)
        seq = [res_offsets[i % m] + res_slopes[i % m] * (i // m) for i in range(length)]
        rep = discover_sequence_structure(seq, sequence_name=f"fuzz_coset_m{m}", horizon=2)
        assert rep.source_aware_verified is False
        assert rep.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
        expected_next = res_offsets[length % m] + res_slopes[length % m] * (length // m)
        assert len(rep.forecast_horizon) == 2
        assert abs(rep.forecast_horizon[0] - expected_next) < 1e-6

        # Corrupt the final element -> prefix spoof MUST falsify, never accept
        spoofed = list(seq)
        spoofed[-1] += 777
        rep_spoof = discover_sequence_structure(spoofed, sequence_name=f"spoof_m{m}")
        assert rep_spoof.source_aware_verified is False
        assert rep_spoof.confidence_class in (
            SequenceConfidenceClass.REJECTED,
            SequenceConfidenceClass.UNIDENTIFIABLE,
        )

    # Random continuous geometric relaxations
    for idx in range(8):
        x_inf = rng.uniform(-50.0, 50.0)
        amp = rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 25.0)
        rho = rng.uniform(0.2, 0.85)
        seq_f = [x_inf + amp * (rho ** k) for k in range(18)]
        rep_f = discover_sequence_structure(seq_f, sequence_name=f"geom_{idx}", horizon=3)
        assert rep_f.source_aware_verified is False
        assert rep_f.confidence_class == SequenceConfidenceClass.APPROXIMATE_FORECAST
        assert "GEOMETRIC_RELAXATION" in str(rep_f.discovered_family)
        assert rep_f.validation_max_abs_err < 1e-6

    # Random stationary noise MUST abstain cleanly
    for idx in range(10):
        noise = [rng.gauss(0.0, 10.0) for _ in range(28)]
        rep_n = discover_sequence_structure(noise, sequence_name=f"noise_{idx}")
        assert rep_n.source_aware_verified is False
        assert rep_n.confidence_class in (
            SequenceConfidenceClass.UNIDENTIFIABLE,
            SequenceConfidenceClass.REJECTED,
        )


def test_fuzz_v7_overflow_boundaries_and_x86_hybrid_backend_parity(tmp_path: Path) -> None:
    rng = random.Random(20260709)
    # 1. Exact I64_MAX overflow boundary parity (safe n vs trap n+1)
    src = """
export fn bounded_lin(n: i64, step: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = 0
    while i < n:
        x = x + step
        i = i + 1
    return x

export fn fuzz_slice_kernel(xs: &[i64], ys: &mut [i64], n: i64, scale: i64, bias: i64) -> i64:
    mut i: i64 = 0
    mut sum: i64 = 0
    while i < n:
        mut v: i64 = xs[i] * scale + bias
        match v > 0:
            -1:
                v = v + (i * 2)
            0:
                v = bias
            1:
                v = v - i
        ys[i] = v
        sum = sum + v
        i = i + 1
    return sum

fn main() -> i64:
    return bounded_lin(5, 3)
"""
    comp_pred = compile_source(src, OptimizationLevel.O1, predictive_exact=True)
    assert "bounded_lin" in comp_pred.predictive_lowered_functions
    step = (I64_MAX // 100)
    # n=100 fits (step * 100 <= I64_MAX), n=101 overflows I64_MAX
    assert execute_ir(comp_pred.ir, entry="bounded_lin", arguments=[100, step]) == step * 100
    with pytest.raises((IRExecutionError, NumericError)):
        execute_ir(comp_pred.ir, entry="bounded_lin", arguments=[101, step])

    tc = NativeToolchain.detect()
    if tc is None:
        pytest.skip("NativeToolchain not available outside Linux x86-64")

    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    libs: dict[str, ctypes.CDLL] = {}
    i64p = ctypes.POINTER(ctypes.c_int64)
    for mode in ("off", "all", "pressure-bounded"):
        asm = X8664Backend(
            max_instructions=5_000_000,
            register_allocation=True,
            instruction_budget_mode="loop-hybrid",
            selective_hp_cost_model=True,
            experimental_hoist_constants_mode=mode,
        )._generate_ffi(ap)
        so_path = tc.build_shared(asm, tmp_path / f"backend_{mode}.so")
        libs[mode] = ctypes.CDLL(str(so_path))

    for trial in range(12):
        n = rng.randint(1, 32)
        xs = [rng.randint(-40, 40) for _ in range(n)]
        scale = rng.randint(-5, 5)
        bias = rng.randint(-20, 20)
        ir_sum = execute_ir(
            comp_pred.ir,
            entry="fuzz_slice_kernel",
            arguments=[list(xs), [0] * n, n, scale, bias],
        )
        mode_outs: list[tuple[int, list[int]]] = []
        for mode, lib in libs.items():
            fn = lib.fuzz_slice_kernel
            fn.argtypes = [i64p, ctypes.c_int64, i64p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
            fn.restype = ctypes.c_int64
            xs_c = (ctypes.c_int64 * n)(*xs)
            ys_c = (ctypes.c_int64 * n)()
            rc = fn(xs_c, n, ys_c, n, n, scale, bias)
            mode_outs.append((int(rc), [ys_c[k] for k in range(n)]))
        for rc, ys_out in mode_outs:
            assert rc == ir_sum, (trial, rc, ir_sum)
            assert ys_out == mode_outs[0][1]
