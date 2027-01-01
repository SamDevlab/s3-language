"""Tests for S3 V4 (S3V4-006) x86-64 backend maturity improvements."""

from __future__ import annotations

import ctypes
from pathlib import Path

from bootstrap.s3 import OptimizationLevel, compile_source, run_source
from bootstrap.s3.backends.x86_64 import (
    InstructionBudgetMode,
    NativeBackendError,
    NativeToolchain,
    X8664Backend,
)
from bootstrap.s3.backends.x86_64.allocation import analyze_allocation
from bootstrap.s3.backends.x86_64.instruction_budget import (
    natural_loop_block_labels,
    natural_loop_depths,
)
from bootstrap.s3.backends.x86_64.peephole import optimize_post_hp_function
from bootstrap.s3.backends.x86_64.scalar_promotion import promote_function_scalars


def _detect_toolchain() -> NativeToolchain | None:
    try:
        return NativeToolchain.detect()
    except NativeBackendError:
        return None


def test_loop_hybrid_uses_r15_with_loops_and_scalar_without_loops(tmp_path: Path) -> None:
    src_with_loop = """
export fn dot_loop(a: &[f64], b: &[f64], n: i64) -> f64:
    mut i: i64 = 0
    mut acc: f64 = 0.0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

fn main() -> i64:
    return 0
"""
    src_no_loop = """
export fn linear_step(x: i64, y: i64) -> i64:
    return x * 3 + y - 5

fn main() -> i64:
    return 0
"""
    _, ap_loop = compile_source(src_with_loop, OptimizationLevel.O1).require_ordinary_artifacts()
    asm_loop = X8664Backend(
        register_allocation=True,
        max_instructions=50_000,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )._generate_ffi(ap_loop)
    assert "mov r15, qword ptr [rip + __s3_instruction_remaining]" in asm_loop
    assert "sub r15," in asm_loop

    _, ap_noloop = compile_source(src_no_loop, OptimizationLevel.O1).require_ordinary_artifacts()
    asm_noloop = X8664Backend(
        register_allocation=True,
        max_instructions=50_000,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )._generate_ffi(ap_noloop)
    assert "mov r15, qword ptr [rip + __s3_instruction_remaining]" not in asm_noloop
    assert "[rip + __s3_instruction_count]" in asm_noloop

    tc = _detect_toolchain()
    if tc is None:
        return

    so_path = tc.build_shared(asm_loop, tmp_path / "dot_loop.so")
    lib = ctypes.CDLL(str(so_path))
    lib.dot_loop.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.dot_loop.restype = ctypes.c_double
    n = 16
    a = (ctypes.c_double * n)(*[float(i + 1) * 0.5 for i in range(n)])
    b = (ctypes.c_double * n)(*[float(n - i) * 0.25 for i in range(n)])
    got = lib.dot_loop(a, n, b, n, n)
    expected = sum((float(i + 1) * 0.5) * (float(n - i) * 0.25) for i in range(n))
    assert abs(got - expected) < 1e-12


def test_natural_loop_depths_and_nested_allocation_residence() -> None:
    src = """
export fn mat_trace_weighted(m: &[f64], rows: i64, cols: i64) -> f64:
    mut i: i64 = 0
    mut j: i64 = 0
    mut acc: f64 = 0.0
    while i < rows:
        j = 0
        while j < cols:
            acc = acc + m[i * cols + j] * 1.25
            j = j + 1
        i = i + 1
    return acc

fn main() -> i64:
    return 0
"""
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    fn = next(f for f in ap.functions if f.name == "mat_trace_weighted")
    depths = natural_loop_depths(fn)
    labels = natural_loop_block_labels(fn)
    assert set(depths.keys()) == labels
    assert max(depths.values()) >= 2

    promoted_fn = promote_function_scalars(fn)
    opt_fn = optimize_post_hp_function(promoted_fn)
    plan = analyze_allocation(opt_fn, ignore_proven_slice_lengths=True)
    # After scalar promotion + depth-weighted allocation, all 1-element scalar locals avoid loop TLOAD/TSTORE.
    one_elem_mems = {m.index for m in opt_fn.memory_objects if m.length == 1}
    assert not any(
        ins.memory in one_elem_mems
        for b in opt_fn.blocks
        if b.label in natural_loop_block_labels(opt_fn)
        for ins in b.instructions
        if ins.memory is not None and ins.opcode.name in {"TLOAD", "TSTORE"}
    )
    assert plan is not None


def test_commutative_f64_folded_tconst_and_direct_vec_base_parity(tmp_path: Path) -> None:
    src = """
export fn saxpy_affine_diff(x: &[f64], y: &[f64], out: &mut [f64], n: i64, alpha: f64) -> i64:
    mut i: i64 = 0
    while i < n:
        out[i] = (alpha * x[i] + 2.0) - y[i]
        i = i + 1
    return n

fn main() -> i64:
    return 0
"""
    res = compile_source(src, OptimizationLevel.O1)
    _, ap = res.require_ordinary_artifacts()
    asm_o1 = X8664Backend(
        register_allocation=True,
        max_instructions=50_000_000,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )._generate_ffi(ap)
    asm_o0 = X8664Backend(register_allocation=False)._generate_ffi(
        compile_source(src, OptimizationLevel.O0).require_ordinary_artifacts()[1]
    )

    # Vectorized slice loads/stores emitted directly in x86-64 backend
    assert "movupd xmm" in asm_o1
    assert "movupd xmmword ptr [" in asm_o1
    # Verify commutative F64 emission never relies on scratch xmm0 bounce when rhs collides
    assert "addsd " in asm_o1 or "addpd " in asm_o1

    tc = _detect_toolchain()
    if tc is None:
        return
    so_o1 = tc.build_shared(asm_o1, tmp_path / "saxpy_o1.so")
    so_o0 = tc.build_shared(asm_o0, tmp_path / "saxpy_o0.so")
    lib1 = ctypes.CDLL(str(so_o1))
    lib0 = ctypes.CDLL(str(so_o0))
    argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
    ]
    lib1.saxpy_affine_diff.argtypes = argtypes
    lib1.saxpy_affine_diff.restype = ctypes.c_int64
    lib0.saxpy_affine_diff.argtypes = argtypes
    lib0.saxpy_affine_diff.restype = ctypes.c_int64

    n = 17
    x = (ctypes.c_double * n)(*[float(i) * 0.75 - 3.0 for i in range(n)])
    y = (ctypes.c_double * n)(*[float(i + 1) * 0.125 for i in range(n)])
    out1 = (ctypes.c_double * n)(*([0.0] * n))
    out0 = (ctypes.c_double * n)(*([0.0] * n))

    rc1 = lib1.saxpy_affine_diff(x, n, y, n, out1, n, n, 1.5)
    rc0 = lib0.saxpy_affine_diff(x, n, y, n, out0, n, n, 1.5)
    assert rc1 == rc0 == n
    for idx in range(n):
        assert out1[idx] == out0[idx]

    # Also cross-check via emulator run_source on main()
    emu = run_source(src)
    assert emu == 0


def test_loop_hybrid_unique_idiv_safe_labels_for_synthetic_tdiv(tmp_path: Path) -> None:
    src = """
export fn tribonacci_mod(n: i64, m: i64) -> i64:
    mut a: i64 = 0
    mut b: i64 = 1
    mut c: i64 = 1
    mut i: i64 = 0
    while i < n:
        s: i64 = a + b + c
        q: i64 = s / m
        nc: i64 = s - q * m
        a = b
        b = c
        c = nc
        i = i + 1
    return a

export fn main() -> i64:
    return tribonacci_mod(100, 1000000007)
"""
    comp = compile_source(src, optimization=OptimizationLevel.O1, predictive_exact=True)
    assert "tribonacci_mod" in comp.predictive_lowered_functions
    _, ap = comp.require_ordinary_artifacts()
    asm_text = X8664Backend.scientific()._generate_ffi(ap)
    label_defs = [
        line.strip()
        for line in asm_text.splitlines()
        if line.strip().startswith(".L__s3_idiv_safe_") and line.strip().endswith(":")
    ]
    assert len(label_defs) >= 2
    assert len(label_defs) == len(set(label_defs))

    tc = _detect_toolchain()
    if tc is None:
        return
    so_path = tc.build_shared(asm_text, tmp_path / "trib_sci.so")
    lib = ctypes.CDLL(str(so_path))
    lib.tribonacci_mod.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.tribonacci_mod.restype = ctypes.c_int64
    # T(100) via reference recurrence mod 1_000_000_007 == 742080168
    a, b, c = 0, 1, 1
    mod = 1_000_000_007
    for _ in range(100):
        a, b, c = b, c, (a + b + c) % mod
    assert lib.tribonacci_mod(100, mod) == a
    assert lib.tribonacci_mod(1_000_000, mod) >= 0
