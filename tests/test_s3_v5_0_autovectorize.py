"""End-to-end tests for S3 V5.0 automatic SSE2 F64 loop vectorization (scalar S3 -> vector IR -> SSE2)."""

from __future__ import annotations

import ctypes
import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bootstrap.s3.auto_vectorize import auto_vectorize_function
from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.optimizer import _fold_relational_memory_diamonds
from bootstrap.s3.pipeline import OptimizationLevel, compile_source

AUTOVEC_KERNELS_S3 = """\
export fn vec_add(left: &[f64], right: &[f64], output: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        output[i] = left[i] + right[i]
        i = i + 1
    return 0

export fn vec_mul(left: &[f64], right: &[f64], output: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        output[i] = left[i] * right[i]
        i = i + 1
    return 0

export fn vec_sub(left: &[f64], right: &[f64], output: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        output[i] = left[i] - right[i]
        i = i + 1
    return 0

export fn vec_scale(alpha: f64, x: &[f64], output: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        output[i] = alpha * x[i]
        i = i + 1
    return 0

export fn vec_axpy_inplace(alpha: f64, x: &[f64], y: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        y[i] = alpha * x[i] + y[i]
        i = i + 1
    return 0

fn main() -> i64:
    return 0
"""

REJECT_KERNELS_S3 = """\
export fn strict_dot_reduction(a: &[f64], b: &[f64], n: i64) -> f64:
    mut acc: f64 = 0.0
    mut i: i64 = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

fn helper(x: f64) -> f64:
    return x + 1.0

export fn loop_with_call(x: &[f64], out: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        out[i] = helper(x[i])
        i = i + 1
    return 0

export fn loop_with_branch(x: &[f64], out: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        match x[i] > 0.0:
            -1:
                out[i] = x[i]
            else:
                out[i] = 0.0
        i = i + 1
    return 0

fn main() -> i64:
    return 0
"""


def test_autovec_diagnostics_and_native_sse2_execution(tmp_path: Path) -> None:
    NativeToolchain.detect()
    comp_o0 = compile_source(AUTOVEC_KERNELS_S3, OptimizationLevel.O0)
    ir_o0, _ = comp_o0.require_ordinary_artifacts()
    for fn in ir_o0.functions:
        if fn.name.startswith("vec_"):
            _, rep = auto_vectorize_function(_fold_relational_memory_diamonds(fn))
            d = rep.to_dict()
            assert d["VECTORIZATION_ATTEMPTED"] == 1
            assert d["VECTORIZATION_APPLIED"] == 1
            assert d["VECTOR_WIDTH"] == 2
            assert d["VECTOR_ISA"] == "SSE2"
            assert d["SCALAR_REMAINDER"] is True

    comp = compile_source(AUTOVEC_KERNELS_S3, OptimizationLevel.O1)
    ir_o1, asm_ir = comp.require_ordinary_artifacts()
    for fn in ir_o1.functions:
        if fn.name.startswith("vec_"):
            assert any(b.name.startswith("vec_body_") for b in fn.blocks), f"{fn.name} was not autovectorized at O1"
    asm_text = X8664Backend.scientific()._generate_ffi(asm_ir)

    assert "movupd" in asm_text
    assert "addpd" in asm_text
    assert "mulpd" in asm_text
    assert "subpd" in asm_text
    assert "unpcklpd" in asm_text
    assert "cpuid" in asm_text

    s_path = tmp_path / "autovec.s"
    so_path = tmp_path / "autovec.so"
    s_path.write_text(asm_text, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)

    lib = ctypes.CDLL(str(so_path))
    D_PTR = ctypes.POINTER(ctypes.c_double)

    for name in ("vec_add", "vec_mul", "vec_sub"):
        fn = getattr(lib, name)
        fn.argtypes = [D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, ctypes.c_int64]
        fn.restype = ctypes.c_int64

    lib.vec_scale.argtypes = [ctypes.c_double, D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, ctypes.c_int64]
    lib.vec_scale.restype = ctypes.c_int64

    lib.vec_axpy_inplace.argtypes = [ctypes.c_double, D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, ctypes.c_int64]
    lib.vec_axpy_inplace.restype = ctypes.c_int64

    for n in (0, 1, 2, 3, 7, 16, 127, 513):
        sz = max(1, n)
        a_vals = [(-1.0 if i % 2 else 1.0) * (i * 1e-3 + 0.5) for i in range(n)]
        b_vals = [(i + 1) * 0.25 - 10.0 for i in range(n)]
        a = (ctypes.c_double * sz)(*a_vals) if n else (ctypes.c_double * 1)(0.0)
        b = (ctypes.c_double * sz)(*b_vals) if n else (ctypes.c_double * 1)(0.0)
        out = (ctypes.c_double * sz)()

        assert lib.vec_add(a, n, b, n, out, n, n) == 0
        for i in range(n):
            assert abs(out[i] - (a_vals[i] + b_vals[i])) < 1e-12

        assert lib.vec_mul(a, n, b, n, out, n, n) == 0
        for i in range(n):
            assert abs(out[i] - (a_vals[i] * b_vals[i])) < 1e-12

        assert lib.vec_sub(a, n, b, n, out, n, n) == 0
        for i in range(n):
            assert abs(out[i] - (a_vals[i] - b_vals[i])) < 1e-12

        assert lib.vec_scale(-2.5, a, n, out, n, n) == 0
        for i in range(n):
            assert abs(out[i] - (-2.5 * a_vals[i])) < 1e-12

        y = (ctypes.c_double * sz)(*b_vals) if n else (ctypes.c_double * 1)(0.0)
        assert lib.vec_axpy_inplace(1.75, a, n, y, n, n) == 0
        for i in range(n):
            assert abs(y[i] - (1.75 * a_vals[i] + b_vals[i])) < 1e-12

    # Special IEEE-754 values: NaN, +inf, -inf, -0.0, huge/tiny
    special_a = [float("nan"), float("inf"), float("-inf"), -0.0, 1e12, 1e-12, -3.5]
    special_b = [1.0, 2.0, -5.0, -0.0, -1e12, 2e-12, 3.5]
    n_sp = len(special_a)
    sa = (ctypes.c_double * n_sp)(*special_a)
    sb = (ctypes.c_double * n_sp)(*special_b)
    sout = (ctypes.c_double * n_sp)()
    assert lib.vec_add(sa, n_sp, sb, n_sp, sout, n_sp, n_sp) == 0
    assert math.isnan(sout[0])
    assert math.isinf(sout[1]) and sout[1] > 0
    assert math.isinf(sout[2]) and sout[2] < 0
    assert sout[3] == 0.0
    assert sout[4] == 0.0
    assert abs(sout[5] - 3e-12) < 1e-20
    assert sout[6] == 0.0

    # Overlapping alias fallback check: out[i] = buf[i] + buf[i] where out overlaps buf+1
    buf = (ctypes.c_double * 8)(*[float(i + 1) for i in range(8)])
    buf_base = ctypes.addressof(buf)
    left_ptr = ctypes.cast(buf_base, D_PTR)
    out_ptr = ctypes.cast(buf_base + ctypes.sizeof(ctypes.c_double), D_PTR)
    assert lib.vec_add(left_ptr, 6, left_ptr, 6, out_ptr, 6, 6) == 0
    # Scalar order: buf[1]=buf[0]+buf[0]=2, buf[2]=buf[1]+buf[1]=4, buf[3]=8, buf[4]=16, buf[5]=32, buf[6]=64
    assert [buf[i] for i in range(1, 7)] == [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def test_autovec_ir_emulator_parity() -> None:
    comp = compile_source(AUTOVEC_KERNELS_S3, OptimizationLevel.O1)
    ir_prog, _ = comp.require_ordinary_artifacts()
    a_list = [float(i + 1) for i in range(5)]
    b_list = [float((i + 1) * 2) for i in range(5)]
    out_list = [0.0] * 5
    rc = execute_ir(
        ir_prog,
        entry="vec_add",
        arguments=[a_list, b_list, out_list, 5],
    )
    assert rc == 0
    assert out_list == [3.0, 6.0, 9.0, 12.0, 15.0]


def test_autovec_rejects_unsafe_and_strict_fp_loops() -> None:
    comp = compile_source(REJECT_KERNELS_S3, OptimizationLevel.O0)
    ir_prog, _ = comp.require_ordinary_artifacts()
    by_name = {fn.name: fn for fn in ir_prog.functions}

    _, rep_dot = auto_vectorize_function(_fold_relational_memory_diamonds(by_name["strict_dot_reduction"]))
    assert rep_dot.applied == 0
    assert "STRICT_FP_REDUCTION_REASSOCIATION_FORBIDDEN" in rep_dot.reject_reasons

    _, rep_call = auto_vectorize_function(_fold_relational_memory_diamonds(by_name["loop_with_call"]))
    assert rep_call.applied == 0
    assert "CONTAINS_CALL_OR_SIDE_EFFECT" in rep_call.reject_reasons

    _, rep_br = auto_vectorize_function(_fold_relational_memory_diamonds(by_name["loop_with_branch"]))
    assert rep_br.applied == 0
    assert "MULTI_BLOCK_LOOP_BODY" in rep_br.reject_reasons
