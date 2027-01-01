"""S3 Scientific Horizons V4: Scientific notation P0 + Numerics Core V4 tests."""

from __future__ import annotations

import ctypes
import math
import subprocess
from pathlib import Path

from bootstrap.s3.backends.x86_64 import InstructionBudgetMode, NativeToolchain, X8664Backend
from bootstrap.s3.lexer import Lexer, TokenKind
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_sources

CORE_PATH = Path(__file__).resolve().parents[1] / "examples" / "horizons_v3" / "s3_sci_core.s3"


def _compile_so(sources: dict[str, str], entry: str, tmp_path: Path, opt: OptimizationLevel = OptimizationLevel.O1) -> Path:
    NativeToolchain.detect()
    comp = compile_sources(sources, entry_module=entry, optimization=opt)
    _, asm = comp.require_ordinary_artifacts()
    asm_text = X8664Backend(
        max_instructions=5_000_000,
        register_allocation=True,
        instruction_budget_mode=InstructionBudgetMode.EXACT_SEGMENT,
    )._generate_ffi(asm)
    s_path = tmp_path / f"{entry}_{opt.value}.s"
    so_path = tmp_path / f"{entry}_{opt.value}.so"
    s_path.write_text(asm_text, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)
    return so_path


def test_scientific_notation_lexer_and_native_ffi(tmp_path: Path) -> None:
    tokens = Lexer("1e-12 2.5e3 6.02e23 1.5E+2").tokenize()
    floats = [t for t in tokens if t.kind == TokenKind.FLOAT]
    assert [t.text for t in floats] == ["1e-12", "2.5e3", "6.02e23", "1.5E+2"]

    src = """module sci_lit

export fn sci_lit_sum() -> f64:
    mut a: f64 = 1e-12
    mut b: f64 = 2.5e3
    mut c: f64 = 1.5E+2
    return a + b + c

fn main() -> i64:
    return 0
"""
    so = _compile_so({"sci_lit.s3": src}, "sci_lit", tmp_path)
    lib = ctypes.CDLL(str(so))
    fn = lib.__s3mod_sci_lit__sci_lit_sum
    fn.restype = ctypes.c_double
    assert math.isclose(fn(), 2650.0 + 1e-12, rel_tol=1e-15, abs_tol=1e-15)


def test_v4_numerics_solvers_csr_and_units(tmp_path: Path) -> None:
    core_src = CORE_PATH.read_text(encoding="utf-8")
    driver = """module v4_driver

from s3_sci_core import SciScalarResult
from s3_sci_core import Ode2StepResult
from s3_sci_core import solve_tridiagonal
from s3_sci_core import verlet_step_1d
from s3_sci_core import verlet_step_2dof_coupled
from s3_sci_core import bisect_quadratic
from s3_sci_core import newton_cubic
from s3_sci_core import vec_linf_norm
from s3_sci_core import csr_mat_vec_mul
from s3_sci_core import unit_convert

export fn test_thomas(
    a: &[f64], b: &[f64], c: &[f64], d: &[f64],
    cp: &mut [f64], dp: &mut [f64], x: &mut [f64], n: i64
) -> i64:
    return solve_tridiagonal(a, b, c, d, cp, dp, x, n)

export fn test_verlet_1d_energy(dt: f64, steps: i64) -> f64:
    mut x: f64 = 1.0
    mut v: f64 = 0.0
    mut i: i64 = 0
    mut one: i64 = 1
    while i < steps:
        mut r: Ode2StepResult = verlet_step_1d(x, v, 4.0, 0.0, dt)
        x = r.y0
        v = r.y1
        i = i + one
    return 0.5 * v * v + 0.5 * 4.0 * x * x

export fn test_verlet_2dof(dt: f64, out: &mut [f64]) -> i64:
    return verlet_step_2dof_coupled(1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 0.0, 0.0, dt, out)

export fn test_bisect_sqrt2() -> f64:
    mut r: SciScalarResult = bisect_quadratic(1.0, 0.0, -2.0, 1.0, 2.0, 1e-12, to_i64(100))
    return r.value

export fn test_bisect_invalid() -> i64:
    mut r: SciScalarResult = bisect_quadratic(1.0, 0.0, 1.0, 1.0, 2.0, 1e-12, to_i64(10))
    return r.status

export fn test_newton_cubic_root() -> f64:
    mut r: SciScalarResult = newton_cubic(1.0, 0.0, -2.0, -5.0, 2.0, 1e-12, to_i64(30))
    return r.value

export fn test_newton_zero_deriv() -> i64:
    mut r: SciScalarResult = newton_cubic(1.0, 0.0, 0.0, 1.0, 0.0, 1e-12, to_i64(10))
    return r.status

export fn test_csr_and_norm(
    vals: &[f64], cols: &[i64], rptr: &[i64],
    x: &[f64], y: &mut [f64], nrows: i64
) -> f64:
    mut st: i64 = csr_mat_vec_mul(vals, cols, rptr, x, y, nrows)
    match st == 0:
        -1:
            mut nr: SciScalarResult = vec_linf_norm(y, nrows)
            return nr.value
        0:
            return -1.0
        1:
            return -1.0

export fn test_unit_conv(v: f64, f: i64, t: i64) -> f64:
    mut r: SciScalarResult = unit_convert(v, f, t)
    match r.status == 0:
        -1:
            return r.value
        0:
            return -999.0
        1:
            return -999.0

fn main() -> i64:
    return 0
"""
    so = _compile_so({"s3_sci_core.s3": core_src, "v4_driver.s3": driver}, "v4_driver", tmp_path)
    lib = ctypes.CDLL(str(so))
    D_PTR = ctypes.POINTER(ctypes.c_double)
    I_PTR = ctypes.POINTER(ctypes.c_int64)

    # 1. Thomas tridiagonal: 4x4 [-1, 2, -1] system with d=[1, 0, 0, 1] -> x=[1, 1, 1, 1]
    n = 4
    a = (ctypes.c_double * n)(0.0, -1.0, -1.0, -1.0)
    b = (ctypes.c_double * n)(2.0, 2.0, 2.0, 2.0)
    c = (ctypes.c_double * n)(-1.0, -1.0, -1.0, 0.0)
    d = (ctypes.c_double * n)(1.0, 0.0, 0.0, 1.0)
    cp = (ctypes.c_double * n)()
    dp = (ctypes.c_double * n)()
    x = (ctypes.c_double * n)()
    f_thomas = lib.__s3mod_v4_driver__test_thomas
    f_thomas.argtypes = [D_PTR, ctypes.c_int64] * 7 + [ctypes.c_int64]
    f_thomas.restype = ctypes.c_int64
    assert f_thomas(a, n, b, n, c, n, d, n, cp, n, dp, n, x, n, n) == 0
    for i in range(n):
        assert math.isclose(x[i], 1.0, abs_tol=1e-12)

    # 2. Velocity Verlet energy conservation over 2000 steps (dt=0.005)
    f_verlet = lib.__s3mod_v4_driver__test_verlet_1d_energy
    f_verlet.argtypes = [ctypes.c_double, ctypes.c_int64]
    f_verlet.restype = ctypes.c_double
    assert math.isclose(f_verlet(0.005, 2000), 2.0, abs_tol=1e-4)

    # 3. 2-DOF Verlet smoke
    out2 = (ctypes.c_double * 4)()
    f_v2 = lib.__s3mod_v4_driver__test_verlet_2dof
    f_v2.argtypes = [ctypes.c_double, D_PTR, ctypes.c_int64]
    f_v2.restype = ctypes.c_int64
    assert f_v2(0.01, out2, 4) == 0
    assert out2[0] < 1.0 and out2[2] > 0.0

    # 4. Bisection & Newton
    f_bi = lib.__s3mod_v4_driver__test_bisect_sqrt2
    f_bi.restype = ctypes.c_double
    assert math.isclose(f_bi(), math.sqrt(2.0), abs_tol=1e-11)

    f_bi_err = lib.__s3mod_v4_driver__test_bisect_invalid
    f_bi_err.restype = ctypes.c_int64
    assert f_bi_err() == 2

    f_nw = lib.__s3mod_v4_driver__test_newton_cubic_root
    f_nw.restype = ctypes.c_double
    root = f_nw()
    assert abs(root**3 - 2.0 * root - 5.0) < 1e-11

    f_nw_err = lib.__s3mod_v4_driver__test_newton_zero_deriv
    f_nw_err.restype = ctypes.c_int64
    assert f_nw_err() == 3

    # 5. CSR matvec & Linf norm: [[2, -1], [0, 3]] * [4, 5] = [3, 15] -> Linf=15
    vals = (ctypes.c_double * 3)(2.0, -1.0, 3.0)
    cols = (ctypes.c_int64 * 3)(0, 1, 1)
    rptr = (ctypes.c_int64 * 3)(0, 2, 3)
    xv = (ctypes.c_double * 2)(4.0, 5.0)
    yv = (ctypes.c_double * 2)()
    f_csr = lib.__s3mod_v4_driver__test_csr_and_norm
    f_csr.argtypes = [
        D_PTR, ctypes.c_int64,
        I_PTR, ctypes.c_int64,
        I_PTR, ctypes.c_int64,
        D_PTR, ctypes.c_int64,
        D_PTR, ctypes.c_int64,
        ctypes.c_int64,
    ]
    f_csr.restype = ctypes.c_double
    assert math.isclose(f_csr(vals, 3, cols, 3, rptr, 3, xv, 2, yv, 2, 2), 15.0, abs_tol=1e-12)
    assert math.isclose(yv[0], 3.0, abs_tol=1e-12) and math.isclose(yv[1], 15.0, abs_tol=1e-12)

    # 6. Unit conversion
    f_uc = lib.__s3mod_v4_driver__test_unit_conv
    f_uc.argtypes = [ctypes.c_double, ctypes.c_int64, ctypes.c_int64]
    f_uc.restype = ctypes.c_double
    assert math.isclose(f_uc(2.5, 1, 10), 2500.0, abs_tol=1e-12)
    assert math.isclose(f_uc(500.0, 20, 2), 0.5, abs_tol=1e-12)
    assert f_uc(1.0, 1, 2) == -999.0
