"""Verification tests for S3 Scientific Numerics Core (S3_SCIENTIFIC_HORIZONS_V3 Phase B)."""

from __future__ import annotations

import ctypes
import math
import platform
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.ffi import build_shared_library_from_compilation
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_sources


SCI_CORE_PATH = Path(__file__).resolve().parents[1] / "examples" / "horizons_v3" / "s3_sci_core.s3"


def _compile_with_sci_core(main_src: str, optimization: OptimizationLevel = OptimizationLevel.O0):
    sources = {
        "s3_sci_core.s3": SCI_CORE_PATH.read_text(encoding="utf-8"),
        "main.s3": main_src,
    }
    return compile_sources(sources, optimization=optimization)


def test_sci_core_vector_matrix_and_deterministic_errors_ir() -> None:
    main_src = """\
module main
from s3_sci_core import SciScalarResult
from s3_sci_core import UnitQuantity
from s3_sci_core import Ode2StepResult
from s3_sci_core import unit_to_si
from s3_sci_core import vec_dot
from s3_sci_core import vec_axpy
from s3_sci_core import vec_l2_norm
from s3_sci_core import mat_vec_mul
from s3_sci_core import mat_mul
from s3_sci_core import mat_trace
from s3_sci_core import mat_2x2_solve
from s3_sci_core import integrate_trapezoid
from s3_sci_core import euler_step_linear1d
from s3_sci_core import rk4_step_linear1d
from s3_sci_core import rk4_step_linear2d
from s3_sci_core import abs_error
from s3_sci_core import rel_error
from s3_sci_core import check_conservation_tol
from s3_sci_core import check_ftcs_diffusion_stability

fn check(cond: trit) -> i64:
    match cond:
        -1:
            return 0
        0:
            return 1
        1:
            return 1

fn main() -> i64:
    mut fails: i64 = 0

    # Unit conversion: 250.0 mm -> 0.25 m
    mut q: UnitQuantity = UnitQuantity(value=250.0, unit_code=101, scale_si=0.001)
    mut q_si: SciScalarResult = unit_to_si(q)
    fails = fails + check(q_si.status == 0)
    fails = fails + check(abs_error(q_si.value, 0.25) < 0.000000000001)

    mut q_bad: UnitQuantity = UnitQuantity(value=1.0, unit_code=101, scale_si=-1.0)
    fails = fails + check(unit_to_si(q_bad).status == 2)

    # Vectors
    mut a: f64[3] = [1.0, 2.0, 3.0]
    mut b: f64[3] = [4.0, -5.0, 6.0]
    mut s2: f64[2] = [1.0, 2.0]
    mut d_ok: SciScalarResult = vec_dot(&a, &b)
    fails = fails + check(d_ok.status == 0)
    fails = fails + check(abs_error(d_ok.value, 12.0) < 0.000000000001)
    fails = fails + check(vec_dot(&a, &s2).status == 1)
    fails = fails + check(abs_error(vec_l2_norm(&a), sqrt(14.0)) < 0.000000000001)

    mut y: f64[3] = [10.0, 20.0, 30.0]
    fails = fails + check(vec_axpy(&mut y, 2.0, &a) == 0)
    fails = fails + check(abs_error(y[0], 12.0) < 0.000000000001)
    fails = fails + check(abs_error(y[2], 36.0) < 0.000000000001)
    fails = fails + check(vec_axpy(&mut y, 1.0, &s2) == 1)

    # Small matrices & 2x2 linear solver
    mut m_a: f64[4] = [2.0, 1.0, 1.0, 3.0]
    mut m_x: f64[2] = [1.0, 2.0]
    mut m_y: f64[2] = [0.0, 0.0]
    fails = fails + check(mat_vec_mul(&m_a, &m_x, &mut m_y, 2, 2) == 0)
    fails = fails + check(abs_error(m_y[0], 4.0) < 0.000000000001)
    fails = fails + check(abs_error(m_y[1], 7.0) < 0.000000000001)
    fails = fails + check(abs_error(mat_trace(&m_a, 2).value, 5.0) < 0.000000000001)

    mut m_b: f64[4] = [1.0, 0.0, 2.0, 1.0]
    mut m_c: f64[4] = [0.0, 0.0, 0.0, 0.0]
    fails = fails + check(mat_mul(&m_a, &m_b, &mut m_c, 2, 2, 2) == 0)
    fails = fails + check(abs_error(m_c[0], 4.0) < 0.000000000001)
    fails = fails + check(abs_error(m_c[3], 3.0) < 0.000000000001)

    mut rhs: f64[2] = [5.0, 10.0]
    mut sol: f64[2] = [0.0, 0.0]
    fails = fails + check(mat_2x2_solve(&m_a, &rhs, &mut sol, 0.000000000001) == 0)
    fails = fails + check(abs_error(sol[0], 1.0) < 0.000000000001)
    fails = fails + check(abs_error(sol[1], 3.0) < 0.000000000001)

    mut singular: f64[4] = [1.0, 2.0, 2.0, 4.0]
    fails = fails + check(mat_2x2_solve(&singular, &rhs, &mut sol, 0.000000000001) == 3)

    # Trapezoidal integral of y = [0, 1, 2] on dx = 0.5 -> 1.0
    mut trap_y: f64[3] = [0.0, 1.0, 2.0]
    mut trap_res: SciScalarResult = integrate_trapezoid(&trap_y, 0.5)
    fails = fails + check(trap_res.status == 0)
    fails = fails + check(abs_error(trap_res.value, 1.0) < 0.000000000001)
    fails = fails + check(integrate_trapezoid(&trap_y, 0.0).status == 2)

    # Stability & conservation
    fails = fails + check(check_ftcs_diffusion_stability(0.1, 0.01, 0.1) == 0)
    fails = fails + check(check_ftcs_diffusion_stability(0.1, 0.1, 0.1) == 4)
    fails = fails + check(check_conservation_tol(100.0, 100.0 + 0.0000000000001, 0.000000000001) == 0)
    fails = fails + check(check_conservation_tol(100.0, 100.1, 0.000000000001) == 4)

    # Euler vs RK4 accuracy check on dy/dt = -y, y(0)=1, dt=0.1
    mut e1: SciScalarResult = euler_step_linear1d(1.0, -1.0, 0.0, 0.1)
    mut r1: SciScalarResult = rk4_step_linear1d(1.0, -1.0, 0.0, 0.1)
    fails = fails + check(e1.status == 0)
    fails = fails + check(r1.status == 0)
    fails = fails + check(abs_error(e1.value, 0.9) < 0.000000000001)
    fails = fails + check(rel_error(r1.value, 0.9048374180359595, 0.000000000001).value < 0.0000001)
    fails = fails + check(rk4_step_linear1d(1.0, -1.0, 0.0, -0.1).status == 2)

    # 2D harmonic oscillator RK4 step (x'=v, v'=-x)
    mut o2: Ode2StepResult = rk4_step_linear2d(1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.05)
    fails = fails + check(o2.status == 0)
    fails = fails + check(abs_error(o2.y0, 0.9987502603949663) < 0.00000001)
    fails = fails + check(abs_error(o2.y1, -0.04997916927067833) < 0.00000001)

    return fails
"""
    for opt in (OptimizationLevel.O0, OptimizationLevel.O1):
        comp = _compile_with_sci_core(main_src, optimization=opt)
        res = execute_ir(comp.ir)
        assert res == 0, f"opt={opt} returned fails={res}"


@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="native Linux x86-64 test",
)
def test_sci_core_native_ffi_and_executable_parity(tmp_path: Path) -> None:
    ffi_driver = """\
module main
from s3_sci_core import SciScalarResult
from s3_sci_core import Ode2StepResult
from s3_sci_core import vec_dot
from s3_sci_core import mat_2x2_solve
from s3_sci_core import rk4_step_linear1d
from s3_sci_core import rk4_step_linear2d
from s3_sci_core import check_ftcs_diffusion_stability

export fn ffi_vec_dot(a: &[f64], b: &[f64]) -> f64:
    mut r: SciScalarResult = vec_dot(a, b)
    match r.status == 0:
        -1:
            return r.value
        0:
            return -999999.0
        1:
            return -999999.0

export fn ffi_mat_2x2_solve(a: &[f64], b: &[f64], x_out: &mut [f64]) -> i64:
    return mat_2x2_solve(a, b, x_out, 0.000000000001)

export fn ffi_rk4_decay_steps(y0: f64, rate: f64, dt: f64, steps: i64) -> f64:
    mut y: f64 = y0
    mut i: i64 = 0
    while i < steps:
        mut res: SciScalarResult = rk4_step_linear1d(y, rate, 0.0, dt)
        y = res.value
        i = i + 1
    return y

export fn ffi_ftcs_check(alpha: f64, dt: f64, dx: f64) -> i64:
    return check_ftcs_diffusion_stability(alpha, dt, dx)

fn main() -> i64:
    mut st: Ode2StepResult = rk4_step_linear2d(1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.05)
    return st.status
"""
    for opt in (OptimizationLevel.O0, OptimizationLevel.O1):
        comp = _compile_with_sci_core(ffi_driver, optimization=opt)
        toolchain = NativeToolchain.detect()
        _, asm = comp.require_ordinary_artifacts()
        exe = toolchain.build(X8664Backend().generate(asm), tmp_path / f"sci_core_{opt.value}")
        run = toolchain.run(exe)
        assert run.returncode == 0
        assert run.stdout == "program returned: 0\n"

        so_path = build_shared_library_from_compilation(comp, tmp_path / f"libsci_{opt.value}.so")
        lib = ctypes.CDLL(str(so_path))
        D_PTR = ctypes.POINTER(ctypes.c_double)

        dot_fn = lib.__s3mod_main__ffi_vec_dot
        dot_fn.argtypes = [D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64]
        dot_fn.restype = ctypes.c_double
        a = (ctypes.c_double * 3)(1.5, -2.0, 4.0)
        b = (ctypes.c_double * 3)(2.0, 3.0, 0.5)
        assert dot_fn(a, 3, b, 3) == pytest.approx(1.5 * 2.0 - 6.0 + 2.0)

        solve_fn = lib.__s3mod_main__ffi_mat_2x2_solve
        solve_fn.argtypes = [D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64]
        solve_fn.restype = ctypes.c_int64
        mat = (ctypes.c_double * 4)(3.0, 1.0, 1.0, 2.0)
        rhs = (ctypes.c_double * 2)(9.0, 8.0)
        x_out = (ctypes.c_double * 2)(0.0, 0.0)
        assert solve_fn(mat, 4, rhs, 2, x_out, 2) == 0
        assert list(x_out) == pytest.approx([2.0, 3.0])

        rk4_fn = lib.__s3mod_main__ffi_rk4_decay_steps
        rk4_fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int64]
        rk4_fn.restype = ctypes.c_double
        y_1 = rk4_fn(1.0, -0.5, 0.05, 40)
        assert y_1 == pytest.approx(math.exp(-1.0), abs=2e-9)

        ftcs_fn = lib.__s3mod_main__ffi_ftcs_check
        ftcs_fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
        ftcs_fn.restype = ctypes.c_int64
        assert ftcs_fn(0.25, 0.01, 0.1) == 0
        assert ftcs_fn(0.25, 0.03, 0.1) == 4
