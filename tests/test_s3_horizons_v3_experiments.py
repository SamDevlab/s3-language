"""Verification tests for S3 Scientific Horizons V3 Fase C experiments & Fase D prototypes."""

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


V3_DIR = Path(__file__).resolve().parents[1] / "examples" / "horizons_v3"
SCI_CORE = (V3_DIR / "s3_sci_core.s3").read_text(encoding="utf-8")


def _compile_v3_module(filename: str, opt: OptimizationLevel = OptimizationLevel.O0):
    sources = {
        "s3_sci_core.s3": SCI_CORE,
        filename: (V3_DIR / filename).read_text(encoding="utf-8"),
    }
    return compile_sources(sources, entry_module=filename.removesuffix(".s3"), optimization=opt)


@pytest.mark.parametrize(
    "filename",
    [
        "s3_mechanics_lab.s3",
        "s3_materials_diffusion.s3",
        "s3_bio_reaction_kinetics.s3",
        "s3_biomechanics_joint.s3",
        "s3_fem_1d_bar.s3",
    ],
)
def test_horizons_v3_experiments_ir_and_native_elf_pass(tmp_path: Path, filename: str) -> None:
    for opt in (OptimizationLevel.O0, OptimizationLevel.O1):
        comp = _compile_v3_module(filename, opt)
        assert execute_ir(comp.ir) == 0
        if platform.system() == "Linux" and platform.machine().lower() in {"x86_64", "amd64"}:
            toolchain = NativeToolchain.detect()
            _, asm = comp.require_ordinary_artifacts()
            exe = toolchain.build(
                X8664Backend().generate(asm),
                tmp_path / f"{filename.removesuffix('.s3')}_{opt.value}",
            )
            run = toolchain.run(exe)
            assert run.returncode == 0
            assert run.stdout == "program returned: 0\n"


@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="native Linux x86-64 FFI test",
)
def test_horizons_v3_native_analytical_parity(tmp_path: Path) -> None:
    D_PTR = ctypes.POINTER(ctypes.c_double)

    # 1. Mechanics Lab: conservative & underdamped analytical parity
    comp_mech = _compile_v3_module("s3_mechanics_lab.s3", OptimizationLevel.O1)
    lib_mech = ctypes.CDLL(str(build_shared_library_from_compilation(comp_mech, tmp_path / "libmech.so", max_instructions=5_000_000)))
    fn_mech = lib_mech.__s3mod_s3_mechanics_lab__ffi_simulate_oscillator
    fn_mech.argtypes = [ctypes.c_double] * 7 + [ctypes.c_int64, D_PTR, ctypes.c_int64]
    fn_mech.restype = ctypes.c_int64

    out_m = (ctypes.c_double * 6)()
    # Conservative: m=1, c=0, k=4 -> omega=2, x(t)=cos(2t), v(t)=-2sin(2t)
    assert fn_mech(1.0, 0.0, 1.0, 0.0, 4.0, 0.0, 0.01, 200, out_m, 6) == 0
    t = 2.0
    assert out_m[0] == pytest.approx(math.cos(2.0 * t), abs=1e-7)
    assert out_m[1] == pytest.approx(-2.0 * math.sin(2.0 * t), abs=1e-7)
    assert out_m[5] == pytest.approx(2.0, abs=1e-7)  # total energy conserved = 0.5 * 4 * 1^2 = 2.0

    # Underdamped: m=1, c=0.4, k=4.04 -> zeta=0.2, omega_d=2.0
    assert fn_mech(1.0, 0.0, 1.0, 0.4, 4.04, 0.0, 0.01, 200, out_m, 6) == 0
    x_exact = math.exp(-0.2 * t) * (math.cos(2.0 * t) + 0.1 * math.sin(2.0 * t))
    assert out_m[0] == pytest.approx(x_exact, abs=1e-7)
    assert out_m[5] < 2.02  # energy dissipated

    # 2. Materials & Diffusion Lab: 1D FTCS vs analytical Fourier sine mode
    comp_diff = _compile_v3_module("s3_materials_diffusion.s3", OptimizationLevel.O1)
    lib_diff = ctypes.CDLL(str(build_shared_library_from_compilation(comp_diff, tmp_path / "libdiff.so", max_instructions=5_000_000)))
    fn_diff = lib_diff.__s3mod_s3_materials_diffusion__diffuse_1d_ftcs
    fn_diff.argtypes = [D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int64]
    fn_diff.restype = ctypes.c_int64

    n_grid = 21
    dx = 1.0 / (n_grid - 1)
    alpha = 0.05
    dt = 0.005  # r = 0.05 * 0.005 / 0.0025 = 0.1 <= 0.5 (stable)
    steps = 100
    t_fin = dt * steps
    cur = (ctypes.c_double * n_grid)(*[math.sin(math.pi * i * dx) for i in range(n_grid)])
    nxt = (ctypes.c_double * n_grid)()
    assert fn_diff(cur, n_grid, nxt, n_grid, alpha, dt, dx, steps) == 0
    # Compare against analytical continuum eigenmode (FTCS discretization error O(dt + dx^2))
    max_err = max(
        abs(cur[i] - math.sin(math.pi * i * dx) * math.exp(-alpha * (math.pi ** 2) * t_fin))
        for i in range(n_grid)
    )
    assert max_err < 1e-3
    # Verify unstable dt is deterministically rejected with status 4
    assert fn_diff(cur, n_grid, nxt, n_grid, alpha, 0.05, dx, 1) == 4

    # 3. Bio Reaction Kinetics: A -> B RK4 vs analytical & mass conservation
    comp_bio = _compile_v3_module("s3_bio_reaction_kinetics.s3", OptimizationLevel.O1)
    lib_bio = ctypes.CDLL(str(build_shared_library_from_compilation(comp_bio, tmp_path / "libbio.so", max_instructions=5_000_000)))
    fn_bio = lib_bio.__s3mod_s3_bio_reaction_kinetics__ffi_reaction_a_to_b
    fn_bio.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int64, D_PTR, ctypes.c_int64]
    fn_bio.restype = ctypes.c_int64

    ab_out = (ctypes.c_double * 3)()
    assert fn_bio(10.0, 2.0, 0.5, 0.01, 200, ab_out, 3) == 0
    a_exact = 10.0 * math.exp(-1.0)
    b_exact = 2.0 + 10.0 * (1.0 - math.exp(-1.0))
    assert ab_out[0] == pytest.approx(a_exact, abs=1e-9)
    assert ab_out[1] == pytest.approx(b_exact, abs=1e-9)
    assert ab_out[2] == pytest.approx(12.0, abs=1e-12)

    # 4. Biomechanics Joint & 5. FEM 1D Bar
    comp_bio_j = _compile_v3_module("s3_biomechanics_joint.s3", OptimizationLevel.O1)
    lib_j = ctypes.CDLL(str(build_shared_library_from_compilation(comp_bio_j, tmp_path / "libjoint.so", max_instructions=5_000_000)))
    fn_j = lib_j.__s3mod_s3_biomechanics_joint__ffi_simulate_joint
    fn_j.argtypes = [ctypes.c_double] * 7 + [ctypes.c_int64, D_PTR, ctypes.c_int64]
    fn_j.restype = ctypes.c_int64
    j_out = (ctypes.c_double * 2)()
    assert fn_j(0.0, 0.0, 0.05, 0.2, 5.0, 1.0, 0.005, 400, j_out, 2) == 0
    assert j_out[0] == pytest.approx(0.2, abs=5e-3)  # approaches steady-state tau/k = 1.0/5.0 = 0.2 rad

    comp_fem = _compile_v3_module("s3_fem_1d_bar.s3", OptimizationLevel.O1)
    lib_fem = ctypes.CDLL(str(build_shared_library_from_compilation(comp_fem, tmp_path / "libfem.so", max_instructions=5_000_000)))
    fn_fem = lib_fem.__s3mod_s3_fem_1d_bar__ffi_solve_bar_2elem
    fn_fem.argtypes = [ctypes.c_double] * 6 + [D_PTR, ctypes.c_int64]
    fn_fem.restype = ctypes.c_int64
    u_out = (ctypes.c_double * 2)()
    assert fn_fem(1000.0, 1.0, 1000.0, 1.0, 0.0, 100.0, u_out, 2) == 0
    assert list(u_out) == pytest.approx([0.1, 0.2], abs=1e-12)
