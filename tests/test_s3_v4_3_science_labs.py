from __future__ import annotations

import ctypes
import math
from pathlib import Path

from tools.s3_science import D_PTR, _compile_cached_so


def test_mechanics_v2_verlet_energy_and_normal_mode(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    so_path, _, _ = _compile_cached_so(
        repo / "examples" / "horizons_v4" / "s3_mechanics_v2.s3",
        "s3_mechanics_v2",
        cache_dir=tmp_path,
    )
    lib = ctypes.CDLL(str(so_path))
    sim = lib.__s3mod_s3_mechanics_v2__simulate_2dof_timeseries
    sim.argtypes = [ctypes.c_double] * 14 + [ctypes.c_int64, ctypes.c_int64] + [D_PTR, ctypes.c_int64] * 6
    sim.restype = ctypes.c_int64
    drift_fn = lib.__s3mod_s3_mechanics_v2__compute_energy_drift_ratio
    drift_fn.argtypes = [D_PTR, ctypes.c_int64, ctypes.c_int64]
    drift_fn.restype = ctypes.c_double

    steps = 400
    dt = 0.01
    n = steps + 1
    ot, ox1, ov1, ox2, ov2, oe = [(ctypes.c_double * n)() for _ in range(6)]
    # Symmetric mode: x1(0)=x2(0)=1.0, k1=k3=4.0, k2=2.0, m1=m2=1.0 -> omega = sqrt(k1/m1) = 2.0
    rc = sim(1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 4.0, 2.0, 4.0, 0.0, 0.0, 0.0, 0.0, dt, steps, 1, ot, n, ox1, n, ov1, n, ox2, n, ov2, n, oe, n)
    assert rc == 0
    drift = drift_fn(oe, n, steps)
    assert 0.0 <= drift < 1e-4
    # Analytical symmetric mode x1(t) = cos(2*t) at t = 4.0
    assert abs(ox1[steps] - math.cos(2.0 * steps * dt)) < 1e-3


def test_materials_v2_crank_nicolson_fourier_decay(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    so_path, _, _ = _compile_cached_so(
        repo / "examples" / "horizons_v4" / "s3_materials_v2.s3",
        "s3_materials_v2",
        cache_dir=tmp_path,
    )
    lib = ctypes.CDLL(str(so_path))
    diff = lib.__s3mod_s3_materials_v2__diffuse_1d_v2
    diff.argtypes = [D_PTR, ctypes.c_int64] * 10 + [ctypes.c_int64] + [ctypes.c_double] * 5 + [ctypes.c_int64, ctypes.c_int64]
    diff.restype = ctypes.c_int64
    l2_fn = lib.__s3mod_s3_materials_v2__compute_thermal_l2_norm
    l2_fn.argtypes = [D_PTR, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
    l2_fn.restype = ctypes.c_double

    n = 41
    dx = 1.0 / (n - 1)
    alpha = 0.1
    dt = 0.005  # r = alpha*dt/dx^2 = 0.8 > 0.5 (CN remains unconditionally stable!)
    steps = 100
    grid = (ctypes.c_double * n)(*[math.sin(math.pi * i * dx) for i in range(n)])
    bufs = [(ctypes.c_double * n)() for _ in range(8)]
    cs = (ctypes.c_double * (steps + 1))()
    rc = diff(grid, n, bufs[0], n, bufs[1], n, bufs[2], n, bufs[3], n, bufs[4], n, bufs[5], n, bufs[6], n, bufs[7], n, cs, steps + 1, n, alpha, dt, dx, 0.0, 0.0, steps, 1)
    assert rc == 0
    t_end = steps * dt
    exact_mid = math.exp(-alpha * (math.pi ** 2) * t_end)
    assert abs(grid[n // 2] - exact_mid) < 2e-3
    assert l2_fn(grid, n, n, dx) > 0.0


def test_bio_reaction_v2_mass_conservation_and_equilibrium(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    so_path, _, _ = _compile_cached_so(
        repo / "examples" / "horizons_v4" / "s3_bio_reaction_v2.s3",
        "s3_bio_reaction_v2",
        cache_dir=tmp_path,
    )
    lib = ctypes.CDLL(str(so_path))
    sim = lib.__s3mod_s3_bio_reaction_v2__simulate_abc_kinetics
    sim.argtypes = [ctypes.c_double] * 7 + [ctypes.c_int64, ctypes.c_int64] + [D_PTR, ctypes.c_int64] * 5
    sim.restype = ctypes.c_int64
    merr_fn = lib.__s3mod_s3_bio_reaction_v2__compute_max_mass_error
    merr_fn.argtypes = [D_PTR, ctypes.c_int64, ctypes.c_int64]
    merr_fn.restype = ctypes.c_double

    steps = 500
    n = steps + 1
    ot, oa, ob, oc, om = [(ctypes.c_double * n)() for _ in range(5)]
    # Reversible A <-> B (k2=0) approaches B_eq / A_eq = k1 / k_rev = 2.0
    rc = sim(1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.02, steps, 1, ot, n, oa, n, ob, n, oc, n, om, n)
    assert rc == 0
    assert merr_fn(om, n, steps) < 1e-12
    assert abs((ob[steps] / oa[steps]) - 2.0) < 1e-4


def test_biomechanics_v2_joint_damping_energy_audit(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    so_path, _, _ = _compile_cached_so(
        repo / "examples" / "horizons_v4" / "s3_biomechanics_v2.s3",
        "s3_biomechanics_v2",
        cache_dir=tmp_path,
    )
    lib = ctypes.CDLL(str(so_path))
    sim = lib.__s3mod_s3_biomechanics_v2__simulate_2dof_joint
    sim.argtypes = [ctypes.c_double] * 14 + [ctypes.c_int64] + [D_PTR, ctypes.c_int64] * 5
    sim.restype = ctypes.c_int64
    en_fn = lib.__s3mod_s3_biomechanics_v2__compute_joint_mechanical_energy
    en_fn.argtypes = [ctypes.c_double] * 9
    en_fn.restype = ctypes.c_double

    steps = 400
    n = steps + 1
    ot, oth1, ow1, oth2, ow2 = [(ctypes.c_double * n)() for _ in range(5)]
    rc = sim(0.3, 0.0, -0.1, 0.0, 1.0, 1.0, 4.0, 1.5, 4.0, 0.5, 0.5, 0.0, 0.0, 0.01, steps, ot, n, oth1, n, ow1, n, oth2, n, ow2, n)
    assert rc == 0
    e0 = en_fn(oth1[0], ow1[0], oth2[0], ow2[0], 1.0, 1.0, 4.0, 1.5, 4.0)
    ef = en_fn(oth1[steps], ow1[steps], oth2[steps], ow2[steps], 1.0, 1.0, 4.0, 1.5, 4.0)
    assert ef < 0.2 * e0  # positive damping strictly dissipates mechanical energy


def test_fem_v2_tip_displacement_and_stress_convergence(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    so_path, _, _ = _compile_cached_so(
        repo / "examples" / "horizons_v4" / "s3_fem_v2.s3",
        "s3_fem_v2",
        cache_dir=tmp_path,
    )
    lib = ctypes.CDLL(str(so_path))
    solve_fn = lib.__s3mod_s3_fem_v2__solve_1d_bar_fem
    solve_fn.argtypes = [ctypes.c_int64] + [ctypes.c_double] * 5 + [D_PTR, ctypes.c_int64] * 10
    solve_fn.restype = ctypes.c_int64

    young_e, area, length, q_dist, f_tip = 210e9, 0.002, 2.0, 5000.0, 12000.0
    ea = young_e * area
    u_tip_exact = (q_dist * length ** 2) / (2.0 * ea) + (f_tip * length) / ea
    nelem = 128
    bufs = [(ctypes.c_double * nelem)() for _ in range(7)]
    out_u = (ctypes.c_double * (nelem + 1))()
    out_eps = (ctypes.c_double * nelem)()
    out_sig = (ctypes.c_double * nelem)()
    rc = solve_fn(
        nelem, young_e, area, length, q_dist, f_tip,
        bufs[0], nelem, bufs[1], nelem, bufs[2], nelem, bufs[3], nelem,
        bufs[4], nelem, bufs[5], nelem, bufs[6], nelem,
        out_u, nelem + 1, out_eps, nelem, out_sig, nelem,
    )
    assert rc == 0
    assert abs(out_u[nelem] - u_tip_exact) / u_tip_exact < 1e-4
    # Stress at tip matches f_tip / area within half-element body force
    assert abs(out_sig[nelem - 1] - (f_tip / area)) / (f_tip / area) < 1e-2
