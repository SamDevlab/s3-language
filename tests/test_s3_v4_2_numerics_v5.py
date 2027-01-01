from __future__ import annotations

import ctypes
import math
from pathlib import Path

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def _build_v5_lib(tmp_path: Path) -> ctypes.CDLL:
    src = (Path(__file__).resolve().parents[1] / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3").read_text(
        encoding="utf-8"
    )
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    asm = X8664Backend(register_allocation=True, selective_hp_cost_model=True)._generate_ffi(ap)
    so_path = NativeToolchain.detect().build_shared(asm, tmp_path / "s3_sci_numerics_v5.so")
    lib = ctypes.CDLL(str(so_path))
    d_ptr = ctypes.POINTER(ctypes.c_double)
    lib.simpson_integrate.argtypes = [d_ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
    lib.simpson_integrate.restype = ctypes.c_double
    lib.lerp_uniform.argtypes = [
        d_ptr,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.lerp_uniform.restype = ctypes.c_double
    lib.cg_solve_dense.argtypes = (
        [d_ptr, ctypes.c_int64] * 6
        + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
    )
    lib.cg_solve_dense.restype = ctypes.c_int64
    lib.rk4_adaptive_linear1d.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int64,
    ]
    lib.rk4_adaptive_linear1d.restype = ctypes.c_double
    return lib


def test_numerics_v5_simpson_lerp_cg_and_adaptive_rk4(tmp_path: Path) -> None:
    lib = _build_v5_lib(tmp_path)

    # 1. Simpson's 1/3 rule on f(x) = x^3 over [0, 2] -> exact integral = 4.0
    n = 101
    dx = 2.0 / (n - 1)
    ys = (ctypes.c_double * n)(*[(i * dx) ** 3 for i in range(n)])
    integral = lib.simpson_integrate(ys, n, n, dx)
    assert abs(integral - 4.0) < 1e-12

    # 2. Uniform linear interpolation on f(x) = 2x + 1
    grid = (ctypes.c_double * 5)(*[2.0 * i + 1.0 for i in range(5)])
    assert abs(lib.lerp_uniform(grid, 5, 5, 0.0, 1.0, 2.35) - (2.0 * 2.35 + 1.0)) < 1e-12

    # 3. Conjugate Gradient on 4x4 SPD tridiagonal Poisson matrix
    dim = 4
    a_vals = [
        2.0, -1.0, 0.0, 0.0,
        -1.0, 2.0, -1.0, 0.0,
        0.0, -1.0, 2.0, -1.0,
        0.0, 0.0, -1.0, 2.0,
    ]
    b_vals = [1.0, 0.0, 0.0, 1.0]  # exact solution x = [1, 1, 1, 1]
    a_arr = (ctypes.c_double * (dim * dim))(*a_vals)
    b_arr = (ctypes.c_double * dim)(*b_vals)
    x_arr = (ctypes.c_double * dim)(0.0, 0.0, 0.0, 0.0)
    r_arr = (ctypes.c_double * dim)(0.0, 0.0, 0.0, 0.0)
    p_arr = (ctypes.c_double * dim)(0.0, 0.0, 0.0, 0.0)
    ap_arr = (ctypes.c_double * dim)(0.0, 0.0, 0.0, 0.0)
    iters = lib.cg_solve_dense(
        a_arr, dim * dim,
        b_arr, dim,
        x_arr, dim,
        r_arr, dim,
        p_arr, dim,
        ap_arr, dim,
        dim, 1e-20, 50,
    )
    assert 1 <= iters <= 4
    for i in range(dim):
        assert abs(x_arr[i] - 1.0) < 1e-9

    # 4. Adaptive RK4 on dy/dt = -2y + 4, y(0) = 0 -> y(t) = 2(1 - exp(-2t))
    y_num = lib.rk4_adaptive_linear1d(0.0, -2.0, 4.0, 1.5, 0.25, 1e-10, 500)
    y_exact = 2.0 * (1.0 - math.exp(-3.0))
    assert abs(y_num - y_exact) < 1e-9


def test_fem_v2_strain_energy_and_mesh_convergence(tmp_path: Path) -> None:
    from tools.s3_science import _compile_cached_so, D_PTR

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

    energy_fn = lib.__s3mod_s3_fem_v2__compute_bar_strain_energy
    energy_fn.argtypes = [ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_double, D_PTR, ctypes.c_int64]
    energy_fn.restype = ctypes.c_double

    young_e, area, length, q_dist, f_tip = 210e9, 0.002, 2.0, 5000.0, 12000.0
    ea = young_e * area
    u_exact_energy = (
        (q_dist ** 2 * length ** 3) / 6.0
        + (q_dist * f_tip * length ** 2) / 2.0
        + (f_tip ** 2 * length) / 2.0
    ) / ea

    errs = []
    for nelem in (16, 64, 256):
        a = (ctypes.c_double * nelem)()
        b = (ctypes.c_double * nelem)()
        c = (ctypes.c_double * nelem)()
        d = (ctypes.c_double * nelem)()
        cp = (ctypes.c_double * nelem)()
        dp = (ctypes.c_double * nelem)()
        uf = (ctypes.c_double * nelem)()
        out_u = (ctypes.c_double * (nelem + 1))()
        out_eps = (ctypes.c_double * nelem)()
        out_sig = (ctypes.c_double * nelem)()
        rc = solve_fn(
            nelem, young_e, area, length, q_dist, f_tip,
            a, nelem, b, nelem, c, nelem, d, nelem, cp, nelem, dp, nelem, uf, nelem,
            out_u, nelem + 1, out_eps, nelem, out_sig, nelem,
        )
        assert rc == 0
        u_strain = energy_fn(nelem, young_e, area, length, out_eps, nelem)
        assert u_strain > 0.0
        errs.append(abs(u_strain - u_exact_energy))
    # Strains and energy converge monotonically
    assert errs[1] < errs[0] and errs[2] < errs[1]
    assert errs[2] / u_exact_energy < 1e-4


def test_numerics_v5_2_sparse_cg_quadrature_and_adaptive_rk4_v2(tmp_path: Path) -> None:
    src = (Path(__file__).resolve().parents[1] / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3").read_text(
        encoding="utf-8"
    )
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    asm = X8664Backend(register_allocation=True, selective_hp_cost_model=True)._generate_ffi(ap)
    so_path = NativeToolchain.detect().build_shared(asm, tmp_path / "s3_sci_numerics_v5_2.so")
    lib = ctypes.CDLL(str(so_path))

    d_ptr = ctypes.POINTER(ctypes.c_double)
    i_ptr = ctypes.POINTER(ctypes.c_int64)

    lib.simpson_integrate.argtypes = [d_ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
    lib.simpson_integrate.restype = ctypes.c_double
    lib.trapz_integrate.argtypes = [d_ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
    lib.trapz_integrate.restype = ctypes.c_double
    lib.cg_solve_dense_v2.argtypes = (
        [d_ptr, ctypes.c_int64] * 6
        + [ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int64, d_ptr, ctypes.c_int64]
    )
    lib.cg_solve_dense_v2.restype = ctypes.c_int64
    lib.cg_solve_csr.argtypes = (
        [i_ptr, ctypes.c_int64] * 2
        + [d_ptr, ctypes.c_int64] * 6
        + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
    )
    lib.cg_solve_csr.restype = ctypes.c_int64
    lib.rk4_adaptive_linear1d_v2.argtypes = [ctypes.c_double] * 8 + [ctypes.c_int64, i_ptr, ctypes.c_int64]
    lib.rk4_adaptive_linear1d_v2.restype = ctypes.c_double

    # NUM-01 & NUM-05: Edge cases & O(h^2) Trapz vs O(h^4) Simpson on sin(x) over [0, pi] (exact = 2.0)
    bad_y = (ctypes.c_double * 4)(1.0, 2.0, 3.0, 4.0)
    assert lib.simpson_integrate(bad_y, 4, 4, 0.5) == -1.0  # even intervals rejected
    assert lib.trapz_integrate(bad_y, 4, 1, 0.5) == -1.0    # n < 2 rejected

    err_trapz = []
    err_simp = []
    for n in (11, 21, 41):
        dx = math.pi / (n - 1)
        ys = (ctypes.c_double * n)(*[math.sin(i * dx) for i in range(n)])
        err_trapz.append(abs(lib.trapz_integrate(ys, n, n, dx) - 2.0))
        err_simp.append(abs(lib.simpson_integrate(ys, n, n, dx) - 2.0))
    assert err_trapz[0] / err_trapz[1] > 3.8  # O(h^2) -> ~4x per halving
    assert err_simp[0] / err_simp[1] > 14.0   # O(h^4) -> ~16x per halving

    # NUM-02: CG V2 symmetry & indefinite matrix rejection + SPD solve
    dim = 4
    nonsym = (ctypes.c_double * 16)(
        2.0, -1.0, 0.0, 0.0,
        0.0, 2.0, -1.0, 0.0,
        0.0, -1.0, 2.0, -1.0,
        0.0, 0.0, -1.0, 2.0,
    )
    b = (ctypes.c_double * dim)(1.0, 0.0, 0.0, 1.0)
    x = (ctypes.c_double * dim)()
    r = (ctypes.c_double * dim)()
    p = (ctypes.c_double * dim)()
    ap_buf = (ctypes.c_double * dim)()
    res2 = (ctypes.c_double * 1)()
    assert lib.cg_solve_dense_v2(nonsym, 16, b, dim, x, dim, r, dim, p, dim, ap_buf, dim, dim, 1e-20, 1e-12, 20, res2, 1) == -2

    indef = (ctypes.c_double * 16)(
        -2.0, 0.0, 0.0, 0.0,
        0.0, 2.0, 0.0, 0.0,
        0.0, 0.0, 2.0, 0.0,
        0.0, 0.0, 0.0, 2.0,
    )
    assert lib.cg_solve_dense_v2(indef, 16, b, dim, x, dim, r, dim, p, dim, ap_buf, dim, dim, 1e-20, 1e-12, 20, res2, 1) == -3

    # NUM-03: Sparse CSR CG on 16x16 1D Laplacian (exact x = [1..1])
    n_sp = 16
    row_ptr_list = [0]
    col_idx_list = []
    vals_list = []
    for i in range(n_sp):
        if i > 0:
            col_idx_list.append(i - 1)
            vals_list.append(-1.0)
        col_idx_list.append(i)
        vals_list.append(2.0)
        if i + 1 < n_sp:
            col_idx_list.append(i + 1)
            vals_list.append(-1.0)
        row_ptr_list.append(len(col_idx_list))
    rp = (ctypes.c_int64 * len(row_ptr_list))(*row_ptr_list)
    ci = (ctypes.c_int64 * len(col_idx_list))(*col_idx_list)
    vl = (ctypes.c_double * len(vals_list))(*vals_list)
    b_sp = (ctypes.c_double * n_sp)(*([1.0] + [0.0] * (n_sp - 2) + [1.0]))
    x_sp = (ctypes.c_double * n_sp)()
    r_sp = (ctypes.c_double * n_sp)()
    p_sp = (ctypes.c_double * n_sp)()
    ap_sp = (ctypes.c_double * n_sp)()
    iters_sp = lib.cg_solve_csr(rp, len(row_ptr_list), ci, len(col_idx_list), vl, len(vals_list), b_sp, n_sp, x_sp, n_sp, r_sp, n_sp, p_sp, n_sp, ap_sp, n_sp, n_sp, 1e-22, 64)
    assert 1 <= iters_sp <= n_sp
    for i in range(n_sp):
        assert abs(x_sp[i] - 1.0) < 1e-9

    # NUM-04: Adaptive RK4 V2 step-rejection & tolerance scaling
    stats = (ctypes.c_int64 * 2)(0, 0)
    y_v2 = lib.rk4_adaptive_linear1d_v2(0.0, -2.0, 4.0, 1.5, 0.8, 1e-6, 0.5, 1e-10, 500, stats, 2)
    y_exact = 2.0 * (1.0 - math.exp(-3.0))
    assert abs(y_v2 - y_exact) < 1e-9
    assert stats[0] > 0 and stats[1] >= 1  # dt_init=0.8 triggers rejection at tight tol=1e-10
