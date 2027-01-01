from __future__ import annotations

import ctypes
import math
from pathlib import Path

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def test_jacobi_preconditioned_csr_cg_and_analytical_rk4(tmp_path: Path) -> None:
    tc = NativeToolchain.detect()
    if tc is None:
        return
    src = (Path(__file__).resolve().parents[1] / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3").read_text(
        encoding="utf-8"
    )
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    asm = X8664Backend(register_allocation=True, selective_hp_cost_model=True)._generate_ffi(ap)
    lib = ctypes.CDLL(str(tc.build_shared(asm, tmp_path / "numerics_v5_3.so")))

    i_ptr = ctypes.POINTER(ctypes.c_int64)
    d_ptr = ctypes.POINTER(ctypes.c_double)
    lib.cg_solve_csr.argtypes = [i_ptr, ctypes.c_int64] * 2 + [d_ptr, ctypes.c_int64] * 6 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
    lib.cg_solve_csr.restype = ctypes.c_int64
    lib.cg_solve_csr_jacobi.argtypes = (
        [i_ptr, ctypes.c_int64] * 2
        + [d_ptr, ctypes.c_int64] * 8
        + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, d_ptr, ctypes.c_int64]
    )
    lib.cg_solve_csr_jacobi.restype = ctypes.c_int64
    lib.rk4_adaptive_linear1d_v2.argtypes = [ctypes.c_double] * 8 + [ctypes.c_int64, i_ptr, ctypes.c_int64]
    lib.rk4_adaptive_linear1d_v2.restype = ctypes.c_double

    # Diagonally ill-conditioned 12x12 SPD tridiagonal matrix (D * T * D)
    n = 12
    scale = [1.0 + i * 2.0 for i in range(n)]
    a_dense = [[0.0] * n for _ in range(n)]
    for i in range(n):
        a_dense[i][i] = 2.1 * scale[i] * scale[i]
        if i > 0:
            a_dense[i][i - 1] = -0.95 * scale[i] * scale[i - 1]
        if i + 1 < n:
            a_dense[i][i + 1] = -0.95 * scale[i] * scale[i + 1]
    x_true = [1.0 + i / (n - 1) for i in range(n)]
    b_vec = [sum(a_dense[i][j] * x_true[j] for j in range(n)) for i in range(n)]

    row_ptr_list = [0]
    col_idx_list: list[int] = []
    vals_list: list[float] = []
    for i in range(n):
        for j in range(n):
            if a_dense[i][j] != 0.0:
                col_idx_list.append(j)
                vals_list.append(a_dense[i][j])
        row_ptr_list.append(len(col_idx_list))

    rp = (ctypes.c_int64 * len(row_ptr_list))(*row_ptr_list)
    ci = (ctypes.c_int64 * len(col_idx_list))(*col_idx_list)
    vl = (ctypes.c_double * len(vals_list))(*vals_list)
    dg = (ctypes.c_double * n)(*[a_dense[i][i] for i in range(n)])
    bb = (ctypes.c_double * n)(*b_vec)

    x_plain = (ctypes.c_double * n)()
    r, p, ap_b = [(ctypes.c_double * n)() for _ in range(3)]
    it_plain = lib.cg_solve_csr(rp, len(row_ptr_list), ci, len(col_idx_list), vl, len(vals_list), bb, n, x_plain, n, r, n, p, n, ap_b, n, n, 1e-12, 60)

    x_jac = (ctypes.c_double * n)()
    r2, z2, p2, ap2 = [(ctypes.c_double * n)() for _ in range(4)]
    out_res2 = (ctypes.c_double * 1)()
    it_jac = lib.cg_solve_csr_jacobi(
        rp, len(row_ptr_list), ci, len(col_idx_list), vl, len(vals_list), dg, n, bb, n,
        x_jac, n, r2, n, z2, n, p2, n, ap2, n, n, 1e-12, 60, out_res2, 1
    )
    assert 1 <= it_jac < it_plain
    assert out_res2[0] <= 1e-12
    for idx in range(n):
        assert abs(x_jac[idx] - x_true[idx]) < 1e-5

    # Zero-diagonal guard -> -4
    dg_bad = (ctypes.c_double * n)(*([0.0] + [1.0] * (n - 1)))
    rc_bad = lib.cg_solve_csr_jacobi(
        rp, len(row_ptr_list), ci, len(col_idx_list), vl, len(vals_list), dg_bad, n, bb, n,
        x_jac, n, r2, n, z2, n, p2, n, ap2, n, n, 1e-18, 200, out_res2, 1
    )
    assert rc_bad == -4

    # Analytical ODE verification: y' = -0.5 * y + 1.0, y(0) = 0 -> y(t) = 2*(1 - exp(-0.5*t))
    stats = (ctypes.c_int64 * 2)()
    y_num = lib.rk4_adaptive_linear1d_v2(0.0, -0.5, 1.0, 2.0, 0.25, 1e-6, 0.5, 1e-8, 200, stats, 2)
    y_exact = 2.0 * (1.0 - math.exp(-0.5 * 2.0))
    assert abs(y_num - y_exact) < 1e-7
    assert stats[0] >= 1
