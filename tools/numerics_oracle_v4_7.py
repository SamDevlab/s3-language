"""S3 V4.7 Scientific Numerics Oracle Study: 2D Poisson (6x6, 12x12, 16x16) vs NumPy & GCC -O3."""

from __future__ import annotations

import ctypes
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.s3_science import _compile_cached_so

GCC_CSR_JACOBI_C = r"""
#include <stdint.h>
#include <math.h>

int64_t gcc_cg_solve_csr_jacobi(
    const int64_t *rp, const int64_t *ci, const double *vl,
    const double *dg, const double *b,
    double *x, double *r, double *z, double *p, double *ap,
    int64_t n, double tol, int64_t max_iter, double *out_res2
) {
    double tol2 = tol * tol;
    for (int64_t i = 0; i < n; i++) {
        x[i] = 0.0;
        r[i] = b[i];
        double inv = (dg[i] != 0.0) ? (1.0 / dg[i]) : 1.0;
        z[i] = r[i] * inv;
        p[i] = z[i];
    }
    double rz = 0.0;
    for (int64_t i = 0; i < n; i++) rz += r[i] * z[i];
    int64_t iters = 0;
    double res2 = 0.0;
    for (int64_t k = 0; k < max_iter; k++) {
        res2 = 0.0;
        for (int64_t i = 0; i < n; i++) res2 += r[i] * r[i];
        if (res2 <= tol2) break;
        for (int64_t i = 0; i < n; i++) {
            double s = 0.0;
            for (int64_t j = rp[i]; j < rp[i + 1]; j++) {
                s += vl[j] * p[ci[j]];
            }
            ap[i] = s;
        }
        double pap = 0.0;
        for (int64_t i = 0; i < n; i++) pap += p[i] * ap[i];
        if (pap == 0.0) break;
        double alpha = rz / pap;
        for (int64_t i = 0; i < n; i++) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        double rz_new = 0.0;
        for (int64_t i = 0; i < n; i++) {
            double inv = (dg[i] != 0.0) ? (1.0 / dg[i]) : 1.0;
            z[i] = r[i] * inv;
            rz_new += r[i] * z[i];
        }
        double beta = (rz != 0.0) ? (rz_new / rz) : 0.0;
        for (int64_t i = 0; i < n; i++) {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
        iters = k + 1;
    }
    res2 = 0.0;
    for (int64_t i = 0; i < n; i++) res2 += r[i] * r[i];
    out_res2[0] = res2;
    return iters;
}
"""


def build_poisson2d(grid: int) -> tuple[list[int], list[int], list[float], list[float], list[float]]:
    n = grid * grid
    rp_l, ci_l, vl_l = [0], [], []
    for r_idx in range(grid):
        for c_idx in range(grid):
            idx = r_idx * grid + c_idx
            if r_idx > 0:
                ci_l.append((r_idx - 1) * grid + c_idx)
                vl_l.append(-1.0)
            if c_idx > 0:
                ci_l.append(r_idx * grid + (c_idx - 1))
                vl_l.append(-1.0)
            ci_l.append(idx)
            vl_l.append(4.0)
            if c_idx + 1 < grid:
                ci_l.append(r_idx * grid + (c_idx + 1))
                vl_l.append(-1.0)
            if r_idx + 1 < grid:
                ci_l.append((r_idx + 1) * grid + c_idx)
                vl_l.append(-1.0)
            rp_l.append(len(ci_l))
    x_true = [1.0 + i / max(1, n - 1) for i in range(n)]
    b_l = [sum(vl_l[k] * x_true[ci_l[k]] for k in range(rp_l[i], rp_l[i + 1])) for i in range(n)]
    return rp_l, ci_l, vl_l, b_l, x_true


def _dense_solve_oracle(n: int, rp_l: list[int], ci_l: list[int], vl_l: list[float], b_l: list[float]) -> tuple[list[float], str]:
    try:
        import numpy as np
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for k in range(rp_l[i], rp_l[i + 1]):
                mat[i, ci_l[k]] = vl_l[k]
        sol = np.linalg.solve(mat, np.array(b_l, dtype=np.float64))
        return sol.tolist(), "numpy.linalg.solve"
    except ImportError:
        # Pure-Python banded/Gaussian elimination fallback when NumPy is absent in WSL
        a = [[0.0] * (n + 1) for _ in range(n)]
        for i in range(n):
            for k in range(rp_l[i], rp_l[i + 1]):
                a[i][ci_l[k]] = vl_l[k]
            a[i][n] = b_l[i]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(a[r][col]))
            a[col], a[piv] = a[piv], a[col]
            d = a[col][col]
            for j in range(col, n + 1):
                a[col][j] /= d
            for r in range(n):
                if r != col and a[r][col] != 0.0:
                    f = a[r][col]
                    for j in range(col, n + 1):
                        a[r][j] -= f * a[col][j]
        return [a[i][n] for i in range(n)], "python_dense_gaussian_oracle"


def run_oracle_study(grids: tuple[int, ...] = (6, 12, 16), tol: float = 1e-14, max_iter: int = 800) -> list[dict[str, Any]]:
    so_path, _, _ = _compile_cached_so(
        REPO_ROOT / "examples/horizons_v4/s3_sci_numerics_v5.s3",
        "s3_sci_numerics_v5",
        cache_dir=REPO_ROOT / ".s3_science_cache",
    )
    s3_lib = ctypes.CDLL(str(so_path))
    I_PTR = ctypes.POINTER(ctypes.c_int64)
    D_PTR = ctypes.POINTER(ctypes.c_double)
    s3_fn = getattr(s3_lib, "__s3mod_s3_sci_numerics_v5__cg_solve_csr_jacobi", None) or getattr(s3_lib, "cg_solve_csr_jacobi")
    s3_fn.argtypes = [I_PTR, ctypes.c_int64] * 2 + [D_PTR, ctypes.c_int64] * 8 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, D_PTR, ctypes.c_int64]
    s3_fn.restype = ctypes.c_int64

    with tempfile.TemporaryDirectory() as tmp:
        c_path = Path(tmp) / "gcc_oracle.c"
        gcc_so = Path(tmp) / "gcc_oracle.so"
        c_path.write_text(GCC_CSR_JACOBI_C, encoding="utf-8")
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(gcc_so), "-lm"], check=True)
        gcc_lib = ctypes.CDLL(str(gcc_so))
        gcc_fn = gcc_lib.gcc_cg_solve_csr_jacobi
        gcc_fn.argtypes = [I_PTR, I_PTR, D_PTR, D_PTR, D_PTR, D_PTR, D_PTR, D_PTR, D_PTR, D_PTR, ctypes.c_int64, ctypes.c_double, ctypes.c_int64, D_PTR]
        gcc_fn.restype = ctypes.c_int64

        records: list[dict[str, Any]] = []
        for grid in grids:
            n = grid * grid
            rp_l, ci_l, vl_l, b_l, x_true = build_poisson2d(grid)
            rp = (ctypes.c_int64 * len(rp_l))(*rp_l)
            ci = (ctypes.c_int64 * len(ci_l))(*ci_l)
            vl = (ctypes.c_double * len(vl_l))(*vl_l)
            dg = (ctypes.c_double * n)(*([4.0] * n))
            b = (ctypes.c_double * n)(*b_l)

            x_s3, r_b, z_b, p_b, ap_b = [(ctypes.c_double * n)() for _ in range(5)]
            res2_s3 = (ctypes.c_double * 1)()
            s3_times: list[float] = []
            s3_iters = 0
            for _ in range(7):
                ctypes.memset(x_s3, 0, ctypes.sizeof(x_s3))
                t0 = time.perf_counter()
                s3_iters = int(s3_fn(rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), dg, n, b, n, x_s3, n, r_b, n, z_b, n, p_b, n, ap_b, n, n, tol, max_iter, res2_s3, 1))
                s3_times.append((time.perf_counter() - t0) * 1000.0)

            x_gcc, r_g, z_g, p_g, ap_g = [(ctypes.c_double * n)() for _ in range(5)]
            res2_gcc = (ctypes.c_double * 1)()
            gcc_times: list[float] = []
            gcc_iters = 0
            for _ in range(7):
                ctypes.memset(x_gcc, 0, ctypes.sizeof(x_gcc))
                t0 = time.perf_counter()
                gcc_iters = int(gcc_fn(rp, ci, vl, dg, b, x_gcc, r_g, z_g, p_g, ap_g, n, tol, max_iter, res2_gcc))
                gcc_times.append((time.perf_counter() - t0) * 1000.0)

            oracle_sol, oracle_name = _dense_solve_oracle(n, rp_l, ci_l, vl_l, b_l)
            s3_vals = [float(x_s3[i]) for i in range(n)]
            gcc_vals = [float(x_gcc[i]) for i in range(n)]

            records.append({
                "grid": grid,
                "n_unknowns": n,
                "nnz": len(vl_l),
                "tol": tol,
                "s3_iters": s3_iters,
                "gcc_iters": gcc_iters,
                "s3_final_res2": float(res2_s3[0]),
                "gcc_final_res2": float(res2_gcc[0]),
                "s3_max_err_vs_true": max(abs(s3_vals[i] - x_true[i]) for i in range(n)),
                "s3_max_err_vs_gcc": max(abs(s3_vals[i] - gcc_vals[i]) for i in range(n)),
                "s3_max_err_vs_oracle": max(abs(s3_vals[i] - oracle_sol[i]) for i in range(n)),
                "oracle": oracle_name,
                "s3_median_ms": round(statistics.median(s3_times), 4),
                "gcc_median_ms": round(statistics.median(gcc_times), 4),
            })
        return records


def main() -> int:
    recs = run_oracle_study()
    out_path = REPO_ROOT / "numerics_oracle_v4_7.json"
    out_path.write_text(json.dumps(recs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(recs, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
