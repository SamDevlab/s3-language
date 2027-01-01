#!/usr/bin/env python3
"""V4.5 Scientific Numerics Study: CG dense vs CSR vs CSR-Jacobi vs GCC -O3 across conditioning and sizes."""

from __future__ import annotations

import ctypes
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.pipeline import OptimizationLevel, compile_source

_C_REF_SRC = r"""
#include <math.h>
#include <stdint.h>

int64_t c_cg_csr_jacobi(
    const int64_t* row_ptr, const int64_t* col_idx, const double* vals,
    const double* b, double* x, double* r, double* z, double* p, double* ap,
    double* inv_diag, int64_t n, double tol, int64_t max_iter, double* out_res2
) {
    for (int64_t i = 0; i < n; ++i) {
        double diag = 0.0;
        for (int64_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            if (col_idx[k] == i) { diag = vals[k]; break; }
        }
        if (diag <= 0.0) return -4;
        inv_diag[i] = 1.0 / diag;
    }
    for (int64_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int64_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) sum += vals[k] * x[col_idx[k]];
        r[i] = b[i] - sum;
        z[i] = inv_diag[i] * r[i];
        p[i] = z[i];
    }
    double rz_old = 0.0, rr = 0.0;
    for (int64_t i = 0; i < n; ++i) { rz_old += r[i] * z[i]; rr += r[i] * r[i]; }
    double tol2 = tol * tol;
    if (rr <= tol2) { out_res2[0] = rr; return 0; }
    if (rz_old <= 1e-300) { out_res2[0] = rr; return -5; }
    int64_t iters = 0;
    for (int64_t it = 0; it < max_iter; ++it) {
        double pAp = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int64_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) sum += vals[k] * p[col_idx[k]];
            ap[i] = sum;
            pAp += p[i] * sum;
        }
        if (pAp <= 1e-300) { out_res2[0] = rr; return -3; }
        double alpha = rz_old / pAp;
        for (int64_t i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        double rz_new = 0.0, rr_new = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            z[i] = inv_diag[i] * r[i];
            rz_new += r[i] * z[i];
            rr_new += r[i] * r[i];
        }
        iters = it + 1;
        rr = rr_new;
        if (rr <= tol2) { out_res2[0] = rr; return iters; }
        double beta = rz_new / rz_old;
        for (int64_t i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        rz_old = rz_new;
    }
    out_res2[0] = rr;
    return iters;
}
"""


def _build_problem(kind: str, n: int) -> tuple[list[int], list[int], list[float], list[float], list[float], list[float] | None]:
    rp = [0]
    ci: list[int] = []
    vl: list[float] = []
    dense: list[float] | None = [0.0] * (n * n) if n <= 64 else None
    if kind == "tridiag_well":
        for i in range(n):
            if i > 0:
                ci.append(i - 1); vl.append(-1.0)
                if dense is not None: dense[i * n + (i - 1)] = -1.0
            ci.append(i); vl.append(4.0)
            if dense is not None: dense[i * n + i] = 4.0
            if i + 1 < n:
                ci.append(i + 1); vl.append(-1.0)
                if dense is not None: dense[i * n + (i + 1)] = -1.0
            rp.append(len(ci))
    elif kind == "tridiag_ill":
        scale = [1.0 + 2.0 * i for i in range(n)]
        for i in range(n):
            if i > 0:
                v = -0.95 * scale[i] * scale[i - 1]
                ci.append(i - 1); vl.append(v)
                if dense is not None: dense[i * n + (i - 1)] = v
            d = 2.1 * scale[i] * scale[i]
            ci.append(i); vl.append(d)
            if dense is not None: dense[i * n + i] = d
            if i + 1 < n:
                v = -0.95 * scale[i] * scale[i + 1]
                ci.append(i + 1); vl.append(v)
                if dense is not None: dense[i * n + (i + 1)] = v
            rp.append(len(ci))
    elif kind == "poisson_2d":
        g = int(math.isqrt(n))
        assert g * g == n
        for r in range(g):
            for c in range(g):
                idx = r * g + c
                if r > 0:
                    ci.append((r - 1) * g + c); vl.append(-1.0)
                if c > 0:
                    ci.append(r * g + (c - 1)); vl.append(-1.0)
                ci.append(idx); vl.append(4.0)
                if c + 1 < g:
                    ci.append(r * g + (c + 1)); vl.append(-1.0)
                if r + 1 < g:
                    ci.append((r + 1) * g + c); vl.append(-1.0)
                rp.append(len(ci))
    else:
        raise ValueError(kind)

    x_true = [1.0 + i / max(1, n - 1) for i in range(n)]
    b = [0.0] * n
    for i in range(n):
        s = 0.0
        for k in range(rp[i], rp[i + 1]):
            s += vl[k] * x_true[ci[k]]
        b[i] = s
    return rp, ci, vl, b, x_true, dense


def main() -> int:
    tc = NativeToolchain.detect()
    if tc is None:
        print(json.dumps({"status": "SKIPPED", "reason": "no_native_toolchain"}))
        return 0

    src = (REPO_ROOT / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3").read_text(encoding="utf-8")
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    asm = X8664Backend(register_allocation=True, selective_hp_cost_model=True)._generate_ffi(ap)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        so = tc.build_shared(asm, tmp / "s3_num.so")
        c_file = tmp / "ref.c"
        c_so = tmp / "ref.so"
        c_file.write_text(_C_REF_SRC, encoding="utf-8")
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_file), "-o", str(c_so), "-lm"], check=True)

        lib = ctypes.CDLL(str(so))
        clib = ctypes.CDLL(str(c_so))
        i_ptr = ctypes.POINTER(ctypes.c_int64)
        d_ptr = ctypes.POINTER(ctypes.c_double)

        lib.cg_solve_dense.argtypes = [d_ptr, ctypes.c_int64] * 6 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
        lib.cg_solve_dense.restype = ctypes.c_int64
        lib.cg_solve_csr.argtypes = [i_ptr, ctypes.c_int64] * 2 + [d_ptr, ctypes.c_int64] * 6 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
        lib.cg_solve_csr.restype = ctypes.c_int64
        lib.cg_solve_csr_jacobi.argtypes = [i_ptr, ctypes.c_int64] * 2 + [d_ptr, ctypes.c_int64] * 8 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, d_ptr, ctypes.c_int64]
        lib.cg_solve_csr_jacobi.restype = ctypes.c_int64
        clib.c_cg_csr_jacobi.argtypes = [i_ptr, i_ptr, d_ptr, d_ptr, d_ptr, d_ptr, d_ptr, d_ptr, d_ptr, d_ptr, ctypes.c_int64, ctypes.c_double, ctypes.c_int64, d_ptr]
        clib.c_cg_csr_jacobi.restype = ctypes.c_int64

        cases = [
            ("tridiag_well", 12, 200, True),
            ("tridiag_ill", 12, 200, True),
            ("tridiag_ill", 16, 100, True),
            ("poisson_2d", 25, 100, True),
        ]
        results: list[dict[str, Any]] = []
        for kind, n, iters_per_sample, run_unprecond in cases:
            rp_l, ci_l, vl_l, b_l, x_true, dense_l = _build_problem(kind, n)
            rp = (ctypes.c_int64 * len(rp_l))(*rp_l)
            ci = (ctypes.c_int64 * len(ci_l))(*ci_l)
            vl = (ctypes.c_double * len(vl_l))(*vl_l)
            dg_l = []
            for i in range(n):
                dval = 0.0
                for k in range(rp_l[i], rp_l[i + 1]):
                    if ci_l[k] == i:
                        dval = vl_l[k]
                        break
                dg_l.append(dval)
            dg = (ctypes.c_double * n)(*dg_l)
            b = (ctypes.c_double * n)(*b_l)
            x, r, z, p, apb, inv_d = [(ctypes.c_double * n)() for _ in range(6)]
            out_res2 = (ctypes.c_double * 1)()

            def measure(fn):
                for _ in range(3):
                    for k in range(n): x[k] = 0.0
                    it = fn()
                ts = []
                for _ in range(15):
                    t0 = time.perf_counter()
                    for _ in range(iters_per_sample):
                        for k in range(n): x[k] = 0.0
                        it = fn()
                    ts.append((time.perf_counter() - t0) * 1000.0 / iters_per_sample)
                max_err = max(abs(x[k] - x_true[k]) for k in range(n))
                return {"iters": int(it), "max_err": max_err, "median_call_ms": statistics.median(ts)}

            entry: dict[str, Any] = {"problem": kind, "n": n, "nnz": len(vl_l)}
            if dense_l is not None and n <= 12:
                A = (ctypes.c_double * len(dense_l))(*dense_l)
                entry["s3_cg_dense"] = measure(lambda: lib.cg_solve_dense(A, len(dense_l), b, n, x, n, r, n, p, n, apb, n, n, 1e-8, 500))
            if run_unprecond:
                entry["s3_cg_csr"] = measure(lambda: lib.cg_solve_csr(rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), b, n, x, n, r, n, p, n, apb, n, n, 1e-8, 500))
            entry["s3_cg_csr_jacobi"] = measure(lambda: lib.cg_solve_csr_jacobi(rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), dg, n, b, n, x, n, r, n, z, n, p, n, apb, n, n, 1e-8, 500, out_res2, 1))
            entry["gcc_o3_csr_jacobi"] = measure(lambda: clib.c_cg_csr_jacobi(rp, ci, vl, b, x, r, z, p, apb, inv_d, n, 1e-8, 500, out_res2))
            results.append(entry)

    out_path = REPO_ROOT / "numerics_study_v4_5.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
