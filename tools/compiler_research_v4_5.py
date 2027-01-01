#!/usr/bin/env python3
"""V4.5 Compiler Performance Research: InstructionBudgetMode ablation (per-instruction vs exact-segment vs loop-hybrid)."""

from __future__ import annotations

import ctypes
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.instruction_budget import InstructionBudgetMode
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def main() -> int:
    tc = NativeToolchain.detect()
    if tc is None:
        print(json.dumps({"status": "SKIPPED", "reason": "no_native_toolchain"}))
        return 0

    src = (REPO_ROOT / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3").read_text(encoding="utf-8")
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()

    n = 12
    A = (ctypes.c_double * (n * n))()
    b = (ctypes.c_double * n)()
    for i in range(n):
        A[i * n + i] = 4.0
        if i > 0: A[i * n + i - 1] = -1.0
        if i + 1 < n: A[i * n + i + 1] = -1.0
        b[i] = 1.0
    rp_l, ci_l, vl_l = [0], [], []
    for i in range(n):
        if i > 0: ci_l.append(i - 1); vl_l.append(-1.0)
        ci_l.append(i); vl_l.append(4.0)
        if i + 1 < n: ci_l.append(i + 1); vl_l.append(-1.0)
        rp_l.append(len(ci_l))
    rp = (ctypes.c_int64 * len(rp_l))(*rp_l)
    ci = (ctypes.c_int64 * len(ci_l))(*ci_l)
    vl = (ctypes.c_double * len(vl_l))(*vl_l)
    dg = (ctypes.c_double * n)(*([4.0] * n))
    ys = (ctypes.c_double * 2001)(*[(i * 0.001) ** 3 for i in range(2001)])

    modes = [
        InstructionBudgetMode.PER_INSTRUCTION,
        InstructionBudgetMode.EXACT_SEGMENT,
        InstructionBudgetMode.LOOP_HYBRID,
    ]
    report: dict[str, Any] = {}
    for mode in modes:
        asm = X8664Backend(
            register_allocation=True,
            selective_hp_cost_model=True,
            instruction_budget_mode=mode,
        )._generate_ffi(ap)
        with tempfile.TemporaryDirectory() as td:
            so = tc.build_shared(asm, Path(td) / f"lib_{mode.value}.so")
            lib = ctypes.CDLL(str(so))
            d_ptr, i_ptr = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)
            lib.simpson_integrate.argtypes = [d_ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
            lib.simpson_integrate.restype = ctypes.c_double
            lib.cg_solve_dense.argtypes = [d_ptr, ctypes.c_int64] * 6 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
            lib.cg_solve_dense.restype = ctypes.c_int64
            lib.cg_solve_csr.argtypes = [i_ptr, ctypes.c_int64] * 2 + [d_ptr, ctypes.c_int64] * 6 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
            lib.cg_solve_csr.restype = ctypes.c_int64
            lib.cg_solve_csr_jacobi.argtypes = [i_ptr, ctypes.c_int64] * 2 + [d_ptr, ctypes.c_int64] * 8 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, d_ptr, ctypes.c_int64]
            lib.cg_solve_csr_jacobi.restype = ctypes.c_int64

            x, r, z, p, apb = [(ctypes.c_double * n)() for _ in range(5)]
            out_res2 = (ctypes.c_double * 1)()

            def bench(fn, iters=200):
                for _ in range(5):
                    for k in range(n): x[k] = 0.0
                    fn()
                ts = []
                for _ in range(25):
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        for k in range(n): x[k] = 0.0
                        fn()
                    ts.append((time.perf_counter() - t0) * 1000.0)
                return round(statistics.median(ts), 4)

            simp_val = lib.simpson_integrate(ys, 2001, 2001, 0.001)
            report[mode.value] = {
                "asm_lines": len(asm.splitlines()),
                "so_bytes": so.stat().st_size,
                "simpson_val": round(simp_val, 9),
                "simpson_200x_ms": bench(lambda: lib.simpson_integrate(ys, 2001, 2001, 0.001)),
                "cg_dense_200x_ms": bench(lambda: lib.cg_solve_dense(A, n * n, b, n, x, n, r, n, p, n, apb, n, n, 1e-10, 50)),
                "cg_csr_200x_ms": bench(lambda: lib.cg_solve_csr(rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), b, n, x, n, r, n, p, n, apb, n, n, 1e-10, 50)),
                "cg_jacobi_200x_ms": bench(lambda: lib.cg_solve_csr_jacobi(rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), dg, n, b, n, x, n, r, n, z, n, p, n, apb, n, n, 1e-10, 50, out_res2, 1)),
            }

    base = report["per-instruction"]
    for m in ("exact-segment", "loop-hybrid"):
        cur = report[m]
        cur["speedup_vs_per_instruction"] = {
            k: round(base[k] / cur[k], 3)
            for k in ("simpson_200x_ms", "cg_dense_200x_ms", "cg_csr_200x_ms", "cg_jacobi_200x_ms")
        }
    out = REPO_ROOT / "compiler_research_v4_5.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

