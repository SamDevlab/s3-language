"""S3 V4.8 Compiler & Numerics Study: LICM GO/NO-GO, SSE2 SIMD vs GCC -O3, and 20x20 Poisson."""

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

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.licm import hoist_loop_invariants
from labs.compiler_research.backends.x86_64.simd_features import compile_sse2_simd_lib, detect_cpu_features
from bootstrap.s3.pipeline import OptimizationLevel, compile_sources
from tools.numerics_oracle_v4_7 import run_oracle_study


def run_licm_ablation() -> dict[str, Any]:
    NativeToolchain.detect()
    core_src = (REPO_ROOT / "examples/horizons_v3/s3_sci_core.s3").read_text(encoding="utf-8")
    app_src = (REPO_ROOT / "examples/horizons_v4/s3_sci_numerics_v5.s3").read_text(encoding="utf-8")
    comp = compile_sources(
        {"s3_sci_core.s3": core_src, "s3_sci_numerics_v5.s3": app_src},
        entry_module="s3_sci_numerics_v5",
        optimization=OptimizationLevel.O1,
    )
    _, base_asm = comp.require_ordinary_artifacts()
    _, hoisted_count = hoist_loop_invariants(base_asm)

    results: dict[str, Any] = {"hoisted_instructions": hoisted_count}
    with tempfile.TemporaryDirectory() as tmp:
        for label, use_licm in (("baseline", False), ("licm_enabled", True)):
            asm_prog = base_asm
            if use_licm:
                asm_prog, _ = hoist_loop_invariants(asm_prog)
            backend = X8664Backend.scientific()
            asm_text = backend._generate_ffi(asm_prog)
            s_path = Path(tmp) / f"{label}.s"
            so_path = Path(tmp) / f"{label}.so"
            s_path.write_text(asm_text, encoding="utf-8")
            subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)
            lib = ctypes.CDLL(str(so_path))
            simpson = getattr(lib, "__s3mod_s3_sci_numerics_v5__simpson_integrate")
            simpson.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int64]
            simpson.restype = ctypes.c_double

            times: list[float] = []
            val = 0.0
            for _ in range(7):
                t0 = time.perf_counter()
                for _ in range(200):
                    val = simpson(0.0, 2.0, 200)
                times.append((time.perf_counter() - t0) * 1000.0)
            results[label] = {
                "asm_lines": len(asm_text.splitlines()),
                "so_bytes": so_path.stat().st_size,
                "simpson_val": val,
                "simpson_200x_ms": round(statistics.median(times), 4),
            }
    base_ms = results["baseline"]["simpson_200x_ms"]
    licm_ms = results["licm_enabled"]["simpson_200x_ms"]
    speedup = round(base_ms / licm_ms, 3) if licm_ms > 0 else 1.0
    results["speedup"] = speedup
    results["decision"] = "GO" if (hoisted_count > 0 and speedup >= 1.02) else "NO_GO"
    return results


GCC_SIMD_C = r"""
#include <stdint.h>
double gcc_dot_f64(const double *a, const double *b, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}
void gcc_axpy_f64(double alpha, const double *x, double *y, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] += alpha * x[i];
}
"""


def run_simd_benchmark(n: int = 1024, iters: int = 2000) -> dict[str, Any]:
    feats = detect_cpu_features()
    with tempfile.TemporaryDirectory() as tmp:
        so_simd, _ = compile_sse2_simd_lib(Path(tmp) / "s3_simd.so")
        s3_lib = ctypes.CDLL(str(so_simd))
        D_PTR = ctypes.POINTER(ctypes.c_double)
        s3_lib.s3_simd_dot_f64.argtypes = [D_PTR, D_PTR, ctypes.c_int64]
        s3_lib.s3_simd_dot_f64.restype = ctypes.c_double

        c_path = Path(tmp) / "gcc_simd.c"
        gcc_so = Path(tmp) / "gcc_simd.so"
        c_path.write_text(GCC_SIMD_C, encoding="utf-8")
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(gcc_so)], check=True)
        gcc_lib = ctypes.CDLL(str(gcc_so))
        gcc_lib.gcc_dot_f64.argtypes = [D_PTR, D_PTR, ctypes.c_int64]
        gcc_lib.gcc_dot_f64.restype = ctypes.c_double

        ca = (ctypes.c_double * n)(*[float(i + 1) * 0.5 for i in range(n)])
        cb = (ctypes.c_double * n)(*[float(n - i) * 0.25 for i in range(n)])

        s3_times: list[float] = []
        gcc_times: list[float] = []
        s3_val = 0.0
        gcc_val = 0.0
        for _ in range(7):
            t0 = time.perf_counter()
            for _ in range(iters):
                s3_val = s3_lib.s3_simd_dot_f64(ca, cb, n)
            s3_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            for _ in range(iters):
                gcc_val = gcc_lib.gcc_dot_f64(ca, cb, n)
            gcc_times.append((time.perf_counter() - t0) * 1000.0)

        return {
            "cpu_features": feats,
            "n": n,
            "iters": iters,
            "s3_sse2_dot_ms": round(statistics.median(s3_times), 4),
            "gcc_o3_dot_ms": round(statistics.median(gcc_times), 4),
            "abs_diff": abs(s3_val - gcc_val),
        }


def main() -> int:
    payload = {
        "licm_ablation": run_licm_ablation(),
        "simd_benchmark": run_simd_benchmark(),
        "poisson_oracles": run_oracle_study(grids=(6, 12, 16, 20), tol=1e-14, max_iter=1000),
    }
    out_path = REPO_ROOT / "compiler_v4_8_study.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
