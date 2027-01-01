"""S3 V4.9 Engineering Study: F64 Codegen Profile, Native SSE2 SIMD Benchmark, and 24x24/32x32 Chunked Poisson."""

from __future__ import annotations

import ctypes
import json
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
from tools.numerics_oracle_v4_7 import GCC_CSR_JACOBI_C, build_poisson2d
from tools.s3_science import _run_s3_kernel

S3_DOT_BENCH_SRC = """\
export fn s3_simd_dot_bench(n: i64, reps: i64) -> f64:
    mut a: f64_vector = f64_vector_new(n)
    mut b: f64_vector = f64_vector_new(n)
    mut i: i64 = 0
    while i < n:
        fi: f64 = to_f64(i + 1)
        discard f64_vector_push(&mut a, fi * 0.001)
        discard f64_vector_push(&mut b, 1.0 / (fi + 1.0))
        i = i + 1
    mut r: i64 = 0
    mut acc: f64 = 0.0
    while r < reps:
        acc = acc + f64_vector_dot(&a, &b)
        r = r + 1
    return acc

export fn s3_scalar_dot_bench(n: i64, reps: i64) -> f64:
    mut a: f64_vector = f64_vector_new(n)
    mut b: f64_vector = f64_vector_new(n)
    mut i: i64 = 0
    while i < n:
        fi: f64 = to_f64(i + 1)
        discard f64_vector_push(&mut a, fi * 0.001)
        discard f64_vector_push(&mut b, 1.0 / (fi + 1.0))
        i = i + 1
    mut r: i64 = 0
    mut acc: f64 = 0.0
    while r < reps:
        mut j: i64 = 0
        mut s: f64 = 0.0
        while j < n:
            s = s + f64_vector_get(&a, j) * f64_vector_get(&b, j)
            j = j + 1
        acc = acc + s
        r = r + 1
    return acc

fn main() -> i64:
    return 0
"""

GCC_DOT_BENCH_C = r"""
#include <stdint.h>
#include <stdlib.h>

double gcc_dot_bench(int64_t n, int64_t reps) {
    double *a = (double *)malloc((size_t)n * sizeof(double));
    double *b = (double *)malloc((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        double fi = (double)(i + 1);
        a[i] = fi * 0.001;
        b[i] = 1.0 / (fi + 1.0);
    }
    double acc = 0.0;
    for (int64_t r = 0; r < reps; r++) {
        double s = 0.0;
        for (int64_t j = 0; j < n; j++) {
            s += a[j] * b[j];
        }
        acc += s;
    }
    free(a);
    free(b);
    return acc;
}
"""


def _extract_fn_asm_stats(asm_text: str, fn_label: str) -> dict[str, int]:
    lines = asm_text.splitlines()
    idx = next((i for i, l in enumerate(lines) if l.strip() == f"{fn_label}:"), None)
    if idx is None:
        return {"lines": 0, "rbp_mem": 0, "movsd": 0, "movq": 0, "fp_arith": 0}
    end = next(
        (
            i
            for i in range(idx + 1, len(lines))
            if lines[i].endswith(":") and not lines[i].startswith(".L") and not lines[i].startswith(" ")
        ),
        len(lines),
    )
    body = lines[idx:end]
    return {
        "lines": len(body),
        "rbp_mem": sum(1 for l in body if "[rbp-" in l),
        "movsd": sum(1 for l in body if "movsd" in l),
        "movq": sum(1 for l in body if "movq" in l),
        "fp_arith": sum(1 for l in body if any(op in l for op in ("addsd", "subsd", "mulsd", "divsd"))),
    }


def profile_f64_codegen() -> dict[str, Any]:
    src = (REPO_ROOT / "examples/horizons_v4/s3_sci_numerics_v5.s3").read_text(encoding="utf-8")
    profiles: dict[str, Any] = {}
    configs = [
        ("O0_no_ra", OptimizationLevel.O0, X8664Backend(register_allocation=False)),
        ("O1_no_ra", OptimizationLevel.O1, X8664Backend(register_allocation=False)),
        ("O1_ra", OptimizationLevel.O1, X8664Backend.scientific()),
    ]
    for name, opt, backend in configs:
        comp = compile_source(src, opt)
        _, asm_ir = comp.require_ordinary_artifacts()
        asm = backend._generate_ffi(asm_ir)
        profiles[name] = {
            "total_asm_lines": len(asm.splitlines()),
            "csr_matvec_f64": _extract_fn_asm_stats(asm, "csr_matvec_f64"),
            "cg_solve_csr_jacobi": _extract_fn_asm_stats(asm, "cg_solve_csr_jacobi"),
        }
    return profiles


def benchmark_s3_simd_vs_scalar_vs_gcc(
    sizes: tuple[int, ...] = (256, 1024, 4096, 16384),
    repeats: int = 5,
) -> list[dict[str, Any]]:
    NativeToolchain.detect()
    comp = compile_source(S3_DOT_BENCH_SRC, OptimizationLevel.O1)
    _, asm_ir = comp.require_ordinary_artifacts()
    asm_text = X8664Backend.scientific()._generate_ffi(asm_ir)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        s_path = td_path / "s3_dot.s"
        s3_so = td_path / "s3_dot.so"
        s_path.write_text(asm_text, encoding="utf-8")
        subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(s3_so)], check=True)

        c_path = td_path / "gcc_dot.c"
        gcc_so = td_path / "gcc_dot.so"
        c_path.write_text(GCC_DOT_BENCH_C, encoding="utf-8")
        subprocess.run(["gcc", "-shared", "-fPIC", "-O3", str(c_path), "-o", str(gcc_so)], check=True)

        s3_lib = ctypes.CDLL(str(s3_so))
        s3_simd = s3_lib.s3_simd_dot_bench
        s3_simd.argtypes = [ctypes.c_int64, ctypes.c_int64]
        s3_simd.restype = ctypes.c_double

        s3_scalar = s3_lib.s3_scalar_dot_bench
        s3_scalar.argtypes = [ctypes.c_int64, ctypes.c_int64]
        s3_scalar.restype = ctypes.c_double

        gcc_lib = ctypes.CDLL(str(gcc_so))
        gcc_fn = gcc_lib.gcc_dot_bench
        gcc_fn.argtypes = [ctypes.c_int64, ctypes.c_int64]
        gcc_fn.restype = ctypes.c_double

        records: list[dict[str, Any]] = []
        for n in sizes:
            reps = max(20, 400_000 // n)
            simd_times, scalar_times, gcc_times = [], [], []
            val_simd = val_scalar = val_gcc = 0.0
            for _ in range(repeats):
                t0 = time.perf_counter()
                val_simd = s3_simd(n, reps)
                simd_times.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                val_scalar = s3_scalar(n, reps)
                scalar_times.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                val_gcc = gcc_fn(n, reps)
                gcc_times.append((time.perf_counter() - t0) * 1000.0)

            s3_simd_ms = statistics.median(simd_times)
            s3_scalar_ms = statistics.median(scalar_times)
            gcc_o3_ms = statistics.median(gcc_times)
            records.append(
                {
                    "n": n,
                    "reps": reps,
                    "s3_simd_origin": "S3_COMPILER_GENERATED",
                    "s3_scalar_origin": "S3_COMPILER_GENERATED",
                    "gcc_origin": "GCC_GENERATED",
                    "s3_simd_ms": round(s3_simd_ms, 4),
                    "s3_scalar_ms": round(s3_scalar_ms, 4),
                    "gcc_o3_ms": round(gcc_o3_ms, 4),
                    "simd_vs_scalar_speedup": round(s3_scalar_ms / max(1e-9, s3_simd_ms), 2),
                    "s3_simd_vs_gcc_o3_ratio": round(s3_simd_ms / max(1e-9, gcc_o3_ms), 2),
                    "max_abs_diff_vs_gcc": abs(val_simd - val_gcc),
                    "max_abs_diff_scalar_vs_gcc": abs(val_scalar - val_gcc),
                }
            )
        return records


def benchmark_poisson2d_large_chunked(
    grids: tuple[int, ...] = (16, 24, 32),
    tol: float = 1e-12,
    max_iter: int = 2500,
    chunk_iter: int = 50,
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        c_path = td_path / "gcc_csr.c"
        gcc_so = td_path / "gcc_csr.so"
        c_path.write_text(GCC_CSR_JACOBI_C, encoding="utf-8")
        subprocess.run(["gcc", "-shared", "-fPIC", "-O3", str(c_path), "-o", str(gcc_so)], check=True)
        gcc_lib = ctypes.CDLL(str(gcc_so))
        gcc_fn = gcc_lib.gcc_cg_solve_csr_jacobi
        I_PTR = ctypes.POINTER(ctypes.c_int64)
        D_PTR = ctypes.POINTER(ctypes.c_double)
        gcc_fn.argtypes = [I_PTR, I_PTR, D_PTR, D_PTR, D_PTR, D_PTR, D_PTR, D_PTR, D_PTR, D_PTR, ctypes.c_int64, ctypes.c_double, ctypes.c_int64, D_PTR]
        gcc_fn.restype = ctypes.c_int64

        records: list[dict[str, Any]] = []
        for g in grids:
            # Warmup once so shared library is paged into memory before timing
            _ = _run_s3_kernel(
                "poisson2d",
                {"grid": g, "tol": tol, "max_iter": max_iter, "method": "cg_jacobi", "chunk_iter": chunk_iter},
            )
            s3_kernel_samples: list[float] = []
            s3_e2e_samples: list[float] = []
            s3_res: dict[str, Any] = {}
            for _ in range(5):
                s3_res = _run_s3_kernel(
                    "poisson2d",
                    {"grid": g, "tol": tol, "max_iter": max_iter, "method": "cg_jacobi", "chunk_iter": chunk_iter},
                )
                s3_kernel_samples.append(float(s3_res.get("kernel_only_s", s3_res["exec_s"])) * 1000.0)
                s3_e2e_samples.append(float(s3_res["exec_s"]) * 1000.0)

            rp_l, ci_l, vl_l, b_l, x_true = build_poisson2d(g)
            n = g * g
            rp = (ctypes.c_int64 * len(rp_l))(*rp_l)
            ci = (ctypes.c_int64 * len(ci_l))(*ci_l)
            vl = (ctypes.c_double * len(vl_l))(*vl_l)
            dg = (ctypes.c_double * n)(*([4.0] * n))
            b = (ctypes.c_double * n)(*b_l)
            x_g, r_g, z_g, p_g, ap_g = [(ctypes.c_double * n)() for _ in range(5)]
            out_res2 = (ctypes.c_double * 1)()

            # Warmup GCC once, then 5 samples
            _ = gcc_fn(rp, ci, vl, dg, b, x_g, r_g, z_g, p_g, ap_g, n, tol, max_iter, out_res2)
            gcc_samples: list[float] = []
            gcc_iters = 0
            for _ in range(5):
                t0 = time.perf_counter()
                gcc_iters = gcc_fn(rp, ci, vl, dg, b, x_g, r_g, z_g, p_g, ap_g, n, tol, max_iter, out_res2)
                gcc_samples.append((time.perf_counter() - t0) * 1000.0)
            gcc_ms = statistics.median(gcc_samples)
            s3_kernel_ms = statistics.median(s3_kernel_samples)
            s3_e2e_ms = statistics.median(s3_e2e_samples)

            s3_x = [row["u_s3"] for row in s3_res["rows"]]
            max_err_vs_gcc = max(abs(s3_x[i] - x_g[i]) for i in range(n))
            records.append(
                {
                    "grid": f"{g}x{g}",
                    "n_unknowns": n,
                    "nnz": len(vl_l),
                    "chunk_iter": chunk_iter,
                    "s3_iters": s3_res["metrics"]["cg_iters"],
                    "gcc_iters": int(gcc_iters),
                    "s3_exec_ms": round(s3_kernel_ms, 4),
                    "gcc_exec_ms": round(gcc_ms, 4),
                    "s3_kernel_only_ms": round(s3_kernel_ms, 4),
                    "gcc_kernel_only_ms": round(gcc_ms, 4),
                    "s3_end_to_end_ms": round(s3_e2e_ms, 4),
                    "s3_over_gcc_kernel_ratio": round(s3_kernel_ms / max(1e-9, gcc_ms), 2),
                    "s3_max_err_vs_true": float(s3_res["metrics"]["max_abs_error"]),
                    "s3_max_err_vs_gcc": float(max_err_vs_gcc),
                    "s3_final_res2": float(s3_res["metrics"]["final_res2"]),
                }
            )
        return records


def main() -> None:
    report = {
        "f64_codegen_profile": profile_f64_codegen(),
        "simd_benchmark": benchmark_s3_simd_vs_scalar_vs_gcc(),
        "poisson2d_large_chunked": benchmark_poisson2d_large_chunked(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
