"""Benchmark S3 O1 + AVX2/SSE2 auto-vectorization against GCC -O2/-O3 and Rust opt-level=2."""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from bootstrap.s3.backends.x86_64 import (
    InstructionBudgetMode,
    NativeToolchain,
    generate_ffi_assembly,
)
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source

DEFAULT_N = 4096
DEFAULT_WARMUPS = 5
DEFAULT_SAMPLES = 31

SIMD_S3_SOURCE = """\
export fn vec_add(left: &[f64], right: &[f64], output: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        output[i] = left[i] + right[i]
        i = i + 1
    return 0

export fn vec_sub(left: &[f64], right: &[f64], output: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        output[i] = left[i] - right[i]
        i = i + 1
    return 0

export fn vec_mul(left: &[f64], right: &[f64], output: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        output[i] = left[i] * right[i]
        i = i + 1
    return 0

export fn vec_scale(alpha: f64, x: &[f64], output: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        output[i] = alpha * x[i]
        i = i + 1
    return 0

export fn vec_axpy(alpha: f64, x: &[f64], y: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        y[i] = alpha * x[i] + y[i]
        i = i + 1
    return 0

fn main() -> i64:
    return 0
"""

SIMD_C_SOURCE = """\
#include <stdint.h>
int64_t vec_add(const double * __restrict left, int64_t l_len,
                const double * __restrict right, int64_t r_len,
                double * __restrict output, int64_t o_len, int64_t n) {
    (void)l_len; (void)r_len; (void)o_len;
    for (int64_t i = 0; i < n; i++) output[i] = left[i] + right[i];
    return 0;
}
int64_t vec_sub(const double * __restrict left, int64_t l_len,
                const double * __restrict right, int64_t r_len,
                double * __restrict output, int64_t o_len, int64_t n) {
    (void)l_len; (void)r_len; (void)o_len;
    for (int64_t i = 0; i < n; i++) output[i] = left[i] - right[i];
    return 0;
}
int64_t vec_mul(const double * __restrict left, int64_t l_len,
                const double * __restrict right, int64_t r_len,
                double * __restrict output, int64_t o_len, int64_t n) {
    (void)l_len; (void)r_len; (void)o_len;
    for (int64_t i = 0; i < n; i++) output[i] = left[i] * right[i];
    return 0;
}
int64_t vec_scale(double alpha,
                  const double * __restrict x, int64_t x_len,
                  double * __restrict output, int64_t o_len, int64_t n) {
    (void)x_len; (void)o_len;
    for (int64_t i = 0; i < n; i++) output[i] = alpha * x[i];
    return 0;
}
int64_t vec_axpy(double alpha,
                 const double * __restrict x, int64_t x_len,
                 double * __restrict y, int64_t y_len, int64_t n) {
    (void)x_len; (void)y_len;
    for (int64_t i = 0; i < n; i++) y[i] = alpha * x[i] + y[i];
    return 0;
}
"""

SIMD_RUST_SOURCE = """\
#[no_mangle]
pub unsafe extern "C" fn vec_add(
    left: *const f64, l_len: i64, right: *const f64, r_len: i64, output: *mut f64, o_len: i64, n: i64
) -> i64 {
    let (l, r, o) = (std::slice::from_raw_parts(left, l_len as usize), std::slice::from_raw_parts(right, r_len as usize), std::slice::from_raw_parts_mut(output, o_len as usize));
    for i in 0..(n as usize) { o[i] = l[i] + r[i]; }
    0
}
#[no_mangle]
pub unsafe extern "C" fn vec_sub(
    left: *const f64, l_len: i64, right: *const f64, r_len: i64, output: *mut f64, o_len: i64, n: i64
) -> i64 {
    let (l, r, o) = (std::slice::from_raw_parts(left, l_len as usize), std::slice::from_raw_parts(right, r_len as usize), std::slice::from_raw_parts_mut(output, o_len as usize));
    for i in 0..(n as usize) { o[i] = l[i] - r[i]; }
    0
}
#[no_mangle]
pub unsafe extern "C" fn vec_mul(
    left: *const f64, l_len: i64, right: *const f64, r_len: i64, output: *mut f64, o_len: i64, n: i64
) -> i64 {
    let (l, r, o) = (std::slice::from_raw_parts(left, l_len as usize), std::slice::from_raw_parts(right, r_len as usize), std::slice::from_raw_parts_mut(output, o_len as usize));
    for i in 0..(n as usize) { o[i] = l[i] * r[i]; }
    0
}
#[no_mangle]
pub unsafe extern "C" fn vec_scale(
    alpha: f64, x: *const f64, x_len: i64, output: *mut f64, o_len: i64, n: i64
) -> i64 {
    let (xs, o) = (std::slice::from_raw_parts(x, x_len as usize), std::slice::from_raw_parts_mut(output, o_len as usize));
    for i in 0..(n as usize) { o[i] = alpha * xs[i]; }
    0
}
#[no_mangle]
pub unsafe extern "C" fn vec_axpy(
    alpha: f64, x: *const f64, x_len: i64, y: *mut f64, y_len: i64, n: i64
) -> i64 {
    let (xs, ys) = (std::slice::from_raw_parts(x, x_len as usize), std::slice::from_raw_parts_mut(y, y_len as usize));
    for i in 0..(n as usize) { ys[i] = alpha * xs[i] + ys[i]; }
    0
}
"""


def run_benchmark(*, n: int = DEFAULT_N, warmups: int = DEFAULT_WARMUPS, samples: int = DEFAULT_SAMPLES) -> dict[str, object]:
    tc = NativeToolchain.detect()
    rustc = shutil.which("rustc")
    comp = compile_source(SIMD_S3_SOURCE, OptimizationLevel.O1)
    asm = generate_ffi_assembly(
        comp.assembly,
        max_instructions=100_000_000,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )
    with tempfile.TemporaryDirectory(prefix="s3-simd-bench-") as td_str:
        td = Path(td_str)
        s3_so = td / "libs3_simd.so"
        tc.build_shared(asm, s3_so)

        c_src = td / "simd.c"
        c_src.write_text(SIMD_C_SOURCE, encoding="utf-8")
        c_o2 = td / "libc_o2.so"
        c_o3 = td / "libc_o3.so"
        subprocess.run([tc.compiler, "-O2", "-mavx2", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-shared", str(c_src), "-o", str(c_o2)], check=True)
        subprocess.run([tc.compiler, "-O3", "-mavx2", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-shared", str(c_src), "-o", str(c_o3)], check=True)

        targets: list[tuple[str, ctypes.CDLL, int]] = [
            ("s3", ctypes.CDLL(str(s3_so)), s3_so.stat().st_size),
            ("gcc_o2_avx2", ctypes.CDLL(str(c_o2)), c_o2.stat().st_size),
            ("gcc_o3_avx2", ctypes.CDLL(str(c_o3)), c_o3.stat().st_size),
        ]
        if rustc is not None:
            rs_src = td / "simd.rs"
            rs_src.write_text(SIMD_RUST_SOURCE, encoding="utf-8")
            rs_o2 = td / "librs_o2.so"
            subprocess.run([rustc, "--crate-type", "cdylib", "--edition=2021", "-C", "opt-level=2", "-C", "target-feature=+avx2", str(rs_src), "-o", str(rs_o2)], check=True)
            targets.append(("rust_o2_avx2", ctypes.CDLL(str(rs_o2)), rs_o2.stat().st_size))

        D_ARR = ctypes.c_double * n
        D_PTR = ctypes.POINTER(ctypes.c_double)
        a = D_ARR(*[float((i % 97) - 48) * 0.25 for i in range(n)])
        b = D_ARR(*[float((i % 53) - 26) * 0.5 for i in range(n)])

        results: dict[str, object] = {}
        for kname in ("vec_add", "vec_sub", "vec_mul", "vec_scale", "vec_axpy"):
            is_binary = kname in ("vec_add", "vec_sub", "vec_mul")
            for _, lib, _ in targets:
                fn = getattr(lib, kname)
                if is_binary:
                    fn.argtypes = [D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, ctypes.c_int64]
                else:
                    fn.argtypes = [ctypes.c_double, D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, ctypes.c_int64]
                fn.restype = ctypes.c_int64

            # Exact bit-for-bit parity check across all implementations.
            ref_out = None
            for tname, lib, _ in targets:
                out = D_ARR(*list(b)) if kname == "vec_axpy" else D_ARR()
                fn = getattr(lib, kname)
                if is_binary:
                    fn(a, n, b, n, out, n, n)
                else:
                    fn(1.5, a, n, out, n, n)
                vals = list(out)
                if ref_out is None:
                    ref_out = vals
                else:
                    assert vals == ref_out, f"bit parity mismatch on {kname} for {tname}"

            # Rotating-order paired measurements.
            raw_ns: dict[str, list[int]] = {tname: [] for tname, _, _ in targets}
            bufs = {tname: (D_ARR(*list(b)) if kname == "vec_axpy" else D_ARR()) for tname, _, _ in targets}
            for _ in range(warmups):
                for tname, lib, _ in targets:
                    fn = getattr(lib, kname)
                    if is_binary:
                        fn(a, n, b, n, bufs[tname], n, n)
                    else:
                        fn(1.5, a, n, bufs[tname], n, n)
            for s_idx in range(samples):
                order = targets[s_idx % len(targets) :] + targets[: s_idx % len(targets)]
                for tname, lib, _ in order:
                    fn = getattr(lib, kname)
                    t0 = time.perf_counter_ns()
                    if is_binary:
                        fn(a, n, b, n, bufs[tname], n, n)
                    else:
                        fn(1.5, a, n, bufs[tname], n, n)
                    raw_ns[tname].append(time.perf_counter_ns() - t0)

            s3_med = statistics.median(raw_ns["s3"])
            entry: dict[str, object] = {"bit_exact_parity": True, "elements": n, "implementations": {}}
            for tname, _, sz in targets:
                med = statistics.median(raw_ns[tname])
                entry["implementations"][tname] = {
                    "median_ns": med,
                    "median_us": round(med / 1000.0, 2),
                    "s3_over_ref_ratio": round(s3_med / med, 2),
                    "artifact_bytes": sz,
                }
            results[kname] = entry

        return {
            "schema_version": "1.0.0",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "has_avx2_instructions": "vaddpd" in asm and "vmulpd" in asm,
            "has_sse2_fallback": "addpd" in asm and "mulpd" in asm,
            "elements": n,
            "samples": samples,
            "kernels": results,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark S3 AVX2/SSE2 SIMD vs GCC -O2/-O3 and Rust -O2.")
    parser.add_argument("--elements", type=int, default=DEFAULT_N)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    report = run_benchmark(n=args.elements, samples=args.samples)
    payload = json.dumps(report, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
