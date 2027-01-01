"""CPU-01, CPU-02, CPU-03, CPU-06: Per-function compiler ablation & 25x paired Simpson variance study."""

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
from bootstrap.s3.backends.x86_64.cost_model import evaluate_function_cost_model
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def _build_variant(ap: Any, tc: NativeToolchain, tmp: Path, tag: str, *, selective: bool) -> tuple[ctypes.CDLL, int]:
    asm = X8664Backend(register_allocation=True, selective_hp_cost_model=selective)._generate_ffi(ap)
    so = tc.build_shared(asm, tmp / f"lib_{tag}.so")
    d_ptr = ctypes.POINTER(ctypes.c_double)
    i_ptr = ctypes.POINTER(ctypes.c_int64)
    lib = ctypes.CDLL(str(so))
    lib.simpson_integrate.argtypes = [d_ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
    lib.simpson_integrate.restype = ctypes.c_double
    lib.cg_solve_dense.argtypes = [d_ptr, ctypes.c_int64] * 6 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
    lib.cg_solve_dense.restype = ctypes.c_int64
    lib.cg_solve_csr.argtypes = (
        [i_ptr, ctypes.c_int64] * 2
        + [d_ptr, ctypes.c_int64] * 6
        + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
    )
    lib.cg_solve_csr.restype = ctypes.c_int64
    return lib, so.stat().st_size


def main() -> int:
    tc = NativeToolchain.detect()
    if tc is None:
        print(json.dumps({"status": "SKIPPED", "reason": "no_native_toolchain"}))
        return 0

    src = (REPO_ROOT / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3").read_text(encoding="utf-8")
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()

    cost_decisions = {}
    ir_profile = {}
    for fn in ap.functions:
        if not fn.external and fn.name != "main":
            d = evaluate_function_cost_model(fn)
            cost_decisions[fn.name] = {
                "hp02": d.apply_hp02,
                "hp03": d.apply_hp03,
                "hp10": d.apply_hp10,
                "metrics": d.metrics,
            }
            insns = [ins for b in fn.blocks for ins in b.instructions]
            ir_profile[fn.name] = {
                "total_ir": len(insns),
                "tsload": sum(1 for i in insns if i.opcode.name == "TSLOAD"),
                "tsload_unproven": sum(1 for i in insns if i.opcode.name == "TSLOAD" and not i.bounds_proven),
                "tsstore": sum(1 for i in insns if i.opcode.name == "TSSTORE"),
                "tsstore_unproven": sum(1 for i in insns if i.opcode.name == "TSSTORE" and not i.bounds_proven),
            }

    # Count assembly instructions / spills in cg_solve_dense vs cg_solve_csr
    asm_base = X8664Backend(register_allocation=True, selective_hp_cost_model=False)._generate_ffi(ap)
    asm_cm = X8664Backend(register_allocation=True, selective_hp_cost_model=True)._generate_ffi(ap)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        lib_base, sz_base = _build_variant(ap, tc, tmp, "base", selective=False)
        lib_cm, sz_cm = _build_variant(ap, tc, tmp, "cm", selective=True)

        # CPU-02: 25 interleaved paired runs of Simpson N=2001 x 500
        n_sim = 2001
        dx = 2.0 / (n_sim - 1)
        ys = (ctypes.c_double * n_sim)(*[(i * dx) ** 3 for i in range(n_sim)])
        # Warmup
        for _ in range(3):
            lib_base.simpson_integrate(ys, n_sim, n_sim, dx)
            lib_cm.simpson_integrate(ys, n_sim, n_sim, dx)

        base_times = []
        cm_times = []
        for _ in range(25):
            t0 = time.perf_counter()
            for _ in range(300):
                lib_base.simpson_integrate(ys, n_sim, n_sim, dx)
            base_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            for _ in range(300):
                lib_cm.simpson_integrate(ys, n_sim, n_sim, dx)
            cm_times.append((time.perf_counter() - t0) * 1000.0)

        # Dense CG N=12 vs Sparse CSR CG N=12 (15 paired runs)
        dim = 12
        a_arr = (ctypes.c_double * (dim * dim))()
        rp_list, ci_list, vl_list = [0], [], []
        for i in range(dim):
            if i > 0:
                a_arr[i * dim + i - 1] = -1.0
                ci_list.append(i - 1)
                vl_list.append(-1.0)
            a_arr[i * dim + i] = 2.0
            ci_list.append(i)
            vl_list.append(2.0)
            if i + 1 < dim:
                a_arr[i * dim + i + 1] = -1.0
                ci_list.append(i + 1)
                vl_list.append(-1.0)
            rp_list.append(len(ci_list))
        rp = (ctypes.c_int64 * len(rp_list))(*rp_list)
        ci = (ctypes.c_int64 * len(ci_list))(*ci_list)
        vl = (ctypes.c_double * len(vl_list))(*vl_list)
        b_arr = (ctypes.c_double * dim)(*([1.0] + [0.0] * (dim - 2) + [1.0]))
        x_arr = (ctypes.c_double * dim)()
        r_arr = (ctypes.c_double * dim)()
        p_arr = (ctypes.c_double * dim)()
        ap_arr = (ctypes.c_double * dim)()

        cg_dense_base, cg_dense_cm, cg_csr_cm = [], [], []
        for _ in range(15):
            t0 = time.perf_counter()
            for _ in range(300):
                for idx in range(dim):
                    x_arr[idx] = 0.0
                lib_base.cg_solve_dense(a_arr, dim * dim, b_arr, dim, x_arr, dim, r_arr, dim, p_arr, dim, ap_arr, dim, dim, 1e-20, 100)
            cg_dense_base.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            for _ in range(300):
                for idx in range(dim):
                    x_arr[idx] = 0.0
                lib_cm.cg_solve_dense(a_arr, dim * dim, b_arr, dim, x_arr, dim, r_arr, dim, p_arr, dim, ap_arr, dim, dim, 1e-20, 100)
            cg_dense_cm.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            for _ in range(300):
                for idx in range(dim):
                    x_arr[idx] = 0.0
                lib_cm.cg_solve_csr(rp, len(rp_list), ci, len(ci_list), vl, len(vl_list), b_arr, dim, x_arr, dim, r_arr, dim, p_arr, dim, ap_arr, dim, dim, 1e-20, 100)
            cg_csr_cm.append((time.perf_counter() - t0) * 1000.0)

    def _stats(vals: list[float]) -> dict[str, float]:
        s = sorted(vals)
        q1 = s[len(s) // 4]
        q3 = s[(3 * len(s)) // 4]
        return {
            "median_ms": round(statistics.median(s), 4),
            "iqr_ms": round(q3 - q1, 4),
            "min_ms": round(s[0], 4),
        }

    sim_b = _stats(base_times)
    sim_c = _stats(cm_times)
    cg_b = _stats(cg_dense_base)
    cg_c = _stats(cg_dense_cm)
    csr_c = _stats(cg_csr_cm)

    report = {
        "so_bytes": {"base": sz_base, "cost_model": sz_cm},
        "asm_lines": {"base": len(asm_base.splitlines()), "cost_model": len(asm_cm.splitlines())},
        "cost_model_decisions": cost_decisions,
        "ir_profile": ir_profile,
        "simpson_25x_paired": {
            "base": sim_b,
            "cost_model": sim_c,
            "speedup": round(sim_b["median_ms"] / sim_c["median_ms"], 3),
        },
        "cg_12x12_15x_paired": {
            "dense_base": cg_b,
            "dense_cost_model": cg_c,
            "csr_cost_model": csr_c,
            "dense_speedup_cm_vs_base": round(cg_b["median_ms"] / cg_c["median_ms"], 3),
            "csr_speedup_vs_dense_cm": round(cg_c["median_ms"] / csr_c["median_ms"], 3),
        },
    }
    (REPO_ROOT / "ablation_v4_3_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
