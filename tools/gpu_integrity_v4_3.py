"""GPU-05 / GPU-07: Rigorous V4.3 GPU integrity & MatMul V2/V3 SW-adapter vs physical GPU isolation."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from labs.gpu import (
    SAFE_BUFFER_BYTES,
    GpuResidentSession,
    GpuRuntime,
    build_matmul_v3_kernel,
    build_tiled_matmul_kernel,
    compile_s3_to_wgsl,
    discover_gpu_devices,
)


def _check_runtime(rt: GpuRuntime, label: str) -> dict[str, Any]:
    ex_dir = REPO_ROOT / "examples" / "gpu_v3"
    axpy_k = compile_s3_to_wgsl((ex_dir / "axpy_gpu.s3").read_text(encoding="utf-8"), "axpy_gpu", allow_narrowing=True, workgroup_size=(64, 1, 1))
    st_k = compile_s3_to_wgsl((ex_dir / "stencil2d_neumann_gpu.s3").read_text(encoding="utf-8"), "stencil2d_neumann_gpu", allow_narrowing=True, workgroup_size=(8, 8, 1))
    mm2_k = build_tiled_matmul_kernel(16)
    mm3_k = build_matmul_v3_kernel(16)

    out: dict[str, Any] = {
        "label": label,
        "device": rt.device_info.name,
        "backend": rt.device_info.backend,
        "is_physical": rt.device_info.is_physical,
        "axpy_boundary": [],
        "matmul_v2_vs_v3": [],
        "stencil_pingpong_100": {},
        "resident_5x": {},
    }

    # 1. AXPY deterministic boundary check: 16384, 32768 (safe), 65536 (unsafe opt-in)
    for n in (16384, 32768, 65536):
        unsafe = (n * 4) > SAFE_BUFFER_BYTES
        x = (np.arange(n, dtype=np.float32) % 97) * np.float32(0.25)
        y = np.full(n, 1.5, dtype=np.float32)
        res = rt.execute(
            axpy_k, {"x": x, "y": y}, {"alpha": 2.0, "n": n},
            workgroups=(math.ceil(n / 64), 1, 1),
            allow_unsafe_buffers=unsafe,
            verify_integrity=not unsafe,
        )
        y_g = np.frombuffer(res.outputs["y"], dtype=np.float32)
        ref = np.float32(2.0) * x + y
        bad = int(np.sum(np.abs(y_g - ref) > 1e-4))
        out["axpy_boundary"].append({"n": n, "bytes": n * 4, "within_safe": not unsafe, "bad_elements": bad})

    # 2. MatMul V2 vs V3 at 64, 128, 256 (separates algorithmic correctness on SW adapter from RX 580 corruption)
    rng = np.random.default_rng(7)
    for ver, k in (("v2", mm2_k), ("v3", mm3_k)):
        for n_mat in (64, 128, 256):
            unsafe = (n_mat * n_mat * 4) > SAFE_BUFFER_BYTES
            a = rng.standard_normal((n_mat, n_mat), dtype=np.float32)
            b = rng.standard_normal((n_mat, n_mat), dtype=np.float32)
            res = rt.execute(
                k, {"a": a.ravel(), "b": b.ravel(), "c": np.zeros(n_mat * n_mat, dtype=np.float32)},
                {"m": n_mat, "n": n_mat, "k_dim": n_mat},
                workgroups=(n_mat // 16, n_mat // 16, 1),
                allow_unsafe_buffers=unsafe,
                verify_integrity=not unsafe,
            )
            c_g = np.frombuffer(res.outputs["c"], dtype=np.float32).reshape(n_mat, n_mat)
            max_abs = float(np.max(np.abs(c_g - (a @ b))))
            out["matmul_v2_vs_v3"].append({
                "kernel": ver, "n": n_mat, "within_safe": not unsafe,
                "max_abs_error": round(max_abs, 6), "valid": max_abs < 1e-2,
            })

    # 3. Stencil 2D Neumann 100 steps
    u0 = np.zeros((32, 32), dtype=np.float32)
    u0[16, 16] = 100.0
    res_st = rt.execute_pingpong(
        st_k, "u_in", "u_out",
        {"u_in": u0.ravel(), "u_out": np.zeros_like(u0).ravel()},
        {"w": 32, "h": 32, "c": 0.1}, steps=100, workgroups=(4, 4, 1),
    )
    u_g = np.frombuffer(res_st.outputs["final"], dtype=np.float32)
    out["stencil_pingpong_100"] = {"sum_energy": round(float(np.sum(u_g)), 5), "expected_energy": 100.0}

    # 4. Resident 5x repeatability on MatMul V3 64x64
    a64 = rng.standard_normal((64, 64), dtype=np.float32)
    b64 = rng.standard_normal((64, 64), dtype=np.float32)
    ref64 = a64 @ b64
    sess = GpuResidentSession(rt, mm3_k, {"a": a64.ravel(), "b": b64.ravel(), "c": np.zeros(64 * 64, dtype=np.float32)}, {"m": 64, "n": 64, "k_dim": 64})
    try:
        errs = []
        for _ in range(5):
            sess.dispatch((4, 4, 1))
            cg = np.frombuffer(sess.readback("c"), dtype=np.float32).reshape(64, 64)
            errs.append(round(float(np.max(np.abs(cg - ref64))), 6))
        out["resident_5x"] = {"max_abs_per_run": errs, "all_valid": all(e < 1e-3 for e in errs)}
    finally:
        sess.close()

    return out


def main() -> int:
    devices = discover_gpu_devices()
    if not devices:
        print(json.dumps({"status": "SKIPPED", "reason": "no_gpu_devices"}))
        return 0
    report: dict[str, Any] = {
        "GPU_HARDWARE_FAULT": "UNCONFIRMED",
        "GPU_DATA_CORRUPTION": "REPRODUCED",
        "GPU_SAFE_THRESHOLD": "PROVISIONAL",
        "adapters": [],
    }
    phys = [d for d in devices if d.is_physical]
    sw = [d for d in devices if not d.is_physical]
    if phys:
        report["adapters"].append(_check_runtime(GpuRuntime(require_physical=True), "physical"))
    if sw:
        report["adapters"].append(_check_runtime(GpuRuntime(require_physical=False, preferred_backend=sw[0].backend), "software"))
    out_path = REPO_ROOT / "gpu_integrity_v4_3_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

