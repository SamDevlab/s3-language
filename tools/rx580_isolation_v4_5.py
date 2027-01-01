#!/usr/bin/env python3
"""Controlled non-destructive RX 580 isolation study (H2D/D2H copy vs AXPY compute)."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from labs.gpu.runtime import GpuRuntime, discover_gpu_devices
from labs.gpu.wgsl_lowering import compile_s3_to_wgsl


def _test_h2d_d2h_roundtrip(rt: GpuRuntime, num_f32: int, reps: int = 5) -> dict[str, Any]:
    wgpu = rt._wgpu
    raw = struct.pack(f"<{num_f32}f", *[float((i % 97) + 1.0) * 0.25 for i in range(num_f32)])
    nbytes = len(raw)
    failures = []
    for rep in range(reps):
        buf = rt.device.create_buffer_with_data(
            data=raw,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC,
        )
        rb = bytes(rt.device.queue.read_buffer(buf))
        buf.destroy()
        if rb != raw:
            # Find first few mismatched float32 indices
            got = struct.unpack(f"<{num_f32}f", rb)
            exp = struct.unpack(f"<{num_f32}f", raw)
            bad = [i for i in range(num_f32) if got[i] != exp[i]]
            failures.append({
                "rep": rep,
                "mismatch_count": len(bad),
                "first_indices": bad[:8],
                "mod4_eq_3_ratio": sum(1 for i in bad if i % 4 == 3) / len(bad) if bad else 0.0,
            })
    return {"num_f32": num_f32, "nbytes": nbytes, "reps": reps, "failures": failures, "pass_rate": (reps - len(failures)) / reps}


def _test_axpy_compute(rt: GpuRuntime, num_f32: int, reps: int = 5) -> dict[str, Any]:
    axpy_src = (REPO_ROOT / "examples" / "gpu_v3" / "axpy_gpu.s3").read_text(encoding="utf-8")
    kernel = compile_s3_to_wgsl(axpy_src, "axpy_gpu", allow_narrowing=True)
    x = [float((i % 64) + 1) * 0.5 for i in range(num_f32)]
    y = [float((i % 32) + 2) * 0.25 for i in range(num_f32)]
    alpha = 2.0
    expected = [alpha * x[i] + y[i] for i in range(num_f32)]
    xb = struct.pack(f"<{num_f32}f", *x)
    yb = struct.pack(f"<{num_f32}f", *y)
    failures = []
    for rep in range(reps):
        try:
            res = rt.execute(
                kernel,
                buffers={"x": xb, "y": yb},
                scalars={"n": num_f32, "alpha": alpha},
                workgroups=((num_f32 + 63) // 64, 1, 1),
                verify_integrity=True,
                enforce_safe_bounds=False,
            )
            got = struct.unpack(f"<{num_f32}f", res.outputs["y"])
            bad = [i for i in range(num_f32) if abs(got[i] - expected[i]) > 1e-4]
            if bad:
                failures.append({
                    "rep": rep,
                    "stage": "compute_or_d2h",
                    "mismatch_count": len(bad),
                    "first_indices": bad[:8],
                    "mod4_eq_3_ratio": sum(1 for i in bad if i % 4 == 3) / len(bad),
                    "max_abs_err": max(abs(got[i] - expected[i]) for i in bad),
                })
        except Exception as exc:
            failures.append({"rep": rep, "stage": "h2d_or_runtime", "error": f"{type(exc).__name__}: {exc}"})
    return {"num_f32": num_f32, "nbytes": num_f32 * 4, "reps": reps, "failures": failures, "pass_rate": (reps - len(failures)) / reps}


def main() -> int:
    devices = discover_gpu_devices()
    if not any(d.is_physical for d in devices):
        print(json.dumps({"status": "SKIPPED", "reason": "no_physical_gpu"}))
        return 0
    rt = GpuRuntime(require_physical=True)
    report: dict[str, Any] = {
        "device": rt.device_info.name,
        "backend": rt.device_info.backend,
        "h2d_d2h_roundtrip": [_test_h2d_d2h_roundtrip(rt, n, reps=5) for n in (1024, 4096, 8192, 16384, 32768, 65536)],
        "axpy_compute": [_test_axpy_compute(rt, n, reps=5) for n in (1024, 4096, 8192, 16384)],
    }
    out = REPO_ROOT / "rx580_isolation_v4_5.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
