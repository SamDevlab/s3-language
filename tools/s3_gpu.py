#!/usr/bin/env python3
"""S3 GPU Inspector and Runner CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labs.gpu import (  # noqa: E402
    GpuRuntime,
    GpuRuntimeError,
    compile_s3_to_wgsl,
    discover_gpu_devices,
)


def cmd_devices() -> int:
    devices = discover_gpu_devices()
    payload = [
        {
            "name": d.name,
            "vendor": d.vendor,
            "driver": d.driver,
            "backend": d.backend,
            "adapter_type": d.adapter_type,
            "is_physical": d.is_physical,
            "max_buffer_size": d.max_buffer_size,
            "max_workgroup_x": d.max_compute_workgroup_size_x,
            "max_workgroup_y": d.max_compute_workgroup_size_y,
            "max_invocations": d.max_compute_invocations_per_workgroup,
        }
        for d in devices
    ]
    print(json.dumps(payload, indent=2))
    return 0


def cmd_diagnose() -> int:
    try:
        rt = GpuRuntime(require_physical=True)
    except GpuRuntimeError as exc:
        print(json.dumps({"GPU_PHYSICAL_EXECUTION": "BLOCKED", "reason": str(exc)}, indent=2))
        return 1

    import numpy as np

    src = (
        "export fn diag_add(a: &[f64], b: &[f64], out: &mut [f64], n: i64, gid_x: i64) -> i64:\n"
        "    match (gid_x < n):\n"
        "        -1:\n"
        "            out[gid_x] = a[gid_x] + b[gid_x]\n"
        "        else:\n"
        "            return 0\n"
        "    return 0\n"
        "fn main() -> i64:\n"
        "    return 0\n"
    )
    k = compile_s3_to_wgsl(src, "diag_add", allow_narrowing=True, workgroup_size=(64, 1, 1))
    a = np.arange(256, dtype=np.float32)
    b = np.full(256, 2.0, dtype=np.float32)
    out = np.zeros(256, dtype=np.float32)
    res = rt.execute(k, {"a": a, "b": b, "out": out}, {"n": 256}, workgroups=(4, 1, 1))
    out_gpu = np.frombuffer(res.outputs["out"], dtype=np.float32)
    parity = bool(np.allclose(out_gpu, a + b, rtol=1e-5, atol=1e-5))
    print(
        json.dumps(
            {
                "GPU_DEVICE_NAME": res.gpu_device_name,
                "GPU_VENDOR": res.gpu_vendor,
                "GPU_DRIVER": res.gpu_driver,
                "GPU_BACKEND": res.gpu_backend,
                "GPU_IS_PHYSICAL": res.gpu_is_physical,
                "SHADER_COMPILED": res.shader_compiled,
                "S3_SOURCE_HASH": res.s3_source_hash,
                "GPU_KERNEL_HASH": res.gpu_kernel_hash,
                "GPU_DISPATCH_SUCCESS": res.dispatch_success,
                "GPU_READBACK_SUCCESS": res.readback_success,
                "CPU_GPU_PARITY": parity,
                "total_ms": round(res.total_s * 1000.0, 4),
            },
            indent=2,
        )
    )
    return 0 if parity else 1


def cmd_compile(path: Path, fn_name: str, allow_narrowing: bool) -> int:
    k = compile_s3_to_wgsl(path.read_text(encoding="utf-8"), fn_name, allow_narrowing=allow_narrowing)
    print(f"// function={k.function_name} s3_hash={k.s3_source_hash[:12]} wgsl_hash={k.gpu_kernel_hash[:12]}")
    print(k.wgsl_source)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="S3 GPU Inspector and WGSL Compiler")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices")
    sub.add_parser("inspect")
    sub.add_parser("diagnose")
    sub.add_parser("test")
    cp = sub.add_parser("compile")
    cp.add_argument("source", type=Path)
    cp.add_argument("--fn", required=True)
    cp.add_argument("--allow-narrowing", action="store_true")
    args = parser.parse_args()

    if args.cmd in {"devices", "inspect"}:
        return cmd_devices()
    if args.cmd in {"diagnose", "test"}:
        return cmd_diagnose()
    if args.cmd == "compile":
        return cmd_compile(args.source, args.fn, args.allow_narrowing)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
