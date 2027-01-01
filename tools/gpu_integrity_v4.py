#!/usr/bin/env python3
"""S3_GPU_BUFFER_INTEGRITY_V4: Rigorous root-cause isolation for large GPU buffers."""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import wgpu

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labs.gpu import GpuRuntime, compile_s3_to_wgsl  # noqa: E402


WGSL_COPY_F32 = """
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
struct Params { n: i32, _p0: i32, _p1: i32, _p2: i32 };
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(WG_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: i32 = i32(gid.x);
    if (i < params.n) {
        dst[u32(i)] = src[u32(i)];
    }
}
"""

WGSL_COPY_I32 = """
@group(0) @binding(0) var<storage, read> src: array<i32>;
@group(0) @binding(1) var<storage, read_write> dst: array<i32>;
struct Params { n: i32, _p0: i32, _p1: i32, _p2: i32 };
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(WG_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: i32 = i32(gid.x);
    if (i < params.n) {
        dst[u32(i)] = src[u32(i)];
    }
}
"""

WGSL_AXPY_SEPARATE = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
struct Params { alpha: f32, n: i32, _p0: i32, _p1: i32 };
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(WG_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: i32 = i32(gid.x);
    if (i < params.n) {
        out[u32(i)] = params.alpha * x[u32(i)] + y[u32(i)];
    }
}
"""


def _mismatch_report(
    kernel_name: str,
    rt: GpuRuntime,
    n: int,
    dtype_name: str,
    actual: np.ndarray,
    expected: np.ndarray,
    wg_size: int,
    tol: float,
) -> dict[str, Any] | None:
    if np.issubdtype(expected.dtype, np.integer):
        bad = np.where(actual != expected)[0]
    else:
        bad = np.where(np.abs(actual - expected) > tol)[0]
    if len(bad) == 0:
        return None
    idx = int(bad[0])
    ebits = int(expected[idx : idx + 1].view(np.uint32)[0])
    abits = int(actual[idx : idx + 1].view(np.uint32)[0])
    abs_err = float(abs(float(actual[idx]) - float(expected[idx])))
    denom = max(abs(float(expected[idx])), 1e-12)
    return {
        "KERNEL": kernel_name,
        "DEVICE": rt.device_info.name,
        "BACKEND": rt.device_info.backend,
        "BUFFER_SIZE": n,
        "ELEMENT_TYPE": dtype_name,
        "MISMATCH_COUNT": int(len(bad)),
        "FIRST_MISMATCH_INDEX": idx,
        "IDX_MOD_4": idx % 4,
        "EXPECTED_BITS": f"0x{ebits:08x}",
        "ACTUAL_BITS": f"0x{abits:08x}",
        "XOR_PATTERN": f"0x{ebits ^ abits:08x}",
        "ABSOLUTE_ERROR": abs_err,
        "RELATIVE_ERROR": abs_err / denom,
        "WORKGROUP_SIZE": wg_size,
    }


def _run_raw_wgsl_copy(rt: GpuRuntime, src_arr: np.ndarray, wg: int, is_i32: bool) -> np.ndarray:
    n = len(src_arr)
    code = (WGSL_COPY_I32 if is_i32 else WGSL_COPY_F32).replace("WG_SIZE", str(wg))
    shader = rt.device.create_shader_module(code=code)
    bgl = rt.device.create_bind_group_layout(
        entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
            {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.uniform}},
        ]
    )
    pl = rt.device.create_pipeline_layout(bind_group_layouts=[bgl])
    pipe = rt.device.create_compute_pipeline(layout=pl, compute={"module": shader, "entry_point": "main"})
    s_buf = rt.device.create_buffer_with_data(data=src_arr, usage=wgpu.BufferUsage.STORAGE)
    d_buf = rt.device.create_buffer(size=src_arr.nbytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    u_buf = rt.device.create_buffer_with_data(data=struct.pack("<iiii", n, 0, 0, 0), usage=wgpu.BufferUsage.UNIFORM)
    bg = rt.device.create_bind_group(
        layout=bgl,
        entries=[
            {"binding": 0, "resource": {"buffer": s_buf, "offset": 0, "size": src_arr.nbytes}},
            {"binding": 1, "resource": {"buffer": d_buf, "offset": 0, "size": src_arr.nbytes}},
            {"binding": 2, "resource": {"buffer": u_buf, "offset": 0, "size": 16}},
        ],
    )
    enc = rt.device.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups(math.ceil(n / wg), 1, 1)
    cp.end()
    rt.device.queue.submit([enc.finish()])
    out = np.frombuffer(rt.device.queue.read_buffer(d_buf), dtype=src_arr.dtype).copy()
    for b in (s_buf, d_buf, u_buf):
        b.destroy()
    return out


def _run_raw_wgsl_axpy_sep(rt: GpuRuntime, x: np.ndarray, y: np.ndarray, alpha: float, wg: int) -> np.ndarray:
    n = len(x)
    code = WGSL_AXPY_SEPARATE.replace("WG_SIZE", str(wg))
    shader = rt.device.create_shader_module(code=code)
    bgl = rt.device.create_bind_group_layout(
        entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
            {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
            {"binding": 3, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.uniform}},
        ]
    )
    pl = rt.device.create_pipeline_layout(bind_group_layouts=[bgl])
    pipe = rt.device.create_compute_pipeline(layout=pl, compute={"module": shader, "entry_point": "main"})
    xb = rt.device.create_buffer_with_data(data=x, usage=wgpu.BufferUsage.STORAGE)
    yb = rt.device.create_buffer_with_data(data=y, usage=wgpu.BufferUsage.STORAGE)
    ob = rt.device.create_buffer(size=x.nbytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    ub = rt.device.create_buffer_with_data(data=struct.pack("<fiii", alpha, n, 0, 0), usage=wgpu.BufferUsage.UNIFORM)
    bg = rt.device.create_bind_group(
        layout=bgl,
        entries=[
            {"binding": 0, "resource": {"buffer": xb, "offset": 0, "size": x.nbytes}},
            {"binding": 1, "resource": {"buffer": yb, "offset": 0, "size": y.nbytes}},
            {"binding": 2, "resource": {"buffer": ob, "offset": 0, "size": x.nbytes}},
            {"binding": 3, "resource": {"buffer": ub, "offset": 0, "size": 16}},
        ],
    )
    enc = rt.device.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups(math.ceil(n / wg), 1, 1)
    cp.end()
    rt.device.queue.submit([enc.finish()])
    out = np.frombuffer(rt.device.queue.read_buffer(ob), dtype=np.float32).copy()
    for b in (xb, yb, ob, ub):
        b.destroy()
    return out


def main() -> int:
    sizes = [256, 1024, 16384, 65536, 131072, 262144, 524288, 1048576, 2097152]
    axpy_s3_src = (ROOT / "examples" / "gpu_v3" / "axpy_gpu.s3").read_text(encoding="utf-8")
    report: dict[str, Any] = {"backends": {}}

    for backend in ("Vulkan", "D3D12"):
        rt = GpuRuntime(require_physical=True, preferred_backend=backend)
        failures: list[dict[str, Any]] = []
        roundtrip_failures = 0
        raw_copy_f32_failures = 0
        raw_copy_i32_failures = 0
        raw_axpy_sep_failures = 0
        s3_axpy_failures = 0

        for n in sizes:
            # 1. Pure buffer roundtrip (no shader)
            arr_f = np.linspace(0.0, 1.0, n, dtype=np.float32)
            buf = rt.device.create_buffer_with_data(
                data=arr_f, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
            )
            rt.device.queue.on_submitted_work_done_sync()
            rt_out = np.frombuffer(rt.device.queue.read_buffer(buf), dtype=np.float32).copy()
            buf.destroy()
            m = _mismatch_report("roundtrip_f32", rt, n, "f32", rt_out, arr_f, 0, 0.0)
            if m:
                roundtrip_failures += 1
                failures.append(m)

            # 2. Raw WGSL copy f32 & i32 (no S3 compiler)
            out_cf = _run_raw_wgsl_copy(rt, arr_f, 64, False)
            m = _mismatch_report("raw_wgsl_copy_f32", rt, n, "f32", out_cf, arr_f, 64, 0.0)
            if m:
                raw_copy_f32_failures += 1
                failures.append(m)

            arr_i = np.arange(n, dtype=np.int32)
            out_ci = _run_raw_wgsl_copy(rt, arr_i, 64, True)
            m = _mismatch_report("raw_wgsl_copy_i32", rt, n, "i32", out_ci, arr_i, 64, 0.0)
            if m:
                raw_copy_i32_failures += 1
                failures.append(m)

            # 3. Raw WGSL AXPY separate output
            y_f = np.linspace(1.0, 2.0, n, dtype=np.float32)
            ref = np.float32(2.5) * arr_f + y_f
            out_ax = _run_raw_wgsl_axpy_sep(rt, arr_f, y_f, 2.5, 64)
            m = _mismatch_report("raw_wgsl_axpy_sep", rt, n, "f32", out_ax, ref, 64, 1e-4)
            if m:
                raw_axpy_sep_failures += 1
                failures.append(m)

            # 4. S3-compiled AXPY (with sentinel guard elements)
            k = compile_s3_to_wgsl(axpy_s3_src, "axpy_gpu", allow_narrowing=True, workgroup_size=(64, 1, 1))
            res = rt.execute(k, {"x": arr_f, "y": y_f.copy()}, {"alpha": 2.5, "n": n}, workgroups=(math.ceil(n / 64), 1, 1))
            s3_out = np.frombuffer(res.outputs["y"], dtype=np.float32)
            m = _mismatch_report("s3_axpy_gpu", rt, n, "f32", s3_out, ref, 64, 1e-4)
            if m:
                s3_axpy_failures += 1
                failures.append(m)

        report["backends"][backend] = {
            "device": rt.device_info.name,
            "driver": rt.device_info.driver,
            "roundtrip_f32_failures": roundtrip_failures,
            "raw_wgsl_copy_f32_failures": raw_copy_f32_failures,
            "raw_wgsl_copy_i32_failures": raw_copy_i32_failures,
            "raw_wgsl_axpy_sep_failures": raw_axpy_sep_failures,
            "s3_axpy_gpu_failures": s3_axpy_failures,
            "failure_details": failures,
        }
        print(
            f"[{backend}] roundtrip={roundtrip_failures} copy_f32={raw_copy_f32_failures} "
            f"copy_i32={raw_copy_i32_failures} raw_axpy={raw_axpy_sep_failures} s3_axpy={s3_axpy_failures}",
            flush=True,
        )

    out_path = ROOT / "gpu_integrity_v4_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

