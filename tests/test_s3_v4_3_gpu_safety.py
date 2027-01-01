from __future__ import annotations

import math
from pathlib import Path
import pytest

np = pytest.importorskip(
    "numpy", reason="optional numpy for the GPU lab tests is not installed"
)

from labs.gpu import (
    SAFE_BUFFER_BYTES,
    GpuBufferLimits,
    GpuIntegrityError,
    GpuResidentSession,
    GpuRuntime,
    GpuRuntimeError,
    build_matmul_v3_kernel,
    compile_s3_to_wgsl,
    discover_gpu_devices,
    recommend_execution_target,
)


def test_gpu_v4_3_safe_defaults_limits_and_auto_dispatch() -> None:
    # GPU-06: GpuBufferLimits checks per-buffer, aggregate, and simultaneous count
    limits = GpuBufferLimits()
    assert limits.provisional is True
    limits.validate_buffers({"a": SAFE_BUFFER_BYTES, "b": SAFE_BUFFER_BYTES})
    with pytest.raises(GpuIntegrityError):
        limits.validate_buffers({"a": SAFE_BUFFER_BYTES + 4})
    with pytest.raises(GpuIntegrityError):
        limits.validate_buffers({f"b{i}": 4096 for i in range(9)})

    # GPU-10: Auto-dispatch checks bytes, precision, elements, and multi-step amortization
    assert recommend_execution_target(op_kind="stencil2d", num_elements=16384, steps=50, requires_f64=True)[0] == "cpu"
    assert recommend_execution_target(op_kind="stencil2d", num_elements=16384, steps=50, requires_f64=False)[0] == "gpu"
    assert recommend_execution_target(op_kind="stencil2d", num_elements=16384, steps=50, element_bytes=16)[0] == "cpu"
    assert recommend_execution_target(op_kind="matmul", num_elements=16384, steps=1)[0] == "cpu"
    assert recommend_execution_target(op_kind="matmul", num_elements=65536, steps=1)[0] == "cpu"


def test_gpu_v4_3_hardware_safety_pingpong_resident_and_v3() -> None:
    pytest.importorskip("wgpu", reason="optional WebGPU runtime is not installed")
    devices = discover_gpu_devices()
    if not devices:
        pytest.skip("No WebGPU GPU device available")
    rt = GpuRuntime()
    ex_dir = Path(__file__).resolve().parents[1] / "examples" / "gpu_v3"

    # GPU-01: Safe-by-default rejects oversized buffer unless allow_unsafe_buffers=True
    axpy_k = compile_s3_to_wgsl((ex_dir / "axpy_gpu.s3").read_text(encoding="utf-8"), "axpy_gpu", allow_narrowing=True, workgroup_size=(64, 1, 1))
    oversize_n = (SAFE_BUFFER_BYTES // 4) + 64
    with pytest.raises(GpuIntegrityError):
        rt.execute(
            axpy_k,
            {"x": np.ones(oversize_n, dtype=np.float32), "y": np.zeros(oversize_n, dtype=np.float32)},
            {"alpha": 1.0, "n": oversize_n},
            workgroups=(math.ceil(oversize_n / 64), 1, 1),
        )

    # GPU-02: execute_pingpong rejects aliasing and size mismatches, and enforces safe bounds by default
    st_k = compile_s3_to_wgsl((ex_dir / "stencil2d_neumann_gpu.s3").read_text(encoding="utf-8"), "stencil2d_neumann_gpu", allow_narrowing=True, workgroup_size=(8, 8, 1))
    with pytest.raises(GpuRuntimeError, match="aliasing"):
        rt.execute_pingpong(
            st_k, "u_in", "u_in",
            {"u_in": np.zeros(64, dtype=np.float32), "u_out": np.zeros(64, dtype=np.float32)},
            {"w": 8, "h": 8, "c": 0.1},
            steps=2, workgroups=(1, 1, 1),
        )
    with pytest.raises(GpuRuntimeError, match="mismatch"):
        rt.execute_pingpong(
            st_k, "u_in", "u_out",
            {"u_in": np.zeros(64, dtype=np.float32), "u_out": np.zeros(128, dtype=np.float32)},
            {"w": 8, "h": 8, "c": 0.1},
            steps=2, workgroups=(1, 1, 1),
        )

    # GPU-09: Neumann 2D Stencil across 1, 10, 50, 100 steps (conservation + NumPy parity)
    side = 32
    u0 = np.zeros((side, side), dtype=np.float32)
    u0[side // 2, side // 2] = 100.0
    c_val = np.float32(0.1)
    for steps in (1, 10, 50, 100):
        res_st = rt.execute_pingpong(
            st_k, "u_in", "u_out",
            {"u_in": u0.ravel(), "u_out": np.zeros_like(u0).ravel()},
            {"w": side, "h": side, "c": 0.1},
            steps=steps, workgroups=(side // 8, side // 8, 1),
        )
        u_gpu = np.frombuffer(res_st.outputs["final"], dtype=np.float32).reshape(side, side)
        u_ref = u0.copy()
        for _ in range(steps):
            up = np.pad(u_ref, 1, mode="edge")
            u_ref = u_ref + c_val * (up[:-2, 1:-1] + up[2:, 1:-1] + up[1:-1, :-2] + up[1:-1, 2:] - np.float32(4.0) * u_ref)
        np.testing.assert_allclose(u_gpu, u_ref, rtol=1e-4, atol=1e-4)
        assert abs(float(np.sum(u_gpu)) - 100.0) < 1e-2

    # GPU-03 & GPU-08: MatMul V3 compiles cleanly; GpuResidentSession 5x repeatability uses qualified V1_naive 64x64
    mm3_k = build_matmul_v3_kernel(16)
    assert "fma(" in mm3_k.wgsl_source
    mm1_k = compile_s3_to_wgsl((ex_dir / "matmul_gpu.s3").read_text(encoding="utf-8"), "matmul_gpu", allow_narrowing=True, workgroup_size=(8, 8, 1))
    rng = np.random.default_rng(123)
    n_mat = 64
    a = rng.standard_normal((n_mat, n_mat), dtype=np.float32)
    b = rng.standard_normal((n_mat, n_mat), dtype=np.float32)
    sess = GpuResidentSession(rt, mm1_k, {"a": a.ravel(), "b": b.ravel(), "c": np.zeros(n_mat * n_mat, dtype=np.float32)}, {"m": n_mat, "n": n_mat, "k_dim": n_mat})
    try:
        ref = a @ b
        for _ in range(5):
            sess.dispatch((n_mat // 8, n_mat // 8, 1))
            c_gpu = np.frombuffer(sess.readback("c"), dtype=np.float32).reshape(n_mat, n_mat)
            np.testing.assert_allclose(c_gpu, ref, rtol=1e-4, atol=1e-4)
    finally:
        sess.close()
    with pytest.raises(GpuRuntimeError, match="closed"):
        sess.readback("c")

