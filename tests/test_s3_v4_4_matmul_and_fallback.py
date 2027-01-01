from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

np = pytest.importorskip(
    "numpy", reason="optional numpy for the GPU lab tests is not installed"
)

from labs.gpu import (
    SAFE_BUFFER_BYTES,
    GpuIntegrityError,
    GpuRuntime,
    compile_s3_to_wgsl,
    discover_gpu_devices,
    recommend_execution_target,
)


def test_recommend_execution_target_falls_back_for_matmul_and_unsafe_buffers() -> None:
    target, reason = recommend_execution_target(op_kind="matmul", num_elements=16384, steps=1)
    assert target == "cpu"
    assert "matmul" in reason

    target2, reason2 = recommend_execution_target(op_kind="stencil2d", num_elements=65536, steps=50)
    assert target2 == "cpu"
    assert "safe" in reason2

    target3, _ = recommend_execution_target(op_kind="stencil2d", num_elements=4096, steps=16)
    assert target3 == "gpu"


def test_matmul_v1_64x64_repeatability_and_safe_rejection() -> None:
    pytest.importorskip("wgpu", reason="optional WebGPU runtime is not installed")
    if not discover_gpu_devices():
        pytest.skip("No WebGPU GPU device available")
    rt = GpuRuntime(require_physical=True)
    ex_dir = Path(__file__).resolve().parents[1] / "examples" / "gpu_v3"
    mm1 = compile_s3_to_wgsl(
        (ex_dir / "matmul_gpu.s3").read_text(encoding="utf-8"),
        "matmul_gpu",
        allow_narrowing=True,
        workgroup_size=(8, 8, 1),
    )
    rng = np.random.default_rng(7)
    n = 64
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)
    ref = a @ b
    hashes: list[str] = []
    for _ in range(5):
        res = rt.execute(
            mm1,
            {"a": a.ravel(), "b": b.ravel(), "c": np.zeros(n * n, dtype=np.float32)},
            {"m": n, "n": n, "k_dim": n},
            workgroups=(n // 8, n // 8, 1),
        )
        c_bytes = bytes(res.outputs["c"])
        hashes.append(hashlib.sha256(c_bytes).hexdigest())
        c_gpu = np.frombuffer(c_bytes, dtype=np.float32).reshape(n, n)
        np.testing.assert_allclose(c_gpu, ref, rtol=1e-4, atol=1e-4)
    assert len(set(hashes)) == 1

    # Oversized 256x256 must be rejected safely by default
    n_big = 256
    with pytest.raises(GpuIntegrityError):
        rt.execute(
            mm1,
            {
                "a": np.ones(n_big * n_big, dtype=np.float32),
                "b": np.ones(n_big * n_big, dtype=np.float32),
                "c": np.zeros(n_big * n_big, dtype=np.float32),
            },
            {"m": n_big, "n": n_big, "k_dim": n_big},
            workgroups=(n_big // 8, n_big // 8, 1),
        )

