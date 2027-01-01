from __future__ import annotations

import math
from pathlib import Path
import pytest

np = pytest.importorskip(
    "numpy", reason="optional numpy for the GPU lab tests is not installed"
)

from labs.gpu import GpuRuntime, compile_s3_to_wgsl, discover_gpu_devices


def test_gpu_v4_2_signal_image_tensor_labs() -> None:
    pytest.importorskip("wgpu", reason="optional WebGPU runtime is not installed")
    if not discover_gpu_devices():
        pytest.skip("No WebGPU GPU device available")
    rt = GpuRuntime()
    ex_dir = Path(__file__).resolve().parents[1] / "examples" / "gpu_v3"

    # 1. Signal Lab V2: DFT Power Spectrum
    n_sig = 64
    t = np.arange(n_sig, dtype=np.float32)
    sig = (np.sin(2.0 * np.pi * 5.0 * t / n_sig) + 0.5 * np.cos(2.0 * np.pi * 12.0 * t / n_sig)).astype(np.float32)
    k_idx = np.arange(n_sig, dtype=np.float32)[:, None]
    n_idx = np.arange(n_sig, dtype=np.float32)[None, :]
    angles = (2.0 * np.pi * k_idx * n_idx / n_sig).astype(np.float32)
    cos_tw = np.cos(angles).astype(np.float32).ravel()
    sin_tw = np.sin(angles).astype(np.float32).ravel()
    dft_k = compile_s3_to_wgsl(
        (ex_dir / "dft_mag_gpu.s3").read_text(encoding="utf-8"),
        "dft_power_gpu",
        allow_narrowing=True,
        workgroup_size=(64, 1, 1),
    )
    res_dft = rt.execute(
        dft_k,
        {"sig": sig, "cos_tw": cos_tw, "sin_tw": sin_tw, "power_out": np.zeros(n_sig, dtype=np.float32)},
        {"n": n_sig},
        workgroups=(1, 1, 1),
        verify_integrity=True,
        enforce_safe_bounds=True,
    )
    power_gpu = np.frombuffer(res_dft.outputs["power_out"], dtype=np.float32)
    power_ref = (np.abs(np.fft.fft(sig.astype(np.float64))) ** 2).astype(np.float32)
    np.testing.assert_allclose(power_gpu, power_ref, rtol=1e-3, atol=1e-2)

    # 2. Image Lab V2: 3x3 Box Blur + Threshold
    w, h = 32, 32
    img = np.zeros((h, w), dtype=np.float32)
    img[10:22, 10:22] = 1.0
    blur_k = compile_s3_to_wgsl(
        (ex_dir / "box_blur_threshold_gpu.s3").read_text(encoding="utf-8"),
        "box_blur_threshold_gpu",
        allow_narrowing=True,
        workgroup_size=(8, 8, 1),
    )
    res_blur = rt.execute(
        blur_k,
        {"img_in": img.ravel(), "img_out": np.zeros(w * h, dtype=np.float32)},
        {"w": w, "h": h, "thresh": 0.5},
        workgroups=(w // 8, h // 8, 1),
        verify_integrity=True,
        enforce_safe_bounds=True,
    )
    blur_gpu = np.frombuffer(res_blur.outputs["img_out"], dtype=np.float32).reshape(h, w)
    # Interior 11:21 has avg = 1.0 >= 0.5 -> 1.0; boundary 0,0 has 0.0
    assert float(blur_gpu[15, 15]) == 1.0
    assert float(blur_gpu[2, 2]) == 0.0

    # 3. Tensor Lab V1: Fused Scale + Bias + ReLU
    n_ten = 1024
    rng = np.random.default_rng(7)
    x = rng.standard_normal(n_ten, dtype=np.float32)
    bias = rng.standard_normal(n_ten, dtype=np.float32) * 0.25
    scale = 1.5
    ten_k = compile_s3_to_wgsl(
        (ex_dir / "tensor_relu_scale_gpu.s3").read_text(encoding="utf-8"),
        "tensor_relu_scale_gpu",
        allow_narrowing=True,
        workgroup_size=(64, 1, 1),
    )
    res_ten = rt.execute(
        ten_k,
        {"x": x, "bias": bias, "out": np.zeros(n_ten, dtype=np.float32)},
        {"n": n_ten, "scale": scale},
        workgroups=(math.ceil(n_ten / 64), 1, 1),
        verify_integrity=True,
        enforce_safe_bounds=True,
    )
    ten_gpu = np.frombuffer(res_ten.outputs["out"], dtype=np.float32)
    ten_ref = np.maximum(0.0, np.float32(scale) * x + bias)
    np.testing.assert_allclose(ten_gpu, ten_ref, rtol=1e-5, atol=1e-5)
