from __future__ import annotations

import math
from pathlib import Path
import pytest

np = pytest.importorskip(
    "numpy", reason="optional numpy for the GPU lab tests is not installed"
)

from labs.gpu import GpuRuntime, compile_s3_to_wgsl, discover_gpu_devices


def test_gpu_v4_3_wave_particle_signal_image_tensor_labs() -> None:
    pytest.importorskip("wgpu", reason="optional WebGPU runtime is not installed")
    if not discover_gpu_devices():
        pytest.skip("No WebGPU GPU device available")
    rt = GpuRuntime()
    ex_dir = Path(__file__).resolve().parents[1] / "examples" / "gpu_v3"

    # SCI-06: Wave Lab 2D multi-step CFL stability & NumPy parity (5 steps)
    wave_k = compile_s3_to_wgsl((ex_dir / "wave_2d_gpu.s3").read_text(encoding="utf-8"), "wave2d_step", allow_narrowing=True, workgroup_size=(8, 8, 1))
    side = 32
    c2 = np.float32(0.2)
    u_prev = np.zeros((side, side), dtype=np.float32)
    u_curr = np.zeros((side, side), dtype=np.float32)
    u_curr[side // 2, side // 2] = 10.0
    u_prev_ref = u_prev.copy()
    u_curr_ref = u_curr.copy()
    for _ in range(5):
        res_w = rt.execute(
            wave_k,
            {"u_curr": u_curr.ravel(), "u_prev": u_prev.ravel(), "u_next": np.zeros(side * side, dtype=np.float32)},
            {"w": side, "h": side, "c2": float(c2)},
            workgroups=(side // 8, side // 8, 1),
        )
        u_next = np.frombuffer(res_w.outputs["u_next"], dtype=np.float32).reshape(side, side).copy()
        u_prev = u_curr
        u_curr = u_next
        u_next_ref = np.zeros_like(u_curr_ref)
        u_next_ref[1:-1, 1:-1] = np.float32(2.0) * u_curr_ref[1:-1, 1:-1] - u_prev_ref[1:-1, 1:-1] + c2 * (
            u_curr_ref[1:-1, :-2] + u_curr_ref[1:-1, 2:] + u_curr_ref[:-2, 1:-1] + u_curr_ref[2:, 1:-1] - np.float32(4.0) * u_curr_ref[1:-1, 1:-1]
        )
        u_prev_ref = u_curr_ref
        u_curr_ref = u_next_ref
    np.testing.assert_allclose(u_curr, u_curr_ref, rtol=1e-4, atol=1e-4)

    # SCI-07: Particle Lab 2D with elastic restitution (10 steps)
    part_k = compile_s3_to_wgsl((ex_dir / "particles_2d_restitution_gpu.s3").read_text(encoding="utf-8"), "particles_2d_restitution_gpu", allow_narrowing=True, workgroup_size=(64, 1, 1))
    np_count = 128
    px = np.linspace(0.5, 9.5, np_count, dtype=np.float32)
    py = np.full(np_count, 0.3, dtype=np.float32)
    vx = np.full(np_count, 1.5, dtype=np.float32)
    vy = np.full(np_count, -3.0, dtype=np.float32)
    dt, gx, gy, bw, bh, rest = np.float32(0.05), np.float32(0.0), np.float32(-9.8), np.float32(10.0), np.float32(10.0), np.float32(0.8)
    px_r, py_r, vx_r, vy_r = px.copy(), py.copy(), vx.copy(), vy.copy()
    for _ in range(10):
        res_p = rt.execute(
            part_k, {"px": px, "py": py, "vx": vx, "vy": vy},
            {"n": np_count, "dt": float(dt), "gx": float(gx), "gy": float(gy), "box_w": float(bw), "box_h": float(bh), "restitution": float(rest)},
            workgroups=(math.ceil(np_count / 64), 1, 1),
        )
        px = np.frombuffer(res_p.outputs["px"], dtype=np.float32).copy()
        py = np.frombuffer(res_p.outputs["py"], dtype=np.float32).copy()
        vx = np.frombuffer(res_p.outputs["vx"], dtype=np.float32).copy()
        vy = np.frombuffer(res_p.outputs["vy"], dtype=np.float32).copy()

        vx_r = vx_r + gx * dt
        vy_r = vy_r + gy * dt
        px_r = px_r + vx_r * dt
        py_r = py_r + vy_r * dt
        m_xl = px_r < 0.0
        px_r[m_xl] = 0.0
        vx_r[m_xl] = -vx_r[m_xl] * rest
        m_xh = px_r > bw
        px_r[m_xh] = bw
        vx_r[m_xh] = -vx_r[m_xh] * rest
        m_yl = py_r < 0.0
        py_r[m_yl] = 0.0
        vy_r[m_yl] = -vy_r[m_yl] * rest
        m_yh = py_r > bh
        py_r[m_yh] = bh
        vy_r[m_yh] = -vy_r[m_yh] * rest
    np.testing.assert_allclose(py, py_r, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(vy, vy_r, rtol=1e-4, atol=1e-4)

    # SCI-08: Signal Lab generic N-tap FIR
    fir_k = compile_s3_to_wgsl((ex_dir / "fir_generic_gpu.s3").read_text(encoding="utf-8"), "fir_generic_gpu", allow_narrowing=True, workgroup_size=(64, 1, 1))
    n_sig = 256
    taps = np.array([0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05], dtype=np.float32)
    sig = np.sin(np.linspace(0.0, 12.0, n_sig, dtype=np.float32)).astype(np.float32)
    res_f = rt.execute(fir_k, {"sig": sig, "coeff": taps, "out": np.zeros(n_sig, dtype=np.float32)}, {"n": n_sig, "n_taps": len(taps)}, workgroups=(n_sig // 64, 1, 1))
    fir_gpu = np.frombuffer(res_f.outputs["out"], dtype=np.float32)
    fir_ref = np.convolve(sig, taps, mode="full")[:n_sig]
    np.testing.assert_allclose(fir_gpu, fir_ref, rtol=1e-5, atol=1e-5)

    # SCI-09: Image Lab RGB -> Grayscale BT.601 luminance
    gray_k = compile_s3_to_wgsl((ex_dir / "grayscale_luminance_gpu.s3").read_text(encoding="utf-8"), "grayscale_luminance_gpu", allow_narrowing=True, workgroup_size=(64, 1, 1))
    n_px = 1024
    rng = np.random.default_rng(99)
    r_ch = rng.random(n_px, dtype=np.float32)
    g_ch = rng.random(n_px, dtype=np.float32)
    b_ch = rng.random(n_px, dtype=np.float32)
    res_g = rt.execute(gray_k, {"r_ch": r_ch, "g_ch": g_ch, "b_ch": b_ch, "gray_out": np.zeros(n_px, dtype=np.float32)}, {"n": n_px}, workgroups=(n_px // 64, 1, 1))
    gray_gpu = np.frombuffer(res_g.outputs["gray_out"], dtype=np.float32)
    gray_ref = np.float32(0.299) * r_ch + np.float32(0.587) * g_ch + np.float32(0.114) * b_ch
    np.testing.assert_allclose(gray_gpu, gray_ref, rtol=1e-5, atol=1e-5)

    # SCI-10: Tensor Lab LayerNorm elementwise affine
    ln_k = compile_s3_to_wgsl((ex_dir / "tensor_layernorm_elem_gpu.s3").read_text(encoding="utf-8"), "tensor_layernorm_elem_gpu", allow_narrowing=True, workgroup_size=(64, 1, 1))
    n_ten = 1024
    x = rng.standard_normal(n_ten, dtype=np.float32)
    gamma = rng.uniform(0.5, 1.5, n_ten).astype(np.float32)
    beta = rng.uniform(-0.2, 0.2, n_ten).astype(np.float32)
    mean = float(np.mean(x))
    inv_std = float(1.0 / np.sqrt(np.var(x) + 1e-5))
    res_ln = rt.execute(ln_k, {"x": x, "gamma": gamma, "beta": beta, "out": np.zeros(n_ten, dtype=np.float32)}, {"n": n_ten, "mean": mean, "inv_std": inv_std}, workgroups=(n_ten // 64, 1, 1))
    ln_gpu = np.frombuffer(res_ln.outputs["out"], dtype=np.float32)
    ln_ref = gamma * ((x - np.float32(mean)) * np.float32(inv_std)) + beta
    np.testing.assert_allclose(ln_gpu, ln_ref, rtol=1e-5, atol=1e-5)

