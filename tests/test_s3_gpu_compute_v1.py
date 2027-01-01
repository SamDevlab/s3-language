from __future__ import annotations

import math
import pytest

np = pytest.importorskip(
    "numpy", reason="optional numpy for the GPU lab tests is not installed"
)

from labs.gpu import (
    GpuEligibilityError,
    GpuRuntime,
    analyze_gpu_eligibility,
    compile_s3_to_wgsl,
    discover_gpu_devices,
)
from bootstrap.s3.async_language import parse_async_language_source
from bootstrap.s3.compilation_context import SyntaxMode
from bootstrap.s3.parser import parse_tokens


_AXPY_S3 = """
export fn axpy_gpu(alpha: f64, x: &[f64], y: &mut [f64], n: i64, gid_x: i64) -> i64:
    match (gid_x < n):
        -1:
            y[gid_x] = alpha * x[gid_x] + y[gid_x]
        else:
            return 0
    return 0

fn main() -> i64:
    return 0
"""

_STENCIL2D_S3 = """
export fn stencil2d_gpu(u_in: &[f64], u_out: &mut [f64], w: i64, h: i64, c: f64, gid_x: i64, gid_y: i64) -> i64:
    mut idx: i64 = 0
    mut center: f64 = 0.0
    mut lap: f64 = 0.0
    mut one: i64 = 1
    mut zero: i64 = 0
    match (gid_x > zero):
        -1:
            match (gid_x < w - one):
                -1:
                    match (gid_y > zero):
                        -1:
                            match (gid_y < h - one):
                                -1:
                                    idx = gid_y * w + gid_x
                                    center = u_in[idx]
                                    lap = u_in[idx - one] + u_in[idx + one] + u_in[idx - w] + u_in[idx + w] - 4.0 * center
                                    u_out[idx] = center + c * lap
                                else:
                                    return 0
                        else:
                            return 0
                else:
                    return 0
        else:
            return 0
    return 0

fn main() -> i64:
    return 0
"""

_CONWAY_S3 = """
export fn conway_step(grid_in: &[i64], grid_out: &mut [i64], w: i64, h: i64, gid_x: i64, gid_y: i64) -> i64:
    mut idx: i64 = 0
    mut alive: i64 = 0
    mut neighbors: i64 = 0
    mut zero: i64 = 0
    mut one: i64 = 1
    mut two: i64 = 2
    mut three: i64 = 3
    mut dy: i64 = -1
    mut dx: i64 = -1
    mut nx: i64 = 0
    mut ny: i64 = 0
    mut next_state: i64 = 0
    match (gid_x < w):
        -1:
            match (gid_y < h):
                -1:
                    idx = gid_y * w + gid_x
                    alive = grid_in[idx]
                    neighbors = zero
                    dy = -one
                    while dy <= one:
                        dx = -one
                        while dx <= one:
                            nx = gid_x + dx
                            ny = gid_y + dy
                            match (nx >= zero):
                                -1:
                                    match (nx < w):
                                        -1:
                                            match (ny >= zero):
                                                -1:
                                                    match (ny < h):
                                                        -1:
                                                            match (dx == zero):
                                                                -1:
                                                                    match (dy == zero):
                                                                        0:
                                                                            neighbors = neighbors + grid_in[ny * w + nx]
                                                                        else:
                                                                            neighbors = neighbors
                                                                else:
                                                                    neighbors = neighbors + grid_in[ny * w + nx]
                                                        else:
                                                            neighbors = neighbors
                                                else:
                                                    neighbors = neighbors
                                        else:
                                            neighbors = neighbors
                                else:
                                    neighbors = neighbors
                            dx = dx + one
                        dy = dy + one
                    next_state = zero
                    match (neighbors == three):
                        -1:
                            next_state = one
                        else:
                            match (alive == one):
                                -1:
                                    match (neighbors == two):
                                        -1:
                                            next_state = one
                                        else:
                                            next_state = zero
                                else:
                                    next_state = zero
                    grid_out[idx] = next_state
                else:
                    return 0
        else:
            return 0
    return 0

fn main() -> i64:
    return 0
"""

_MATMUL_S3 = """
export fn matmul_gpu(a: &[f64], b: &[f64], c: &mut [f64], m: i64, n: i64, k_dim: i64, gid_x: i64, gid_y: i64) -> i64:
    mut acc: f64 = 0.0
    mut k: i64 = 0
    mut one: i64 = 1
    match (gid_x < n):
        -1:
            match (gid_y < m):
                -1:
                    acc = 0.0
                    k = 0
                    while k < k_dim:
                        acc = acc + a[gid_y * k_dim + k] * b[k * n + gid_x]
                        k = k + one
                    c[gid_y * n + gid_x] = acc
                else:
                    return 0
        else:
            return 0
    return 0

fn main() -> i64:
    return 0
"""


def test_gpu_eligibility_rejects_silent_narrowing_and_trit() -> None:
    parsed = parse_async_language_source(_AXPY_S3, mode=SyntaxMode.V0_6)
    prog = parse_tokens(parsed.tokens, mode=SyntaxMode.V0_6)
    fn = next(f for f in prog.functions if f.name == "axpy_gpu")
    strict_report = analyze_gpu_eligibility(fn, allow_narrowing=False)
    assert strict_report.eligible is False
    assert "allow_narrowing=True" in strict_report.reason

    with pytest.raises(GpuEligibilityError):
        compile_s3_to_wgsl(_AXPY_S3, "axpy_gpu", allow_narrowing=False)

    trit_src = (
        "export fn bad_trit(a: &[trit], out: &mut [trit], gid_x: i64) -> i64:\n"
        "    out[gid_x] = a[gid_x]\n"
        "    return 0\n"
        "fn main() -> i64:\n"
        "    return 0\n"
    )
    with pytest.raises(GpuEligibilityError, match="ternary type"):
        compile_s3_to_wgsl(trit_src, "bad_trit", allow_narrowing=True)


def test_gpu_real_execution_all_four_kernels_on_physical_gpu() -> None:
    pytest.importorskip("wgpu", reason="optional WebGPU runtime is not installed")
    devices = discover_gpu_devices()
    physical = [d for d in devices if d.is_physical]
    if not physical:
        pytest.skip("No physical GPU adapter visible in this environment")

    rt = GpuRuntime(require_physical=True)
    assert rt.device_info.is_physical is True

    # 1. AXPY
    n = 16384
    axpy_k = compile_s3_to_wgsl(_AXPY_S3, "axpy_gpu", allow_narrowing=True, workgroup_size=(64, 1, 1))
    x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y = np.linspace(1.0, 2.0, n, dtype=np.float32)
    res_axpy = rt.execute(
        axpy_k,
        {"x": x, "y": y},
        {"alpha": 2.5, "n": n},
        workgroups=(math.ceil(n / 64), 1, 1),
    )
    assert res_axpy.gpu_is_physical and res_axpy.dispatch_success and res_axpy.readback_success
    y_gpu = np.frombuffer(res_axpy.outputs["y"], dtype=np.float32)
    np.testing.assert_allclose(y_gpu, 2.5 * x + y, rtol=1e-5, atol=1e-5)

    # 2. Stencil 2D
    w, h = 64, 64
    s2d_k = compile_s3_to_wgsl(_STENCIL2D_S3, "stencil2d_gpu", allow_narrowing=True, workgroup_size=(8, 8, 1))
    u_in = np.zeros((h, w), dtype=np.float32)
    u_in[32, 32] = 100.0
    u_out = u_in.copy()
    res_s2d = rt.execute(
        s2d_k,
        {"u_in": u_in.ravel(), "u_out": u_out.ravel()},
        {"w": w, "h": h, "c": 0.1},
        workgroups=(math.ceil(w / 8), math.ceil(h / 8), 1),
    )
    u_gpu = np.frombuffer(res_s2d.outputs["u_out"], dtype=np.float32).reshape(h, w)
    u_ref = u_in.copy()
    u_ref[1:-1, 1:-1] = u_in[1:-1, 1:-1] + 0.1 * (
        u_in[1:-1, :-2] + u_in[1:-1, 2:] + u_in[:-2, 1:-1] + u_in[2:, 1:-1] - 4.0 * u_in[1:-1, 1:-1]
    )
    np.testing.assert_allclose(u_gpu, u_ref, rtol=1e-5, atol=1e-5)

    # 3. Conway's Game of Life (Blinker oscillator)
    gw, gh = 16, 16
    conway_k = compile_s3_to_wgsl(_CONWAY_S3, "conway_step", allow_narrowing=True, workgroup_size=(8, 8, 1))
    g_in = np.zeros((gh, gw), dtype=np.int32)
    g_in[8, 7:10] = 1  # horizontal blinker
    g_out = np.zeros((gh, gw), dtype=np.int32)
    res_conway = rt.execute(
        conway_k,
        {"grid_in": g_in.ravel(), "grid_out": g_out.ravel()},
        {"w": gw, "h": gh},
        workgroups=(math.ceil(gw / 8), math.ceil(gh / 8), 1),
    )
    g_gpu = np.frombuffer(res_conway.outputs["grid_out"], dtype=np.int32).reshape(gh, gw)
    assert int(g_gpu[7, 8]) == 1 and int(g_gpu[8, 8]) == 1 and int(g_gpu[9, 8]) == 1
    assert int(g_gpu.sum()) == 3

    # 4. MatMul
    m, n_mat, k_dim = 64, 64, 64
    mm_k = compile_s3_to_wgsl(_MATMUL_S3, "matmul_gpu", allow_narrowing=True, workgroup_size=(8, 8, 1))
    rng = np.random.default_rng(42)
    a = rng.standard_normal((m, k_dim), dtype=np.float32)
    b = rng.standard_normal((k_dim, n_mat), dtype=np.float32)
    c = np.zeros((m, n_mat), dtype=np.float32)
    res_mm = rt.execute(
        mm_k,
        {"a": a.ravel(), "b": b.ravel(), "c": c.ravel()},
        {"m": m, "n": n_mat, "k_dim": k_dim},
        workgroups=(math.ceil(n_mat / 8), math.ceil(m / 8), 1),
    )
    c_gpu = np.frombuffer(res_mm.outputs["c"], dtype=np.float32).reshape(m, n_mat)
    np.testing.assert_allclose(c_gpu, a @ b, rtol=1e-4, atol=1e-4)

    # 5. Resident Ping-Pong Conway (examples/gpu_v3/conway_gpu.s3) - 2 steps returns blinker to horizontal
    from pathlib import Path
    ex_dir = Path(__file__).resolve().parents[1] / "examples" / "gpu_v3"
    conway_ex_k = compile_s3_to_wgsl(
        (ex_dir / "conway_gpu.s3").read_text(encoding="utf-8"),
        "conway_gpu",
        allow_narrowing=True,
        workgroup_size=(8, 8, 1),
    )
    g2_in = np.zeros((16, 16), dtype=np.int32)
    g2_in[8, 7:10] = 1
    g2_out = np.zeros((16, 16), dtype=np.int32)
    res_pp = rt.execute_pingpong(
        conway_ex_k,
        "grid_in",
        "grid_out",
        {"grid_in": g2_in.ravel(), "grid_out": g2_out.ravel()},
        {"w": 16, "h": 16},
        steps=2,
        workgroups=(2, 2, 1),
    )
    g2_final = np.frombuffer(res_pp.outputs["final"], dtype=np.int32).reshape(16, 16)
    np.testing.assert_array_equal(g2_final, g2_in)

    # 6. Particle Lab 2D (examples/gpu_v3/particles_2d_gpu.s3)
    part_k = compile_s3_to_wgsl(
        (ex_dir / "particles_2d_gpu.s3").read_text(encoding="utf-8"),
        "particles_2d_gpu",
        allow_narrowing=True,
        workgroup_size=(64, 1, 1),
    )
    np_count = 256
    px = np.linspace(0.5, 9.5, np_count, dtype=np.float32)
    py = np.linspace(0.2, 9.8, np_count, dtype=np.float32)
    vx = np.full(np_count, 2.0, dtype=np.float32)
    vy = np.full(np_count, -3.0, dtype=np.float32)
    dt, gx, gy, bw, bh = 0.25, 0.0, -9.8, 10.0, 10.0
    res_part = rt.execute(
        part_k,
        {"px": px.copy(), "py": py.copy(), "vx": vx.copy(), "vy": vy.copy()},
        {"n": np_count, "dt": dt, "gx": gx, "gy": gy, "box_w": bw, "box_h": bh},
        workgroups=(math.ceil(np_count / 64), 1, 1),
    )
    px_g = np.frombuffer(res_part.outputs["px"], dtype=np.float32)
    py_g = np.frombuffer(res_part.outputs["py"], dtype=np.float32)
    vx_ref = vx + np.float32(gx * dt)
    vy_ref = vy + np.float32(gy * dt)
    px_ref = np.clip(px + vx_ref * np.float32(dt), 0.0, bw)
    py_ref = np.clip(py + vy_ref * np.float32(dt), 0.0, bh)
    np.testing.assert_allclose(px_g, px_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(py_g, py_ref, rtol=1e-5, atol=1e-5)

    # 7. MatMul GPU V2 (16x16 shared-memory tiled) + GpuResidentSession
    from labs.gpu import GpuResidentSession, build_tiled_matmul_kernel, recommend_execution_target
    tiled_k = build_tiled_matmul_kernel(16)
    tm, tn, tk = 64, 64, 64
    ta = rng.standard_normal((tm, tk), dtype=np.float32)
    tb = rng.standard_normal((tk, tn), dtype=np.float32)
    tc = np.zeros((tm, tn), dtype=np.float32)
    sess = GpuResidentSession(rt, tiled_k, {"a": ta.ravel(), "b": tb.ravel(), "c": tc.ravel()}, {"m": tm, "n": tn, "k_dim": tk})
    try:
        disp_s = sess.dispatch((math.ceil(tn / 16), math.ceil(tm / 16), 1))
        assert disp_s >= 0.0
        tc_gpu = np.frombuffer(sess.readback("c"), dtype=np.float32).reshape(tm, tn)
        np.testing.assert_allclose(tc_gpu, ta @ tb, rtol=1e-4, atol=1e-4)
    finally:
        sess.close()

    # 8. HighLife B36/S23 & Signal Lab FIR-5
    hl_k = compile_s3_to_wgsl((ex_dir / "highlife_gpu.s3").read_text(encoding="utf-8"), "highlife_gpu", allow_narrowing=True, workgroup_size=(8, 8, 1))
    hl_in = np.zeros((16, 16), dtype=np.int32)
    hl_in[8, 7:10] = 1
    hl_res = rt.execute(hl_k, {"grid_in": hl_in.ravel(), "grid_out": np.zeros_like(hl_in).ravel()}, {"w": 16, "h": 16}, workgroups=(2, 2, 1))
    hl_out = np.frombuffer(hl_res.outputs["grid_out"], dtype=np.int32).reshape(16, 16)
    assert int(hl_out.sum()) == 3

    fir_k = compile_s3_to_wgsl((ex_dir / "fir_filter_gpu.s3").read_text(encoding="utf-8"), "fir5_gpu", allow_narrowing=True, workgroup_size=(64, 1, 1))
    sig = np.linspace(1.0, 10.0, 256, dtype=np.float32)
    coeff = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    fir_out = np.zeros(256, dtype=np.float32)
    fir_res = rt.execute(fir_k, {"sig": sig, "coeff": coeff, "out": fir_out}, {"n": 256}, workgroups=(4, 1, 1))
    fir_gpu = np.frombuffer(fir_res.outputs["out"], dtype=np.float32)
    fir_ref = np.convolve(sig, coeff, mode="full")[:256]
    np.testing.assert_allclose(fir_gpu[4:], fir_ref[4:], rtol=1e-5, atol=1e-5)

    # 9. Conservative Auto-Dispatch (respects RX 580 safe 32768-element boundary)
    assert recommend_execution_target(op_kind="stencil2d", num_elements=16384, steps=50, requires_f64=True)[0] == "cpu"
    assert recommend_execution_target(op_kind="stencil2d", num_elements=16384, steps=50, requires_f64=False)[0] == "gpu"
    assert recommend_execution_target(op_kind="stencil2d", num_elements=65536, steps=50, requires_f64=False)[0] == "cpu"
    assert recommend_execution_target(op_kind="axpy", num_elements=1024, steps=1, requires_f64=False)[0] == "cpu"

    # 10. GPU Integrity V4.2 (verify_integrity + enforce_safe_bounds)
    from labs.gpu import GpuIntegrityError, SAFE_BUFFER_BYTES
    axpy_k = compile_s3_to_wgsl(_AXPY_S3, "axpy_gpu", allow_narrowing=True, workgroup_size=(64, 1, 1))
    safe_n = 1024
    res_verified = rt.execute(
        axpy_k,
        {"x": np.ones(safe_n, dtype=np.float32), "y": np.full(safe_n, 2.0, dtype=np.float32)},
        {"alpha": 3.0, "n": safe_n},
        workgroups=(safe_n // 64, 1, 1),
        verify_integrity=True,
        enforce_safe_bounds=True,
    )
    np.testing.assert_allclose(np.frombuffer(res_verified.outputs["y"], dtype=np.float32), 5.0)
    oversize_n = (SAFE_BUFFER_BYTES // 4) + 64
    with pytest.raises(GpuIntegrityError):
        rt.execute(
            axpy_k,
            {"x": np.ones(oversize_n, dtype=np.float32), "y": np.zeros(oversize_n, dtype=np.float32)},
            {"alpha": 1.0, "n": oversize_n},
            workgroups=(math.ceil(oversize_n / 64), 1, 1),
            enforce_safe_bounds=True,
        )
