"""End-to-end verification tests for S3 V4 compiler-emitted AVX2/FMA SIMD and Poisson scaling."""

from __future__ import annotations

import ctypes
import inspect
import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bootstrap.s3.auto_vectorize import auto_vectorize_function
from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.backend import SCIENTIFIC_MAX_INSTRUCTIONS
from bootstrap.s3.backends.x86_64.cost_model import evaluate_function_cost_model
from bootstrap.s3.ffi_image import private_ffi_image
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.optimizer import _fold_relational_memory_diamonds
from bootstrap.s3.pipeline import OptimizationLevel, compile_source, compile_sources
from tools.numerics_oracle_v4_7 import GCC_CSR_JACOBI_C, build_poisson2d

AVX2_KERNELS_S3 = """\
export fn mixed_multi_store_div_red(
    a: &[f64], b: &[f64], c: &[f64], out_q: &mut [f64], out_r: &mut [f64], scale: f64, n: i64
) -> f64:
    mut acc: f64 = 0.0
    mut i: i64 = 0
    mut prod: f64 = 0.0
    mut q: f64 = 0.0
    while i < n:
        prod = a[i] * b[i] + c[i]
        q = (a[i] - b[i]) / c[i]
        out_q[i] = q
        out_r[i] = scale * prod + c[i]
        acc = acc + prod
        i = i + 1
    return acc

export fn pure_dot_red(a: &[f64], b: &[f64], n: i64) -> f64:
    mut acc: f64 = 0.0
    mut i: i64 = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

export fn axpy_two_out(alpha: f64, x: &[f64], y: &mut [f64], z: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    mut v: f64 = 0.0
    while i < n:
        v = alpha * x[i] + y[i]
        y[i] = v
        z[i] = v - x[i]
        i = i + 1
    return 0

fn main() -> i64:
    return 0
"""


def _build_shared_lib(asm_text: str, out_dir: Path, stem: str) -> ctypes.CDLL:
    s_path = out_dir / f"{stem}.s"
    so_path = out_dir / f"{stem}.so"
    s_path.write_text(asm_text, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)
    return ctypes.CDLL(str(so_path))


def _make_inputs(n: int) -> tuple[list[float], list[float], list[float]]:
    a = [((i * 7 + 3) % 29) * 0.125 - 1.5 for i in range(n)]
    b = [((i * 11 + 5) % 23) * 0.25 - 2.0 for i in range(n)]
    c = [1.5 + ((i * 5 + 1) % 17) * 0.5 for i in range(n)]
    return a, b, c


def test_direct_compiler_avx2_strict_vs_reassoc_and_negative_controls(tmp_path: Path) -> None:
    NativeToolchain.detect()

    comp_o0 = compile_source(AVX2_KERNELS_S3, OptimizationLevel.O0)
    ir_o0, _ = comp_o0.require_ordinary_artifacts()
    asm_o0_text = X8664Backend.scientific()._generate_ffi(comp_o0.require_ordinary_artifacts()[1])
    lib_o0 = _build_shared_lib(asm_o0_text, tmp_path, "avx2_o0")

    # Strict mode (default allow_fp_reassociation=False):
    # - mixed loop with slice stores vectorizes via VEC_ORDERED_ADD_F64X4 (0 vfmadd, 0-ULP parity vs O0)
    # - pure scalar dot reduction is strictly rejected
    assert inspect.signature(compile_source).parameters["allow_fp_reassociation"].default is False
    assert inspect.signature(compile_sources).parameters["allow_fp_reassociation"].default is False
    comp_strict = compile_source(AVX2_KERNELS_S3, OptimizationLevel.O1)
    ir_strict, asm_strict_ir = comp_strict.require_ordinary_artifacts()
    asm_strict_text = X8664Backend.scientific()._generate_ffi(asm_strict_ir)

    assert "vmovupd" in asm_strict_text
    assert "vaddpd" in asm_strict_text
    assert "vsubpd" in asm_strict_text
    assert "vmulpd" in asm_strict_text
    assert "vdivpd" in asm_strict_text
    assert "vbroadcastsd" in asm_strict_text
    assert "vzeroupper" in asm_strict_text
    assert "xgetbv" in asm_strict_text
    assert "vfmadd" not in asm_strict_text

    o0_by_name = {fn.name: fn for fn in ir_o0.functions}
    _, rep_pure_strict = auto_vectorize_function(
        _fold_relational_memory_diamonds(o0_by_name["pure_dot_red"]),
        allow_fp_reassociation=False,
        enable_avx2=True,
    )
    assert rep_pure_strict.applied == 0
    assert "STRICT_FP_REDUCTION_REASSOCIATION_FORBIDDEN" in rep_pure_strict.reject_reasons

    # Reassociation mode (allow_fp_reassociation=True):
    # - compiler directly emits hardware vfmadd*pd and vectorizes pure_dot_red
    comp_fma = compile_source(
        AVX2_KERNELS_S3,
        OptimizationLevel.O1,
        allow_fp_reassociation=True,
    )
    ir_fma, asm_fma_ir = comp_fma.require_ordinary_artifacts()
    asm_fma_text = X8664Backend.scientific()._generate_ffi(asm_fma_ir)
    assert "vfmadd" in asm_fma_text
    for fn_name in ("mixed_multi_store_div_red", "pure_dot_red", "axpy_two_out"):
        fn = next(f for f in ir_fma.functions if f.name == fn_name)
        assert any(b.name.startswith("vec4_body_") for b in fn.blocks), f"{fn_name} missing vec4_body"

    lib_strict = _build_shared_lib(asm_strict_text, tmp_path, "avx2_strict")
    lib_fma = _build_shared_lib(asm_fma_text, tmp_path, "avx2_fma")
    D_PTR = ctypes.POINTER(ctypes.c_double)

    for lib in (lib_o0, lib_strict, lib_fma):
        lib.mixed_multi_store_div_red.argtypes = [
            D_PTR, ctypes.c_int64,
            D_PTR, ctypes.c_int64,
            D_PTR, ctypes.c_int64,
            D_PTR, ctypes.c_int64,
            D_PTR, ctypes.c_int64,
            ctypes.c_double, ctypes.c_int64,
        ]
        lib.mixed_multi_store_div_red.restype = ctypes.c_double
        lib.pure_dot_red.argtypes = [D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, ctypes.c_int64]
        lib.pure_dot_red.restype = ctypes.c_double
        lib.axpy_two_out.argtypes = [
            ctypes.c_double,
            D_PTR, ctypes.c_int64,
            D_PTR, ctypes.c_int64,
            D_PTR, ctypes.c_int64,
            ctypes.c_int64,
        ]
        lib.axpy_two_out.restype = ctypes.c_int64

    # Parity across zero, negative-bound, tail-only, and multi-vec4 sizes with exact slice lengths
    for n in (-3, 0, 1, 2, 3, 4, 5, 7, 13, 63):
        count = max(0, n)
        sz = max(1, count)
        a_l, b_l, c_l = _make_inputs(sz)
        a_arr = (ctypes.c_double * sz)(*a_l)
        b_arr = (ctypes.c_double * sz)(*b_l)
        c_arr = (ctypes.c_double * sz)(*c_l)
        q0, r0 = (ctypes.c_double * sz)(), (ctypes.c_double * sz)()
        q_s, r_s = (ctypes.c_double * sz)(), (ctypes.c_double * sz)()
        q_f, r_f = (ctypes.c_double * sz)(), (ctypes.c_double * sz)()

        acc_0 = lib_o0.mixed_multi_store_div_red(a_arr, count, b_arr, count, c_arr, count, q0, count, r0, count, 1.375, n)
        acc_s = lib_strict.mixed_multi_store_div_red(a_arr, count, b_arr, count, c_arr, count, q_s, count, r_s, count, 1.375, n)
        acc_f = lib_fma.mixed_multi_store_div_red(a_arr, count, b_arr, count, c_arr, count, q_f, count, r_f, count, 1.375, n)

        assert acc_s == acc_0
        for i in range(count):
            assert q_s[i] == q0[i]
            assert r_s[i] == r0[i]

        assert abs(acc_f - acc_0) < 1e-12
        for i in range(count):
            assert abs(q_f[i] - q0[i]) < 1e-13
            assert abs(r_f[i] - r0[i]) < 1e-13

        dot_0 = lib_o0.pure_dot_red(a_arr, count, b_arr, count, n)
        dot_s = lib_strict.pure_dot_red(a_arr, count, b_arr, count, n)
        dot_f = lib_fma.pure_dot_red(a_arr, count, b_arr, count, n)
        assert dot_s == dot_0
        assert abs(dot_f - dot_0) < 1e-12

    # IR emulator parity with VEC_*_F64X4 / VEC_FMA_F64X4 / VEC_ORDERED_ADD_F64X4
    a7, b7, c7 = _make_inputs(7)
    q_em_o0, r_em_o0 = [0.0] * 7, [0.0] * 7
    q_em_st, r_em_st = [0.0] * 7, [0.0] * 7
    q_em_fm, r_em_fm = [0.0] * 7, [0.0] * 7
    acc_em_o0 = execute_ir(ir_o0, entry="mixed_multi_store_div_red", arguments=[a7, b7, c7, q_em_o0, r_em_o0, 1.375, 7])
    acc_em_st = execute_ir(ir_strict, entry="mixed_multi_store_div_red", arguments=[a7, b7, c7, q_em_st, r_em_st, 1.375, 7])
    acc_em_fm = execute_ir(ir_fma, entry="mixed_multi_store_div_red", arguments=[a7, b7, c7, q_em_fm, r_em_fm, 1.375, 7])
    assert acc_em_st == acc_em_o0
    assert q_em_st == q_em_o0 and r_em_st == r_em_o0
    assert abs(acc_em_fm - acc_em_o0) < 1e-12
    for i in range(7):
        assert abs(q_em_fm[i] - q_em_o0[i]) < 1e-13
        assert abs(r_em_fm[i] - r_em_o0[i]) < 1e-13

    dot_em_o0 = execute_ir(ir_o0, entry="pure_dot_red", arguments=[a7, b7, 7])
    dot_em_fm = execute_ir(ir_fma, entry="pure_dot_red", arguments=[a7, b7, 7])
    assert abs(dot_em_fm - dot_em_o0) < 1e-12

    # Overlapping alias negative control: y overlaps x at +1 in axpy_two_out -> must preserve sequential O0 semantics
    for lib_target in (lib_strict, lib_fma):
        buf = (ctypes.c_double * 10)(*[float(i + 1) for i in range(10)])
        base = ctypes.addressof(buf)
        x_ptr = ctypes.cast(base, D_PTR)
        y_ptr = ctypes.cast(base + ctypes.sizeof(ctypes.c_double), D_PTR)
        z_buf = (ctypes.c_double * 8)()
        assert lib_target.axpy_two_out(2.0, x_ptr, 8, y_ptr, 8, z_buf, 8, 8) == 0

        buf_ref = (ctypes.c_double * 10)(*[float(i + 1) for i in range(10)])
        base_ref = ctypes.addressof(buf_ref)
        x_ref = ctypes.cast(base_ref, D_PTR)
        y_ref = ctypes.cast(base_ref + ctypes.sizeof(ctypes.c_double), D_PTR)
        z_ref = (ctypes.c_double * 8)()
        assert lib_o0.axpy_two_out(2.0, x_ref, 8, y_ref, 8, z_ref, 8, 8) == 0

        assert [buf[i] for i in range(10)] == [buf_ref[i] for i in range(10)]
        assert [z_buf[i] for i in range(8)] == [z_ref[i] for i in range(8)]

    # IEEE-754 special values parity
    sp_a = [float("nan"), float("inf"), float("-inf"), -0.0, 2.5, -3.5, 4.0]
    sp_b = [1.0, 2.0, -5.0, -0.0, -2.5, 3.5, 1.5]
    sp_c = [1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 4.0]
    n_sp = len(sp_a)
    qs, rs = (ctypes.c_double * n_sp)(), (ctypes.c_double * n_sp)()
    lib_strict.mixed_multi_store_div_red(
        (ctypes.c_double * n_sp)(*sp_a), n_sp,
        (ctypes.c_double * n_sp)(*sp_b), n_sp,
        (ctypes.c_double * n_sp)(*sp_c), n_sp,
        qs, n_sp, rs, n_sp, 2.0, n_sp,
    )
    assert math.isnan(qs[0])
    assert math.isinf(qs[1]) and qs[1] > 0
    assert math.isinf(qs[2]) and qs[2] < 0
    assert qs[3] == 0.0
    assert qs[4] == 5.0


def test_poisson_2d_csr_v4_simd_budget_and_gcc_parity(tmp_path: Path) -> None:
    NativeToolchain.detect()
    core_src = (REPO_ROOT / "examples/horizons_v3/s3_sci_core.s3").read_text(encoding="utf-8")
    app_src = (REPO_ROOT / "examples/horizons_v4/s3_sci_numerics_v5.s3").read_text(encoding="utf-8")

    # Compile strict IEEE-754 GCC -O3 reference once (disable FMA contraction so
    # GCC 15+ x86-64-v3 matches strict non-reassociated S3 bit-for-bit).
    c_path = tmp_path / "gcc_csr.c"
    gcc_so = tmp_path / "libgcc_csr.so"
    c_path.write_text(GCC_CSR_JACOBI_C, encoding="utf-8")
    subprocess.run(
        ["gcc", "-O3", "-ffp-contract=off", "-shared", "-fPIC", str(c_path), "-o", str(gcc_so)],
        check=True,
    )
    glib = ctypes.CDLL(str(gcc_so))
    I_PTR = ctypes.POINTER(ctypes.c_int64)
    D_PTR = ctypes.POINTER(ctypes.c_double)
    gfn = glib.gcc_cg_solve_csr_jacobi
    gfn.argtypes = [I_PTR, I_PTR] + [D_PTR] * 8 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, D_PTR]
    gfn.restype = ctypes.c_int64

    for allow_reassoc, expected_vec_count in ((False, 3), (True, 4)):
        comp = compile_sources(
            {"s3_sci_core.s3": core_src, "s3_sci_numerics_v5.s3": app_src},
            entry_module="s3_sci_numerics_v5",
            optimization=OptimizationLevel.O1,
            allow_fp_reassociation=allow_reassoc,
        )
        _, asm_prog = comp.require_ordinary_artifacts()
        chunk_asm_fn = next(fn for fn in asm_prog.functions if fn.name.endswith("cg_solve_csr_jacobi_chunk"))
        cost = evaluate_function_cost_model(chunk_asm_fn)
        assert cost.apply_hp02 is True
        assert cost.metrics["regs"] <= 512
        vec4_blocks = [b for b in chunk_asm_fn.blocks if b.label.startswith("vec4_body_")]
        assert len(vec4_blocks) == expected_vec_count

        backend = X8664Backend.scientific(max_instructions=SCIENTIFIC_MAX_INSTRUCTIONS)
        asm_text = backend._generate_ffi(asm_prog)
        if allow_reassoc:
            assert "vfmadd" in asm_text
        else:
            assert "vfmadd" not in asm_text

        stem = f"poisson_v4_{'fma' if allow_reassoc else 'strict'}"
        _build_shared_lib(asm_text, tmp_path, stem)
        so_path = tmp_path / f"{stem}.so"
        sig = [I_PTR, ctypes.c_int64] * 2 + [D_PTR, ctypes.c_int64] * 8 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, D_PTR, ctypes.c_int64]

        # The 50M budget lasts for a loaded image, so every full solve and
        # every chunk runs in its own private image with its own budget.
        def call_s3(symbol: str, *args: object) -> int:
            with private_ffi_image(so_path) as lib:
                fn = getattr(lib, f"__s3mod_s3_sci_numerics_v5__{symbol}")
                fn.argtypes = sig
                fn.restype = ctypes.c_int64
                return int(fn(*args))

        for grid, chunk_step, unchunked_ok in (
            (32, 100, True),
            (48, 50, True),
            (64, 50, False),
            (96, 25, False),
            (128, 20, False),
        ):
            n = grid * grid
            rp_l, ci_l, vl_l, b_l, _ = build_poisson2d(grid)
            rp = (ctypes.c_int64 * len(rp_l))(*rp_l)
            ci = (ctypes.c_int64 * len(ci_l))(*ci_l)
            vl = (ctypes.c_double * len(vl_l))(*vl_l)
            dg = (ctypes.c_double * n)(*([4.0] * n))
            b = (ctypes.c_double * n)(*b_l)

            gx, gr, gz, gp, gap = [(ctypes.c_double * n)() for _ in range(5)]
            gout = (ctypes.c_double * 1)()
            giters = gfn(rp, ci, vl, dg, b, gx, gr, gz, gp, gap, n, 1e-10, 5000, gout)

            # Un-chunked full solve within 50M budget for 32x32 and 48x48
            if unchunked_ok:
                fx, fr, fz, fp, fap = [(ctypes.c_double * n)() for _ in range(5)]
                fout = (ctypes.c_double * 1)()
                fiters = call_s3("cg_solve_csr_jacobi", rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), dg, n, b, n, fx, n, fr, n, fz, n, fp, n, fap, n, n, 1e-20, 5000, fout, 1)
                assert fiters == giters
                max_ferr = max(abs(fx[i] - gx[i]) for i in range(n))
                if not allow_reassoc:
                    assert max_ferr == 0.0
                else:
                    assert max_ferr < 1e-10

            # Chunked solve within unmodified 50M budget across 32x32..128x128
            sx, sr, sz, sp, sap = [(ctypes.c_double * n)() for _ in range(5)]
            state = (ctypes.c_double * 4)(0.0, 0.0, 0.0, 0.0)
            siters = 0
            while siters < 5000 and state[3] < 0.5:
                step = min(chunk_step, 5000 - siters)
                rc = call_s3("cg_solve_csr_jacobi_chunk", rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), dg, n, b, n, sx, n, sr, n, sz, n, sp, n, sap, n, n, 1e-20, step, state, 4)
                assert rc >= 0, f"S3 chunk failed rc={rc} grid={grid}"
                siters += rc
            assert siters == giters
            max_err = max(abs(sx[i] - gx[i]) for i in range(n))
            if not allow_reassoc:
                assert max_err == 0.0
            else:
                assert max_err < 1e-10
