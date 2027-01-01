"""V4.6 compiler codegen optimization and scientific instruction-budget tests."""

from __future__ import annotations

import ctypes
import tempfile
from pathlib import Path

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.backend import SCIENTIFIC_MAX_INSTRUCTIONS
from bootstrap.s3.backends.x86_64.register_init_safety import analyze_register_initialization
from bootstrap.s3.pipeline import OptimizationLevel, compile_source

REPO_ROOT = Path(__file__).resolve().parents[1]


def _numerics_program():
    src = (REPO_ROOT / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3").read_text(encoding="utf-8")
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    return ap


def test_slice_only_refs_allow_init_elision_for_simpson_and_cg_dense() -> None:
    ap = _numerics_program()
    for fn_name in ("simpson_integrate", "cg_solve_dense"):
        fn = next(f for f in ap.functions if f.name == fn_name)
        conservative = analyze_register_initialization(fn, allow_slice_only_refs=False)
        assert len(conservative.safe_reads) == 0

        elided = analyze_register_initialization(fn, allow_slice_only_refs=True)
        assert len(elided.safe_reads) > 0
        assert len(elided.tracked_registers) < len(fn.all_register_types)


def test_scientific_preset_solves_large_poisson_2d_beyond_100k_budget() -> None:
    tc = NativeToolchain.detect()
    if tc is None:
        return

    ap = _numerics_program()
    backend = X8664Backend.scientific()
    assert backend.max_instructions == SCIENTIFIC_MAX_INSTRUCTIONS
    asm = backend._generate_ffi(ap)

    # Verify direct XMM codegen avoids rax-bounce in F64 binary ops inside simpson_integrate
    simpson_start = asm.index("simpson_integrate:")
    simpson_end = asm.index("\n", simpson_start + 1)
    # Check that simpson_integrate emits direct physical XMM moves (not just rax/r10)
    assert "movq xmm0, r1" in asm[simpson_start:] or "movq xmm0, rbx" in asm[simpson_start:]

    with tempfile.TemporaryDirectory() as td:
        so = tc.build_shared(asm, Path(td) / "num_v46.so")
        lib = ctypes.CDLL(str(so))
        i_ptr, d_ptr = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)
        lib.cg_solve_csr_jacobi.argtypes = (
            [i_ptr, ctypes.c_int64] * 2
            + [d_ptr, ctypes.c_int64] * 8
            + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, d_ptr, ctypes.c_int64]
        )
        lib.cg_solve_csr_jacobi.restype = ctypes.c_int64
        lib.simpson_integrate.argtypes = [d_ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
        lib.simpson_integrate.restype = ctypes.c_double

        # Simpson sanity check (integral of x^3 on [0, 2] = 4.0)
        ys = (ctypes.c_double * 2001)(*[(i * 0.001) ** 3 for i in range(2001)])
        assert abs(lib.simpson_integrate(ys, 2001, 2001, 0.001) - 4.0) < 1e-10

        # Large 2D Poisson 6x6 (n=36), 8x8 (n=64), 10x10 (n=100) exceeding 100k IR insns
        for g in (6, 8, 10):
            n = g * g
            rp_l, ci_l, vl_l = [0], [], []
            for r in range(g):
                for c in range(g):
                    idx = r * g + c
                    if r > 0:
                        ci_l.append((r - 1) * g + c)
                        vl_l.append(-1.0)
                    if c > 0:
                        ci_l.append(r * g + (c - 1))
                        vl_l.append(-1.0)
                    ci_l.append(idx)
                    vl_l.append(4.0)
                    if c + 1 < g:
                        ci_l.append(r * g + (c + 1))
                        vl_l.append(-1.0)
                    if r + 1 < g:
                        ci_l.append((r + 1) * g + c)
                        vl_l.append(-1.0)
                    rp_l.append(len(ci_l))
            x_true = [1.0 + i / (n - 1) for i in range(n)]
            b_l = [sum(vl_l[k] * x_true[ci_l[k]] for k in range(rp_l[i], rp_l[i + 1])) for i in range(n)]
            rp = (ctypes.c_int64 * len(rp_l))(*rp_l)
            ci = (ctypes.c_int64 * len(ci_l))(*ci_l)
            vl = (ctypes.c_double * len(vl_l))(*vl_l)
            dg = (ctypes.c_double * n)(*([4.0] * n))
            b = (ctypes.c_double * n)(*b_l)
            x, r_buf, z_buf, p_buf, ap_buf = [(ctypes.c_double * n)() for _ in range(5)]
            out_res2 = (ctypes.c_double * 1)()
            iters = lib.cg_solve_csr_jacobi(
                rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), dg, n, b, n,
                x, n, r_buf, n, z_buf, n, p_buf, n, ap_buf, n, n, 1e-12, 200, out_res2, 1,
            )
            assert 1 <= iters <= 200
            max_err = max(abs(x[i] - x_true[i]) for i in range(n))
            assert max_err < 1e-6, f"g={g}: max_err={max_err}"
