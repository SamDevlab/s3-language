from __future__ import annotations

import ctypes
import textwrap
from pathlib import Path

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.allocation import analyze_allocation
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def test_loop_weighted_regalloc_reduces_csr_cg_spills_and_preserves_correctness(tmp_path: Path) -> None:
    src = (Path(__file__).resolve().parents[1] / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3").read_text(
        encoding="utf-8"
    )
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    fn = next(f for f in ap.functions if f.name == "cg_solve_csr")
    plan = analyze_allocation(fn)
    assert len(plan.stack_resident_registers) <= 40

    tc = NativeToolchain.detect()
    if tc is None:
        return
    asm = X8664Backend(register_allocation=True, selective_hp_cost_model=True)._generate_ffi(ap)
    lib = ctypes.CDLL(str(tc.build_shared(asm, tmp_path / "numerics_regalloc.so")))
    i_ptr = ctypes.POINTER(ctypes.c_int64)
    d_ptr = ctypes.POINTER(ctypes.c_double)
    lib.cg_solve_csr.argtypes = [i_ptr, ctypes.c_int64] * 2 + [d_ptr, ctypes.c_int64] * 6 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
    lib.cg_solve_csr.restype = ctypes.c_int64

    n = 8
    row_ptr = (ctypes.c_int64 * (n + 1))(*range(n + 1))
    col_idx = (ctypes.c_int64 * n)(*range(n))
    vals = (ctypes.c_double * n)(*([2.0] * n))
    b = (ctypes.c_double * n)(*([4.0] * n))
    x = (ctypes.c_double * n)(*([0.0] * n))
    r, p, ap_buf = [(ctypes.c_double * n)() for _ in range(3)]
    iters = lib.cg_solve_csr(row_ptr, n + 1, col_idx, n, vals, n, b, n, x, n, r, n, p, n, ap_buf, n, n, 1e-10, 50)
    assert iters >= 1
    for idx in range(n):
        assert abs(x[idx] - 2.0) < 1e-8


def test_large_array_copy_rep_stosb_preserves_scratch_operands_at_runtime(tmp_path: Path) -> None:
    src = textwrap.dedent("""
        fn copy9(values: tryte[9]) -> tryte[9]:
            return values

        fn main() -> tryte:
            source: tryte[9] = [1, 2, 3, 4, 5, 6, 7, 8, 9]
            copied: tryte[9] = copy9(source)
            return copied[0] + copied[1] + copied[2] + copied[3] + copied[4] + copied[5] + copied[6] + copied[7] + copied[8]
    """)
    tc = NativeToolchain.detect()
    if tc is None:
        return
    program = compile_source(src, OptimizationLevel.O1).assembly
    asm = X8664Backend(register_allocation=True).generate(program)
    exe = tc.build(asm, tmp_path / "copy9_test")
    result = tc.run(exe)
    assert result.returncode == 0
    assert "program returned: 45" in result.stdout


