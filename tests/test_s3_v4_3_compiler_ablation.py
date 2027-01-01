from __future__ import annotations

import ctypes
from pathlib import Path

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.cost_model import evaluate_function_cost_model
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def test_cost_model_v4_3_spill_gate_and_semantic_parity(tmp_path: Path) -> None:
    src = (Path(__file__).resolve().parents[1] / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3").read_text(
        encoding="utf-8"
    )
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    decisions = {fn.name: evaluate_function_cost_model(fn) for fn in ap.functions if not fn.external and fn.name != "main"}

    # High-spill functions (cg_solve_csr_jacobi_chunk) keep HP-02 scalar promotion active
    # while gating off HP-03 loop versioning and HP-10 under spill pressure (> 16 spills).
    assert decisions["cg_solve_csr_jacobi_chunk"].metrics["spills"] > 16
    assert decisions["cg_solve_csr_jacobi_chunk"].apply_hp02 is True
    assert decisions["cg_solve_csr_jacobi_chunk"].apply_hp03 is False
    assert decisions["cg_solve_csr_jacobi_chunk"].apply_hp10 is False
    # Improved V4 register allocation drops cg_solve_dense below 16 spills while keeping HP-02 active.
    assert decisions["cg_solve_dense"].metrics["spills"] <= 16
    assert decisions["cg_solve_dense"].apply_hp02 is True
    assert decisions["cg_solve_dense"].apply_hp03 is False
    # Zero-spill function (simpson_integrate) keeps HP-02 + HP-03 active
    assert decisions["simpson_integrate"].metrics["spills"] == 0
    assert decisions["simpson_integrate"].apply_hp02 is True
    assert decisions["simpson_integrate"].apply_hp03 is True

    # Semantic parity between selective_hp_cost_model=False and True
    tc = NativeToolchain.detect()
    if tc is None:
        return
    outs = []
    for sel in (False, True):
        asm = X8664Backend(register_allocation=True, selective_hp_cost_model=sel)._generate_ffi(ap)
        so = tc.build_shared(asm, tmp_path / f"parity_{int(sel)}.so")
        lib = ctypes.CDLL(str(so))
        lib.simpson_integrate.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
        lib.simpson_integrate.restype = ctypes.c_double
        ys = (ctypes.c_double * 21)(*[(i * 0.1) ** 3 for i in range(21)])
        outs.append(lib.simpson_integrate(ys, 21, 21, 0.1))
    assert abs(outs[0] - outs[1]) < 1e-12

