"""Tests for S3 V4.8 LICM (V47-PLAN-COMP-LICM-01) and SSE2 SIMD prototype with scalar fallback."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bootstrap.s3.assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyOpcode,
    AssemblyParameter,
    AssemblyType,
)
from bootstrap.s3.backends.x86_64.licm import hoist_loop_invariants_in_function
from labs.compiler_research.backends.x86_64.simd_features import (
    compile_sse2_simd_lib,
    detect_cpu_features,
    scalar_axpy_f64,
    scalar_dot_f64,
)
from tools.s3_science import EXPERIMENTS, _run_s3_kernel


def _sample_loop_fn(with_unsafe_ops: bool = False) -> AssemblyFunction:
    # r0: loop counter init, r1: limit, r2: const 1 (invariant), r3: ptr, r4: loaded/div result, r5: cond
    header_insns = [
        AssemblyInstruction(AssemblyOpcode.TCONST, (2,), immediate=1),
        AssemblyInstruction(AssemblyOpcode.TADD, (6, 2, 2)),
    ]
    if with_unsafe_ops:
        header_insns.extend([
            AssemblyInstruction(AssemblyOpcode.TLOAD, (4, 3)),
            AssemblyInstruction(AssemblyOpcode.TDIV, (7, 6, 2)),
        ])
    header_insns.extend([
        AssemblyInstruction(AssemblyOpcode.TREL, (5, 0, 1), immediate=3),
        AssemblyInstruction(AssemblyOpcode.TBR3, (5,), labels=("body", "exit", "exit")),
    ])
    return AssemblyFunction(
        name="loop_fn",
        return_type=AssemblyType.I64,
        parameters=(
            AssemblyParameter(0, AssemblyType.I64),
            AssemblyParameter(1, AssemblyType.I64),
            AssemblyParameter(3, AssemblyType.I64),
        ),
        register_types=(
            (0, AssemblyType.I64),
            (1, AssemblyType.I64),
            (2, AssemblyType.I64),
            (3, AssemblyType.I64),
            (4, AssemblyType.I64),
            (5, AssemblyType.TRIT),
            (6, AssemblyType.I64),
            (7, AssemblyType.I64),
        ),
        blocks=(
            AssemblyBlock("entry", (AssemblyInstruction(AssemblyOpcode.TJMP, labels=("header",)),)),
            AssemblyBlock("header", tuple(header_insns)),
            AssemblyBlock("body", (AssemblyInstruction(AssemblyOpcode.TJMP, labels=("header",)),)),
            AssemblyBlock("exit", (AssemblyInstruction(AssemblyOpcode.TRET, (0,)),)),
        ),
    )


def test_licm_hoists_pure_invariants_into_preheader() -> None:
    fn = _sample_loop_fn(with_unsafe_ops=False)
    updated, count = hoist_loop_invariants_in_function(fn)
    assert count == 2
    entry_opcodes = [ins.opcode for ins in updated.blocks[0].instructions]
    header_opcodes = [ins.opcode for ins in updated.blocks[1].instructions]
    assert AssemblyOpcode.TCONST in entry_opcodes
    assert AssemblyOpcode.TADD in entry_opcodes
    assert AssemblyOpcode.TCONST not in header_opcodes
    assert AssemblyOpcode.TADD not in header_opcodes


def test_licm_never_hoists_loads_or_divs() -> None:
    fn = _sample_loop_fn(with_unsafe_ops=True)
    updated, count = hoist_loop_invariants_in_function(fn)
    assert count == 2  # Only TCONST and TADD; TLOAD and TDIV stay in header
    header_opcodes = [ins.opcode for ins in updated.blocks[1].instructions]
    assert AssemblyOpcode.TLOAD in header_opcodes
    assert AssemblyOpcode.TDIV in header_opcodes


def test_cpu_feature_detection_and_sse2_dot_axpy(tmp_path: Path) -> None:
    feats = detect_cpu_features()
    assert isinstance(feats, dict)
    assert feats["sse2"] is True

    so_path, _ = compile_sse2_simd_lib(tmp_path / "s3_simd.so")
    lib = ctypes.CDLL(str(so_path))
    D_PTR = ctypes.POINTER(ctypes.c_double)
    lib.s3_simd_dot_f64.argtypes = [D_PTR, D_PTR, ctypes.c_int64]
    lib.s3_simd_dot_f64.restype = ctypes.c_double
    lib.s3_simd_axpy_f64.argtypes = [ctypes.c_double, D_PTR, D_PTR, ctypes.c_int64]
    lib.s3_simd_axpy_f64.restype = None

    for n in (0, 1, 2, 7, 17, 128):
        a = [float(i + 1) * 0.5 for i in range(n)]
        b = [float(n - i) * 0.25 for i in range(n)]
        ca = (ctypes.c_double * max(1, n))(*a) if n else (ctypes.c_double * 1)()
        cb = (ctypes.c_double * max(1, n))(*b) if n else (ctypes.c_double * 1)()
        got_dot = lib.s3_simd_dot_f64(ca, cb, n)
        exp_dot = scalar_dot_f64(a, b)
        assert abs(got_dot - exp_dot) < 1e-11

        cy = (ctypes.c_double * max(1, n))(*b) if n else (ctypes.c_double * 1)()
        lib.s3_simd_axpy_f64(2.5, ca, cy, n)
        exp_y = scalar_axpy_f64(2.5, a, b)
        for i in range(n):
            assert abs(cy[i] - exp_y[i]) < 1e-12


def test_simd_scalar_fallback_when_sse2_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "labs.compiler_research.backends.x86_64.simd_features.detect_cpu_features",
        lambda: {"sse2": False, "sse4_1": False, "sse4_2": False, "avx": False, "avx2": False, "fma": False},
    )
    with pytest.raises(RuntimeError, match="scalar fallback"):
        compile_sse2_simd_lib(tmp_path / "nope.so")


def test_workbench_poisson2d_grid20x20(tmp_path: Path) -> None:
    assert "grid20x20" in EXPERIMENTS["poisson2d"]["presets"]
    params = dict(EXPERIMENTS["poisson2d"]["presets"]["grid20x20"])
    res = _run_s3_kernel("poisson2d", params, cache_dir=tmp_path / "cache")
    assert res["validation"] == "verified_analytical_parity"
    assert res["metrics"]["n_unknowns"] == 400
    assert res["metrics"]["max_abs_error"] < 1e-6
