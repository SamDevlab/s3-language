"""Tests for S3 V4.9 F64 codegen profile, native SIMD benchmark, 24x24/32x32 chunked Poisson, and Workbench V5.9."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.numerics_v4_9_study import (
    benchmark_poisson2d_large_chunked,
    benchmark_s3_simd_vs_scalar_vs_gcc,
    profile_f64_codegen,
)
from tools.s3_science import EXPERIMENTS, _run_s3_kernel


def test_workbench_poisson2d_presets_24x24_and_32x32(tmp_path: Path) -> None:
    assert "grid24x24" in EXPERIMENTS["poisson2d"]["presets"]
    assert "grid32x32" in EXPERIMENTS["poisson2d"]["presets"]
    for preset in ("grid24x24", "grid32x32"):
        params = dict(EXPERIMENTS["poisson2d"]["presets"][preset])
        res = _run_s3_kernel("poisson2d", params, cache_dir=tmp_path / "cache")
        assert res["validation"] == "verified_analytical_parity"
        assert res["metrics"]["n_unknowns"] == params["grid"] ** 2
        assert res["metrics"]["max_abs_error"] < 1e-10


def test_poisson2d_large_chunked_gcc_parity() -> None:
    records = benchmark_poisson2d_large_chunked(grids=(16, 24, 32), tol=1e-12, max_iter=2500, chunk_iter=50)
    assert len(records) == 3
    for rec in records:
        assert rec["s3_iters"] == rec["gcc_iters"]
        assert rec["s3_max_err_vs_true"] < 1e-10
        assert rec["s3_max_err_vs_gcc"] < 1e-10


def test_s3_native_simd_benchmark_and_f64_profile() -> None:
    profile = profile_f64_codegen()
    assert profile["O1_ra"]["total_asm_lines"] < profile["O0_no_ra"]["total_asm_lines"]
    simd_recs = benchmark_s3_simd_vs_scalar_vs_gcc(sizes=(256, 1024), repeats=3)
    assert len(simd_recs) == 2
    for rec in simd_recs:
        assert rec["s3_simd_origin"] == "S3_COMPILER_GENERATED"
        assert rec["gcc_origin"] == "GCC_GENERATED"
        assert rec["simd_vs_scalar_speedup"] > 2.0
        assert rec["max_abs_diff_vs_gcc"] < 1e-9

