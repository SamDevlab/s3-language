"""Tests for S3 V5.0 scientific numerics (40x40, 48x48 Poisson) and Workbench V6.0."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools.numerics_v4_9_study import benchmark_poisson2d_large_chunked


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKBENCH = REPO_ROOT / "tools" / "s3_science.py"


def test_workbench_v6_poisson2d_presets_40x40_and_48x48(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    for preset, expected_grid, expected_n in (("grid40x40", 40, 1600), ("grid48x48", 48, 2304)):
        out_dir = tmp_path / f"bundle_{preset}"
        subprocess.run(
            [
                sys.executable,
                str(WORKBENCH),
                "run",
                "poisson2d",
                "--preset",
                preset,
                "--out-dir",
                str(out_dir),
                "--cache-dir",
                str(cache_dir),
            ],
            check=True,
        )
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        assert manifest["workbench_version"] == "6.0"
        assert manifest["compiler_profile"]["autovectorize_sse2"] is True
        assert manifest["compiler_profile"]["f64_xmm_regalloc"] is True
        assert manifest["validation_status"] == "verified_analytical_parity"
        assert metrics["grid"] == expected_grid
        assert metrics["n_unknowns"] == expected_n
        assert metrics["cg_iters"] > 0
        assert metrics["max_abs_error"] < 1e-10


def test_poisson2d_40x40_and_48x48_match_gcc_oracle() -> None:
    records = benchmark_poisson2d_large_chunked(grids=(40, 48), tol=1e-12, max_iter=4500, chunk_iter=50)
    assert len(records) == 2
    for rec in records:
        assert rec["s3_iters"] == rec["gcc_iters"]
        assert rec["s3_max_err_vs_true"] < 1e-10
        assert rec["s3_max_err_vs_gcc"] < 1e-12

