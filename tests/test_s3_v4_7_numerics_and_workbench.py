"""Tests for S3 V4.7 large 2D Poisson oracles (12x12, 16x16) and Workbench V5.7."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.numerics_oracle_v4_7 import run_oracle_study
from tools.s3_science import EXPERIMENTS, _run_s3_kernel


def test_poisson2d_large_grids_oracle_parity() -> None:
    records = run_oracle_study(grids=(6, 12, 16), tol=1e-14, max_iter=800)
    assert len(records) == 3
    for rec in records:
        assert rec["s3_iters"] > 0
        assert rec["gcc_iters"] > 0
        assert rec["s3_max_err_vs_true"] < 1e-7
        assert rec["s3_max_err_vs_gcc"] < 1e-7
        assert rec["s3_max_err_vs_oracle"] < 1e-7


def test_workbench_poisson2d_presets_12x12_and_16x16(tmp_path: Path) -> None:
    assert "grid12x12" in EXPERIMENTS["poisson2d"]["presets"]
    assert "grid16x16" in EXPERIMENTS["poisson2d"]["presets"]
    for preset in ("grid12x12", "grid16x16"):
        params = dict(EXPERIMENTS["poisson2d"]["presets"][preset])
        res = _run_s3_kernel("poisson2d", params, cache_dir=tmp_path / "cache")
        assert res["validation"] == "verified_analytical_parity"
        assert res["metrics"]["n_unknowns"] == params["grid"] ** 2
        assert res["metrics"]["max_abs_error"] < 1e-6


def test_workbench_batch_poisson2d_sweep(tmp_path: Path) -> None:
    sweep_file = tmp_path / "sweep.json"
    sweep_file.write_text(
        json.dumps({
            "experiment": "poisson2d",
            "preset": "grid6x6",
            "grid": {"grid": [6, 12]},
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "batch_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools/s3_science.py"),
            "batch",
            str(sweep_file),
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["total"] == 2
    assert summary["ok"] == 2
    assert summary["failed"] == 0
    assert (out_dir / "batch_summary.csv").is_file()
