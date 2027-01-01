"""V4.6 Workbench Poisson 2D sparse CG parity and bundle validation test."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_workbench_v4_6_poisson2d_grid10x10_bundle(tmp_path: Path) -> None:
    out_dir = tmp_path / "poisson2d_bundle"
    cache_dir = tmp_path / "cache"
    script = REPO_ROOT / "tools" / "s3_science.py"

    run_res = subprocess.run(
        [
            sys.executable,
            str(script),
            "run",
            "poisson2d",
            "--preset",
            "grid10x10",
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(run_res.stdout)
    assert payload["validation"] == "verified_analytical_parity"
    assert payload["metrics"]["n_unknowns"] == 100
    assert payload["metrics"]["max_abs_error"] < 1e-6

    val_payload = json.loads((out_dir / "validation.json").read_text(encoding="utf-8"))
    assert val_payload["NUMERICAL_VALIDITY"] == "VALID"
    assert (out_dir / "report.html").is_file()
    assert (out_dir / "results.csv").is_file()
