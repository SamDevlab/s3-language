from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_workbench(exp: str, method: str | None, preset: str | None, out_dir: Path, cache_dir: Path) -> dict[str, dict]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "tools" / "s3_science.py"),
        "run",
        exp,
        "--out-dir",
        str(out_dir),
        "--cache-dir",
        str(cache_dir),
    ]
    if preset:
        cmd.extend(["--preset", preset])
    if method:
        cmd.extend(["--param", f"method={method}"])
    subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    return {
        "manifest": json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")),
        "metrics": json.loads((out_dir / "metrics.json").read_text(encoding="utf-8")),
        "validation": json.loads((out_dir / "validation.json").read_text(encoding="utf-8")),
    }


def test_scientific_labs_conservation_convergence_and_validation(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"

    # 1. Mechanics: conservative Verlet energy drift
    mech = _run_workbench("mechanics", "verlet", "conservative", tmp_path / "mech", cache_dir)
    assert mech["metrics"]["max_energy_drift"] < 1e-2
    assert mech["manifest"]["validation_status"] == "verified_conservative_energy"

    # 2. Diffusion (Materials): Crank-Nicolson stability on large_dt
    diff = _run_workbench("diffusion", "crank-nicolson", "large_dt", tmp_path / "diff", cache_dir)
    assert diff["metrics"]["max_abs_error_vs_exact"] < 5e-2

    # 3. Bio Reaction: reversible mass conservation + Validation Engine VALID
    react = _run_workbench("reaction", "rk4", "reversible", tmp_path / "react", cache_dir)
    assert react["metrics"]["max_mass_conservation_error"] < 1e-11
    assert react["validation"]["NUMERICAL_VALIDITY"] == "VALID"

    # 4. FEM: distributed load analytical parity + Validation Engine VALID
    fem = _run_workbench("fem", "thomas", "distributed", tmp_path / "fem", cache_dir)
    assert fem["metrics"]["max_abs_error_u"] < 1e-9
    assert fem["validation"]["NUMERICAL_VALIDITY"] == "VALID"
