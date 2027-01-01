"""S3 Scientific Horizons V4: Workbench CLI & 5 V2 Scientific Applications tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import s3_science


def test_workbench_list_and_all_five_v2_apps(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    assert s3_science.main(["list"]) == 0

    # 1. Mechanics V2: RK4 vs Verlet + cache hit on second run
    mech_dir = tmp_path / "mech_cmp"
    assert s3_science.main(
        [
            "compare", "mechanics",
            "--methods", "rk4,verlet",
            "--preset", "conservative",
            "--param", "steps=200",
            "--out-dir", str(mech_dir),
            "--cache-dir", str(cache_dir),
        ]
    ) == 0
    for fn in ("manifest.json", "parameters.json", "results.csv", "results.json", "metrics.json", "provenance.json", "report.html", "zettel_proposal.md"):
        assert (mech_dir / fn).exists(), f"missing {fn}"
    m_manifest = json.loads((mech_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m_manifest["cache_hit"] is True
    assert "<svg" in (mech_dir / "report.html").read_text(encoding="utf-8")

    # Second run must hit cache
    mech_dir2 = tmp_path / "mech_run2"
    assert s3_science.main(
        [
            "run", "mechanics",
            "--preset", "damped_forced",
            "--param", "steps=100",
            "--out-dir", str(mech_dir2),
            "--cache-dir", str(cache_dir),
        ]
    ) == 0
    assert json.loads((mech_dir2 / "manifest.json").read_text(encoding="utf-8"))["cache_hit"] is True

    # 2. Materials Diffusion V2: FTCS vs Crank-Nicolson (check both methods' parity)
    diff_dir = tmp_path / "diff_cmp"
    assert s3_science.main(
        [
            "compare", "diffusion",
            "--methods", "ftcs,crank-nicolson",
            "--preset", "standard",
            "--param", "steps=50",
            "--out-dir", str(diff_dir),
            "--cache-dir", str(cache_dir),
        ]
    ) == 0
    diff_metrics = json.loads((diff_dir / "metrics.json").read_text(encoding="utf-8"))
    assert diff_metrics["max_abs_error_vs_exact"] < 1e-3

    diff_ftcs_dir = tmp_path / "diff_ftcs"
    assert s3_science.main(
        [
            "run", "diffusion",
            "--preset", "standard",
            "--param", "method=ftcs",
            "--param", "steps=50",
            "--out-dir", str(diff_ftcs_dir),
            "--cache-dir", str(cache_dir),
        ]
    ) == 0
    assert json.loads((diff_ftcs_dir / "metrics.json").read_text(encoding="utf-8"))["max_abs_error_vs_exact"] < 1e-3

    # 3. Bio Reaction V2: Euler vs RK4
    rxn_dir = tmp_path / "rxn_cmp"
    assert s3_science.main(
        [
            "compare", "reaction",
            "--methods", "euler,rk4",
            "--preset", "reversible",
            "--param", "steps=100",
            "--out-dir", str(rxn_dir),
            "--cache-dir", str(cache_dir),
        ]
    ) == 0
    rxn_metrics = json.loads((rxn_dir / "metrics.json").read_text(encoding="utf-8"))
    assert rxn_metrics["max_mass_conservation_error"] < 1e-12

    # 4. Biomechanics V2
    bio_dir = tmp_path / "bio_run"
    assert s3_science.main(
        [
            "run", "biomechanics",
            "--preset", "standard",
            "--param", "steps=100",
            "--out-dir", str(bio_dir),
            "--cache-dir", str(cache_dir),
        ]
    ) == 0
    assert "non_clinical" in json.loads((bio_dir / "manifest.json").read_text(encoding="utf-8"))["validation_status"]

    # 5. Structural FEM V2: tip_load and distributed
    fem_dir = tmp_path / "fem_run"
    assert s3_science.main(
        [
            "run", "fem",
            "--preset", "distributed",
            "--param", "nelem=12",
            "--out-dir", str(fem_dir),
            "--cache-dir", str(cache_dir),
        ]
    ) == 0
    fem_metrics = json.loads((fem_dir / "metrics.json").read_text(encoding="utf-8"))
    assert fem_metrics["max_abs_error_u"] < 1e-12


def test_workbench_templates_batch_and_csv_ingest(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"

    # Template scaffolding + compile check
    custom_dir = tmp_path / "custom"
    assert s3_science.main(["new-experiment", "my_osc", "--template", "ode", "--out-dir", str(custom_dir)]) == 0
    tpl_file = custom_dir / "my_osc.s3"
    assert tpl_file.exists()
    so, hit, _ = s3_science._compile_cached_so(tpl_file, "my_osc", cache_dir=cache_dir)
    assert so.exists() and hit is False

    # Batch sweep with 1 valid + 1 intentionally unstable FTCS run (isolated failure)
    sweep_file = tmp_path / "sweep.json"
    sweep_file.write_text(
        json.dumps(
            {
                "experiment": "diffusion",
                "preset": "standard",
                "runs": [
                    {"method": "crank-nicolson", "dt": 0.01, "steps": 10},
                    {"method": "ftcs", "dt": 0.01, "steps": 10},
                ],
            }
        ),
        encoding="utf-8",
    )
    batch_dir = tmp_path / "batch_out"
    assert s3_science.main(["batch", str(sweep_file), "--out-dir", str(batch_dir), "--cache-dir", str(cache_dir)]) == 0
    summary = json.loads((batch_dir / "batch_summary.json").read_text(encoding="utf-8"))
    assert summary[0]["status"] == "ok"
    assert summary[1]["status"] == "failed"

    # CSV ingest
    csv_in = tmp_path / "obs.csv"
    csv_in.write_text("t,x1\n0.0,1.0\n0.005,0.99\n0.010,0.98\n", encoding="utf-8")
    ing_dir = tmp_path / "ingest_out"
    assert s3_science.main(["ingest-csv", str(csv_in), "--experiment", "mechanics", "--out-dir", str(ing_dir), "--cache-dir", str(cache_dir)]) == 0
    assert (ing_dir / "results.csv").exists()
