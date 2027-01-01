from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.s3_science import main as science_main


def test_workbench_compare_preserves_per_method_bundles_and_overlay_svg(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "cmp_mechanics"
    cache_dir = tmp_path / "cache"
    rc = science_main(
        [
            "compare",
            "mechanics",
            "--methods",
            "verlet,rk4",
            "--param",
            "steps=40",
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
        ]
    )
    assert rc == 0
    capsys.readouterr()

    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "comparison.json").is_file()
    assert (out_dir / "comparison.csv").is_file()
    assert (out_dir / "report.html").is_file()

    for m in ("verlet", "rk4"):
        sub = out_dir / m
        assert (sub / "results.csv").is_file()
        assert (sub / "metrics.json").is_file()
        assert (sub / "provenance.json").is_file()
        assert (sub / "manifest.json").is_file()

    html = (out_dir / "report.html").read_text(encoding="utf-8")
    assert html.count("<polyline") >= 2
    assert "verlet" in html and "rk4" in html


def test_workbench_ingest_csv_valid_and_invalid(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cache_dir = tmp_path / "cache"
    csv_ok = tmp_path / "obs_ms.csv"
    with csv_ok.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_ms", "pos_cm"])
        for i in range(11):
            w.writerow([i * 100.0, 100.0 * (1.0 - 0.05 * i)])

    out_dir = tmp_path / "ingest_ok"
    rc = science_main(
        [
            "ingest-csv",
            str(csv_ok),
            "--experiment",
            "mechanics",
            "--x-col",
            "time_ms",
            "--y-col",
            "pos_cm",
            "--sim-col",
            "x1",
            "--x-scale",
            "0.001",
            "--y-scale",
            "0.01",
            "--dataset-origin",
            "synthetic_dataset",
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
        ]
    )
    assert rc == 0
    capsys.readouterr()

    res_csv = out_dir / "comparison_residuals.csv"
    assert res_csv.is_file()
    with res_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 11
    assert set(rows[0].keys()) == {"t", "x_observado", "x_simulado", "residuo"}

    ing_metrics = json.loads((out_dir / "ingestion_metrics.json").read_text(encoding="utf-8"))
    assert ing_metrics["n_points"] == 11
    assert ing_metrics["rmse"] >= 0.0
    prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["dataset_origin"] == "synthetic_dataset"

    # Reject NaN
    csv_nan = tmp_path / "obs_nan.csv"
    csv_nan.write_text("t,x\n0.0,1.0\n0.1,nan\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="Non-finite"):
        science_main(["ingest-csv", str(csv_nan), "--out-dir", str(tmp_path / "bad1"), "--cache-dir", str(cache_dir)])

    # Reject non-monotonic time
    csv_nonmono = tmp_path / "obs_nonmono.csv"
    csv_nonmono.write_text("t,x\n0.0,1.0\n0.2,0.9\n0.1,0.8\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="strictly increasing"):
        science_main(["ingest-csv", str(csv_nonmono), "--out-dir", str(tmp_path / "bad2"), "--cache-dir", str(cache_dir)])


def test_workbench_batch_v2_grid_incremental_and_isolated_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    sweep_too_big = tmp_path / "too_big.json"
    sweep_too_big.write_text(
        json.dumps({"experiment": "mechanics", "grid": {"methods": ["verlet", "rk4"], "steps": [10, 20, 30]}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="--max-runs"):
        science_main(["batch", str(sweep_too_big), "--max-runs", "4", "--cache-dir", str(cache_dir)])

    sweep = tmp_path / "sweep.json"
    sweep.write_text(
        json.dumps(
            {
                "experiment": "mechanics",
                "runs": [
                    {"method": "verlet", "steps": 20},
                    {"method": "nonexistent_method", "steps": 20},
                    {"method": "rk4", "steps": 20},
                ],
            }
        ),
        encoding="utf-8",
    )
    batch_dir = tmp_path / "batch_out"
    rc = science_main(["batch", str(sweep), "--out-dir", str(batch_dir), "--cache-dir", str(cache_dir)])
    assert rc == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["total"] == 3
    assert out1["ok"] == 2
    assert out1["failed"] == 1
    assert (batch_dir / "batch_summary.csv").is_file()

    # Incremental re-run caches the 2 ok runs
    rc2 = science_main(
        ["batch", str(sweep), "--out-dir", str(batch_dir), "--incremental", "--cache-dir", str(cache_dir)]
    )
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["cached"] == 2
    assert out2["failed"] == 1


def test_workbench_reproduce_and_new_experiment_v2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    run_dir = tmp_path / "run_ode"
    assert (
        science_main(
            ["run", "mechanics", "--param", "steps=25", "--out-dir", str(run_dir), "--cache-dir", str(cache_dir)]
        )
        == 0
    )
    capsys.readouterr()

    assert science_main(["reproduce", str(run_dir), "--cache-dir", str(cache_dir)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "reproduced_exact"
    assert receipt["sha256_match"] is True
    assert (run_dir / "reproduction_receipt.json").is_file()

    scaffold_dir = tmp_path / "custom_exp"
    assert (
        science_main(
            ["new-experiment", "wave_demo", "--template", "ode", "--out-dir", str(scaffold_dir)]
        )
        == 0
    )
    info = json.loads(capsys.readouterr().out)
    assert Path(info["created"]).is_file()
    assert Path(info["config"]).is_file()
    assert Path(info["test"]).is_file()
    assert Path(info["workbench_entry"]).is_file()

    # Run the generated pytest file
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", info["test"]],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
