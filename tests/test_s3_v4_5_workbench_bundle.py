from __future__ import annotations

import os
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_workbench_v5_5_run_bundle_validation_and_reproduce(tmp_path: Path) -> None:
    out_dir = tmp_path / "fem_bundle"
    cache_dir = tmp_path / "cache"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "s3_science.py"),
            "run",
            "fem",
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
    assert out_dir.is_dir()
    for fname in ("manifest.json", "parameters.json", "results.json", "validation.json", "benchmark.json", "provenance.json"):
        assert (out_dir / fname).is_file(), f"missing {fname}"

    validation = json.loads((out_dir / "validation.json").read_text(encoding="utf-8"))
    assert validation["NUMERICAL_VALIDITY"] == "VALID"
    assert validation["DATA_INTEGRITY"] in ("PASS", "VALID")
    assert validation["benchmark_eligible"] is True
    # The external validator lives in a sibling S3-Benchmarks checkout (or at
    # S3_VALIDATION_ENGINE_CLI). Without it, tools/s3_science.py uses its
    # documented built-in fallback, which must still validate the run.
    cli_override = os.environ.get("S3_VALIDATION_ENGINE_CLI")
    cli_path = Path(cli_override) if cli_override else (
        REPO_ROOT.parent / "S3-Benchmarks" / "benchmarks" / "v4_gpu_and_cpu" / "validation_engine.py"
    )
    expected_source = (
        "s3_benchmarks_cli" if cli_path.is_file() else "builtin_fallback:cli_not_found"
    )
    assert validation["validator_source"] == expected_source

    bench = json.loads((out_dir / "benchmark.json").read_text(encoding="utf-8"))
    assert bench["BENCHMARK_ELIGIBLE"] is True
    assert bench["PRECISION"] == "f64"

    rep = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "s3_science.py"),
            "reproduce",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    receipt = json.loads((out_dir / "reproduction_receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] in ("reproduced_exact", "reproduced_numeric_match")
    assert receipt["reproduced_validation_status"] == "VALID"
