"""AV3-011: Tests for Scientific Workbench V8.0 (predictive-v3 CLI & diagnostics)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKBENCH = REPO_ROOT / "tools" / "s3_science.py"


def _run_cli(args: list[str]) -> dict:
    proc = subprocess.run(
        [sys.executable, str(WORKBENCH), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_workbench_v8_ir_lcg_mod_and_bundle_export(tmp_path: Path) -> None:
    out_dir = tmp_path / "ir_bundle"
    payload = _run_cli([
        "predictive-v3",
        "--preset", "ir-lcg-mod",
        "--steps", "100000",
        "--repeats", "3",
        "--out-dir", str(out_dir),
    ])
    assert payload["workbench_version"] == "8.0"
    assert payload["predictive_v3"] is True
    assert payload["parity_matched"] is True
    assert "lcg_mod" in payload["lowered_functions"]
    assert payload["selector"]["decision"] == "TRY_AFFINE_RECURRENCE"
    assert payload["independent_checker"]["accepted"] is True
    assert payload["ir_comparison"]["predictive"]["blocks"] > payload["ir_comparison"]["conventional"]["blocks"]
    assert payload["ir_comparison"]["predictive"]["instructions"] != payload["ir_comparison"]["conventional"]["instructions"]
    assert payload["timings_ns"]["conv_warm_median_ns"] > payload["timings_ns"]["pred_parity_warm_median_ns"]
    assert payload["speedup_vs_conv_native_at_parity_steps"] > 5.0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["workbench_version"] == "8.0"
    assert manifest["results_sha256"] == hashlib.sha256((out_dir / "results.json").read_bytes()).hexdigest()
    cert = json.loads((out_dir / "certificate.json").read_text(encoding="utf-8"))
    assert cert["source_sha"] and cert["source_ir_sha"] and cert["target_ir_sha"]


def test_workbench_v8_negative_control_small_t_and_gf2_circulant() -> None:
    small_payload = _run_cli(["predictive-v3", "--preset", "ir-small-t"])
    assert small_payload["workbench_version"] == "8.0"
    assert small_payload["lowered_functions"] == []
    assert "SELECTOR_USE_CONVENTIONAL_STATIC_SMALL_T" in small_payload["skipped_functions"]["sum_small"]
    assert small_payload["parity_matched"] is True
    assert small_payload["value"] == 45

    gf2_payload = _run_cli([
        "predictive-v3",
        "--preset", "gf2-circulant-rule90",
        "--width", "64",
        "--steps", "1000000",
    ])
    assert gf2_payload["workbench_version"] == "8.0"
    assert gf2_payload["parity_matched"] is True
    assert gf2_payload["accelerated"] is True
    assert gf2_payload["selector"]["decision"] == "TRY_GF2_FAST_FORWARD"


def test_workbench_v8_all_suite_including_hashlife_v3_and_poisson_64x64(tmp_path: Path) -> None:
    payload = _run_cli([
        "predictive-v3",
        "--preset", "all",
        "--steps", "50000",
        "--width", "64",
        "--height", "64",
        "--repeats", "3",
        "--cache-dir", str(tmp_path / "cache"),
    ])
    assert payload["workbench_version"] == "8.0"
    suites = payload["suites"]
    assert set(suites.keys()) == {
        "ir-lcg-mod",
        "ir-small-t",
        "gf2-circulant-rule90",
        "hashlife-v3-gliders",
        "hashlife-v3-rpentomino",
        "poisson-64x64",
    }
    assert suites["ir-lcg-mod"]["parity_matched"] is True
    assert suites["ir-small-t"]["lowered_functions"] == []
    assert suites["gf2-circulant-rule90"]["parity_matched"] is True
    assert suites["hashlife-v3-gliders"]["parity_matched"] is True
    assert suites["hashlife-v3-gliders"]["accelerated"] is True
    assert suites["hashlife-v3-rpentomino"]["parity_matched"] is True
    assert suites["hashlife-v3-rpentomino"]["details"]["aborted_chaotic"] is True

    p64 = suites["poisson-64x64"]
    assert p64["metrics"]["n_unknowns"] == 4096
    assert p64["metrics"]["max_abs_error"] < 1e-6
    assert p64["validation"] == "verified_analytical_parity"
    assert p64["warm_cache_hit"] is True
    assert p64["post_hp_peephole_density"]["csr_matvec_f64_inner_body_insns"] <= 10
    assert p64["post_hp_peephole_density"]["cg_solve_csr_jacobi_inner_body_insns"] <= 28
