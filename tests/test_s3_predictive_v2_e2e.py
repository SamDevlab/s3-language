"""Wave 10 end-to-end tests: unified V2 API & Scientific Workbench V7.0 predictive-v2 CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from labs.predictive.predictive_compute_v2 import predictive_execute, predictive_select
from bootstrap.s3.predictive_selector import SelectorDecision
from bootstrap.s3.predictive_verifier import CorrectnessClass


def test_unified_predictive_v2_api_and_workbench_v7_cli(tmp_path: Path) -> None:
    # 1. Unified predictive_select + predictive_execute on IR & GF(2) & C11 Brent
    src = """
export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        nxt: i64 = 3 * x + 5
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x
export fn main() -> i64:
    return 0
"""
    sel = predictive_select(source_or_module=src, function_name="lcg_mod", steps=10**9)
    assert sel.decision == SelectorDecision.TRY_AFFINE_RECURRENCE
    res = predictive_execute(src, function_name="lcg_mod", arguments=[10**9, 7, 1_000_000_007])
    assert res.accelerated is True
    assert res.certificate.soundness_class == CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS

    # GF(2) via unified predictive_execute
    init = [0] * 32
    init[16] = 1
    gf2_res = predictive_execute("rule90", ca_initial_state=init, width=32, height=1, steps=10**6)
    assert gf2_res.accelerated is True
    assert gf2_res.certificate.soundness_class == CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS

    # Hashlife V2 via unified predictive_execute (boundary-touching glider on 32x32, long horizon)
    hl_init = [0] * (32 * 32)
    for dr, dc in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        hl_init[(28 + dr) * 32 + (28 + dc)] = 1
    hl_res = predictive_execute("conway", ca_initial_state=hl_init, width=32, height=32, steps=512)
    assert hl_res.accelerated is True
    assert hl_res.certificate.method_used == "hashlife_v2_wall_aware"

    # 2. Workbench V7.0 CLI predictive-v2 presets & exported bundle
    workbench = Path(__file__).resolve().parents[1] / "tools" / "s3_science.py"
    run_bundle = tmp_path / "pv2_run"
    for preset, extra in (
        ("ir-lcg-mod", ["--steps", "1000000000", "--out-dir", str(run_bundle)]),
        ("gf2-rule90", ["--width", "64", "--steps", "1000000", "--boundary", "periodic"]),
        ("hashlife-v2", ["--width", "20", "--height", "20", "--steps", "50"]),
        ("c11-brent", ["--width", "16", "--height", "16", "--steps", "500"]),
    ):
        out = subprocess.check_output(
            [sys.executable, str(workbench), "predictive-v2", "--preset", preset, *extra],
            text=True,
        )
        payload = json.loads(out)
        assert payload["workbench_version"] == "7.0"
        assert payload["predictive_v2"] is True
        assert payload["accelerated"] is True

    assert (run_bundle / "results.json").is_file()
    assert (run_bundle / "certificate.json").is_file()
    manifest = json.loads((run_bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["workbench_version"] == "7.0"

