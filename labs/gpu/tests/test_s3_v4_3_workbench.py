from __future__ import annotations

import json
from pathlib import Path
import pytest

from labs.gpu import GpuIntegrityError, discover_gpu_devices
from tools.s3_science import main as s3_science_main


def test_workbench_v4_3_wb05_provenance_safe_bounds_and_html(tmp_path: Path) -> None:
    if not discover_gpu_devices():
        pytest.skip("No WebGPU GPU device available")

    out_dir = tmp_path / "wb_run_neumann"
    rc = s3_science_main(["run", "gpu-stencil2d-neumann", "--device", "gpu", "--out-dir", str(out_dir)])
    assert rc == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    required_wb05 = [
        "EXPERIMENT_ID",
        "SOURCE_SHA",
        "COMPILER_SHA",
        "BACKEND",
        "DEVICE",
        "INPUT_PARAMETERS",
        "INITIAL_STATE",
        "REFERENCE",
        "NUMERICAL_TOLERANCE",
        "OUTPUT_HASH",
        "CORRECTNESS",
        "RUNTIME",
    ]
    for k in required_wb05:
        assert k in manifest, f"Missing WB-05 key: {k}"
    assert manifest["CORRECTNESS"] == "PASS"
    assert (out_dir / "report.html").is_file()
    assert (out_dir / "results.csv").is_file()

    # WB-02: Oversized GPU buffer rejected by default without --allow-unsafe-gpu
    with pytest.raises(GpuIntegrityError):
        s3_science_main(["run", "gpu-grayscale", "--device", "gpu", "--param", "n=65536", "--out-dir", str(tmp_path / "unsafe")])

