from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from s3devplatform.compiler import compiler_status, compiler_root, current_compiler_sha
from s3devplatform.trace import TraceDocument


def test_cli_info_and_real_trace_output(tmp_path: Path) -> None:
    if not compiler_status()["available"]:
        return
    info = subprocess.run(
        [sys.executable, "-m", "s3devplatform.cli", "compiler", "info"],
        check=False, capture_output=True, text=True, timeout=20,
    )
    assert info.returncode == 0
    assert json.loads(info.stdout)["actual_sha"] == current_compiler_sha()

    source = compiler_root() / "examples" / "first.s3"
    output = tmp_path / "first.trace.json"
    result = subprocess.run(
        [sys.executable, "-m", "s3devplatform.cli", "trace", str(source), "--out", str(output)],
        check=False, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["events"] > 0
    assert TraceDocument.read(output).termination == "completed"
    second = subprocess.run(
        [sys.executable, "-m", "s3devplatform.cli", "trace", str(source), "--out", str(output)],
        check=False, capture_output=True, text=True, timeout=30,
    )
    assert second.returncode == 2
    assert "refusing to overwrite existing output path" in second.stderr
