"""The programs of docs/tutorial/primeiro-programa.md run with the results the tutorial promises."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bootstrap.s3.pipeline import run_source

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL_DIR = ROOT / "examples" / "tutorial"
TUTORIAL_DOCS = [ROOT / "docs" / "tutorial" / "primeiro-programa.md", ROOT / "docs" / "tutorial" / "first-program.md"]

EXPECTED_RESULTS = {
    "01-primeiro.s3": 6,
    "02-funcoes.s3": 21,
    "03-comparacao.s3": 1,
    "04-lacos.s3": 55,
    "05-arrays-recursao.s3": 126,
    "06-condicionais-if.s3": 20,
    "07-for-e-logica.s3": 16,
}

NATIVE_AVAILABLE = platform.system() == "Linux" and platform.machine() in {"x86_64", "AMD64"} and bool(shutil.which("cc"))


def test_every_tutorial_program_has_an_expected_result() -> None:
    programs = {path.name for path in TUTORIAL_DIR.glob("*.s3")}
    assert programs == set(EXPECTED_RESULTS) | {"overflow.s3"}


@pytest.mark.s3_fast
@pytest.mark.parametrize("name", sorted(EXPECTED_RESULTS))
def test_tutorial_program_runs_in_the_emulator(name: str) -> None:
    source = (TUTORIAL_DIR / name).read_text(encoding="utf-8")
    assert run_source(source) == EXPECTED_RESULTS[name]


@pytest.mark.s3_fast
def test_tutorial_overflow_program_stops_with_a_tryte_overflow() -> None:
    source = (TUTORIAL_DIR / "overflow.s3").read_text(encoding="utf-8")
    with pytest.raises(Exception, match="tryte overflow: 300 \\+ 100 = 400"):
        run_source(source)


@pytest.mark.s3_native
@pytest.mark.skipif(not NATIVE_AVAILABLE, reason="needs Linux x86-64 with a C toolchain")
@pytest.mark.parametrize("name", sorted(EXPECTED_RESULTS))
def test_tutorial_program_runs_natively(name: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "bootstrap.s3.cli", "run-native", str(TUTORIAL_DIR / name)],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-800:]
    assert f"program returned: {EXPECTED_RESULTS[name]}" in completed.stdout


@pytest.mark.parametrize("document", TUTORIAL_DOCS, ids=lambda path: path.name)
def test_tutorial_quotes_the_example_files_and_results(document: Path) -> None:
    text = document.read_text(encoding="utf-8")
    for name, result in EXPECTED_RESULTS.items():
        assert f"examples/tutorial/{name}" in text, name
        source = (TUTORIAL_DIR / name).read_text(encoding="utf-8").rstrip("\n")
        assert source in text, f"{document.name} does not show the current {name}"
        assert f"program returned: {result}" in text, name
