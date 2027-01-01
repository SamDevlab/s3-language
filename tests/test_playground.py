"""The Python side of tools/playground, run in CPython: the browser runs the same function in Pyodide."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLAYGROUND = ROOT / "tools" / "playground"
TUTORIAL = ROOT / "examples" / "tutorial"

_spec = importlib.util.spec_from_file_location("s3_playground", PLAYGROUND / "playground.py")
playground = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(playground)

pytestmark = pytest.mark.s3_fast


@pytest.mark.parametrize(
    ("name", "expected"),
    [("01-primeiro.s3", 6), ("02-funcoes.s3", 21), ("03-comparacao.s3", 1), ("04-lacos.s3", 55), ("05-arrays-recursao.s3", 126)],
)
@pytest.mark.parametrize("optimization", ["O0", "O1"])
def test_playground_runs_the_tutorial_programs(name: str, expected: int, optimization: str) -> None:
    output = playground.run((TUTORIAL / name).read_text(encoding="utf-8"), optimization)
    assert output == {"ok": True, "result": expected, "error": "", "assembly": output["assembly"]}
    assert output["assembly"].startswith(".s3asm ")
    assert "TRET" in output["assembly"]


def test_playground_shows_tryte_assembly() -> None:
    output = playground.run((TUTORIAL / "01-primeiro.s3").read_text(encoding="utf-8"))
    assert output["assembly"].startswith(".s3asm ")
    assert "TRET" in output["assembly"]


def test_playground_reports_runtime_traps_with_the_assembly() -> None:
    output = playground.run((TUTORIAL / "overflow.s3").read_text(encoding="utf-8"))
    assert output["ok"] is False
    assert "tryte overflow: 300 + 100 = 400" in output["error"]
    assert output["assembly"].startswith(".s3asm ")


def test_playground_reports_compile_errors() -> None:
    output = playground.run("fn main( -> tryte:\n    return 1\n")
    assert output["ok"] is False
    assert "parse error" in output["error"]
    assert output["assembly"] == ""


def test_playground_stops_programs_that_never_end() -> None:
    source = "fn main() -> tryte:\n    mut i: tryte = 0\n    while i <= 1:\n        i = 0\n    return i\n"
    output = playground.run(source)
    assert output["ok"] is False
    assert f"instruction limit {playground.MAX_INSTRUCTIONS} exceeded" in output["error"]


def test_page_loads_the_files_the_build_script_writes() -> None:
    page = (PLAYGROUND / "index.html").read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net/pyodide/v0.27.8/full/" in page
    # The page must never wait forever: a blocked download and a slow one both end in a message.
    assert "securitypolicyviolation" in page
    assert "GIVE_UP_SECONDS" in page
    assert 'fetch("dist/manifest.json")' in page
    assert 'fetch("playground.py")' in page
    assert "pyodide@0.27.8" in (PLAYGROUND / "smoke.mjs").read_text(encoding="utf-8")
