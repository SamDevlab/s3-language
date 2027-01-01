"""The compiler core (bootstrap/s3) must never depend on experimental labs (labs/)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.s3_contract

CORE = Path(__file__).resolve().parents[1] / "bootstrap" / "s3"


def _lab_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name == "labs" or a.name.startswith("labs.")]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == "labs" or node.module.startswith("labs."):
                found.append(node.module)
    return found


def test_core_does_not_import_labs():
    offenders = {
        str(p.relative_to(CORE)): mods
        for p in sorted(CORE.rglob("*.py"))
        if (mods := _lab_imports(p))
    }
    assert offenders == {}
