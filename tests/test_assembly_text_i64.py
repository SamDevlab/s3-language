"""S3 assembly text covers the i64 opcodes: rendering, parsing back and running give the program's own result."""

from __future__ import annotations

from pathlib import Path

import pytest

from bootstrap.s3.assembly import parse_assembly
from bootstrap.s3.emulator import execute_assembly
from bootstrap.s3.pipeline import compile_source, run_source

ROOT = Path(__file__).resolve().parents[1]

PROGRAMS = {
    "multiply_and_recurse": (ROOT / "examples" / "tutorial" / "05-arrays-recursao.s3").read_text(encoding="utf-8"),
    "divide": "fn main() -> i64:\n    a: i64 = 100\n    b: i64 = 7\n    return a / b\n",
    "convert": "fn main() -> tryte:\n    x: tryte = 20\n    y: i64 = to_i64(x) * 3\n    return to_tryte(y - 1)\n",
}

EXPECTED_OPCODES = {
    "multiply_and_recurse": {"TMUL", "TNDIFF"},
    "divide": {"TDIV"},
    "convert": {"TCVT", "TNDIFF"},
}


@pytest.mark.s3_fast
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_i64_program_assembly_text_round_trips(name: str) -> None:
    source = PROGRAMS[name]
    text = compile_source(source).assembly_text
    opcodes = {line.split()[0] for line in text.splitlines() if line.startswith("    T")}
    assert EXPECTED_OPCODES[name] <= opcodes
    assert execute_assembly(parse_assembly(text)) == run_source(source)
