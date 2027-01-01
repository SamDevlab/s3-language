from __future__ import annotations

import platform
import re
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import (
    InstructionBudgetMode,
    NativeToolchain,
    X8664Backend,
)
from bootstrap.s3.diagnostics import SemanticError
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source, run_source
from bootstrap.s3.source_frontend import (
    parse_source_to_syntax,
    parse_source_to_syntax_independent,
)


pytestmark = pytest.mark.s3_fast


def _assert_frontend_parity(source: str) -> None:
    ref = parse_source_to_syntax(source)
    indep = parse_source_to_syntax_independent(source)
    ref.syntax_arena.validate()
    indep.syntax_arena.validate()
    assert ref.symbol_names == indep.symbol_names
    ref_tokens = [
        (rec.kind, rec.text, rec.span.start, rec.span.end)
        for _, rec in ref.token_arena.tokens.items()
    ]
    ind_tokens = [
        (rec.kind, rec.text, rec.span.start, rec.span.end)
        for _, rec in indep.token_arena.tokens.items()
    ]
    assert ref_tokens == ind_tokens
    ref_nodes = [
        (node.kind, ref.syntax_arena.payload(node), ref.syntax_arena.child_ids(node_id))
        for node_id, node in ref.syntax_arena.nodes.items()
    ]
    ind_nodes = [
        (node.kind, indep.syntax_arena.payload(node), indep.syntax_arena.child_ids(node_id))
        for node_id, node in indep.syntax_arena.nodes.items()
    ]
    assert ref_nodes == ind_nodes


def test_for_dot_dot_default_tryte_and_explicit_bounds() -> None:
    source = """fn main() -> tryte:
    mut total: tryte = 0
    for i in 0..6:
        total = total + i
    for j: tryte in 2..5:
        total = total + j
    return total
"""
    _assert_frontend_parity(source)
    # (0+1+2+3+4+5) + (2+3+4) = 15 + 9 = 24
    assert run_source(source, optimization="O0") == 24
    assert run_source(source, optimization="O1") == 24


def test_for_i64_dot_dot_and_range_step() -> None:
    source = """fn sum_i64(n: i64) -> i64:
    mut acc: i64 = 0
    for i: i64 in 0..n:
        acc = acc + i
    for j: i64 in range(0, n, 2):
        acc = acc + j
    return acc
fn main() -> i64:
    return sum_i64(10)
"""
    _assert_frontend_parity(source)
    # (0..9 -> 45) + (0+2+4+6+8 -> 20) = 65
    assert run_source(source, optimization="O0") == 65
    assert run_source(source, optimization="O1") == 65


def test_logical_and_or_not_precedence_and_constant_folding() -> None:
    source = """fn classify(x: tryte, y: tryte) -> tryte:
    if x >= 0 and x < 10 and not (y == 0):
        return 100
    elif x < 0 or y < 0:
        return -50
    elif not (x == 10 or y == 10):
        return 25
    else:
        return 1

fn main() -> tryte:
    a: tryte = classify(5, 2)
    b: tryte = classify(5, 0)
    c: tryte = classify(-1, 3)
    d: tryte = classify(12, 4)
    e: tryte = classify(10, 4)
    return a + b + c + d + e
"""
    _assert_frontend_parity(source)
    # 100 + 25 + (-50) + 25 + 1 = 101
    assert run_source(source, optimization="O0") == 101
    assert run_source(source, optimization="O1") == 101


def test_logical_and_or_short_circuit_prevents_oob_and_div_by_zero() -> None:
    oob_guard_source = """fn safe_check(idx: tryte) -> tryte:
    arr: tryte[4] = [10, 20, 30, 40]
    if idx >= 0 and idx < 4 and arr[idx] > 15:
        return 1
    else:
        return 0

fn main() -> tryte:
    return safe_check(-1) + safe_check(0) + safe_check(2) + safe_check(4) + safe_check(99)
"""
    _assert_frontend_parity(oob_guard_source)
    assert run_source(oob_guard_source, optimization="O0") == 1
    assert run_source(oob_guard_source, optimization="O1") == 1

    div_guard_source = """fn safe_div_or(num: i64, d: i64) -> i64:
    if d == 0 or num / d > 10:
        return 1
    else:
        return 0

fn safe_div_and(num: i64, d: i64) -> i64:
    if d != 0 and num / d > 10:
        return 1
    else:
        return 0

fn main() -> i64:
    return safe_div_or(100, 0) + safe_div_or(100, 5) + safe_div_or(100, 50) + safe_div_and(100, 0) + safe_div_and(100, 5) + safe_div_and(100, 50)
"""
    _assert_frontend_parity(div_guard_source)
    # or: 1 + 1 + 0 = 2; and: 0 + 1 + 0 = 1 => 3
    assert run_source(div_guard_source, optimization="O0") == 3
    assert run_source(div_guard_source, optimization="O1") == 3


def test_for_dot_dot_unrolls_and_sroas_in_o1() -> None:
    source = """fn main() -> tryte:
    arr: tryte[5] = [1, 2, 3, 4, 5]
    mut total: tryte = 0
    for i in 0..5:
        total = total + arr[i]
    return total
"""
    _assert_frontend_parity(source)
    assert run_source(source, optimization="O0") == 15
    assert run_source(source, optimization="O1") == 15
    comp = compile_source(source, optimization=OptimizationLevel.O1)
    assert len(comp.assembly.functions[0].memory_objects) == 0


def test_logical_and_for_semantic_errors_rejected() -> None:
    with pytest.raises(SemanticError):
        compile_source("fn main() -> trit:\n    return not 5\n")
    with pytest.raises(SemanticError):
        compile_source("fn main() -> trit:\n    return 1 and 2\n")
    with pytest.raises(SemanticError):
        compile_source("fn main() -> tryte:\n    for i: f64 in 0..5:\n        return 0\n    return 0\n")


def _parse_native_result(stdout: str) -> int:
    match = re.fullmatch(r"program returned: (-?\d+)", stdout.strip())
    if match is None:
        raise ValueError(f"unexpected native output: {stdout!r}")
    return int(match.group(1))


@pytest.mark.s3_native
def test_for_range_and_short_circuit_logic_native_linux(tmp_path: Path) -> None:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        pytest.skip("native Linux x86-64 execution required")

    source = """fn safe_sum(limit: i64) -> i64:
    arr: tryte[5] = [5, 15, 25, 35, 45]
    mut acc: i64 = 0
    for i: i64 in 0..limit:
        if i >= 0 and i < 5 and not (arr[to_tryte(i)] < 15):
            acc = acc + to_i64(arr[to_tryte(i)])
        elif i >= 5 or i < 0:
            acc = acc + 1
    return acc
fn main() -> i64:
    return safe_sum(8)
"""
    # i=0 (5<15 -> skip), i=1..4 (15+25+35+45=120), i=5,6,7 (+1 each = 3) => 123
    toolchain = NativeToolchain.detect()
    for opt in (OptimizationLevel.O0, OptimizationLevel.O1):
        comp = compile_source(source, optimization=opt)
        _, ordinary = comp.require_ordinary_artifacts()
        asm = X8664Backend(
            register_allocation=True,
            selective_hp_cost_model=True,
            instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
        ).generate(ordinary)
        exe = toolchain.build(asm, tmp_path / f"for_logic_{opt.value}")
        res = toolchain.run(exe)
        assert res.returncode == 0, res.stderr
        assert _parse_native_result(res.stdout) == 123
