from __future__ import annotations

import platform
import re
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.diagnostics import ParseError, SemanticError
from bootstrap.s3.lexer import SyntaxMode, TokenKind, tokenize
from bootstrap.s3.pipeline import compile_source, run_source
from bootstrap.s3.source_frontend import (
    parse_source_to_syntax,
    parse_source_to_syntax_independent,
)


pytestmark = pytest.mark.s3_fast


def _run_both_opts(source: str) -> int:
    o0 = run_source(source, optimization="O0")
    o1 = run_source(source, optimization="O1")
    assert o0 == o1
    return o0


def _assert_frontend_parity(source: str) -> None:
    reference = parse_source_to_syntax(source)
    independent = parse_source_to_syntax_independent(source)
    reference.syntax_arena.validate()
    independent.syntax_arena.validate()
    assert reference.symbol_names == independent.symbol_names
    ref_tokens = [
        (rec.kind, rec.text, rec.span.start, rec.span.end)
        for _, rec in reference.token_arena.tokens.items()
    ]
    ind_tokens = [
        (rec.kind, rec.text, rec.span.start, rec.span.end)
        for _, rec in independent.token_arena.tokens.items()
    ]
    assert ref_tokens == ind_tokens
    ref_nodes = [
        (
            node.kind,
            reference.syntax_arena.payload(node),
            reference.syntax_arena.child_ids(node_id),
        )
        for node_id, node in reference.syntax_arena.nodes.items()
    ]
    ind_nodes = [
        (
            node.kind,
            independent.syntax_arena.payload(node),
            independent.syntax_arena.child_ids(node_id),
        )
        for node_id, node in independent.syntax_arena.nodes.items()
    ]
    assert ref_nodes == ind_nodes


def test_if_without_else_true_and_false() -> None:
    source = """fn classify(x: tryte) -> tryte:
    mut out: tryte = 10
    if x > 0:
        out = 42
    return out

fn main() -> tryte:
    return classify(5) + classify(0) + classify(-3)
"""
    _assert_frontend_parity(source)
    assert _run_both_opts(source) == 62


def test_if_else_definite_return() -> None:
    source = """fn abs_tryte(x: tryte) -> tryte:
    if x < 0:
        return -x
    else:
        return x

fn main() -> tryte:
    return abs_tryte(-17) + abs_tryte(25)
"""
    _assert_frontend_parity(source)
    assert _run_both_opts(source) == 42


def test_if_elif_else_chain_and_omitted_else() -> None:
    source = """fn bucket(x: tryte) -> tryte:
    if x < 0:
        return -10
    elif x == 0:
        return 0
    elif x < 10:
        return 10
    else:
        return 20

fn clamp_positive(x: tryte) -> tryte:
    mut acc: tryte = x
    if x < 0:
        acc = 0
    elif x > 50:
        acc = 50
    return acc

fn main() -> tryte:
    a: tryte = bucket(-5) + bucket(0) + bucket(4) + bucket(99)
    b: tryte = clamp_positive(-8) + clamp_positive(12) + clamp_positive(80)
    return a + b
"""
    _assert_frontend_parity(source)
    assert _run_both_opts(source) == (-10 + 0 + 10 + 20) + (0 + 12 + 50)


def test_if_ternary_truth_semantics_minus_one_true_zero_and_one_false() -> None:
    source = """fn trit_branch(t: trit) -> tryte:
    if t:
        return 100
    else:
        return 1

fn main() -> tryte:
    a: tryte = trit_branch(-1)
    b: tryte = trit_branch(0)
    c: tryte = trit_branch(1)
    return a + b + c
"""
    _assert_frontend_parity(source)
    assert _run_both_opts(source) == 102


def test_nested_if_with_comments_blank_lines_and_loops() -> None:
    source = """fn sum_filtered(limit: i64) -> i64:
    mut total: i64 = 0
    mut i: i64 = 0
    while i < limit:
        i += 1
        if i == 3:
            continue

        # comment between if and elif
        elif i == 7:
            break

        else:
            if i < 5:
                total += i * 10
            else:
                total += i
    return total

fn main() -> i64:
    return sum_filtered(20)
"""
    _assert_frontend_parity(source)
    # i=1 (+10), i=2 (+20), i=3 (skip), i=4 (+40), i=5 (+5), i=6 (+6), i=7 (break)
    assert _run_both_opts(source) == 81


def test_if_non_trit_condition_is_rejected() -> None:
    source = """fn main() -> tryte:
    if 10:
        return 1
    return 0
"""
    with pytest.raises(SemanticError, match="trit"):
        compile_source(source, "O0")


@pytest.mark.parametrize(
    ("source", "expected_message"),
    [
        (
            """fn main() -> tryte:
    elif 1 == 1:
        return 1
    return 0
""",
            "elif",
        ),
        (
            """fn main() -> tryte:
    else:
        return 1
    return 0
""",
            "else",
        ),
        (
            """fn main() -> tryte:
    if 1 == 1
        return 1
    return 0
""",
            ":",
        ),
    ],
)
def test_if_syntax_errors_match_between_parsers(
    source: str,
    expected_message: str,
) -> None:
    with pytest.raises(ParseError, match=expected_message):
        parse_source_to_syntax(source)
    with pytest.raises(ParseError, match=expected_message):
        parse_source_to_syntax_independent(source)


def test_v0_5_keeps_if_and_elif_as_identifiers() -> None:
    tokens = tokenize("fn main() -> tryte { tryte if = 1; tryte elif = 2; return if + elif; }", mode=SyntaxMode.V0_5)
    ident_texts = [tok.text for tok in tokens if tok.kind is TokenKind.IDENTIFIER]
    assert "if" in ident_texts
    assert "elif" in ident_texts


def _parse_native_result(stdout: str) -> int:
    match = re.fullmatch(r"program returned: (-?\d+)", stdout.strip())
    if match is None:
        raise ValueError(f"unexpected native result output: {stdout!r}")
    return int(match.group(1))


@pytest.mark.s3_native
@pytest.mark.parametrize("optimization", ["O0", "O1"])
def test_if_elif_else_native_x86_64_execution(
    optimization: str,
    tmp_path: Path,
) -> None:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        pytest.skip("native x86-64 ELF execution requires Linux x86-64")

    source = """fn score(n: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    while i < n:
        if i < 3:
            acc += 10
        elif i == 3:
            acc += 100
        else:
            acc += 1
        i += 1
    return acc

fn main() -> i64:
    return score(6)
"""
    compiled = compile_source(source, optimization)
    backend = X8664Backend(register_allocation=(optimization == "O1"))
    toolchain = NativeToolchain.detect()
    binary = toolchain.build(backend.generate(compiled.assembly), tmp_path / f"if_else_{optimization}")
    run = toolchain.run(binary)
    assert run.returncode == 0, run.stderr
    assert run.stderr == ""
    assert _parse_native_result(run.stdout) == 132
