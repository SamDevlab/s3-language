"""Phase 2 (ROADMAP_2.0.md L1-L8) TDD regression tests.

Every bug item in Phase 2 must FIRST be proven RED on pre-Phase-2 main
before applying its fix. Any item that does not reproduce on main is
removed from docs/ROADMAP_2.0.md per campaign rules.
"""

from __future__ import annotations

import json
import math
import platform
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from bootstrap.s3 import cli
from bootstrap.s3.builtin_effects import BuiltinEffect, builtin_effect
from bootstrap.s3.diagnostics import (
    DiagnosticCode,
    ParseError,
    SemanticError,
    diagnostic_from_exception,
)
from bootstrap.s3.emulator import Emulator, EmulatorError
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.numeric import f64_max, f64_min
from bootstrap.s3.pipeline import compile_source, compile_sources

_IS_LINUX_X86_64 = (
    platform.system() == "Linux"
    and platform.machine().lower() in {"x86_64", "amd64"}
)


# ---------------------------------------------------------------------------
# L1: IEEE-754 -0.0 / NaN parity across frontend and backends
# ---------------------------------------------------------------------------


def test_l1_f64_neg_zero_plus_pos_zero_preserves_pos_zero() -> None:
    """IEEE-754: (-0.0) + (+0.0) must be +0.0, not simplified to -0.0."""
    src = """
fn neg_zero() -> f64:
    mut z: f64 = -0.0
    return z + 0.0

fn main() -> f64:
    return neg_zero()
"""
    comp = compile_source(src, optimization="O0")
    assert comp.ir is not None
    val = execute_ir(comp.ir)
    assert val == 0.0
    assert math.copysign(1.0, val) == 1.0, f"expected +0.0, got {val!r}"


def test_l1_f64_min_max_signed_zero_and_nan_python() -> None:
    """IEEE-754 minimum/maximum: NaN propagates and -0.0 < +0.0."""
    nan = float("nan")
    assert math.isnan(f64_min(nan, 1.0))
    assert math.isnan(f64_min(1.0, nan))
    assert math.isnan(f64_max(nan, 1.0))
    assert math.isnan(f64_max(1.0, nan))
    mn = f64_min(-0.0, 0.0)
    mx = f64_max(-0.0, 0.0)
    assert mn == 0.0 and math.copysign(1.0, mn) == -1.0, f"f64_min(-0.0, +0.0)={mn!r}"
    assert mx == 0.0 and math.copysign(1.0, mx) == 1.0, f"f64_max(-0.0, +0.0)={mx!r}"
    mn2 = f64_min(0.0, -0.0)
    mx2 = f64_max(0.0, -0.0)
    assert mn2 == 0.0 and math.copysign(1.0, mn2) == -1.0
    assert mx2 == 0.0 and math.copysign(1.0, mx2) == 1.0


@pytest.mark.s3_native
@pytest.mark.skipif(not _IS_LINUX_X86_64, reason="requires Linux x86-64 native toolchain")
def test_l1_x86_64_tcmp_and_f64_minmax_nan_and_signed_zero(tmp_path: Path) -> None:
    """x86-64 native TCMP on NaN must return 0 and f64_min/max must match IEEE-754."""
    import ctypes
    from bootstrap.s3.ffi import build_shared_library

    src = """
export fn cmp_f64(a: f64, b: f64) -> trit:
    return a <=> b

export fn min_f64(a: f64, b: f64) -> f64:
    return f64_min(a, b)

export fn max_f64(a: f64, b: f64) -> f64:
    return f64_max(a, b)

export fn main() -> i64:
    return 0
"""
    so_path = build_shared_library(src, output=tmp_path / "l1_ieee.so", optimization="O1")
    lib = ctypes.CDLL(str(so_path))
    lib.cmp_f64.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.cmp_f64.restype = ctypes.c_int64
    lib.min_f64.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.min_f64.restype = ctypes.c_double
    lib.max_f64.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.max_f64.restype = ctypes.c_double

    nan = float("nan")
    assert lib.cmp_f64(nan, 1.0) == 0
    assert lib.cmp_f64(1.0, nan) == 0
    assert lib.cmp_f64(nan, nan) == 0
    assert lib.cmp_f64(-1.0, 2.0) == -1
    assert lib.cmp_f64(2.0, -1.0) == 1
    assert lib.cmp_f64(0.0, -0.0) == 0

    assert math.isnan(lib.min_f64(nan, 1.0))
    assert math.isnan(lib.min_f64(1.0, nan))
    assert math.isnan(lib.max_f64(nan, 1.0))
    assert math.isnan(lib.max_f64(1.0, nan))
    assert math.copysign(1.0, lib.min_f64(-0.0, 0.0)) == -1.0
    assert math.copysign(1.0, lib.min_f64(0.0, -0.0)) == -1.0
    assert math.copysign(1.0, lib.max_f64(-0.0, 0.0)) == 1.0
    assert math.copysign(1.0, lib.max_f64(0.0, -0.0)) == 1.0


# ---------------------------------------------------------------------------
# L2: Live AttributeError / AssertionError crashes in frontend & lowering
# ---------------------------------------------------------------------------


def test_l2_compound_assign_record_field_no_crash() -> None:
    src = """
record Point:
    x: i64
    y: i64

fn main() -> i64:
    mut p: Point = Point(x=10, y=20)
    p.x += 5
    return p.x
"""
    comp = compile_source(src)
    assert comp.ir is not None
    assert execute_ir(comp.ir) == 15


def test_l2_payload_enum_equality_no_crash() -> None:
    src = """
enum Maybe:
    None
    Some(value: i64)

fn main() -> i64:
    a: Maybe = Maybe.Some(value=7)
    b: Maybe = Maybe.Some(value=7)
    if a == b:
        return 1
    return 0
"""
    # Must either work cleanly or raise SemanticError — never crash in lowering!
    try:
        comp = compile_source(src)
    except SemanticError:
        return
    assert comp.ir is not None
    assert execute_ir(comp.ir) == 1


def test_l2_v05_nested_index_field_assign_no_tokenkind_ident_crash() -> None:
    from bootstrap.s3.lexer import SyntaxMode
    from bootstrap.s3.parser import parse

    src = """
fn main() -> tryte {
    a[0].b.c = 1;
    return 0;
}
"""
    # Must parse into FieldTarget (NOT crash with AttributeError: TokenKind.IDENT).
    prog = parse(src, mode=SyntaxMode.V0_5)
    assert len(prog.functions) == 1


def test_l2_compound_assign_on_record_raises_semantic_error_not_assertion() -> None:
    src = """
record Point:
    x: i64

fn main() -> i64:
    mut p: Point = Point(x=1)
    p += Point(x=2)
    return p.x
"""
    with pytest.raises(SemanticError):
        compile_source(src)


# ---------------------------------------------------------------------------
# L3: Silent semantic/mutability leaks, array length 365, dynamic for step
# ---------------------------------------------------------------------------


def test_l3_mut_ref_to_immutable_scalar_and_param_rejected() -> None:
    src_local = """
fn bump(p: &mut i64) -> i64:
    *p = *p + 1
    return *p

fn main() -> i64:
    x: i64 = 10
    return bump(&mut x)
"""
    with pytest.raises(SemanticError):
        compile_source(src_local)


def test_l3_mut_ref_to_immutable_param_rejected() -> None:
    src = """
fn bump(p: &mut i64) -> i64:
    *p = *p + 1
    return *p

fn f(x: i64) -> i64:
    return bump(&mut x)

fn main() -> i64:
    return f(10)
"""
    with pytest.raises(SemanticError):
        compile_source(src)


def test_l3_mutable_alias_conflict_on_scalar_rejected() -> None:
    src = """
fn swap_add(a: &mut i64, b: &mut i64) -> i64:
    *a = *a + 1
    *b = *b + 2
    return *a + *b

fn main() -> i64:
    mut x: i64 = 10
    return swap_add(&mut x, &mut x)
"""
    with pytest.raises(SemanticError) as exc:
        compile_source(src)
    assert exc.value.diagnostic_code is DiagnosticCode.SEMANTIC_BORROW_CONFLICT


def test_l3_len_of_365_element_array_does_not_overflow_tryte() -> None:
    zeros = ", ".join(["0"] * 365)
    src = f"""
fn main() -> i64:
    mut arr: i64[365] = [{zeros}]
    return len(arr)
"""
    comp = compile_source(src)
    assert comp.ir is not None
    assert execute_ir(comp.ir) == 365


def test_l3_for_loop_dynamic_negative_and_zero_step() -> None:
    src_neg = """
fn sum_down(s: i64) -> i64:
    mut acc: i64 = 0
    for i: i64 in range(5, 0, s):
        acc = acc + i
    return acc

fn main() -> i64:
    return sum_down(-1)
"""
    comp_neg = compile_source(src_neg)
    assert comp_neg.ir is not None
    # 5 + 4 + 3 + 2 + 1 = 15
    assert execute_ir(comp_neg.ir) == 15

    src_zero = """
fn loop_zero(s: i64) -> i64:
    mut acc: i64 = 0
    for i: i64 in range(0, 5, s):
        acc = acc + i
    return acc

fn main() -> i64:
    return loop_zero(0)
"""
    comp_zero = compile_source(src_zero)
    assert comp_zero.ir is not None
    # Dynamic step == 0 must not loop forever (terminates immediately or traps cleanly).
    assert execute_ir(comp_zero.ir) == 0


# ---------------------------------------------------------------------------
# L4: Parser < / > generic lookahead bug across lines
# ---------------------------------------------------------------------------


def test_l4_less_than_followed_later_by_greater_than_paren_parses() -> None:
    src = """
fn check(a: i64, b: i64, c: i64, d: i64) -> i64:
    if a < b:
        if c > (d):
            return 1
    return 0

fn main() -> i64:
    return check(1, 2, 5, 3)
"""
    comp = compile_source(src)
    assert comp.ir is not None
    assert execute_ir(comp.ir) == 1


# ---------------------------------------------------------------------------
# L5: Literal symmetry, I64_MIN, %, slice +=, text_i64_map
# ---------------------------------------------------------------------------


def test_l5_literal_symmetry_with_i64_and_trit() -> None:
    src = """
fn check_i64(x: i64) -> i64:
    if 0 < x:
        return -1 + x
    return 0

fn check_trit(t: trit) -> trit:
    if 0 < t:
        return t
    return 0

fn main() -> i64:
    a: i64 = check_i64(10)
    b: trit = check_trit(1)
    if b == 1:
        return a + 1
    return a
"""
    comp = compile_source(src)
    assert comp.ir is not None
    assert execute_ir(comp.ir) == 10


def test_l5_i64_min_via_checked_expression() -> None:
    # Per test_compiler_ng_semantic.py, bare literal -9223372036854775808 is
    # intentionally rejected in parity with compiler_ng; I64_MIN is formed via
    # (-9223372036854775807 - 1) and must preserve exact value across lowering.
    src = """
fn main() -> i64:
    x: i64 = -9223372036854775807 - 1
    return x
"""
    comp = compile_source(src)
    assert comp.ir is not None
    assert execute_ir(comp.ir) == -9223372036854775808


def test_l5_modulo_operator() -> None:
    src = """
fn main() -> i64:
    a: i64 = 17
    b: i64 = 5
    return a % b
"""
    comp = compile_source(src)
    assert comp.ir is not None
    assert execute_ir(comp.ir) == 2


def test_l5_slice_compound_assignment() -> None:
    src = """
fn bump_first(s: &mut [i64]) -> i64:
    s[0] += 7
    return s[0]

fn main() -> i64:
    mut arr: i64[2] = [10, 20]
    return bump_first(&mut arr)
"""
    comp = compile_source(src)
    assert comp.ir is not None
    assert execute_ir(comp.ir) == 17


def test_l5_text_i64_map_direct_type_name() -> None:
    src = """
fn main() -> i64:
    mut m: text_i64_map = text_i64_map_new(4)
    return text_i64_map_len(&m)
"""
    comp = compile_source(src)
    assert comp.ir is not None
    assert execute_ir(comp.ir) == 0


# ---------------------------------------------------------------------------
# L6: sqrt non-dynamic and f64_trunc_i64 trapping effect
# ---------------------------------------------------------------------------


def test_l6_sqrt_is_not_dynamic_and_f64_trunc_is_not_pure() -> None:
    src = """
fn main() -> f64:
    x: f64 = 9.0
    return sqrt(x)
"""
    comp = compile_source(src)
    assert comp.semantic_model.contains_dynamic is False
    assert builtin_effect("f64_trunc_i64") is not BuiltinEffect.PURE


# ---------------------------------------------------------------------------
# L7: Multi-module foreign fn & AST rewriter completeness
# ---------------------------------------------------------------------------


def test_l7_module_compilation_preserves_foreign_fn() -> None:
    sources = {
        "main.s3": """
module main
from ext import helper
fn main() -> i64:
    return helper(5)
""",
        "ext.s3": """
module ext
foreign fn c_abs(x: i64) -> i64
export fn helper(x: i64) -> i64:
    return x + 1
""",
    }
    comp = compile_sources(sources, entry_module="main")
    assert len(comp.ast.foreign_functions) == 1


def test_l7_module_rewriter_handles_refs_deref_and_field_target() -> None:
    sources = {
        "main.s3": """
module main
from types import Box, idx, read_ref
fn main() -> i64:
    mut arr: i64[2] = [10, 42]
    return read_ref(&arr[idx()])
""",
        "types.s3": """
module types
export record Box:
    val: i64

export fn idx() -> tryte:
    return 1

export fn read_ref(p: &i64) -> i64:
    return *p
""",
    }
    comp = compile_sources(sources, entry_module="main")
    assert comp.ir is not None
    assert execute_ir(comp.ir) == 42


# ---------------------------------------------------------------------------
# L8: Diagnostics spans, Emulator NumericError, build-wasm JSON schema
# ---------------------------------------------------------------------------


def test_l8_diagnostics_populate_end_span() -> None:
    src = "fn main() -> i64:\n    return unknown_var\n"
    with pytest.raises(SemanticError) as exc:
        compile_source(src)
    assert exc.value.location is not None
    assert exc.value.location.end_line == 2
    assert exc.value.location.end_column is not None
    assert exc.value.location.end_column > exc.value.location.column
    diag = diagnostic_from_exception(exc.value, include_span=True)
    assert diag.source is not None
    assert diag.source.end_line == 2
    assert diag.source.end_column == exc.value.location.end_column


def test_l8_emulator_catches_numeric_error() -> None:
    src = """
fn main() -> i64:
    a: i64 = 10
    b: i64 = 0
    return a / b
"""
    comp = compile_source(src)
    assert comp.assembly is not None
    with pytest.raises(EmulatorError):
        Emulator().execute(comp.assembly)


def test_l8_build_wasm_json_diagnostic_uses_s3_schema(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad_src = tmp_path / "host_only.s3"
    bad_src.write_text(
        "fn main() -> i64:\n    mut b: bytes = bytes_new(4)\n    return bytes_len(&b)\n",
        encoding="utf-8",
    )
    rc = cli.main(["build-wasm", "--diagnostic-format", "json", str(bad_src)])
    assert rc == 1
    err = capsys.readouterr().err
    payload = json.loads(err)
    assert payload.get("schema") == "s3-diagnostic"
    assert payload.get("schema_version") == "1.0.0"
    assert "code" in payload and "category" in payload and "message" in payload
