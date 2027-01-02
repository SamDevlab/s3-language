"""Phase 3A (ROADMAP_2.0.md B2, B3, B4-x86_64, B5-core/x86_64, B7) TDD regressions.

Every item must first fail RED on pre-Phase-3A main before its fix is applied.
"""

from __future__ import annotations

import ctypes
import math
import platform
import subprocess
from pathlib import Path

import pytest

from bootstrap.s3.assembly import parse_assembly
from bootstrap.s3.backends.x86_64 import generate_native_assembly
from bootstrap.s3.backends.x86_64.toolchain import NativeToolchain, assembly_program_digest
from bootstrap.s3.emulator import Emulator
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.pipeline import compile_source

_IS_LINUX_X86_64 = (
    platform.system() == "Linux"
    and platform.machine().lower() in {"x86_64", "amd64"}
)


def test_b2_aggregate_ref_emulator_and_x86_64(tmp_path: Path) -> None:
    src = """
record Triple:
    a: i64
    b: i64
    c: i64

fn read_triple(r: &Triple) -> i64:
    p: &i64 = &r.b
    return r.a + *p + r.c

fn main() -> i64:
    t: Triple = Triple(a=10, b=20, c=12)
    return read_triple(&t)
"""
    comp = compile_source(src, optimization="O1")
    assert comp.ir is not None and comp.assembly is not None
    assert execute_ir(comp.ir) == 42
    assert Emulator().execute(comp.assembly) == 42

    if _IS_LINUX_X86_64:
        exe = NativeToolchain.detect().build(generate_native_assembly(comp.assembly), tmp_path / "agg_ref")
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True, timeout=15)
        assert out.stdout.strip() == "program returned: 42"


def test_b3_emulator_executes_slices_and_slice_no_alias() -> None:
    src = """
fn scale_add(dst: &mut [f64], src: &[f64]) -> i64:
    mut i: i64 = 0
    n: i64 = len(dst)
    while i < n:
        dst[i] = dst[i] + src[i] * 2.0
        i += 1
    return n

fn main() -> i64:
    mut a: f64[8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    b: f64[8] = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    n: i64 = scale_add(&mut a, &b)
    return n + f64_trunc_i64(a[0] + a[7])
"""
    comp_o0 = compile_source(src, optimization="O0")
    comp_o1 = compile_source(src, optimization="O1")
    assert comp_o0.ir is not None and comp_o0.assembly is not None and comp_o1.assembly is not None
    expected = execute_ir(comp_o0.ir)
    assert expected == 8 + 21 + 28
    assert Emulator().execute(comp_o0.assembly) == expected
    assert Emulator().execute(comp_o1.assembly) == expected


def test_b3_emulator_returns_multi_cell_main() -> None:
    src = """
record Pair:
    x: i64
    y: i64

fn make_pair() -> Pair:
    return Pair(x=11, y=29)

fn main() -> i64:
    p: Pair = make_pair()
    return p.x + p.y
"""
    comp = compile_source(src, optimization="O0")
    assert comp.ir is not None and comp.assembly is not None
    assert execute_ir(comp.ir, entry="make_pair") == (11, 29)
    assert Emulator().execute(comp.assembly, entry="make_pair") == (11, 29)


def test_b4_x86_64_toolchain_digest_with_static_strings() -> None:
    src = """
fn main() -> tryte:
    s: string = "hello"
    return len(s)
"""
    comp = compile_source(src, optimization="O0")
    assert comp.assembly is not None
    digest = assembly_program_digest(comp.assembly)
    assert isinstance(digest, str) and len(digest) == 64


@pytest.mark.s3_native
@pytest.mark.skipif(not _IS_LINUX_X86_64, reason="requires Linux x86-64 native toolchain")
@pytest.mark.parametrize(
    ("expr", "expected_val"),
    [
        ("0.5", 0.5),
        ("-12.25", -12.25),
        ("0.0", 0.0),
        ("123456.75", 123456.75),
    ],
)
def test_b4_x86_64_elf_main_returns_f64(tmp_path: Path, expr: str, expected_val: float) -> None:
    src = f"fn main() -> f64:\n    return {expr}\n"
    comp = compile_source(src, optimization="O1")
    assert comp.assembly is not None
    exe = NativeToolchain.detect().build(generate_native_assembly(comp.assembly), tmp_path / "f64_main")
    proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True, timeout=15)
    line = proc.stdout.strip()
    assert line.startswith("program returned: "), f"unexpected stdout: {line!r}"
    parsed = float(line.split(": ", 1)[1])
    assert math.isclose(parsed, expected_val, rel_tol=1e-12, abs_tol=1e-12)


def test_b5_ir_emulator_enforces_max_frames_and_max_instructions() -> None:
    loop_src = """
fn main() -> i64:
    mut i: i64 = 0
    while i >= 0:
        i += 1
    return i
"""
    comp_loop = compile_source(loop_src, optimization="O0")
    assert comp_loop.ir is not None
    with pytest.raises(IRExecutionError, match="instruction limit"):
        execute_ir(comp_loop.ir, max_instructions=25)

    rec_src = """
fn rec(n: i64) -> i64:
    if n <= 0:
        return 0
    return rec(n - 1) + 1

fn main() -> i64:
    return rec(20)
"""
    comp_rec = compile_source(rec_src, optimization="O0")
    assert comp_rec.ir is not None
    with pytest.raises(IRExecutionError, match="frame limit"):
        execute_ir(comp_rec.ir, max_frames=5)


@pytest.mark.s3_native
@pytest.mark.skipif(not _IS_LINUX_X86_64, reason="requires Linux x86-64 native toolchain")
def test_b5_ffi_max_frames_and_reset_fuel(tmp_path: Path) -> None:
    from bootstrap.s3.ffi import build_shared_library

    src = """
export fn sum_to(n: i64) -> i64:
    mut i: i64 = 0
    mut s: i64 = 0
    while i < n:
        s += i
        i += 1
    return s

export fn main() -> i64:
    return 0
"""
    so_path = build_shared_library(
        src,
        output=tmp_path / "fuel_test.so",
        optimization="O1",
        max_instructions=200,
        max_frames=16,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.sum_to.argtypes = [ctypes.c_int64]
    lib.sum_to.restype = ctypes.c_int64
    lib.s3_reset_fuel.argtypes = []
    lib.s3_reset_fuel.restype = None
    lib.s3_set_fuel.argtypes = [ctypes.c_int64]
    lib.s3_set_fuel.restype = None
    lib.s3_remaining_fuel.argtypes = []
    lib.s3_remaining_fuel.restype = ctypes.c_int64

    # Repeated calls would exceed 200 instructions without s3_reset_fuel!
    for _ in range(25):
        lib.s3_reset_fuel()
        assert lib.s3_remaining_fuel() == 200
        assert lib.sum_to(10) == 45
        assert lib.s3_remaining_fuel() < 200

    lib.s3_set_fuel(500)
    assert lib.s3_remaining_fuel() == 500
    assert lib.sum_to(20) == 190


@pytest.mark.s3_native
@pytest.mark.skipif(not _IS_LINUX_X86_64, reason="requires Linux x86-64 native toolchain")
def test_b5_x86_64_sret_with_f64_parameters(tmp_path: Path) -> None:
    src = """
record PairF:
    lo: f64
    hi: f64

fn make_pair(a: f64, k: i64, b: f64) -> PairF:
    return PairF(lo=a + 1.5, hi=b * 2.0 + to_f64(k))

fn main() -> i64:
    p: PairF = make_pair(2.5, 10, 3.0)
    return f64_trunc_i64(p.lo + p.hi)
"""
    comp = compile_source(src, optimization="O1")
    assert comp.ir is not None and comp.assembly is not None
    expected = execute_ir(comp.ir)
    assert expected == 20  # (2.5 + 1.5) + (3.0 * 2.0 + 10.0) = 4 + 16 = 20
    exe = NativeToolchain.detect().build(generate_native_assembly(comp.assembly), tmp_path / "sret_f64")
    proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True, timeout=15)
    assert proc.stdout.strip() == f"program returned: {expected}"


def test_b7_assembly_roundtrip_o1_tvec_slices_and_aggref() -> None:
    src_vec = """
fn scale_add(dst: &mut [f64], src: &[f64]) -> i64:
    mut i: i64 = 0
    n: i64 = len(dst)
    while i < n:
        dst[i] = dst[i] + src[i] * 2.0
        i += 1
    return n

fn main() -> i64:
    mut a: f64[8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    b: f64[8] = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    return scale_add(&mut a, &b)
"""
    comp_vec = compile_source(src_vec, optimization="O1")
    assert comp_vec.assembly is not None
    rendered_vec = comp_vec.assembly.render()
    reparsed_vec = parse_assembly(rendered_vec)
    assert len(reparsed_vec.functions) == len(comp_vec.assembly.functions)

    src_agg = """
record Triple:
    a: i64
    b: i64
    c: i64

fn sum3(t: &Triple) -> i64:
    return t.a + t.b + t.c

fn main() -> i64:
    t: Triple = Triple(a=1, b=2, c=3)
    return sum3(&t)
"""
    comp_agg = compile_source(src_agg, optimization="O0")
    assert comp_agg.assembly is not None
    rendered_agg = comp_agg.assembly.render()
    reparsed_agg = parse_assembly(rendered_agg)
    assert len(reparsed_agg.functions) == len(comp_agg.assembly.functions)
