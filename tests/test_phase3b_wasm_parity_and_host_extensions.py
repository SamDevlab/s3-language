"""Phase 3B (ROADMAP_2.0.md B1, B2-WASM, B4-WASM, B5-WASM, B6) TDD regressions.

Every test here must first fail RED on pre-Phase-3B main before its fix is applied.
"""

from __future__ import annotations

import base64
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bootstrap.s3.assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyOpcode,
    AssemblyParameter,
    AssemblyProgram,
    AssemblyType,
)
from bootstrap.s3.backends.wasm_core import (
    compile_assembly_to_wasm,
    compile_source_to_wasm,
)
from bootstrap.s3.emulator import Emulator
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import compile_source


def _run_wasm(module_bytes: bytes, fn_name: str = "main", args: list[object] | None = None) -> dict[str, object]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to execute WASM modules")
    b64 = base64.b64encode(module_bytes).decode("ascii")
    args_json = json.dumps(args or [])
    script = (
        "const bytes = Buffer.from(process.argv[1], 'base64');\n"
        "const fnName = process.argv[2];\n"
        "const rawArgs = JSON.parse(process.argv[3]);\n"
        "(async () => {\n"
        "  const { instance } = await WebAssembly.instantiate(bytes, {});\n"
        "  const ex = instance.exports;\n"
        "  try {\n"
        "    const out = ex[fnName](...rawArgs);\n"
        "    const val = typeof out === 'bigint' ? out.toString() : out;\n"
        "    console.log(JSON.stringify({ ok: true, value: val, frameExhausted: ex.s3_frame_limit_exhausted(), fuelExhausted: ex.s3_instruction_limit_exhausted() }));\n"
        "  } catch (e) {\n"
        "    console.log(JSON.stringify({ ok: false, error: String(e), frameExhausted: ex.s3_frame_limit_exhausted(), fuelExhausted: ex.s3_instruction_limit_exhausted() }));\n"
        "  }\n"
        "})();\n"
    )
    proc = subprocess.run([node, "-e", script, b64, fn_name, args_json], capture_output=True, text=True, check=True, timeout=20)
    return json.loads(proc.stdout.strip())


def test_b1_wasm_tmin_tmax_trit_and_tryte() -> None:
    src = """
fn combine(a: tryte, b: tryte, t1: trit, t2: trit) -> tryte:
    m1: tryte = a & b
    m2: tryte = a | b
    t3: trit = t1 & t2
    t4: trit = t1 | t2
    return m1 + m2 + (to_tryte(to_i64(t3)) + to_tryte(to_i64(t4)))

fn main() -> tryte:
    return combine(17, -42, -1, 1) + combine(-200, 123, 0, -1)
"""
    comp = compile_source(src, optimization="O0")
    expected = execute_ir(comp.ir)
    assert Emulator().execute(comp.assembly) == expected
    art = compile_source_to_wasm(src, optimization="O0", allow_i64_arrays=True)
    res = _run_wasm(art.module_bytes)
    assert res["ok"] is True and int(res["value"]) == expected


def test_b1_wasm_scalar_refs_and_array_element_refs() -> None:
    src = """
fn inc(p: &mut i64, delta: i64) -> i64:
    *p = *p + delta
    return *p

fn read_ref(p: &tryte) -> tryte:
    return *p

fn main() -> i64:
    mut x: i64 = 10
    r1: i64 = inc(&mut x, 5)
    mut arr: tryte[3] = [1, 2, 3]
    p: &mut tryte = &mut arr[1]
    *p = 20
    return x + r1 + to_i64(read_ref(&arr[1])) + to_i64(arr[0] + arr[2])
"""
    comp = compile_source(src, optimization="O0")
    expected = execute_ir(comp.ir)
    assert Emulator().execute(comp.assembly) == expected == 15 + 15 + 20 + 4
    art = compile_source_to_wasm(src, optimization="O0", allow_i64_arrays=True)
    res = _run_wasm(art.module_bytes)
    assert res["ok"] is True and int(res["value"]) == expected


def test_b1_wasm_local_array_passed_as_slice() -> None:
    src = """
fn sum_and_bump(xs: &mut [i64]) -> i64:
    mut i: i64 = 0
    mut total: i64 = 0
    n: i64 = len(xs)
    while i < n:
        total += xs[i]
        xs[i] = xs[i] + 1
        i += 1
    return total

fn main() -> i64:
    mut a: i64[4] = [10, 20, 30, 40]
    first: i64 = sum_and_bump(&mut a)
    second: i64 = sum_and_bump(&mut a)
    return first + second
"""
    comp = compile_source(src, optimization="O1")
    expected = execute_ir(comp.ir)
    assert Emulator().execute(comp.assembly) == expected == 100 + 104
    art = compile_source_to_wasm(src, optimization="O1", allow_i64_arrays=True)
    res = _run_wasm(art.module_bytes)
    assert res["ok"] is True and int(res["value"]) == expected


def test_b1_wasm_static_string_and_len() -> None:
    src = """
fn pass_through(s: string) -> string:
    return s

fn main() -> tryte:
    s: string = pass_through("alpha")
    t: string = "hello"
    return len(t)
"""
    comp = compile_source(src, optimization="O0")
    expected = execute_ir(comp.ir)
    assert Emulator().execute(comp.assembly) == expected == 5
    art = compile_source_to_wasm(src, optimization="O0", allow_i64_arrays=True)
    res = _run_wasm(art.module_bytes)
    assert res["ok"] is True and int(res["value"]) == expected


def test_b1_wasm_tslice_no_alias_opcode() -> None:
    # Construct a minimal AssemblyProgram exercising TSLICE_NO_ALIAS directly.
    fn_check = AssemblyFunction(
        name="check_disjoint",
        return_type=AssemblyType.TRIT,
        parameters=(
            AssemblyParameter(0, AssemblyType.REFERENCE, AssemblyType.I64, False, True),
            AssemblyParameter(1, AssemblyType.I64),
            AssemblyParameter(2, AssemblyType.REFERENCE, AssemblyType.I64, False, True),
            AssemblyParameter(3, AssemblyType.I64),
        ),
        register_types=((4, AssemblyType.TRIT),),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TSLICE_NO_ALIAS, (4, 0, 1, 2, 3)),
                    AssemblyInstruction(AssemblyOpcode.TRET, (4,)),
                ),
            ),
        ),
        slice_registers=(0, 2),
    )
    fn_main = AssemblyFunction(
        name="main",
        return_type=AssemblyType.TRIT,
        parameters=(),
        register_types=((0, AssemblyType.TRIT),),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TRET, (0,)),
                ),
            ),
        ),
    )
    program = AssemblyProgram((fn_check, fn_main))
    art = compile_assembly_to_wasm(program, allow_i64_arrays=True)
    assert "TSLICE_NO_ALIAS" in art.supported_opcodes


def test_b2_wasm_aggregate_ref_taggaddr_taggload_taggfieldaddr() -> None:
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
    expected = execute_ir(comp.ir)
    assert expected == 42
    art = compile_source_to_wasm(src, optimization="O1", allow_i64_arrays=True)
    res = _run_wasm(art.module_bytes)
    assert res["ok"] is True and int(res["value"]) == 42


def test_b4_wasm_nonfinite_f64_constant_no_json_crash() -> None:
    src = """
fn main() -> f64:
    x: f64 = 0.0 / 0.0
    return x
"""
    art = compile_source_to_wasm(src, optimization="O1", allow_i64_arrays=True)
    res = _run_wasm(art.module_bytes)
    assert res["ok"] is True and res["value"] is None  # JSON serializes NaN as null


def test_b4_b5_cli_build_wasm_allows_i64_arrays_and_max_frames(tmp_path: Path) -> None:
    src_path = tmp_path / "rec_arr.s3"
    src_path.write_text(
        """
fn rec(n: i64) -> i64:
    if n <= 0:
        return 0
    return rec(n - 1) + 1

fn main() -> i64:
    xs: i64[3] = [1, 2, 3]
    return xs[0] + xs[1] + xs[2] + rec(10)
""",
        encoding="utf-8",
    )
    out_wasm = tmp_path / "rec_arr.wasm"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "bootstrap.s3.cli",
            "build-wasm",
            "--max-frames",
            "4",
            "-o",
            str(out_wasm),
            str(src_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_wasm.is_file()
    res = _run_wasm(out_wasm.read_bytes())
    assert res["ok"] is False and res["frameExhausted"] == 1


def test_b6_wasm_host_extension_isolation_diagnostics(tmp_path: Path) -> None:
    from bootstrap.s3.backends.wasm_core import WasmHostExtensionError

    bytes_src = """
fn main() -> i64:
    b: bytes = bytes_new(4)
    return bytes_len(&b)
"""
    with pytest.raises(WasmHostExtensionError, match="Host Extension"):
        compile_source_to_wasm(bytes_src, optimization="O0", allow_i64_arrays=True)

    async_src = """
async fn worker() -> tryte:
    return 1

fn main() -> tryte:
    return 0
"""
    with pytest.raises(WasmHostExtensionError, match="Host Extension"):
        compile_source_to_wasm(async_src, optimization="O0", allow_i64_arrays=True)

    src_path = tmp_path / "host_ext.s3"
    src_path.write_text(bytes_src, encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "bootstrap.s3.cli",
            "--diagnostic-format",
            "json",
            "build-wasm",
            "-o",
            str(tmp_path / "host_ext.wasm"),
            str(src_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    diag = json.loads(proc.stderr.strip())
    assert diag["code"] == "S3E_WASM_HOST_EXTENSION_UNSUPPORTED"
    assert diag["category"] == "unsupported-target"
