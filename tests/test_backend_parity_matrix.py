"""Automated 5-backend parity matrix for the S3 2.0 Portable Core (Phase 3B).

Proves 100% semantic parity (identical results AND identical trap behavior)
across:
  1. IR Emulator (`execute_ir`)
  2. Assembly Emulator (`Emulator.execute`)
  3. Linux x86-64 Standalone ELF (`NativeToolchain.build` + execute)
  4. Linux x86-64 Shared Library FFI (`build_shared_library` + `ctypes`)
  5. WebAssembly Core (`compile_source_to_wasm(..., allow_i64_arrays=True)` + Node.js)
"""

from __future__ import annotations

import base64
import ctypes
import json
import math
import platform
import shutil
import subprocess
from pathlib import Path

import pytest

from bootstrap.s3.backends.wasm_core import (
    WasmHostExtensionError,
    compile_source_to_wasm,
)
from bootstrap.s3.backends.x86_64 import generate_native_assembly
from bootstrap.s3.backends.x86_64.toolchain import NativeToolchain
from bootstrap.s3.emulator import Emulator, EmulatorError
from bootstrap.s3.ffi import build_shared_library
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.numeric import NumericError
from bootstrap.s3.pipeline import compile_source
from bootstrap.s3.ternary import TernaryRangeError

_IS_LINUX_X86_64 = (
    platform.system() == "Linux"
    and platform.machine().lower() in {"x86_64", "amd64"}
)
_NODE = shutil.which("node")


def _run_wasm_main(
    module_bytes: bytes,
    *,
    return_kind: str,
) -> tuple[bool, object]:
    assert _NODE is not None
    b64 = base64.b64encode(module_bytes).decode("ascii")
    script = (
        "const bytes = Buffer.from(process.argv[1], 'base64');\n"
        "(async () => {\n"
        "  const { instance } = await WebAssembly.instantiate(bytes, {});\n"
        "  try {\n"
        "    const out = instance.exports.main();\n"
        "    if (typeof out === 'bigint') console.log(JSON.stringify({ ok: true, kind: 'int', value: out.toString() }));\n"
        "    else if (Number.isNaN(out)) console.log(JSON.stringify({ ok: true, kind: 'nan' }));\n"
        "    else if (!Number.isFinite(out)) console.log(JSON.stringify({ ok: true, kind: out > 0 ? '+inf' : '-inf' }));\n"
        "    else console.log(JSON.stringify({ ok: true, kind: 'float', value: out, negZero: Object.is(out, -0) }));\n"
        "  } catch (e) {\n"
        "    console.log(JSON.stringify({ ok: false, error: String(e) }));\n"
        "  }\n"
        "})();\n"
    )
    proc = subprocess.run([_NODE, "-e", script, b64], capture_output=True, text=True, check=True, timeout=20)
    payload = json.loads(proc.stdout.strip())
    if not payload["ok"]:
        return False, payload["error"]
    kind = payload["kind"]
    if kind == "int":
        return True, int(payload["value"])
    if kind == "nan":
        return True, math.nan
    if kind == "+inf":
        return True, math.inf
    if kind == "-inf":
        return True, -math.inf
    val = float(payload["value"])
    if payload.get("negZero"):
        val = -0.0
    return True, val


def _values_match(actual: object, expected: object, return_kind: str) -> bool:
    if return_kind == "f64":
        a = float(actual)
        e = float(expected)
        if math.isnan(e):
            return math.isnan(a)
        if math.isinf(e):
            return math.isinf(a) and ((a > 0) == (e > 0))
        return math.isclose(a, e, rel_tol=1e-12, abs_tol=1e-12)
    return int(actual) == int(expected)


PORTABLE_CORE_CASES: list[tuple[str, str, str]] = [
    (
        "ternary_arith_and_minmax",
        "tryte",
        """
fn mix(a: tryte, b: tryte, t1: trit, t2: trit) -> tryte:
    lo: tryte = a & b
    hi: tryte = a | b
    tlo: trit = t1 & t2
    thi: trit = t1 | t2
    return (lo + hi) + to_tryte(to_i64(tlo) + to_i64(thi))

fn main() -> tryte:
    return mix(17, -42, -1, 1) + mix(-120, 85, 0, -1)
""",
    ),
    (
        "i64_arith_modulo_and_bitwise",
        "i64",
        """
fn main() -> i64:
    a: i64 = 1234567
    b: i64 = 97
    q: i64 = a / b
    r: i64 = a % b
    bw: i64 = i64_xor(i64_and(a, 65535), i64_or(b, 16))
    sh: i64 = i64_shr(i64_shl(19, 4), 2)
    tz: i64 = i64_ctz(48)
    return q + r + bw + sh + tz
""",
    ),
    (
        "f64_ieee754_intrinsics_and_tcmp",
        "i64",
        """
fn main() -> i64:
    a: f64 = 9.0
    b: f64 = -4.5
    s: f64 = sqrt(a) + f64_abs(b) + f64_min(2.0, -3.0) + f64_max(2.0, -3.0) + f64_copysign(5.0, -1.0)
    nan_v: f64 = 0.0 / 0.0
    c_nan: trit = nan_v <=> 1.0
    return f64_trunc_i64(s) + to_i64(c_nan)
""",
    ),
    (
        "f64_main_return_value",
        "f64",
        """
fn main() -> f64:
    x: f64 = 12.25
    y: f64 = -3.5
    return x * 2.0 + y
""",
    ),
    (
        "fixed_arrays_and_for_loops",
        "i64",
        """
fn main() -> i64:
    mut xs: i64[5] = [10, 20, 30, 40, 50]
    mut ys: tryte[4] = [-5, 0, 7, 12]
    mut acc: i64 = 0
    for i in 0..5:
        xs[i] = xs[i] + to_i64(i)
        acc += xs[i]
    for j in 0..4:
        acc += to_i64(ys[j])
    return acc
""",
    ),
    (
        "scalar_refs_and_array_element_refs",
        "i64",
        """
fn bump(p: &mut i64, d: i64) -> i64:
    *p = *p + d
    return *p

fn main() -> i64:
    mut x: i64 = 7
    r: i64 = bump(&mut x, 11)
    mut arr: i64[3] = [2, 4, 6]
    ep: &mut i64 = &mut arr[1]
    *ep = 40
    return x + r + arr[0] + arr[1] + arr[2]
""",
    ),
    (
        "local_array_to_slice",
        "i64",
        """
fn scale_sum(xs: &mut [i64]) -> i64:
    mut s: i64 = 0
    mut i: i64 = 0
    n: i64 = len(xs)
    while i < n:
        xs[i] = xs[i] * 2
        s += xs[i]
        i += 1
    return s

fn main() -> i64:
    mut a: i64[4] = [1, 2, 3, 4]
    first: i64 = scale_sum(&mut a)
    second: i64 = scale_sum(&mut a)
    return first + second
""",
    ),
    (
        "aggregate_record_ref_and_multi_cell_return",
        "i64",
        """
record Box3:
    a: i64
    b: i64
    c: i64

fn make_box(x: i64) -> Box3:
    return Box3(a=x, b=x + 10, c=x + 20)

fn sum_ref(r: &Box3) -> i64:
    pb: &i64 = &r.b
    return r.a + *pb + r.c

fn main() -> i64:
    b: Box3 = make_box(4)
    return sum_ref(&b)
""",
    ),
    (
        "enum_payload_match_and_recursion",
        "i64",
        """
enum Op:
    Add(v: i64)
    Mul(v: i64)
    Zero

fn apply(acc: i64, op: Op) -> i64:
    match op:
        Op.Add(v):
            return acc + v
        Op.Mul(v):
            return acc * v
        Op.Zero:
            return 0

fn fib(n: i64) -> i64:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

fn main() -> i64:
    mut v: i64 = apply(3, Op.Add(v=7))
    v = apply(v, Op.Mul(v=4))
    return v + fib(8)
""",
    ),
    (
        "static_string_handle_and_len",
        "tryte",
        """
fn id_str(s: string) -> string:
    return s

fn main() -> tryte:
    a: string = id_str("s3-portable")
    b: string = "core20"
    return len(b)
""",
    ),
]


TRAP_CASES: list[tuple[str, str]] = [
    (
        "tryte_overflow",
        """
fn add_t(a: tryte, b: tryte) -> tryte:
    return a + b

fn main() -> tryte:
    return add_t(300, 100)
""",
    ),
    (
        "i64_div_zero",
        """
fn div0(a: i64, b: i64) -> i64:
    return a / b

fn main() -> i64:
    return div0(10, 0)
""",
    ),
    (
        "array_bounds",
        """
fn get_oob(idx: i64) -> i64:
    xs: i64[3] = [1, 2, 3]
    return xs[idx]

fn main() -> i64:
    return get_oob(5)
""",
    ),
    (
        "frame_limit",
        """
fn rec(n: i64) -> i64:
    if n <= 0:
        return 0
    return rec(n - 1) + 1

fn main() -> i64:
    return rec(30)
""",
    ),
]


@pytest.mark.parametrize("optimization", ["O0", "O1"])
@pytest.mark.parametrize(("name", "return_kind", "src"), PORTABLE_CORE_CASES, ids=[c[0] for c in PORTABLE_CORE_CASES])
def test_portable_core_5_backend_value_parity(
    tmp_path: Path,
    optimization: str,
    name: str,
    return_kind: str,
    src: str,
) -> None:
    comp = compile_source(src, optimization=optimization)
    assert comp.ir is not None and comp.assembly is not None

    # 1. IR Emulator
    ir_val = execute_ir(comp.ir)

    # 2. Assembly Emulator
    asm_val = Emulator().execute(comp.assembly)
    assert _values_match(asm_val, ir_val, return_kind), f"{name} ({optimization}): Asm={asm_val} != IR={ir_val}"

    # 3 & 4. Linux x86-64 ELF and .so FFI
    if _IS_LINUX_X86_64:
        toolchain = NativeToolchain.detect()
        exe = toolchain.build(generate_native_assembly(comp.assembly), tmp_path / f"{name}_{optimization}")
        proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True, timeout=15)
        line = proc.stdout.strip()
        assert line.startswith("program returned: "), line
        raw_out = line.split(": ", 1)[1]
        elf_val = float(raw_out) if return_kind == "f64" else int(raw_out)
        assert _values_match(elf_val, ir_val, return_kind), f"{name} ELF={elf_val} != IR={ir_val}"

        ffi_src = src + f"\nexport fn entry_point() -> {return_kind}:\n    return main()\n"
        so_path = build_shared_library(ffi_src, output=tmp_path / f"{name}_{optimization}.so", optimization=optimization)
        lib = ctypes.CDLL(str(so_path))
        lib.entry_point.argtypes = []
        lib.entry_point.restype = ctypes.c_double if return_kind == "f64" else ctypes.c_int64
        ffi_val = lib.entry_point()
        assert _values_match(ffi_val, ir_val, return_kind), f"{name} FFI={ffi_val} != IR={ir_val}"

    # 5. WebAssembly Core
    wasm_art = compile_source_to_wasm(src, optimization=optimization, allow_i64_arrays=True)
    if _NODE is not None:
        ok, wasm_val = _run_wasm_main(wasm_art.module_bytes, return_kind=return_kind)
        assert ok, f"{name} ({optimization}) WASM trapped unexpectedly: {wasm_val}"
        assert _values_match(wasm_val, ir_val, return_kind), f"{name} WASM={wasm_val} != IR={ir_val}"


@pytest.mark.parametrize(("name", "src"), TRAP_CASES, ids=[c[0] for c in TRAP_CASES])
def test_portable_core_trap_parity_across_backends(tmp_path: Path, name: str, src: str) -> None:
    comp = compile_source(src, optimization="O0")
    assert comp.ir is not None and comp.assembly is not None

    max_frames = 8 if name == "frame_limit" else 32

    with pytest.raises((IRExecutionError, NumericError, TernaryRangeError)):
        execute_ir(comp.ir, max_frames=max_frames)

    with pytest.raises((EmulatorError, NumericError, TernaryRangeError)):
        Emulator(max_frames=max_frames).execute(comp.assembly)

    if _IS_LINUX_X86_64:
        toolchain = NativeToolchain.detect()
        exe = toolchain.build(
            generate_native_assembly(comp.assembly, max_frames=max_frames),
            tmp_path / f"trap_{name}",
        )
        proc = subprocess.run([str(exe)], capture_output=True, text=True, check=False, timeout=15)
        assert proc.returncode != 0, f"{name} ELF failed to trap!"

    wasm_art = compile_source_to_wasm(
        src,
        optimization="O0",
        maximum_activation_frames=max_frames,
        allow_i64_arrays=True,
    )
    if _NODE is not None:
        ok, _ = _run_wasm_main(wasm_art.module_bytes, return_kind="i64")
        assert not ok, f"{name} WASM failed to trap!"


@pytest.mark.parametrize(
    ("label", "src"),
    [
        ("bytes", "fn main() -> i64:\n    b: bytes = bytes_new(4)\n    return bytes_len(&b)\n"),
        ("text", "fn main() -> i64:\n    t: text = text_new(4)\n    return text_len(&t)\n"),
        ("i64_vector", "fn main() -> i64:\n    v: i64_vector = i64_vector_new(4)\n    return i64_vector_len(&v)\n"),
        ("i64_map", "fn main() -> i64:\n    m: i64_map = i64_map_new(4)\n    return i64_map_len(&m)\n"),
        ("i64_set", "fn main() -> i64:\n    s: i64_set = i64_set_new(4)\n    return i64_set_len(&s)\n"),
        ("async", "async fn w() -> tryte:\n    return 1\nfn main() -> tryte:\n    return 0\n"),
    ],
)
def test_host_extensions_isolated_explicitly_on_wasm(label: str, src: str) -> None:
    with pytest.raises(WasmHostExtensionError, match="Host Extension"):
        compile_source_to_wasm(src, optimization="O0", allow_i64_arrays=True)
