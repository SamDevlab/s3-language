"""Phase 2 minimal cross-backend differential fuzzer (ROADMAP_2.0.md C2-min).

Generates deterministic programs covering trit, tryte, i64, f64 (including
IEEE-754 -0.0 / NaN / f64_min / f64_max / TCMP), modulo %, control flow,
for/while loops, and compound assignments, then verifies semantic agreement
across:
  - O0 IR Emulator (reference)
  - O1 IR Emulator (with SSA per-pass verification enabled)
  - O1 Assembly Emulator
  - O1 x86-64 Native (.so FFI on Linux x86-64)
  - O1 WebAssembly Core (via Node.js when available)
"""

from __future__ import annotations

import ctypes
import json
import math
import platform
import random
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import pytest

from bootstrap.s3 import ssa_opt
from bootstrap.s3.backends.wasm_core import compile_result_to_wasm
from bootstrap.s3.emulator import Emulator, EmulatorError
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.numeric import NumericError
from bootstrap.s3.pipeline import compile_source
from bootstrap.s3.ssa import SSABuilder
from bootstrap.s3.ternary import TernaryRangeError

_IS_LINUX_X86_64 = (
    platform.system() == "Linux"
    and platform.machine().lower() in {"x86_64", "amd64"}
)
_NODE = shutil.which("node")


def _f64_same(a: float, b: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isnan(a) or math.isnan(b):
        return False
    return struct.pack("<d", float(a)) == struct.pack("<d", float(b))


def _gen_i64_body(rng: random.Random) -> str:
    """Generate a deterministic safe i64 function body exercising +, -, *, /, %, loops, if."""
    a = rng.randint(-50, 50)
    b = rng.randint(-50, 50)
    d = rng.choice([-7, -3, -2, 2, 3, 5, 7, 11])
    lines = [
        f"    mut acc: i64 = {a}",
        f"    mut step: i64 = {rng.choice([-2, -1, 1, 2])}",
    ]
    kind = rng.randrange(4)
    if kind == 0:
        lines.extend(
            [
                f"    mut x: i64 = {b}",
                f"    acc += (x * {rng.randint(-5, 5)}) - ({a} / {d})",
                f"    acc += (acc % {d})",
                f"    if 0 < acc:",
                f"        acc -= {rng.randint(1, 9)}",
                "    else:",
                f"        acc += {rng.randint(1, 9)}",
            ]
        )
    elif kind == 1:
        start = rng.randint(1, 8)
        end = rng.randint(1, 8)
        lines.extend(
            [
                f"    for i: i64 in range({start}, {end}, step):",
                f"        acc += (i * 3) % {d}",
            ]
        )
    elif kind == 2:
        n = rng.randint(1, 10)
        lines.extend(
            [
                f"    mut i: i64 = 0",
                f"    while i < {n}:",
                f"        acc += (i + {b}) % {d}",
                "        i += 1",
            ]
        )
    else:
        lines.extend(
            [
                f"    mut arr: i64[4] = [{a}, {b}, {d}, {a + b}]",
                f"    idx: i64 = {rng.randrange(4)}",
                f"    arr[idx] += {rng.randint(-10, 10)}",
                "    acc = arr[0] + arr[1] - arr[2] + arr[3]",
            ]
        )
    lines.append("    return acc")
    return "\n".join(lines)


def _gen_tryte_body(rng: random.Random) -> str:
    """Generate a deterministic safe tryte function body (never overflows [-364, 364])."""
    a = rng.randint(-60, 60)
    b = rng.randint(-60, 60)
    c = rng.randint(-40, 40)
    op = rng.choice(["+", "-"])
    lines = [
        f"    mut x: tryte = {a}",
        f"    y: tryte = {b}",
        f"    x = (x {op} y) + (~({c}))",
        "    match x <=> 0:",
        "        -1:",
        "            x += 7",
        "        0:",
        "            x += 1",
        "        1:",
        "            x -= 7",
        "    return x",
    ]
    return "\n".join(lines)


def _gen_f64_body(rng: random.Random) -> str:
    """Generate a deterministic f64 body exercising -0.0, NaN, f64_min/max, sqrt, copysign, <=>."""
    mode = rng.randrange(5)
    if mode == 0:
        return (
            "    mut z: f64 = -0.0\n"
            "    return z + 0.0"
        )
    if mode == 1:
        a = rng.choice(["-0.0", "0.0", "-3.5", "2.25"])
        b = rng.choice(["-0.0", "0.0", "1.5", "-4.0"])
        fn = rng.choice(["f64_min", "f64_max", "f64_copysign"])
        return (
            f"    a: f64 = {a}\n"
            f"    b: f64 = {b}\n"
            f"    return {fn}(a, b)"
        )
    if mode == 2:
        v = rng.choice(["0.0", "1.0", "4.0", "9.0", "16.0", "2.25"])
        return (
            f"    x: f64 = {v}\n"
            "    return sqrt(x) + f64_abs(-1.5)"
        )
    if mode == 3:
        # NaN propagation via 0.0 / 0.0 in f64_min / f64_max
        fn = rng.choice(["f64_min", "f64_max"])
        order = rng.randrange(2)
        args = "(nan_v, 1.0)" if order == 0 else "(1.0, nan_v)"
        return (
            "    z: f64 = 0.0\n"
            "    nan_v: f64 = z / z\n"
            f"    return {fn}{args}"
        )
    a = rng.choice([-4.5, -1.25, 0.0, 2.5, 6.75])
    b = rng.choice([-2.0, 0.5, 1.5, 4.0])
    return (
        f"    mut x: f64 = {a}\n"
        f"    y: f64 = {b}\n"
        "    x += y * 2.0\n"
        "    return x - y"
    )


def _gen_trit_body(rng: random.Random) -> str:
    """Generate a deterministic trit logic + f64 NaN TCMP body."""
    mode = rng.randrange(3)
    if mode == 0:
        return (
            "    z: f64 = 0.0\n"
            "    nan_v: f64 = z / z\n"
            "    return nan_v <=> 1.0"
        )
    a = rng.randint(-10, 10)
    b = rng.randint(-10, 10)
    if mode == 1:
        return (
            f"    a: i64 = {a}\n"
            f"    b: i64 = {b}\n"
            "    if 0 < a and a <= b:\n"
            "        return -1\n"
            "    if not (a == b):\n"
            "        return 1\n"
            "    return 0"
        )
    return (
        f"    a: tryte = {a}\n"
        f"    b: tryte = {b}\n"
        "    return a <=> b"
    )


def _build_fuzzer_corpus(seed: int = 20270102) -> list[tuple[str, str, str]]:
    """Return 60 deterministic (name, return_type, body) cases."""
    rng = random.Random(seed)
    cases: list[tuple[str, str, str]] = []
    for i in range(20):
        cases.append((f"fuzz_i64_{i}", "i64", _gen_i64_body(rng)))
    for i in range(15):
        cases.append((f"fuzz_tryte_{i}", "tryte", _gen_tryte_body(rng)))
    for i in range(15):
        cases.append((f"fuzz_f64_{i}", "f64", _gen_f64_body(rng)))
    for i in range(10):
        cases.append((f"fuzz_trit_{i}", "trit", _gen_trit_body(rng)))
    return cases


def _run_wasm_batch(wasm_bytes: bytes, entries: list[tuple[str, str]]) -> dict[str, object]:
    """Execute exported 0-arg functions in a single Node.js process."""
    with tempfile.TemporaryDirectory() as tmp:
        wasm_path = Path(tmp) / "fuzz.wasm"
        wasm_path.write_bytes(wasm_bytes)
        script = (
            "const fs = require('fs');\n"
            "const bytes = fs.readFileSync(process.argv[1]);\n"
            "const entries = JSON.parse(process.argv[2]);\n"
            "(async () => {\n"
            "  const { instance } = await WebAssembly.instantiate(bytes, {});\n"
            "  const out = {};\n"
            "  for (const [name, ty] of entries) {\n"
            "    if (instance.exports.s3_reset_fuel) instance.exports.s3_reset_fuel();\n"
            "    const raw = instance.exports[name]();\n"
            "    if (ty === 'f64') {\n"
            "      const buf = new ArrayBuffer(8);\n"
            "      const dv = new DataView(buf);\n"
            "      if (typeof raw === 'bigint') dv.setBigInt64(0, raw, true);\n"
            "      else dv.setFloat64(0, raw, true);\n"
            "      out[name] = dv.getBigUint64(0, true).toString();\n"
            "    } else {\n"
            "      out[name] = raw.toString();\n"
            "    }\n"
            "  }\n"
            "  process.stdout.write(JSON.stringify(out));\n"
            "})().catch(e => { console.error(e); process.exit(1); });\n"
        )
        proc = subprocess.run(
            [_NODE, "-e", script, str(wasm_path), json.dumps(entries)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        raw = json.loads(proc.stdout)
        decoded: dict[str, object] = {}
        for name, ty in entries:
            if ty == "f64":
                bits = int(raw[name])
                decoded[name] = struct.unpack("<d", struct.pack("<Q", bits))[0]
            else:
                decoded[name] = int(raw[name])
        return decoded


@pytest.mark.s3_differential
def test_differential_fuzzer_v2_60_programs_all_backends(tmp_path: Path) -> None:
    """60 deterministic programs agree across O0/O1 IR, SSA verify, Asm, x86-64, and WASM."""
    cases = _build_fuzzer_corpus()
    assert len(cases) == 60

    # Assemble all 60 functions into a single multi-function module for fast
    # batched x86-64 (.so) and WASM compilation, while also verifying SSA per-pass
    # optimization and IR/Asm emulators across every single function.
    parts = [f"export fn {name}() -> {ret}:\n{body}\n" for name, ret, body in cases]
    parts.append("export fn main() -> i64:\n    return 0\n")
    full_source = "\n".join(parts)

    comp_o0 = compile_source(full_source, optimization="O0")
    comp_o1 = compile_source(full_source, optimization="O1")
    assert comp_o0.ir is not None and comp_o1.ir is not None and comp_o1.assembly is not None

    # Verify every SSA optimization pass preserves IR invariants on the full 60-function corpus.
    for ir_fn in comp_o0.ir.functions:
        ssa_opt.run_fixpoint_pipeline(
            SSABuilder.build_function(ir_fn),
            verify_each_pass=True,
        )

    o0_results: dict[str, object] = {}
    o1_ir_results: dict[str, object] = {}
    o1_asm_results: dict[str, object] = {}
    asm_emu = Emulator()

    for name, ret, _ in cases:
        v_o0 = execute_ir(comp_o0.ir, entry=name)
        v_o1 = execute_ir(comp_o1.ir, entry=name)
        v_asm = asm_emu.execute(comp_o1.assembly, entry=name)
        o0_results[name] = v_o0
        o1_ir_results[name] = v_o1
        o1_asm_results[name] = v_asm
        if ret == "f64":
            assert _f64_same(v_o0, v_o1), f"O0 vs O1 IR mismatch in {name}: {v_o0!r} vs {v_o1!r}"
            assert _f64_same(v_o0, v_asm), f"O0 IR vs O1 Asm mismatch in {name}: {v_o0!r} vs {v_asm!r}"
        else:
            assert v_o0 == v_o1, f"O0 vs O1 IR mismatch in {name}: {v_o0!r} vs {v_o1!r}"
            assert v_o0 == v_asm, f"O0 IR vs O1 Asm mismatch in {name}: {v_o0!r} vs {v_asm!r}"

    # Native x86-64 (.so FFI) differential check on Linux x86-64
    if _IS_LINUX_X86_64:
        from bootstrap.s3.ffi import build_shared_library

        so_path = build_shared_library(
            full_source,
            output=tmp_path / "fuzzer_v2.so",
            optimization="O1",
        )
        lib = ctypes.CDLL(str(so_path))
        for name, ret, _ in cases:
            fn = getattr(lib, name)
            fn.argtypes = []
            fn.restype = ctypes.c_double if ret == "f64" else ctypes.c_int64
            native_val = fn()
            ref_val = o0_results[name]
            if ret == "f64":
                assert _f64_same(ref_val, native_val), (
                    f"IR vs x86-64 native mismatch in {name}: {ref_val!r} vs {native_val!r}"
                )
            else:
                assert ref_val == native_val, (
                    f"IR vs x86-64 native mismatch in {name}: {ref_val!r} vs {native_val!r}"
                )

    # WebAssembly Core differential check when Node.js is available
    if _NODE is not None:
        artifact = compile_result_to_wasm(
            comp_o1,
            full_source,
            allow_i64_arrays=True,
        )
        wasm_results = _run_wasm_batch(
            artifact.module_bytes,
            [(name, ret) for name, ret, _ in cases],
        )
        for name, ret, _ in cases:
            ref_val = o0_results[name]
            wasm_val = wasm_results[name]
            if ret == "f64":
                assert _f64_same(ref_val, wasm_val), (
                    f"IR vs WASM mismatch in {name}: {ref_val!r} vs {wasm_val!r}"
                )
            else:
                assert ref_val == wasm_val, (
                    f"IR vs WASM mismatch in {name}: {ref_val!r} vs {wasm_val!r}"
                )


@pytest.mark.s3_differential
@pytest.mark.parametrize(
    ("label", "src"),
    [
        (
            "tryte_overflow",
            "fn main() -> tryte:\n    mut x: tryte = 364\n    return x + 1\n",
        ),
        (
            "i64_div_zero",
            "fn main() -> i64:\n    mut a: i64 = 10\n    mut b: i64 = 0\n    return a / b\n",
        ),
        (
            "i64_mod_zero",
            "fn main() -> i64:\n    mut a: i64 = 10\n    mut b: i64 = 0\n    return a % b\n",
        ),
        (
            "f64_trunc_nan",
            "fn main() -> i64:\n    mut z: f64 = 0.0\n    return f64_trunc_i64(z / z)\n",
        ),
    ],
)
def test_differential_fuzzer_v2_trap_parity(label: str, src: str) -> None:
    """Trapping programs trap identically across O0 IR, O1 IR, and O1 Assembly emulators."""
    comp_o0 = compile_source(src, optimization="O0")
    comp_o1 = compile_source(src, optimization="O1")
    assert comp_o0.ir is not None and comp_o1.ir is not None and comp_o1.assembly is not None

    with pytest.raises((IRExecutionError, NumericError, TernaryRangeError)):
        execute_ir(comp_o0.ir)
    with pytest.raises((IRExecutionError, NumericError, TernaryRangeError)):
        execute_ir(comp_o1.ir)
    with pytest.raises(EmulatorError):
        Emulator().execute(comp_o1.assembly)
