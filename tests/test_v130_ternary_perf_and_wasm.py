"""v1.3.0 tests: CLI budget/HP flags, HP-03 affine bounds hoisting, x86-64 i64/trit/tryte/BitNet AVX2
kernels, and wasm_core nested-loop lowering, bitwise intrinsics, packed slices, and exact traps."""

from __future__ import annotations

import ctypes
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from bootstrap.s3 import compile_source
from bootstrap.s3.backends.wasm_core import (
    WasmUnsupportedType,
    compile_source_to_wasm,
)
from bootstrap.s3.backends.x86_64 import X8664Backend, generate_native_assembly
from bootstrap.s3.emulator import Emulator

REPO = Path(__file__).resolve().parents[1]
TERNARY_I64 = REPO / "labs" / "ternary_inference" / "ternary_matvec.s3"
TERNARY_PACKED = REPO / "labs" / "ternary_inference" / "ternary_matvec_packed.s3"
NODE = shutil.which("node") or (
    "/usr/local/bin/node" if Path("/usr/local/bin/node").exists() else None
)
FUEL = 10**12

_NODE_PRELUDE = r"""
const fs = require('node:fs');
(async () => {
  const bytes = fs.readFileSync(process.argv[1]);
  if (!WebAssembly.validate(bytes)) throw new Error('invalid wasm module');
  const { instance } = await WebAssembly.instantiate(bytes);
  const ex = instance.exports;
  const out = (v) => process.stdout.write(JSON.stringify(v, (k, x) => typeof x === 'bigint' ? x.toString() : x));
  const trap = (fn) => { try { fn(); return 'no-trap'; } catch (e) { return e.name; } };
  const growTo = (need) => {
    const diff = need - ex.memory.buffer.byteLength;
    if (diff > 0) ex.memory.grow(Math.ceil(diff / 65536));
  };
  const placeI64 = (vals, off) => { growTo(off + 8 * vals.length); new BigInt64Array(ex.memory.buffer, off, vals.length).set(vals.map(BigInt)); return off; };
  const placeI8 = (vals, off) => { growTo(off + vals.length); new Int8Array(ex.memory.buffer, off, vals.length).set(vals); return off; };
  const placeI16 = (vals, off) => { growTo(off + 2 * vals.length); new Int16Array(ex.memory.buffer, off, vals.length).set(vals); return off; };
"""
_NODE_EPILOGUE = "\n})().catch((e) => { console.error(e); process.exit(2); });\n"


def _run_node(module_bytes: bytes, body: str) -> object:
    if NODE is None:
        pytest.skip("Node.js is required for real WebAssembly execution")
    with tempfile.TemporaryDirectory(prefix="s3-v130-wasm-") as tmp:
        p = Path(tmp) / "mod.wasm"
        p.write_bytes(module_bytes)
        done = subprocess.run(
            [NODE, "-e", _NODE_PRELUDE + body + _NODE_EPILOGUE, str(p)],
            check=True,
            capture_output=True,
            text=True,
        )
    return json.loads(done.stdout)


def _pack_2bit_words(w_vals: list[int], rows: int, cols: int) -> list[int]:
    assert cols % 32 == 0
    wpr = cols // 32
    out: list[int] = []
    for r in range(rows):
        for k in range(wpr):
            word = 0
            for b in range(32):
                code = (w_vals[r * cols + k * 32 + b] + 1) & 3
                word |= code << (2 * b)
            if word >= (1 << 63):
                word -= 1 << 64
            out.append(word)
    return out


def test_hp03_affine_bounds_and_x86_64_simd_emission() -> None:
    src_i64 = TERNARY_I64.read_text(encoding="utf-8")
    src_pk = TERNARY_PACKED.read_text(encoding="utf-8")

    # Default native-asm stays unchanged (per-instruction, no tsimd/bn2b)
    base_asm = generate_native_assembly(compile_source(src_i64, "O1").assembly)
    assert ".L__s3_tsimd_" not in base_asm

    # Loop-hybrid + selective-hp activates affine HP-03 and all 4 kernel classes
    be = X8664Backend(
        max_instructions=10**12,
        instruction_budget_mode="loop-hybrid",
        selective_hp_cost_model=True,
    )
    i64_asm = be._generate_ffi(compile_source(src_i64, "O1").assembly)
    assert ".L__s3_tsimd_" in i64_asm
    assert "cmovg" in i64_asm and "cmovl" in i64_asm

    pk_asm = be._generate_ffi(compile_source(src_pk, "O1").assembly)
    assert ".L__s3_tsimd_" in pk_asm
    assert ".L__s3_bn2b_" in pk_asm
    assert "vpmaddwd" in pk_asm
    assert "__s3_cpu_cap_avx2" in pk_asm
    assert "__s3_bn2b_shuf" in pk_asm


def test_cli_exposes_budget_hp_and_packed_wasm_flags(tmp_path: Path) -> None:
    asm_out = tmp_path / "out.s"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "bootstrap.s3.cli",
            "native-asm",
            "-O",
            "1",
            "--instruction-budget-mode",
            "loop-hybrid",
            "--selective-hp",
            "-o",
            str(asm_out),
            str(TERNARY_PACKED),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    text = asm_out.read_text(encoding="utf-8")
    assert "vpmaddwd" in text

    wasm_out = tmp_path / "packed.wasm"
    done_w = subprocess.run(
        [
            sys.executable,
            "-m",
            "bootstrap.s3.cli",
            "build-wasm",
            "-O",
            "1",
            "--fuel",
            str(FUEL),
            "--allow-packed-slices",
            "-o",
            str(wasm_out),
            str(TERNARY_PACKED),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert done_w.returncode == 0, done_w.stderr
    assert wasm_out.read_bytes().startswith(b"\x00asm\x01\x00\x00\x00")


def test_wasm_nested_loops_packed_and_bitnet2b_exact() -> None:
    art_i64 = compile_source_to_wasm(TERNARY_I64.read_text(encoding="utf-8"), "O1", instruction_limit=FUEL)
    by_name = {a.name: a.lowering for a in art_i64.analyses}
    assert by_name["ternary_matvec_mul"] == "nested-natural-loops"
    assert by_name["ternary_matvec_match"] == "nested-natural-loops"
    assert by_name["ternary_matvec_scaled"] == "nested-natural-loops"

    art_pk = compile_source_to_wasm(
        TERNARY_PACKED.read_text(encoding="utf-8"),
        "O1",
        instruction_limit=FUEL,
        allow_packed_slices=True,
    )
    pk_by_name = {a.name: a.lowering for a in art_pk.analyses}
    assert pk_by_name["ternary_matvec_packed_mul"] == "nested-natural-loops"
    assert pk_by_name["ternary_matvec_packed_match"] == "nested-natural-loops"
    assert pk_by_name["ternary_matvec_bitnet2b"] == "nested-natural-loops"

    rows, cols = 5, 64
    rng = random.Random(2027)
    w = [rng.choice((-1, 0, 1)) for _ in range(rows * cols)]
    x = [rng.randint(-364, 364) for _ in range(cols)]
    expected = [sum(w[r * cols + c] * x[c] for c in range(cols)) for r in range(rows)]
    w2b = _pack_2bit_words(w, rows, cols)

    w2b_js = "[" + ", ".join(f"{v}n" for v in w2b) + "]"

    got = _run_node(
        art_pk.module_bytes,
        f"""
        const align8 = (v) => (v + 7) & ~7;
        const base = ex.s3_heap_base.value;
        const w8 = placeI8({w}, base);
        const x16 = placeI16({x}, align8(w8 + {len(w)}));
        const w2b = placeI64({w2b_js}, align8(x16 + 2 * {len(x)}));
        const y = placeI64(new Array({rows}).fill(0), align8(w2b + 8 * {len(w2b)}));
        const runOne = (fn, a0, a1) => {{
          ex.s3_reset_fuel();
          new BigInt64Array(ex.memory.buffer, y, {rows}).fill(0n);
          const rc = fn(BigInt(a0), BigInt(a1), BigInt(x16), {cols}n, BigInt(y), {rows}n, {rows}n, {cols}n);
          return {{ rc, y: Array.from(new BigInt64Array(ex.memory.buffer, y, {rows})) }};
        }};
        out({{
          mul: runOne(ex.ternary_matvec_packed_mul, w8, {len(w)}),
          match: runOne(ex.ternary_matvec_packed_match, w8, {len(w)}),
          bn2b: runOne(ex.ternary_matvec_bitnet2b, w2b, {len(w2b)}),
        }});
        """,
    )
    for key in ("mul", "match", "bn2b"):
        assert got[key]["rc"] == "0"
        assert [int(v) for v in got[key]["y"]] == expected, key


def test_wasm_bitwise_intrinsics_and_mul_overflow_boundary() -> None:
    source = (
        "fn bw(a: i64, b: i64, s: i64) -> i64:\n"
        "    x: i64 = i64_xor(i64_and(a, b), i64_or(a, i64_not(b)))\n"
        "    return i64_shl(x, s) + i64_shr(a, s) + i64_ctz(b)\n\n"
        "fn mul64(a: i64, b: i64) -> i64:\n"
        "    return a * b\n\n"
        "fn main() -> i64:\n"
        "    return bw(-123456789, 240, 4) + mul64(1000000000, 1000000000)\n"
    )
    compiled = compile_source(source, "O1")
    emu = Emulator().execute(compiled.assembly)
    art = compile_source_to_wasm(source, "O1")
    got = _run_node(
        art.module_bytes,
        """
        out({
          main: ex.main(),
          shNeg: ex.bw(-1n, 8n, -1n),
          sh64: ex.bw(-1n, 8n, 64n),
          sh63: ex.bw(-1n, 0n, 63n),
          bigOk: ex.mul64(4294967296n, 1048576n),
          minMulNeg1: trap(() => ex.mul64(-9223372036854775808n, -1n)),
          ovfPos: trap(() => ex.mul64(4294967296n, 2147483648n)),
          edge32Ok: ex.mul64(-2147483648n, -2147483648n),
        });
        """,
    )
    assert int(got["main"]) == emu
    assert got["shNeg"] == "3"   # shl=0, shr=0, ctz(8)=3
    assert got["sh64"] == "3"
    assert got["sh63"] == str(-(1 << 63) + 1 + 64)  # x = 0 ^ -1 = -1 -> shl(-1,63) + 1 + 64
    assert got["bigOk"] == str(4294967296 * 1048576)
    assert got["edge32Ok"] == str((-2147483648) * (-2147483648))
    assert got["minMulNeg1"] == "RuntimeError"
    assert got["ovfPos"] == "RuntimeError"


def test_wasm_fast_dot_preserves_int64_min_overflow_and_oob_traps() -> None:
    art = compile_source_to_wasm(TERNARY_I64.read_text(encoding="utf-8"), "O1", instruction_limit=FUEL)
    got = _run_node(
        art.module_bytes,
        """
        const base = ex.s3_heap_base.value;
        const INT64_MIN = -9223372036854775808n;
        const INT64_MAX = 9223372036854775807n;
        const w = placeI64([0n, 1n], base);
        const xMin = placeI64([INT64_MIN, 5n], base + 32);
        const y = placeI64([0n], base + 64);
        // w = [0, 1], x = [INT64_MIN, 5]: w[0]==0 skips INT64_MIN -> result 5, NO trap!
        ex.s3_reset_fuel();
        const rcZeroSkip = ex.ternary_matvec_match(BigInt(w), 2n, BigInt(xMin), 2n, BigInt(y), 1n, 1n, 2n);
        const valZeroSkip = new BigInt64Array(ex.memory.buffer, y, 1)[0];

        // w = [-1, 0], x = [INT64_MIN, 0]: 0 - INT64_MIN overflows -> MUST trap!
        const wNeg = placeI64([-1n, 0n], base + 96);
        ex.s3_reset_fuel();
        const trapSubMin = trap(() => ex.ternary_matvec_match(BigInt(wNeg), 2n, BigInt(xMin), 2n, BigInt(y), 1n, 1n, 2n));

        // w = [1, 1], x = [INT64_MAX, 1]: mul sum overflows -> MUST trap!
        const wPos = placeI64([1n, 1n], base + 128);
        const xMax = placeI64([INT64_MAX, 1n], base + 160);
        ex.s3_reset_fuel();
        const trapMulOvf = trap(() => ex.ternary_matvec_mul(BigInt(wPos), 2n, BigInt(xMax), 2n, BigInt(y), 1n, 1n, 2n));

        // Short w slice -> MUST trap!
        ex.s3_reset_fuel();
        const trapShortW = trap(() => ex.ternary_matvec_mul(BigInt(wPos), 1n, BigInt(xMax), 2n, BigInt(y), 1n, 1n, 2n));

        // Tight fuel exhaustion -> MUST trap with exhausted == 1!
        ex.s3_set_fuel(10n);
        const trapFuel = trap(() => ex.ternary_matvec_mul(BigInt(w), 2n, BigInt(xMin), 2n, BigInt(y), 1n, 1n, 2n));
        const fuelExhausted = ex.s3_instruction_limit_exhausted();

        out({ rcZeroSkip, valZeroSkip, trapSubMin, trapMulOvf, trapShortW, trapFuel, fuelExhausted });
        """,
    )
    assert got["rcZeroSkip"] == "0"
    assert got["valZeroSkip"] == "5"
    assert got["trapSubMin"] == "RuntimeError"
    assert got["trapMulOvf"] == "RuntimeError"
    assert got["trapShortW"] == "RuntimeError"
    assert got["trapFuel"] == "RuntimeError"
    assert got["fuelExhausted"] == 1


@pytest.mark.skipif(sys.platform != "linux", reason="native x86-64 ELF/.so execution runs on Linux")
def test_native_x86_64_v130_parity_odd_sizes_and_traps(tmp_path: Path) -> None:
    from bootstrap.s3.ffi import build_shared_library

    so_i64 = build_shared_library(
        TERNARY_I64.read_text(encoding="utf-8"),
        tmp_path / "i64.so",
        optimization="O1",
        max_instructions=10**12,
        instruction_budget_mode="loop-hybrid",
        selective_hp_cost_model=True,
    )
    so_pk = build_shared_library(
        TERNARY_PACKED.read_text(encoding="utf-8"),
        tmp_path / "pk.so",
        optimization="O1",
        max_instructions=10**12,
        instruction_budget_mode="loop-hybrid",
        selective_hp_cost_model=True,
    )

    I64P = ctypes.POINTER(ctypes.c_int64)
    I8P = ctypes.POINTER(ctypes.c_int8)
    I16P = ctypes.POINTER(ctypes.c_int16)

    def _bind(path: Path, name: str, wp: object, xp: object):
        fn = getattr(ctypes.CDLL(str(path)), name)
        fn.argtypes = [wp, ctypes.c_int64, xp, ctypes.c_int64, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        fn.restype = ctypes.c_int64
        return fn

    fn_i64_mul = _bind(so_i64, "ternary_matvec_mul", I64P, I64P)
    fn_i64_match = _bind(so_i64, "ternary_matvec_match", I64P, I64P)
    fn_trit_mul = _bind(so_pk, "ternary_matvec_packed_mul", I8P, I16P)
    fn_trit_match = _bind(so_pk, "ternary_matvec_packed_match", I8P, I16P)
    fn_bn2b = _bind(so_pk, "ternary_matvec_bitnet2b", I64P, I16P)

    rng = random.Random(9001)
    for rows, cols in ((1, 1), (3, 17), (5, 31), (7, 33), (9, 64), (11, 97), (4, 128)):
        w = [rng.choice((-1, 0, 1)) for _ in range(rows * cols)]
        x = [rng.randint(-364, 364) for _ in range(cols)]
        expected = [sum(w[r * cols + c] * x[c] for c in range(cols)) for r in range(rows)]

        w64 = (ctypes.c_int64 * len(w))(*w)
        x64 = (ctypes.c_int64 * len(x))(*x)
        w8 = (ctypes.c_int8 * len(w))(*w)
        x16 = (ctypes.c_int16 * len(x))(*x)
        y = (ctypes.c_int64 * rows)()

        for fn, wa, xa in (
            (fn_i64_mul, w64, x64),
            (fn_i64_match, w64, x64),
            (fn_trit_mul, w8, x16),
            (fn_trit_match, w8, x16),
        ):
            for i in range(rows):
                y[i] = 0
            assert fn(wa, len(w), xa, cols, y, rows, rows, cols) == 0
            assert [y[i] for i in range(rows)] == expected

        if cols % 32 == 0:
            w2b_list = _pack_2bit_words(w, rows, cols)
            w2b = (ctypes.c_int64 * len(w2b_list))(*w2b_list)
            for i in range(rows):
                y[i] = 0
            assert fn_bn2b(w2b, len(w2b_list), x16, cols, y, rows, rows, cols) == 0
            assert [y[i] for i in range(rows)] == expected

    # Verify non-trit int8 weights clamp cleanly in match and multiply cleanly in mul
    w_raw = [-128, -5, 0, 7, 127] * 8  # 40 elements (> 32 AVX2 vector + 8 tail!)
    x_raw = [((i * 17) % 729) - 364 for i in range(40)]
    exp_match = sum((-1 if a < 0 else (1 if a > 0 else 0)) * b for a, b in zip(w_raw, x_raw))
    exp_mul = sum(a * b for a, b in zip(w_raw, x_raw))
    w8 = (ctypes.c_int8 * 40)(*w_raw)
    x16 = (ctypes.c_int16 * 40)(*x_raw)
    y1 = (ctypes.c_int64 * 1)()
    assert fn_trit_match(w8, 40, x16, 40, y1, 1, 1, 40) == 0 and y1[0] == exp_match
    assert fn_trit_mul(w8, 40, x16, 40, y1, 1, 1, 40) == 0 and y1[0] == exp_mul

    # Verify adversarial traps (short slice & INT64_MIN overflow) fire cleanly in subprocesses
    trap_cases = [
        # Short w slice in i64 mul
        f"import ctypes; l=ctypes.CDLL({str(so_i64)!r}); f=l.ternary_matvec_mul; P=ctypes.POINTER(ctypes.c_int64); f.argtypes=[P,ctypes.c_int64,P,ctypes.c_int64,P,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64]; w=(ctypes.c_int64*2)(1,1); x=(ctypes.c_int64*4)(1,2,3,4); y=(ctypes.c_int64*1)(0); f(w,2,x,4,y,1,1,4)",
        # INT64_MIN overflow in i64 match
        f"import ctypes; l=ctypes.CDLL({str(so_i64)!r}); f=l.ternary_matvec_match; P=ctypes.POINTER(ctypes.c_int64); f.argtypes=[P,ctypes.c_int64,P,ctypes.c_int64,P,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64]; w=(ctypes.c_int64*4)(-1,0,0,0); x=(ctypes.c_int64*4)(-(1<<63),0,0,0); y=(ctypes.c_int64*1)(0); f(w,4,x,4,y,1,1,4)",
        # Short x slice in bitnet2b
        f"import ctypes; l=ctypes.CDLL({str(so_pk)!r}); f=l.ternary_matvec_bitnet2b; P=ctypes.POINTER(ctypes.c_int64); P16=ctypes.POINTER(ctypes.c_int16); f.argtypes=[P,ctypes.c_int64,P16,ctypes.c_int64,P,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64]; w=(ctypes.c_int64*1)(0); x=(ctypes.c_int16*16)(*([1]*16)); y=(ctypes.c_int64*1)(0); f(w,1,x,16,y,1,1,32)",
    ]
    for code in trap_cases:
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert res.returncode != 0, f"expected trap for {code}"


def test_playground_demo_158_snippet_runs_in_emulator_and_wasm() -> None:
    import base64
    import importlib.util
    import re

    html = (REPO / "tools" / "playground" / "index.html").read_text(encoding="utf-8")
    m = re.search(r"const DEMO_158_SOURCE = `([^`]+)`;", html)
    assert m is not None, "DEMO_158_SOURCE not found in tools/playground/index.html"
    demo_src = m.group(1)

    spec = importlib.util.spec_from_file_location("s3_pg_v130", REPO / "tools" / "playground" / "playground.py")
    pg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pg)

    emu = pg.run(demo_src, "O1")
    assert emu["ok"] is True, emu["error"]
    assert emu["result"] == 100.0

    wasm = pg.compile_wasm(demo_src, "O1")
    assert wasm["ok"] is True, wasm["error"]
    mod_bytes = base64.b64decode(wasm["wasm_b64"])
    got = _run_node(mod_bytes, "out({ main: ex.main() });")
    assert got["main"] == 100.0

