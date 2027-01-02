"""Tests for S3 v1.6.0: native hardware sqrt & f64_trunc_i64 intrinsics, 2D 4-row
register-blocked BitNet 2-bit MatVec in AVX2 & WASM SIMD v128, structural f64 Dot & AXPY
SIMD lowering with alias/overlap guards, structured LM quantization, and v1.6.0 surfaces."""

from __future__ import annotations

import ctypes
import json
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bootstrap.s3.backends.wasm_core.backend import (
    _BITNET2B_MUL14_CONST,
    compile_source_to_wasm,
)
from bootstrap.s3.backends.x86_64 import generate_ffi_assembly
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source, run_source
from labs.ternary_inference.bitnet_block_py import pack_ternary_2bit

ROOT = Path(__file__).resolve().parents[1]
LAB_DIR = ROOT / "labs" / "ternary_inference"
PLAYGROUND_DIR = ROOT / "tools" / "playground"
LM_SOURCE = LAB_DIR / "bitnet_transformer_lm.s3"


def _node_bin() -> str | None:
    return shutil.which("node")


_INTRINSICS_SOURCE = """
export fn s3_sqrt(x: f64) -> f64:
    return sqrt(x)

export fn s3_trunc(x: f64) -> i64:
    return f64_trunc_i64(x)

fn main() -> i64:
    a: f64 = sqrt(2.0)
    b: i64 = f64_trunc_i64(a * 1000.0)
    c: i64 = f64_trunc_i64(-364.9)
    return b + c
"""


_F64_SIMD_SOURCE = """
export fn f64_dot_off(a: &[f64], a_off: i64, b: &[f64], b_off: i64, n: i64) -> f64:
    mut acc: f64 = 0.0
    mut i: i64 = 0
    while i < n:
        acc = acc + a[a_off + i] * b[b_off + i]
        i = i + 1
    return acc

export fn f64_axpy_off(y: &mut [f64], y_off: i64, x: &[f64], x_off: i64, alpha: f64, n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        y[y_off + i] = y[y_off + i] + alpha * x[x_off + i]
        i = i + 1
    return 0

export fn f64_axpy_self_overlap(buf: &mut [f64], y_off: i64, x_off: i64, alpha: f64, n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        buf[y_off + i] = buf[y_off + i] + alpha * buf[x_off + i]
        i = i + 1
    return 0

fn main() -> i64:
    return 0
"""


@pytest.mark.s3_fast
def test_v160_sqrt_and_f64_trunc_i64_emulator_asm_and_wasm(tmp_path: Path) -> None:
    # 1. Emulator execution + trap checks
    assert run_source(_INTRINSICS_SOURCE, optimization=OptimizationLevel.O1) == 1414 - 364

    with pytest.raises(Exception):
        run_source("fn main() -> i64:\n    return f64_trunc_i64(1e20)\n")
    with pytest.raises(Exception):
        run_source("fn main() -> i64:\n    return f64_trunc_i64(sqrt(-1.0))\n")

    # 2. x86-64 codegen emits inline hardware sqrtsd + cvttsd2si (zero external libm calls)
    compiled = compile_source(_INTRINSICS_SOURCE, optimization=OptimizationLevel.O1)
    assert compiled.assembly is not None
    asm = generate_ffi_assembly(compiled.assembly)
    assert "sqrtsd" in asm
    assert "cvttsd2si" in asm
    assert "call sqrt" not in asm

    # 3. WASM lowers to f64.sqrt (0x9F) and i64.trunc_f64_s (0xB0) and traps on NaN / overflow
    art = compile_source_to_wasm(_INTRINSICS_SOURCE, OptimizationLevel.O1)
    assert b"\x9f" in art.module_bytes
    assert b"\xb0" in art.module_bytes

    node = _node_bin()
    if node is None:
        pytest.skip("node not installed")

    wasm_path = tmp_path / "intrinsics.wasm"
    wasm_path.write_bytes(art.module_bytes)
    js = r"""
    import fs from "fs";
    const bytes = fs.readFileSync(process.argv[2]);
    if (!WebAssembly.validate(bytes)) throw new Error("invalid wasm");
    const { instance } = await WebAssembly.instantiate(bytes);
    const { s3_sqrt, s3_trunc, s3_set_fuel } = instance.exports;
    s3_set_fuel(1_000_000n);
    const s2 = s3_sqrt(2.0);
    if (Math.abs(s2 - Math.SQRT2) > 0) throw new Error("sqrt(2) mismatch: " + s2);
    if (s3_trunc(364.9) !== 364n) throw new Error("trunc(+364.9) mismatch");
    if (s3_trunc(-364.9) !== -364n) throw new Error("trunc(-364.9) mismatch");
    if (s3_trunc(-0.9) !== 0n) throw new Error("trunc(-0.9) mismatch");
    if (s3_trunc(-9223372036854775808.0) !== -9223372036854775808n) throw new Error("trunc(INT64_MIN) mismatch");
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 9223372036854775808.0, 1e20]) {
      let trapped = false;
      try { s3_set_fuel(1_000_000n); s3_trunc(bad); } catch (_) { trapped = true; }
      if (!trapped) throw new Error("expected trap on f64_trunc_i64(" + bad + ")");
    }
    console.log("OK");
    """
    mjs = tmp_path / "check_intrinsics.mjs"
    mjs.write_text(js, encoding="utf-8")
    out = subprocess.check_output([node, str(mjs), str(wasm_path)], text=True).strip()
    assert out == "OK"


@pytest.mark.s3_fast
def test_v160_2d_bitnet_matvec_activation_and_edge_cases(tmp_path: Path) -> None:
    lm_src = LM_SOURCE.read_text(encoding="utf-8")

    # x86-64 fast clone activates 2D 4-row register blocking (vphaddd parallel row reduction)
    compiled = compile_source(lm_src, optimization=OptimizationLevel.O1)
    assert compiled.assembly is not None
    asm = generate_ffi_assembly(
        compiled.assembly,
        instruction_budget_mode="loop-hybrid",
        selective_hp_cost_model=True,
    )
    assert "vphaddd" in asm, "expected 2D 4-row AVX2 BitNet kernel (vphaddd) in LM assembly"

    # WASM SIMD embeds algebraic mul14 constant for 2D 4-row BitNet MatVec
    art_sc = compile_source_to_wasm(lm_src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=False)
    art_si = compile_source_to_wasm(lm_src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=True)
    assert _BITNET2B_MUL14_CONST in art_si.module_bytes

    node = _node_bin()
    if node is None:
        pytest.skip("node not installed")

    s_path = tmp_path / "lm_sc.wasm"
    v_path = tmp_path / "lm_si.wasm"
    s_path.write_bytes(art_sc.module_bytes)
    v_path.write_bytes(art_si.module_bytes)

    js = r"""
    import fs from "fs";
    const sc = (await WebAssembly.instantiate(fs.readFileSync(process.argv[2]))).instance;
    const si = (await WebAssembly.instantiate(fs.readFileSync(process.argv[3]))).instance;
    function ensure(mem, n) {
      if (n > mem.buffer.byteLength) mem.grow(Math.ceil((n - mem.buffer.byteLength) / 65536));
    }
    const base = (Math.max(Number(sc.exports.s3_heap_base.value), Number(si.exports.s3_heap_base.value)) + 63) & ~63;
    for (const [rows, cols, wWordOff, yOff] of [
      [1, 32, 0, 0], [2, 64, 3, 1], [3, 64, 5, 2], [4, 96, 0, 0],
      [5, 128, 7, 3], [6, 32, 1, 4], [7, 160, 4, 2], [8, 256, 2, 1], [9, 64, 6, 5],
    ]) {
      const words = cols / 32;
      const totalW = wWordOff + rows * words + 4;
      const totalY = yOff + rows + 4;
      const wOff = base;
      const xOff = (wOff + totalW * 8 + 63) & ~63;
      const yBufOff = (xOff + cols * 2 + 63) & ~63;
      ensure(sc.exports.memory, yBufOff + totalY * 8 + 64);
      ensure(si.exports.memory, yBufOff + totalY * 8 + 64);

      const x16 = new Int16Array(cols);
      for (let j = 0; j < cols; j++) x16[j] = ((j * 37 + 123) % 729) - 364;
      const w2 = new BigInt64Array(totalW);
      for (let i = 0; i < totalW; i++) {
        let word = 0n;
        for (let b = 0; b < 32; b++) {
          let code = BigInt((i * 13 + b * 7 + rows) % 3);
          if (i === wWordOff + words && b === 17) code = 3n; // non-canonical code=3 (+2) parity check
          word |= (code & 3n) << BigInt(2 * b);
        }
        w2[i] = BigInt.asIntN(64, word);
      }
      for (const inst of [sc, si]) {
        new BigInt64Array(inst.exports.memory.buffer, wOff, totalW).set(w2);
        new Int16Array(inst.exports.memory.buffer, xOff, cols).set(x16);
        new BigInt64Array(inst.exports.memory.buffer, yBufOff, totalY).fill(999999n);
      }
      sc.exports.s3_set_fuel(10_000_000_000n);
      si.exports.s3_set_fuel(10_000_000_000n);
      sc.exports.lm_linear_2b_off(BigInt(wOff), BigInt(totalW), BigInt(wWordOff), BigInt(xOff), BigInt(cols), BigInt(yBufOff), BigInt(totalY), BigInt(yOff), BigInt(rows), BigInt(cols));
      si.exports.lm_linear_2b_off(BigInt(wOff), BigInt(totalW), BigInt(wWordOff), BigInt(xOff), BigInt(cols), BigInt(yBufOff), BigInt(totalY), BigInt(yOff), BigInt(rows), BigInt(cols));
      const a = Array.from(new BigInt64Array(sc.exports.memory.buffer, yBufOff, totalY), String);
      const b = Array.from(new BigInt64Array(si.exports.memory.buffer, yBufOff, totalY), String);
      if (JSON.stringify(a) !== JSON.stringify(b)) {
        throw new Error(`2D bitnet2b mismatch rows=${rows} cols=${cols} wOff=${wWordOff} yOff=${yOff}`);
      }
      if (sc.exports.s3_remaining_fuel() !== si.exports.s3_remaining_fuel()) {
        throw new Error(`2D bitnet2b fuel mismatch rows=${rows} cols=${cols}`);
      }
    }
    console.log("OK");
    """
    mjs = tmp_path / "check_2d_bitnet.mjs"
    mjs.write_text(js, encoding="utf-8")
    out = subprocess.check_output([node, str(mjs), str(s_path), str(v_path)], text=True).strip()
    assert out == "OK"


@pytest.mark.s3_fast
def test_v160_f64_dot_and_axpy_simd_activation_and_overlap_guard(tmp_path: Path) -> None:
    # 1. x86-64 emits AVX2 f64x4 (vmulpd + vbroadcastsd)
    compiled = compile_source(_F64_SIMD_SOURCE, optimization=OptimizationLevel.O1)
    assert compiled.assembly is not None
    asm = generate_ffi_assembly(
        compiled.assembly,
        instruction_budget_mode="loop-hybrid",
        selective_hp_cost_model=True,
    )
    assert "vfmadd231pd" in asm or "vmulpd" in asm
    assert "vbroadcastsd" in asm

    # 2. WASM SIMD emits f64x2.add (0xFD 0xF0 0x01) and f64x2.mul (0xFD 0xF2 0x01)
    art_sc = compile_source_to_wasm(_F64_SIMD_SOURCE, OptimizationLevel.O1, enable_simd=False)
    art_si = compile_source_to_wasm(_F64_SIMD_SOURCE, OptimizationLevel.O1, enable_simd=True)
    assert len(art_si.module_bytes) > len(art_sc.module_bytes)
    assert b"\xfd\xf0\x01" in art_si.module_bytes
    assert b"\xfd\xf2\x01" in art_si.module_bytes

    node = _node_bin()
    if node is None:
        pytest.skip("node not installed")

    s_path = tmp_path / "f64_sc.wasm"
    v_path = tmp_path / "f64_si.wasm"
    s_path.write_bytes(art_sc.module_bytes)
    v_path.write_bytes(art_si.module_bytes)

    js = r"""
    import fs from "fs";
    const sc = (await WebAssembly.instantiate(fs.readFileSync(process.argv[2]))).instance;
    const si = (await WebAssembly.instantiate(fs.readFileSync(process.argv[3]))).instance;
    function ensure(mem, n) {
      if (n > mem.buffer.byteLength) mem.grow(Math.ceil((n - mem.buffer.byteLength) / 65536));
    }
    const base = (Math.max(Number(sc.exports.s3_heap_base.value), Number(si.exports.s3_heap_base.value)) + 63) & ~63;
    const aOff = base, bOff = base + 1024, yOff = base + 2048;
    ensure(sc.exports.memory, base + 4096);
    ensure(si.exports.memory, base + 4096);

    const a = new Float64Array(96);
    const b = new Float64Array(96);
    for (let i = 0; i < 96; i++) {
      a[i] = Math.sin(i * 0.29 + 0.1);
      b[i] = Math.cos(i * 0.43 - 0.2);
    }
    for (const [n, ao, bo] of [[0,0,0],[1,1,2],[2,0,1],[3,2,0],[4,1,1],[5,3,2],[7,0,4],[8,2,3],[15,1,5],[16,0,0],[33,4,7],[64,8,12]]) {
      for (const inst of [sc, si]) {
        new Float64Array(inst.exports.memory.buffer, aOff, 96).set(a);
        new Float64Array(inst.exports.memory.buffer, bOff, 96).set(b);
        new Float64Array(inst.exports.memory.buffer, yOff, 96).set(a);
      }
      sc.exports.s3_set_fuel(1_000_000n); si.exports.s3_set_fuel(1_000_000n);
      const dSc = sc.exports.f64_dot_off(BigInt(aOff), 96n, BigInt(ao), BigInt(bOff), 96n, BigInt(bo), BigInt(n));
      const dSi = si.exports.f64_dot_off(BigInt(aOff), 96n, BigInt(ao), BigInt(bOff), 96n, BigInt(bo), BigInt(n));
      if (Math.abs(dSc - dSi) > 1e-13) throw new Error(`dot mismatch n=${n}: ${dSc} vs ${dSi}`);
      if (sc.exports.s3_remaining_fuel() !== si.exports.s3_remaining_fuel()) throw new Error(`dot fuel mismatch n=${n}`);

      sc.exports.s3_set_fuel(1_000_000n); si.exports.s3_set_fuel(1_000_000n);
      sc.exports.f64_axpy_off(BigInt(yOff), 96n, BigInt(ao), BigInt(bOff), 96n, BigInt(bo), 0.375, BigInt(n));
      si.exports.f64_axpy_off(BigInt(yOff), 96n, BigInt(ao), BigInt(bOff), 96n, BigInt(bo), 0.375, BigInt(n));
      const ySc = new Float64Array(sc.exports.memory.buffer, yOff, 96);
      const ySi = new Float64Array(si.exports.memory.buffer, yOff, 96);
      for (let i = 0; i < 96; i++) {
        if (Math.abs(ySc[i] - ySi[i]) > 1e-14) throw new Error(`axpy mismatch n=${n} i=${i}`);
      }
      if (sc.exports.s3_remaining_fuel() !== si.exports.s3_remaining_fuel()) throw new Error(`axpy fuel mismatch n=${n}`);
    }

    // Overlap guard: y_off = 2, x_off = 1 on the SAME buffer MUST fall back to scalar bit-exact execution
    for (const inst of [sc, si]) new Float64Array(inst.exports.memory.buffer, yOff, 96).set(a);
    sc.exports.s3_set_fuel(1_000_000n); si.exports.s3_set_fuel(1_000_000n);
    sc.exports.f64_axpy_self_overlap(BigInt(yOff), 96n, 2n, 1n, 0.5, 32n);
    si.exports.f64_axpy_self_overlap(BigInt(yOff), 96n, 2n, 1n, 0.5, 32n);
    const oSc = new Float64Array(sc.exports.memory.buffer, yOff, 96);
    const oSi = new Float64Array(si.exports.memory.buffer, yOff, 96);
    for (let i = 0; i < 96; i++) {
      if (oSc[i] !== oSi[i]) throw new Error(`overlap axpy mismatch i=${i}: ${oSc[i]} vs ${oSi[i]}`);
    }
    if (sc.exports.s3_remaining_fuel() !== si.exports.s3_remaining_fuel()) throw new Error("overlap fuel mismatch");
    console.log("OK");
    """
    mjs = tmp_path / "check_f64_simd.mjs"
    mjs.write_text(js, encoding="utf-8")
    out = subprocess.check_output([node, str(mjs), str(s_path), str(v_path)], text=True).strip()
    assert out == "OK"


@pytest.mark.s3_fast
def test_v160_lm_structured_quantize_size_and_surfaces() -> None:
    lm_src = LM_SOURCE.read_text(encoding="utf-8")
    art = compile_source_to_wasm(lm_src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=True)
    by_name = {fn.name: fn for fn in art.analyses}
    assert by_name["lm_quantize_tryte_off"].lowering == "nested-natural-loops"
    assert len(art.module_bytes) < 36_000, f"expected compact LM .wasm (<36 KB), got {len(art.module_bytes)}"

    rel = (LAB_DIR / "RELATORIO_V160.md").read_text(encoding="utf-8")
    assert "11.843 tok/s" in rel
    assert "1.704 tok/s" in rel
    bitnet_html = (PLAYGROUND_DIR / "bitnet.html").read_text(encoding="utf-8")
    assert "v1.8.0" in bitnet_html
    assert "33 KB" in bitnet_html


@pytest.mark.s3_native
def test_v160_native_x86_64_intrinsics_2d_bitnet_and_f64_simd(tmp_path: Path) -> None:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("Linux x86-64 native test")

    # 1. Native hardware sqrt & f64_trunc_i64 (.so)
    intr_s3 = tmp_path / "intrinsics.s3"
    intr_so = tmp_path / "libintrinsics.so"
    intr_s3.write_text(_INTRINSICS_SOURCE, encoding="utf-8")
    subprocess.run(
        [sys.executable, "-m", "bootstrap.s3.cli", "ffi-build", str(intr_s3), "-O1", "-o", str(intr_so)],
        cwd=ROOT, check=True,
    )
    lib_i = ctypes.CDLL(str(intr_so))
    lib_i.s3_sqrt.argtypes = [ctypes.c_double]
    lib_i.s3_sqrt.restype = ctypes.c_double
    lib_i.s3_trunc.argtypes = [ctypes.c_double]
    lib_i.s3_trunc.restype = ctypes.c_int64
    assert lib_i.s3_sqrt(2.0) == math.sqrt(2.0)
    assert lib_i.s3_trunc(364.9) == 364
    assert lib_i.s3_trunc(-364.9) == -364
    assert lib_i.s3_trunc(-9223372036854775808.0) == -(1 << 63)

    # 2. Native AVX2 f64 Dot & AXPY + overlap alias guard (.so)
    f64_s3 = tmp_path / "f64_simd.s3"
    f64_so = tmp_path / "libf64_simd.so"
    f64_s3.write_text(_F64_SIMD_SOURCE, encoding="utf-8")
    subprocess.run(
        [
            sys.executable, "-m", "bootstrap.s3.cli", "ffi-build", str(f64_s3), "-O1",
            "--instruction-budget-mode", "loop-hybrid", "--selective-hp", "-o", str(f64_so),
        ],
        cwd=ROOT, check=True,
    )
    lib_f = ctypes.CDLL(str(f64_so))
    p_f64 = ctypes.POINTER(ctypes.c_double)
    lib_f.f64_dot_off.argtypes = [p_f64, ctypes.c_int64, ctypes.c_int64, p_f64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib_f.f64_dot_off.restype = ctypes.c_double
    lib_f.f64_axpy_off.argtypes = [p_f64, ctypes.c_int64, ctypes.c_int64, p_f64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
    lib_f.f64_axpy_off.restype = ctypes.c_int64
    lib_f.f64_axpy_self_overlap.argtypes = [p_f64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
    lib_f.f64_axpy_self_overlap.restype = ctypes.c_int64

    a = [math.sin(i * 0.29 + 0.1) for i in range(96)]
    b = [math.cos(i * 0.43 - 0.2) for i in range(96)]
    for n, ao, bo in [(0, 0, 0), (1, 1, 2), (3, 2, 0), (4, 1, 1), (7, 0, 4), (8, 2, 3), (9, 1, 2), (17, 3, 5), (64, 8, 12)]:
        ca = (ctypes.c_double * 96)(*a)
        cb = (ctypes.c_double * 96)(*b)
        got_dot = lib_f.f64_dot_off(ca, 96, ao, cb, 96, bo, n)
        want_dot = sum(a[ao + i] * b[bo + i] for i in range(n))
        assert abs(got_dot - want_dot) < 1e-13

        cy = (ctypes.c_double * 96)(*a)
        assert lib_f.f64_axpy_off(cy, 96, ao, cb, 96, bo, 0.375, n) == 0
        want_y = list(a)
        for i in range(n):
            want_y[ao + i] += 0.375 * b[bo + i]
        assert max(abs(cy[i] - want_y[i]) for i in range(96)) < 1e-14

    co = (ctypes.c_double * 96)(*a)
    assert lib_f.f64_axpy_self_overlap(co, 96, 2, 1, 0.5, 32) == 0
    want_o = list(a)
    for i in range(32):
        want_o[2 + i] += 0.5 * want_o[1 + i]
    assert [co[i] for i in range(96)] == want_o

    # 3. Native 2D 4-row AVX2 BitNet 2-bit MatVec across rows % 4 in {0, 1, 2, 3} + code=3
    lm_so = tmp_path / "liblm_2d.so"
    subprocess.run(
        [
            sys.executable, "-m", "bootstrap.s3.cli", "ffi-build", str(LM_SOURCE), "-O1",
            "--max-instructions", "10000000000", "--instruction-budget-mode", "loop-hybrid",
            "--selective-hp", "-o", str(lm_so),
        ],
        cwd=ROOT, check=True,
    )
    lib_lm = ctypes.CDLL(str(lm_so))
    lib_lm.lm_linear_2b_off.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int16), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
    ]
    lib_lm.lm_linear_2b_off.restype = ctypes.c_int64

    for rows, cols, w_off, y_off in [(1, 32, 0, 0), (2, 64, 2, 1), (3, 96, 3, 2), (4, 128, 0, 0), (5, 128, 4, 3), (7, 64, 1, 2), (8, 256, 5, 1), (9, 64, 3, 4)]:
        words = cols // 32
        mat = [[((r * 13 + c * 7 + rows) % 3) - 1 for c in range(cols)] for r in range(rows)]
        xq = [((c * 37 + 123) % 729) - 364 for c in range(cols)]
        packed = [0] * w_off + pack_ternary_2bit(mat) + [0, 0]
        # Inject non-canonical code=3 (+2) in row 0 word 0 bit 17 if rows > 0
        raw_w = packed[w_off]
        raw_w = (raw_w & ~(3 << 34)) | (3 << 34)
        if raw_w >= (1 << 63):
            raw_w -= 1 << 64
        packed[w_off] = raw_w
        mat[0][17] = 2

        cw = (ctypes.c_int64 * len(packed))(*packed)
        cx = (ctypes.c_int16 * cols)(*xq)
        total_y = y_off + rows + 3
        cy = (ctypes.c_int64 * total_y)(*([777777] * total_y))
        assert lib_lm.lm_linear_2b_off(cw, len(packed), w_off, cx, cols, cy, total_y, y_off, rows, cols) == 0
        for r in range(rows):
            want = sum(mat[r][c] * xq[c] for c in range(cols))
            assert cy[y_off + r] == want, f"rows={rows} cols={cols} r={r}: {cy[y_off + r]} != {want}"
        assert cy[y_off + rows] == 777777
