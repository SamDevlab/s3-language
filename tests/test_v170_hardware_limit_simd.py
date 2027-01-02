"""Tests for S3 v1.7.0 ("Hardware Limit Edition"):
- Native IEEE-754 hardware intrinsics (f64_abs, f64_min, f64_max, f64_copysign) across Emulator, x86-64, and WASM
- Deinterleaved AVX2 vpmaddubsw BitNet 2-bit MatVec (Fast Path A |x_q|<=127 + Fast Path B full tryte [-364,+364])
- FMA3 vfmadd231pd 4-row f64 MatVec + Dot/AXPY + AVX2 8-wide RMSNorm/Absmax/Quantize + 4-wide i64->f64 Scale/ReLU^2
- W3C WASM SIMD v128 companion kernels (all 6 kernels) with 0 dispatchers in bitnet_transformer_lm.s3
- Exact fuel parity, 64-bit |acc|>=2^31 fallback accuracy, overlap guards, NaN traps, and v1.7.0 surfaces."""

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

from bootstrap.s3.backends.wasm_core.backend import compile_source_to_wasm
from bootstrap.s3.backends.x86_64 import generate_ffi_assembly
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source, run_source
from labs.ternary_inference.bitnet_block_py import pack_ternary_2bit

ROOT = Path(__file__).resolve().parents[1]
LAB_DIR = ROOT / "labs" / "ternary_inference"
PLAYGROUND_DIR = ROOT / "tools" / "playground"
LM_SOURCE = LAB_DIR / "bitnet_transformer_lm.s3"
BLOCK_SOURCE = LAB_DIR / "bitnet_transformer_block.s3"
MATVEC_SOURCE = LAB_DIR / "ternary_matvec_packed.s3"


def _node_bin() -> str | None:
    return shutil.which("node")


_F64_HW_INTRINSICS_SOURCE = """
export fn s3_abs(x: f64) -> f64:
    return f64_abs(x)

export fn s3_min(a: f64, b: f64) -> f64:
    return f64_min(a, b)

export fn s3_max(a: f64, b: f64) -> f64:
    return f64_max(a, b)

export fn s3_copysign(a: f64, b: f64) -> f64:
    return f64_copysign(a, b)

fn main() -> i64:
    a: f64 = f64_abs(-42.5)
    b: f64 = f64_min(10.0, -3.5)
    c: f64 = f64_max(-7.0, 2.5)
    d: f64 = f64_copysign(5.0, -1.0)
    return f64_trunc_i64((a + b + c + d) * 2.0)
"""


@pytest.mark.s3_fast
def test_v170_f64_hw_intrinsics_emulator_x86_and_wasm(tmp_path: Path) -> None:
    # 1. Emulator execution + signed-zero copysign check
    assert run_source(_F64_HW_INTRINSICS_SOURCE, optimization=OptimizationLevel.O1) == int((42.5 - 3.5 + 2.5 - 5.0) * 2.0)
    neg_zero_recip = run_source(
        "fn main() -> f64:\n    return 1.0 / f64_copysign(0.0, -1.0)\n",
        optimization=OptimizationLevel.O1,
    )
    assert math.isinf(neg_zero_recip) and neg_zero_recip < 0.0

    # 2. x86-64 codegen uses inline SSE/AVX instructions (zero external libm calls)
    compiled = compile_source(_F64_HW_INTRINSICS_SOURCE, optimization=OptimizationLevel.O1)
    assert compiled.assembly is not None
    asm = generate_ffi_assembly(compiled.assembly)
    assert "minsd" in asm
    assert "maxsd" in asm
    assert "call fabs" not in asm
    assert "call fmin" not in asm
    assert "call fmax" not in asm
    assert "call copysign" not in asm

    # 3. WASM emits native f64.abs (0x99), f64.min (0xA4), f64.max (0xA5), f64.copysign (0xA6)
    art = compile_source_to_wasm(_F64_HW_INTRINSICS_SOURCE, OptimizationLevel.O1)
    for opcode in (b"\x99", b"\xa4", b"\xa5", b"\xa6"):
        assert opcode in art.module_bytes

    node = _node_bin()
    if node is None:
        pytest.skip("node not installed")

    wasm_path = tmp_path / "f64_hw.wasm"
    wasm_path.write_bytes(art.module_bytes)
    js = r"""
    import fs from "fs";
    const bytes = fs.readFileSync(process.argv[2]);
    if (!WebAssembly.validate(bytes)) throw new Error("invalid wasm");
    const { instance } = await WebAssembly.instantiate(bytes);
    const { s3_abs, s3_min, s3_max, s3_copysign, s3_set_fuel } = instance.exports;
    s3_set_fuel(1_000_000n);
    if (s3_abs(-13.75) !== 13.75) throw new Error("abs failed");
    if (!Object.is(s3_abs(-0.0), 0.0)) throw new Error("abs(-0.0) failed");
    if (s3_min(3.5, -2.25) !== -2.25) throw new Error("min failed");
    if (s3_max(3.5, -2.25) !== 3.5) throw new Error("max failed");
    if (!Number.isNaN(s3_min(Number.NaN, 1.0))) throw new Error("min(NaN) failed");
    if (!Number.isNaN(s3_max(1.0, Number.NaN))) throw new Error("max(NaN) failed");
    if (s3_copysign(4.5, -9.0) !== -4.5) throw new Error("copysign(-9) failed");
    if (!Object.is(s3_copysign(0.0, -1.0), -0.0)) throw new Error("copysign(0,-1) failed");
    if (!Object.is(s3_copysign(-0.0, 1.0), 0.0)) throw new Error("copysign(-0,+1) failed");
    console.log("OK");
    """
    mjs = tmp_path / "check_f64_hw.mjs"
    mjs.write_text(js, encoding="utf-8")
    out = subprocess.check_output([node, str(mjs), str(wasm_path)], text=True).strip()
    assert out == "OK"


@pytest.mark.s3_fast
def test_v170_lm_zero_dispatchers_and_all_6_wasm_simd_kernels(tmp_path: Path) -> None:
    lm_src = LM_SOURCE.read_text(encoding="utf-8")
    art_sc = compile_source_to_wasm(lm_src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=False)
    art_si = compile_source_to_wasm(lm_src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=True)

    # Zero dispatcher (br_table) functions across the entire causal Transformer LM
    dispatchers = [fn.name for fn in art_si.analyses if fn.lowering == "dispatcher"]
    assert dispatchers == [], f"expected 0 dispatchers in LM .wasm, got {dispatchers}"
    by_name = {fn.name: fn for fn in art_si.analyses}
    assert by_name["exp_nonpos"].lowering == "linear"
    assert by_name["lm_relu2_gate_off"].lowering == "nested-natural-loops"
    assert by_name["lm_quantize_tryte_off"].lowering == "nested-natural-loops"
    assert len(art_si.module_bytes) < 36_000

    # Verify v1.7.0 WASM SIMD opcodes (f64x2.abs, f64x2.pmin, f64x2.pmax, i32x4.trunc_sat_f64x2_s_zero)
    for seq in (b"\xfd\xec\x01", b"\xfd\xf6\x01", b"\xfd\xf7\x01", b"\xfd\xfc\x01"):
        assert seq in art_si.module_bytes

    node = _node_bin()
    if node is None:
        pytest.skip("node not installed")

    sc_path = tmp_path / "lm_sc.wasm"
    si_path = tmp_path / "lm_si.wasm"
    sc_path.write_bytes(art_sc.module_bytes)
    si_path.write_bytes(art_si.module_bytes)

    js = r"""
    import fs from "fs";
    const sc = (await WebAssembly.instantiate(fs.readFileSync(process.argv[2]))).instance;
    const si = (await WebAssembly.instantiate(fs.readFileSync(process.argv[3]))).instance;
    function ensure(mem, n) {
      if (n > mem.buffer.byteLength) mem.grow(Math.ceil((n - mem.buffer.byteLength) / 65536));
    }
    const base = (Math.max(Number(sc.exports.s3_heap_base.value), Number(si.exports.s3_heap_base.value)) + 63) & ~63;
    const offA = base;
    const offB = base + 16384;
    const offC = base + 32768;
    const offD = base + 49152;
    ensure(sc.exports.memory, base + 65536);
    ensure(si.exports.memory, base + 65536);

    function assertFuel(tag) {
      if (sc.exports.s3_remaining_fuel() !== si.exports.s3_remaining_fuel()) {
        throw new Error(`${tag}: fuel mismatch ${sc.exports.s3_remaining_fuel()} vs ${si.exports.s3_remaining_fuel()}`);
      }
    }

    // 1. lm_head_tied_off(norm, norm_off, tok_emb, logits_out, vocab_size, d_model)
    for (const [vocab, d, nOff] of [[1, 3, 0], [3, 8, 2], [4, 16, 1], [5, 13, 0], [9, 35, 3], [16, 64, 4]]) {
      const emb = new Float64Array(vocab * d);
      const x = new Float64Array(nOff + d);
      for (let i = 0; i < emb.length; i++) emb[i] = Math.sin(i * 0.17 + 0.3);
      for (let i = 0; i < x.length; i++) x[i] = Math.cos(i * 0.23 - 0.5);
      for (const inst of [sc, si]) {
        new Float64Array(inst.exports.memory.buffer, offA, x.length).set(x);
        new Float64Array(inst.exports.memory.buffer, offB, emb.length).set(emb);
        new Float64Array(inst.exports.memory.buffer, offC, vocab).fill(-999.0);
        inst.exports.s3_set_fuel(10_000_000n);
      }
      sc.exports.lm_head_tied_off(BigInt(offA), BigInt(x.length), BigInt(nOff), BigInt(offB), BigInt(emb.length), BigInt(offC), BigInt(vocab), BigInt(vocab), BigInt(d));
      si.exports.lm_head_tied_off(BigInt(offA), BigInt(x.length), BigInt(nOff), BigInt(offB), BigInt(emb.length), BigInt(offC), BigInt(vocab), BigInt(vocab), BigInt(d));
      assertFuel(`lm_head(${vocab},${d})`);
      const a = new Float64Array(sc.exports.memory.buffer, offC, vocab);
      const b = new Float64Array(si.exports.memory.buffer, offC, vocab);
      for (let i = 0; i < vocab; i++) {
        if (Math.abs(a[i] - b[i]) > 1e-12) throw new Error(`lm_head mismatch (${vocab},${d})[${i}]: ${a[i]} vs ${b[i]}`);
      }
    }

    // 2. lm_rmsnorm_off(x, x_off, gammas, g_off, out, out_off, d, eps)
    for (const [n, goff] of [[1, 0], [3, 2], [7, 1], [16, 4], [33, 3], [64, 0]]) {
      const x = new Float64Array(n + 2);
      const g = new Float64Array(goff + n);
      for (let i = 0; i < x.length; i++) x[i] = Math.sin(i * 0.41) * 3.0;
      for (let i = 0; i < g.length; i++) g[i] = 0.7 + 0.3 * Math.cos(i * 0.19);
      for (const inst of [sc, si]) {
        new Float64Array(inst.exports.memory.buffer, offA, x.length).set(x);
        new Float64Array(inst.exports.memory.buffer, offB, g.length).set(g);
        new Float64Array(inst.exports.memory.buffer, offC, n + 2).fill(0);
        inst.exports.s3_set_fuel(10_000_000n);
      }
      sc.exports.lm_rmsnorm_off(BigInt(offA), BigInt(x.length), 1n, BigInt(offB), BigInt(g.length), BigInt(goff), BigInt(offC), BigInt(n + 2), 1n, BigInt(n), 1e-6);
      si.exports.lm_rmsnorm_off(BigInt(offA), BigInt(x.length), 1n, BigInt(offB), BigInt(g.length), BigInt(goff), BigInt(offC), BigInt(n + 2), 1n, BigInt(n), 1e-6);
      assertFuel(`lm_rmsnorm(${n})`);
      const a = new Float64Array(sc.exports.memory.buffer, offC, n + 2);
      const b = new Float64Array(si.exports.memory.buffer, offC, n + 2);
      for (let i = 0; i < n + 2; i++) {
        if (Math.abs(a[i] - b[i]) > 1e-13) throw new Error(`lm_rmsnorm mismatch (${n})[${i}]`);
      }
    }

    // 3. lm_quantize_tryte_off(x, x_off, q_out, d) -> f64 (including NaN trap parity!)
    for (const n of [1, 3, 7, 16, 33, 64]) {
      const x = new Float64Array(n + 2);
      for (let i = 0; i < x.length; i++) x[i] = ((i % 11) - 5) * 0.37;
      for (const inst of [sc, si]) {
        new Float64Array(inst.exports.memory.buffer, offA, x.length).set(x);
        new Int16Array(inst.exports.memory.buffer, offB, n).fill(0);
        inst.exports.s3_set_fuel(10_000_000n);
      }
      const s1 = sc.exports.lm_quantize_tryte_off(BigInt(offA), BigInt(x.length), 1n, BigInt(offB), BigInt(n), BigInt(n));
      const s2 = si.exports.lm_quantize_tryte_off(BigInt(offA), BigInt(x.length), 1n, BigInt(offB), BigInt(n), BigInt(n));
      assertFuel(`lm_quantize(${n})`);
      if (Math.abs(s1 - s2) > 1e-15) throw new Error(`lm_quantize scale mismatch (${n})`);
      const a = new Int16Array(sc.exports.memory.buffer, offB, n);
      const b = new Int16Array(si.exports.memory.buffer, offB, n);
      for (let i = 0; i < n; i++) {
        if (a[i] !== b[i]) throw new Error(`lm_quantize mismatch (${n})[${i}]: ${a[i]} vs ${b[i]}`);
      }
    }
    // NaN input must trap in BOTH scalar and SIMD
    for (const inst of [sc, si]) {
      const x = new Float64Array(16).fill(1.0);
      x[9] = Number.NaN;
      new Float64Array(inst.exports.memory.buffer, offA, 16).set(x);
      inst.exports.s3_set_fuel(10_000_000n);
      let trapped = false;
      try { inst.exports.lm_quantize_tryte_off(BigInt(offA), 16n, 0n, BigInt(offB), 16n, 16n); } catch (_) { trapped = true; }
      if (!trapped) throw new Error("expected trap on NaN in lm_quantize_tryte_off");
    }

    // 4, 5, 6. lm_scale_store_off, lm_scale_add_off, lm_relu2_gate_off (including |acc| >= 2^31!)
    for (const [n, so, doff] of [[1, 0, 0], [5, 2, 1], [16, 4, 3], [33, 1, 2]]) {
      const src = new BigInt64Array(so + 2 * n + 4);
      for (let i = 0; i < src.length; i++) {
        src[i] = (i % 7 === 0) ? 3_500_000_000n : ((i % 7 === 1) ? -3_500_000_000n : BigInt((i * 19) % 401 - 200));
      }
      const dstInit = new Float64Array(doff + n + 4);
      for (let i = 0; i < dstInit.length; i++) dstInit[i] = (i - 3) * 0.25;

      for (const inst of [sc, si]) {
        new BigInt64Array(inst.exports.memory.buffer, offA, src.length).set(src);
        new Float64Array(inst.exports.memory.buffer, offC, dstInit.length).set(dstInit);
        inst.exports.s3_set_fuel(10_000_000n);
      }
      sc.exports.lm_scale_store_off(BigInt(offA), BigInt(src.length), BigInt(so), 0.00125, BigInt(offC), BigInt(dstInit.length), BigInt(doff), BigInt(n));
      si.exports.lm_scale_store_off(BigInt(offA), BigInt(src.length), BigInt(so), 0.00125, BigInt(offC), BigInt(dstInit.length), BigInt(doff), BigInt(n));
      assertFuel(`lm_scale_store(${n})`);
      let a = new Float64Array(sc.exports.memory.buffer, offC, dstInit.length);
      let b = new Float64Array(si.exports.memory.buffer, offC, dstInit.length);
      for (let i = 0; i < dstInit.length; i++) if (a[i] !== b[i]) throw new Error(`scale_store mismatch (${n})[${i}]`);

      for (const inst of [sc, si]) {
        new Float64Array(inst.exports.memory.buffer, offC, dstInit.length).set(dstInit);
        inst.exports.s3_set_fuel(10_000_000n);
      }
      sc.exports.lm_scale_add_off(BigInt(offA), BigInt(src.length), BigInt(so), 0.00125, BigInt(offC), BigInt(dstInit.length), BigInt(doff), BigInt(n));
      si.exports.lm_scale_add_off(BigInt(offA), BigInt(src.length), BigInt(so), 0.00125, BigInt(offC), BigInt(dstInit.length), BigInt(doff), BigInt(n));
      assertFuel(`lm_scale_add(${n})`);
      a = new Float64Array(sc.exports.memory.buffer, offC, dstInit.length);
      b = new Float64Array(si.exports.memory.buffer, offC, dstInit.length);
      for (let i = 0; i < dstInit.length; i++) if (Math.abs(a[i] - b[i]) > 1e-12) throw new Error(`scale_add mismatch (${n})[${i}]`);

      for (const inst of [sc, si]) {
        new Float64Array(inst.exports.memory.buffer, offD, doff + n + 4).fill(0);
        inst.exports.s3_set_fuel(10_000_000n);
      }
      sc.exports.lm_relu2_gate_off(BigInt(offA), BigInt(src.length), BigInt(n), 1e-6, 1e-6, BigInt(offD), BigInt(doff + n + 4), BigInt(doff), BigInt(n));
      si.exports.lm_relu2_gate_off(BigInt(offA), BigInt(src.length), BigInt(n), 1e-6, 1e-6, BigInt(offD), BigInt(doff + n + 4), BigInt(doff), BigInt(n));
      assertFuel(`lm_relu2_gate(${n})`);
      a = new Float64Array(sc.exports.memory.buffer, offD, doff + n + 4);
      b = new Float64Array(si.exports.memory.buffer, offD, doff + n + 4);
      for (let i = 0; i < doff + n + 4; i++) if (Math.abs(a[i] - b[i]) > 1e-12) throw new Error(`relu2 mismatch (${n})[${i}]: ${a[i]} vs ${b[i]}`);
    }
    console.log("OK");
    """
    mjs = tmp_path / "check_v170_wasm.mjs"
    mjs.write_text(js, encoding="utf-8")
    out = subprocess.check_output([node, str(mjs), str(sc_path), str(si_path)], text=True).strip()
    assert out == "OK"


@pytest.mark.s3_fast
def test_v170_x86_64_vpmaddubsw_fma3_and_6_vector_kernels_asm() -> None:
    lm_src = LM_SOURCE.read_text(encoding="utf-8")
    strict_compiled = compile_source(lm_src, optimization=OptimizationLevel.O1)
    assert strict_compiled.assembly is not None
    strict_asm = generate_ffi_assembly(
        strict_compiled.assembly,
        instruction_budget_mode="loop-hybrid",
        selective_hp_cost_model=True,
    )
    assert "vfmadd" not in strict_asm, "strict IEEE-754 mode must not emit FMA3 vfmadd"
    for instr in ("vpmaddubsw", "vcvttpd2dq", "vpackssdw", "vcvtdq2pd", "vmaxpd"):
        assert instr in strict_asm, f"expected v1.7.0 AVX2 instruction {instr!r} in strict LM assembly"

    compiled = compile_source(lm_src, optimization=OptimizationLevel.O1, allow_fp_reassociation=True)
    assert compiled.assembly is not None
    asm = generate_ffi_assembly(
        compiled.assembly,
        instruction_budget_mode="loop-hybrid",
        selective_hp_cost_model=True,
    )
    for instr in ("vpmaddubsw", "vfmadd231pd", "vcvttpd2dq", "vpackssdw", "vcvtdq2pd", "vmaxpd"):
        assert instr in asm, f"expected v1.7.0 AVX2/FMA3 instruction {instr!r} in LM assembly"


@pytest.mark.s3_native
def test_v170_native_x86_64_vpmaddubsw_both_paths_fma3_and_vector_kernels(tmp_path: Path) -> None:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("Linux x86-64 native test")

    lm_so = tmp_path / "liblm_v170.so"
    subprocess.run(
        [
            sys.executable, "-m", "bootstrap.s3.cli", "ffi-build", str(LM_SOURCE), "-O1",
            "--max-instructions", "10000000000", "--instruction-budget-mode", "loop-hybrid",
            "--selective-hp", "-o", str(lm_so),
        ],
        cwd=ROOT, check=True,
    )
    lib = ctypes.CDLL(str(lm_so))
    p_i64 = ctypes.POINTER(ctypes.c_int64)
    p_i16 = ctypes.POINTER(ctypes.c_int16)
    p_f64 = ctypes.POINTER(ctypes.c_double)

    # 1. Both deinterleaved vpmaddubsw BitNet 2-bit paths: Fast Path A (|x_q| <= 127) and Fast Path B (full tryte [-364, +364])
    lib.lm_linear_2b_off.argtypes = [p_i64, ctypes.c_int64, ctypes.c_int64, p_i16, ctypes.c_int64, p_i64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.lm_linear_2b_off.restype = ctypes.c_int64

    for max_abs in (127, 128, 364):
        for rows, cols, w_off, y_off in [(4, 128, 0, 0), (5, 256, 3, 2), (6, 512, 1, 1), (7, 128, 2, 3), (8, 256, 4, 0), (9, 512, 0, 2)]:
            mat = [[((r * 17 + c * 11 + max_abs) % 3) - 1 for c in range(cols)] for r in range(rows)]
            xq = [((c * 41 + 19) % (2 * max_abs + 1)) - max_abs for c in range(cols)]
            xq[0] = max_abs
            xq[cols - 1] = -max_abs
            packed = [0] * w_off + pack_ternary_2bit(mat) + [0, 0]
            # Inject non-canonical code=3 (+2) in row 1 word 1 bit 23 to prove exact algebraic parity
            idx = w_off + (cols // 32) + 1
            raw = (packed[idx] & ~(3 << 46)) | (3 << 46)
            if raw >= (1 << 63):
                raw -= 1 << 64
            packed[idx] = raw
            mat[1][32 + 23] = 2

            cw = (ctypes.c_int64 * len(packed))(*packed)
            cx = (ctypes.c_int16 * cols)(*xq)
            total_y = y_off + rows + 2
            cy = (ctypes.c_int64 * total_y)(*([555555] * total_y))
            assert lib.lm_linear_2b_off(cw, len(packed), w_off, cx, cols, cy, total_y, y_off, rows, cols) == 0
            for r in range(rows):
                want = sum(mat[r][c] * xq[c] for c in range(cols))
                assert cy[y_off + r] == want, f"max_abs={max_abs} rows={rows} cols={cols} r={r}: {cy[y_off + r]} != {want}"
            assert cy[y_off + rows] == 555555

    # 2. FMA3 4-row lm_head_tied_off(norm, norm_off, tok_emb, logits_out, vocab_size, d_model)
    lib.lm_head_tied_off.argtypes = [p_f64, ctypes.c_int64, ctypes.c_int64, p_f64, ctypes.c_int64, p_f64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.lm_head_tied_off.restype = ctypes.c_int64
    for vocab, d, n_off in [(5, 13, 0), (9, 35, 2), (16, 64, 1), (35, 128, 3)]:
        emb = [math.sin(i * 0.17 + 0.3) for i in range(vocab * d)]
        x = [math.cos(i * 0.23 - 0.5) for i in range(n_off + d)]
        ce = (ctypes.c_double * len(emb))(*emb)
        cx = (ctypes.c_double * len(x))(*x)
        co = (ctypes.c_double * vocab)(*([0.0] * vocab))
        assert lib.lm_head_tied_off(cx, len(x), n_off, ce, len(emb), co, vocab, vocab, d) == 0
        for v in range(vocab):
            want = sum(emb[v * d + j] * x[n_off + j] for j in range(d))
            assert abs(co[v] - want) < 1e-12

    # 3. AVX2 8-wide lm_rmsnorm_off & lm_quantize_tryte_off
    lib.lm_rmsnorm_off.argtypes = [p_f64, ctypes.c_int64, ctypes.c_int64, p_f64, ctypes.c_int64, ctypes.c_int64, p_f64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
    lib.lm_rmsnorm_off.restype = ctypes.c_int64
    lib.lm_quantize_tryte_off.argtypes = [p_f64, ctypes.c_int64, ctypes.c_int64, p_i16, ctypes.c_int64, ctypes.c_int64]
    lib.lm_quantize_tryte_off.restype = ctypes.c_double
    for n in (1, 7, 16, 33, 64):
        x = [math.sin(i * 0.41) * 3.0 for i in range(n + 2)]
        g = [0.7 + 0.3 * math.cos(i * 0.19) for i in range(n + 3)]
        cx = (ctypes.c_double * len(x))(*x)
        cg = (ctypes.c_double * len(g))(*g)
        co = (ctypes.c_double * (n + 2))(*([0.0] * (n + 2)))
        assert lib.lm_rmsnorm_off(cx, len(x), 1, cg, len(g), 2, co, n + 2, 1, n, 1e-6) == 0
        inv = 1.0 / math.sqrt(sum(x[1 + i] * x[1 + i] for i in range(n)) / n + 1e-6)
        for i in range(n):
            assert abs(co[1 + i] - x[1 + i] * inv * g[2 + i]) < 1e-13

        cq = (ctypes.c_int16 * n)(*([0] * n))
        scale = lib.lm_quantize_tryte_off(cx, len(x), 1, cq, n, n)
        amax = max(abs(x[1 + i]) for i in range(n))
        want_scale = amax / 364.0
        assert abs(scale - want_scale) < 1e-15
        for i in range(n):
            scaled = x[1 + i] * (364.0 / amax)
            want_q = int(max(-364.0, min(364.0, scaled + (0.5 if scaled >= 0.0 else -0.5))))
            assert cq[i] == want_q

    # 4. AVX2 4-wide i64->f64 scale_store, scale_add, relu2_gate (with |acc| >= 2^31 64-bit fallback!)
    lib.lm_scale_store_off.argtypes = [p_i64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, p_f64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.lm_scale_store_off.restype = ctypes.c_int64
    lib.lm_scale_add_off.argtypes = [p_i64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, p_f64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.lm_scale_add_off.restype = ctypes.c_int64
    lib.lm_relu2_gate_off.argtypes = [p_i64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_double, p_f64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.lm_relu2_gate_off.restype = ctypes.c_int64

    n = 33
    src = [3_500_000_000 if i % 7 == 0 else (-3_500_000_000 if i % 7 == 1 else ((i * 19) % 401 - 200)) for i in range(2 * n + 4)]
    dst_init = [(i - 3) * 0.25 for i in range(n + 4)]
    cs = (ctypes.c_int64 * len(src))(*src)

    cd = (ctypes.c_double * len(dst_init))(*dst_init)
    assert lib.lm_scale_store_off(cs, len(src), 2, 0.00125, cd, len(dst_init), 1, n) == 0
    for i in range(n):
        assert abs(cd[1 + i] - float(src[2 + i]) * 0.00125) < 1e-9

    cd2 = (ctypes.c_double * len(dst_init))(*dst_init)
    assert lib.lm_scale_add_off(cs, len(src), 2, 0.00125, cd2, len(dst_init), 1, n) == 0
    for i in range(n):
        assert abs(cd2[1 + i] - (dst_init[1 + i] + float(src[2 + i]) * 0.00125)) < 1e-9

    co_r = (ctypes.c_double * (n + 4))(*([0.0] * (n + 4)))
    assert lib.lm_relu2_gate_off(cs, len(src), n, 1e-6, 1e-6, co_r, n + 4, 2, n) == 0
    for i in range(n):
        g = max(0.0, float(src[i]) * 1e-6)
        want = g * g * (float(src[n + i]) * 1e-6)
        assert abs(co_r[2 + i] - want) < 1e-9


@pytest.mark.s3_fast
def test_v170_report_and_playground_surfaces() -> None:
    rel = (LAB_DIR / "RELATORIO_V170.md").read_text(encoding="utf-8")
    assert "vpmaddubsw" in rel
    assert "vfmadd231pd" in rel
    assert "0 dispatchers" in rel
    docs_html = (PLAYGROUND_DIR / "docs.html").read_text(encoding="utf-8")
    bitnet_html = (PLAYGROUND_DIR / "bitnet.html").read_text(encoding="utf-8")
    index_html = (PLAYGROUND_DIR / "index.html").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for text in (docs_html, bitnet_html, index_html, readme):
        assert "v1.8.0" in text
    assert "0 dispatchers" in bitnet_html
