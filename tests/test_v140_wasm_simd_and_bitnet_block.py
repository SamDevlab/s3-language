"""Tests for S3 v1.4.0: W3C WebAssembly SIMD (v128) kernels, CLI --wasm-simd,
auto-vectorize safety in WASM, non-linear loop preheaders, end-to-end BitNet b1.58
Transformer FFN block, and Playground BitNet Block demo."""

from __future__ import annotations

import json
import math
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bootstrap.s3.backends.wasm_core.backend import compile_source_to_wasm
from bootstrap.s3.optimizer import OptimizationLevel
from labs.ternary_inference.bitnet_block_py import (
    BLOCK_SOURCE_PATH,
    BitNetFFNBlockNative,
    compile_bitnet_block_wasm,
    pack_ternary_2bit,
)
from tools.playground import playground

ROOT = Path(__file__).resolve().parents[1]
LAB_DIR = ROOT / "labs" / "ternary_inference"
PLAYGROUND_DIR = ROOT / "tools" / "playground"


def _node_bin() -> str | None:
    return shutil.which("node")


def _quant_abs_tryte(v: float) -> int:
    if v >= 364.0:
        return 364
    q = 0
    for bit in (256, 128, 64, 32, 16, 8, 4, 2, 1):
        if v >= float(bit):
            q += bit
            v -= float(bit)
    return q


def _ref_bitnet_ffn(
    x: list[float],
    gamma: list[float],
    w_gate: list[list[int]],
    w_up: list[list[int]],
    w_down: list[list[int]],
    eps: float,
    ag: float,
    au: float,
    ad: float,
) -> list[float]:
    d_model = len(x)
    d_ff = len(w_gate)
    rms = math.sqrt(sum(v * v for v in x) / d_model + eps)
    norm = [x[i] / rms * gamma[i] for i in range(d_model)]
    am = max(abs(v) for v in norm)
    sc_in = am / 364.0 if am > 0.0 else 0.0
    q_in = (
        [0] * d_model
        if am == 0.0
        else [
            _quant_abs_tryte(v * (364.0 / am) + 0.5)
            if v >= 0.0
            else -_quant_abs_tryte(-v * (364.0 / am) + 0.5)
            for v in norm
        ]
    )
    g_acc = [sum(w_gate[r][c] * q_in[c] for c in range(d_model)) for r in range(d_ff)]
    u_acc = [sum(w_up[r][c] * q_in[c] for c in range(d_model)) for r in range(d_ff)]
    mid = [
        (g_acc[j] * sc_in * ag) ** 2 * (u_acc[j] * sc_in * au)
        if g_acc[j] * sc_in * ag > 0.0
        else 0.0
        for j in range(d_ff)
    ]
    am2 = max(abs(v) for v in mid)
    sc_mid = am2 / 364.0 if am2 > 0.0 else 0.0
    q_mid = (
        [0] * d_ff
        if am2 == 0.0
        else [
            _quant_abs_tryte(v * (364.0 / am2) + 0.5)
            if v >= 0.0
            else -_quant_abs_tryte(-v * (364.0 / am2) + 0.5)
            for v in mid
        ]
    )
    d_acc = [sum(w_down[r][c] * q_mid[c] for c in range(d_ff)) for r in range(d_model)]
    return [x[i] + d_acc[i] * sc_mid * ad for i in range(d_model)]


@pytest.mark.s3_fast
def test_wasm_simd_v128_bit_exact_and_exact_fuel_parity(tmp_path: Path) -> None:
    src = (LAB_DIR / "ternary_matvec_packed.s3").read_text(encoding="utf-8")
    art_scalar = compile_source_to_wasm(
        src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=False
    )
    art_simd = compile_source_to_wasm(
        src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=True
    )
    assert len(art_simd.module_bytes) > len(art_scalar.module_bytes)

    node = _node_bin()
    if node is None:
        pytest.skip("node not installed")

    s_path = tmp_path / "scalar.wasm"
    v_path = tmp_path / "simd.wasm"
    s_path.write_bytes(art_scalar.module_bytes)
    v_path.write_bytes(art_simd.module_bytes)

    js = r"""
    import fs from "fs";
    const sB = fs.readFileSync(process.argv[2]);
    const vB = fs.readFileSync(process.argv[3]);
    if (!WebAssembly.validate(sB) || !WebAssembly.validate(vB)) throw new Error("invalid wasm");
    const { instance: sc } = await WebAssembly.instantiate(sB);
    const { instance: si } = await WebAssembly.instantiate(vB);
    function ensure(mem, n) {
      if (n > mem.buffer.byteLength) mem.grow(Math.ceil((n - mem.buffer.byteLength) / 65536));
    }
    for (const [rows, cols] of [[3, 19], [5, 32], [7, 64], [3, 1057], [2, 2080]]) {
      const words = Math.floor(cols / 32);
      const base = (Math.max(Number(sc.exports.s3_heap_base.value), Number(si.exports.s3_heap_base.value)) + 63) & ~63;
      const wOff = base;
      const xOff = (wOff + rows * cols + 63) & ~63;
      const yOff = (xOff + cols * 2 + 63) & ~63;
      const w2Off = (yOff + rows * 8 + 63) & ~63;
      ensure(sc.exports.memory, w2Off + rows * words * 8 + 64);
      ensure(si.exports.memory, w2Off + rows * words * 8 + 64);

      const w8 = new Int8Array(rows * cols);
      const x16 = new Int16Array(cols);
      for (let i = 0; i < w8.length; i++) w8[i] = ((i * 11 + 5) % 3) - 1;
      for (let j = 0; j < cols; j++) x16[j] = ((j * 17 + 200) % 729) - 364;
      const w2 = new BigInt64Array(rows * words);
      for (let r = 0; r < rows; r++) {
        for (let k = 0; k < words; k++) {
          let word = 0n;
          for (let b = 0; b < 32; b++) {
            let code = BigInt(w8[r * cols + k * 32 + b] + 1);
            if (cols === 32 && r === 0 && k === 0 && b === 5) code = 3n; // non-canonical 2-bit code
            word |= (code & 3n) << BigInt(2 * b);
          }
          w2[r * words + k] = BigInt.asIntN(64, word);
        }
      }
      for (const inst of [sc, si]) {
        new Int8Array(inst.exports.memory.buffer, wOff, w8.length).set(w8);
        new Int16Array(inst.exports.memory.buffer, xOff, x16.length).set(x16);
        new BigInt64Array(inst.exports.memory.buffer, w2Off, w2.length).set(w2);
      }
      for (const fn of ["ternary_matvec_packed_mul", "ternary_matvec_packed_match"]) {
        sc.exports.s3_set_fuel(10_000_000_000n);
        si.exports.s3_set_fuel(10_000_000_000n);
        sc.exports[fn](BigInt(wOff), BigInt(rows * cols), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
        si.exports[fn](BigInt(wOff), BigInt(rows * cols), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
        const a = Array.from(new BigInt64Array(sc.exports.memory.buffer, yOff, rows), String);
        const b = Array.from(new BigInt64Array(si.exports.memory.buffer, yOff, rows), String);
        if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${fn} ${rows}x${cols} value mismatch`);
        if (sc.exports.s3_remaining_fuel() !== si.exports.s3_remaining_fuel()) {
          throw new Error(`${fn} ${rows}x${cols} fuel mismatch`);
        }
      }
      if (words > 0) {
        sc.exports.s3_set_fuel(10_000_000_000n);
        si.exports.s3_set_fuel(10_000_000_000n);
        sc.exports.ternary_matvec_bitnet2b(BigInt(w2Off), BigInt(rows * words), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
        si.exports.ternary_matvec_bitnet2b(BigInt(w2Off), BigInt(rows * words), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
        const a = Array.from(new BigInt64Array(sc.exports.memory.buffer, yOff, rows), String);
        const b = Array.from(new BigInt64Array(si.exports.memory.buffer, yOff, rows), String);
        if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`bitnet2b ${rows}x${cols} value mismatch`);
        if (sc.exports.s3_remaining_fuel() !== si.exports.s3_remaining_fuel()) {
          throw new Error(`bitnet2b ${rows}x${cols} fuel mismatch`);
        }
      }
    }
    // Verify fuel exhaustion and OOB traps still trigger under SIMD
    si.exports.s3_set_fuel(20n);
    let trappedFuel = false;
    try {
      si.exports.ternary_matvec_bitnet2b(BigInt(Number(si.exports.s3_heap_base.value)), 1n, BigInt(Number(si.exports.s3_heap_base.value) + 64), 32n, BigInt(Number(si.exports.s3_heap_base.value) + 256), 1n, 1n, 32n);
    } catch (_) { trappedFuel = true; }
    if (!trappedFuel || Number(si.exports.s3_instruction_limit_exhausted()) !== 1) {
      throw new Error("expected fuel exhaustion trap under SIMD");
    }
    si.exports.s3_set_fuel(10_000_000n);
    let trappedOob = false;
    try {
      si.exports.ternary_matvec_packed_mul(BigInt(Number(si.exports.s3_heap_base.value)), 10n, BigInt(Number(si.exports.s3_heap_base.value) + 64), 32n, BigInt(Number(si.exports.s3_heap_base.value) + 256), 1n, 1n, 32n);
    } catch (_) { trappedOob = true; }
    if (!trappedOob) throw new Error("expected OOB trap under SIMD");
    console.log("OK");
    """
    mjs = tmp_path / "check_simd.mjs"
    mjs.write_text(js, encoding="utf-8")
    out = subprocess.check_output([node, str(mjs), str(s_path), str(v_path)], text=True).strip()
    assert out == "OK"


@pytest.mark.s3_fast
def test_cli_build_wasm_with_simd_and_f64_auto_vectorize_safety(tmp_path: Path) -> None:
    out_wasm = tmp_path / "bitnet_block.wasm"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "bootstrap.s3.cli",
            "build-wasm",
            str(BLOCK_SOURCE_PATH),
            "-O1",
            "--allow-packed-slices",
            "--wasm-simd",
            "-o",
            str(out_wasm),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_wasm.is_file() and out_wasm.stat().st_size > 1000
    assert (tmp_path / "bitnet_block.wasm.json").is_file()


@pytest.mark.s3_fast
def test_bitnet_transformer_ffn_block_wasm_simd_parity(tmp_path: Path) -> None:
    wasm_path = compile_bitnet_block_wasm(tmp_path / "ffn.wasm", enable_simd=True)
    node = _node_bin()
    if node is None:
        pytest.skip("node not installed")

    d_model, d_ff = 64, 128
    x = [math.sin(i * 0.37) * 1.5 for i in range(d_model)]
    gamma = [0.8 + 0.01 * (i % 17) for i in range(d_model)]
    w_gate = [[((r * 13 + c * 7 + 1) % 3) - 1 for c in range(d_model)] for r in range(d_ff)]
    w_up = [[((r * 11 + c * 5 + 2) % 3) - 1 for c in range(d_model)] for r in range(d_ff)]
    w_down = [[((r * 17 + c * 3) % 3) - 1 for c in range(d_ff)] for r in range(d_model)]
    eps, ag, au, ad = 1e-6, 0.05, 0.04, 0.03
    want = _ref_bitnet_ffn(x, gamma, w_gate, w_up, w_down, eps, ag, au, ad)

    payload = {
        "d_model": d_model,
        "d_ff": d_ff,
        "x": x,
        "gamma": gamma,
        "w_gate": [str(v) for v in pack_ternary_2bit(w_gate)],
        "w_up": [str(v) for v in pack_ternary_2bit(w_up)],
        "w_down": [str(v) for v in pack_ternary_2bit(w_down)],
        "eps": eps,
        "ag": ag,
        "au": au,
        "ad": ad,
    }
    data_path = tmp_path / "data.json"
    data_path.write_text(json.dumps(payload), encoding="utf-8")
    js = r"""
    import fs from "fs";
    const bytes = fs.readFileSync(process.argv[2]);
    const d = JSON.parse(fs.readFileSync(process.argv[3], "utf-8"));
    if (!WebAssembly.validate(bytes)) throw new Error("invalid wasm");
    const { instance } = await WebAssembly.instantiate(bytes);
    const mem = instance.exports.memory;
    let cur = (Number(instance.exports.s3_heap_base.value) + 63) & ~63;
    function alloc(n) {
      const off = cur; cur = (cur + n + 63) & ~63;
      if (cur > mem.buffer.byteLength) mem.grow(Math.ceil((cur - mem.buffer.byteLength) / 65536));
      return off;
    }
    const { d_model, d_ff } = d;
    const maxD = Math.max(d_model, d_ff);
    const xOff = alloc(d_model * 8), gOff = alloc(d_model * 8);
    const wgOff = alloc(d.w_gate.length * 8), wuOff = alloc(d.w_up.length * 8), wdOff = alloc(d.w_down.length * 8);
    const outOff = alloc(d_model * 8), sfOff = alloc(maxD * 8), sqOff = alloc(maxD * 2);
    const gaOff = alloc(d_ff * 8), uaOff = alloc(d_ff * 8);
    new Float64Array(mem.buffer, xOff, d_model).set(d.x);
    new Float64Array(mem.buffer, gOff, d_model).set(d.gamma);
    new BigInt64Array(mem.buffer, wgOff, d.w_gate.length).set(d.w_gate.map(BigInt));
    new BigInt64Array(mem.buffer, wuOff, d.w_up.length).set(d.w_up.map(BigInt));
    new BigInt64Array(mem.buffer, wdOff, d.w_down.length).set(d.w_down.map(BigInt));
    instance.exports.s3_set_fuel(10_000_000_000n);
    const rc = instance.exports.bitnet_ffn_block(
      BigInt(xOff), BigInt(d_model), BigInt(gOff), BigInt(d_model),
      BigInt(wgOff), BigInt(d.w_gate.length), BigInt(wuOff), BigInt(d.w_up.length), BigInt(wdOff), BigInt(d.w_down.length),
      BigInt(outOff), BigInt(d_model), BigInt(sfOff), BigInt(maxD), BigInt(sqOff), BigInt(maxD),
      BigInt(gaOff), BigInt(d_ff), BigInt(uaOff), BigInt(d_ff),
      BigInt(d_model), BigInt(d_ff), d.eps, d.ag, d.au, d.ad
    );
    console.log(JSON.stringify({ rc: rc.toString(), got: Array.from(new Float64Array(mem.buffer, outOff, d_model)) }));
    """
    mjs = tmp_path / "run_ffn.mjs"
    mjs.write_text(js, encoding="utf-8")
    out = json.loads(subprocess.check_output([node, str(mjs), str(wasm_path), str(data_path)], text=True))
    assert out["rc"] == "0"
    max_err = max(abs(a - b) for a, b in zip(want, out["got"]))
    assert max_err < 1e-12, max_err


@pytest.mark.s3_fast
def test_playground_v140_bitnet_block_demo_and_simd_surface(tmp_path: Path) -> None:
    index_html = (PLAYGROUND_DIR / "index.html").read_text(encoding="utf-8")
    docs_html = (PLAYGROUND_DIR / "docs.html").read_text(encoding="utf-8")
    assert "v1.4.0" in index_html
    assert "demo-bitnet-block" in index_html
    assert "wasm-simd" in index_html
    assert "S3 v1.4.0" in docs_html
    assert "RELATORIO_V140" in (ROOT / "README.md").read_text(encoding="utf-8")

    m = re.search(r"const DEMO_BITNET_BLOCK_SOURCE = `([\s\S]*?)`;", index_html)
    assert m is not None
    demo_src = m.group(1)
    compiled = playground.compile_wasm(demo_src, optimization="O1", enable_simd=True)
    assert compiled["ok"] is True, compiled["error"]
    assert compiled["wasm_bytes"] > 1000

    node = _node_bin()
    if node is not None:
        js = (
            "const b=Buffer.from(process.argv[1],'base64');"
            "(async()=>{if(!WebAssembly.validate(b))throw new Error('bad');"
            "const {instance}=await WebAssembly.instantiate(b);"
            "instance.exports.s3_set_fuel(200000n);"
            "console.log(instance.exports.main());})();"
        )
        val = float(subprocess.check_output([node, "-e", js, compiled["wasm_b64"]], text=True).strip())
        assert abs(val - 5.653880486968451) < 1e-9


@pytest.mark.s3_native
def test_bitnet_transformer_ffn_block_native_x86_avx2_parity(tmp_path: Path) -> None:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("Linux x86-64 native test")
    d_model, d_ff = 64, 128
    x = [math.sin(i * 0.37) * 1.5 for i in range(d_model)]
    gamma = [0.8 + 0.01 * (i % 17) for i in range(d_model)]
    w_gate = [[((r * 13 + c * 7 + 1) % 3) - 1 for c in range(d_model)] for r in range(d_ff)]
    w_up = [[((r * 11 + c * 5 + 2) % 3) - 1 for c in range(d_model)] for r in range(d_ff)]
    w_down = [[((r * 17 + c * 3) % 3) - 1 for c in range(d_ff)] for r in range(d_model)]
    eps, ag, au, ad = 1e-6, 0.05, 0.04, 0.03
    want = _ref_bitnet_ffn(x, gamma, w_gate, w_up, w_down, eps, ag, au, ad)

    runner = BitNetFFNBlockNative(tmp_path / "libbitnet_block.so")
    got = runner.forward(
        x,
        gamma,
        pack_ternary_2bit(w_gate),
        pack_ternary_2bit(w_up),
        pack_ternary_2bit(w_down),
        d_model=d_model,
        d_ff=d_ff,
        eps=eps,
        alpha_gate=ag,
        alpha_up=au,
        alpha_down=ad,
    )
    max_err = max(abs(a - b) for a, b in zip(want, got))
    assert max_err < 1e-12, max_err
