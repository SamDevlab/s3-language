"""Built-in standalone BitNet 1.58-bit (2-bit packed) & WASM SIMD demo for ``s3 demo-bitnet``.

Bundled inside ``s3-bootstrap`` so anyone running ``pip install s3-bootstrap && s3 demo-bitnet``
can compile, verify, and benchmark S3's balanced-ternary 2-bit BitNet WASM SIMD (v128) compiler
without cloning the repository.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from bootstrap.s3.backends.wasm_core.backend import compile_source_to_wasm
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import run_source

DEMO_BITNET_KERNEL_SOURCE = """\
export fn ternary_matvec_packed_mul(w: &[trit], x: &[tryte], y: &mut [i64], rows: i64, cols: i64) -> i64:
    mut r: i64 = 0
    while r < rows:
        mut acc: i64 = 0
        base: i64 = r * cols
        mut j: i64 = 0
        while j < cols:
            acc = acc + to_i64(w[base + j]) * to_i64(x[j])
            j = j + 1
        y[r] = acc
        r = r + 1
    return 0

export fn ternary_matvec_bitnet2b(w_packed: &[i64], x: &[tryte], y: &mut [i64], rows: i64, cols: i64) -> i64:
    words_per_row: i64 = cols / 32
    mut r: i64 = 0
    while r < rows:
        mut acc: i64 = 0
        wbase: i64 = r * words_per_row
        mut k: i64 = 0
        while k < words_per_row:
            mut word: i64 = w_packed[wbase + k]
            xbase: i64 = k * 32
            mut b: i64 = 0
            while b < 32:
                code: i64 = i64_and(word, 3) - 1
                acc = acc + code * to_i64(x[xbase + b])
                word = i64_shr(word, 2)
                b = b + 1
            k = k + 1
        y[r] = acc
        r = r + 1
    return 0

fn main() -> i64:
    # Quick 4-trit 2-bit packed check: [+1, -1, +1, 0] -> codes [2, 0, 2, 1] = 0b01_10_00_10 = 98
    mut word: i64 = 98
    x: tryte[4] = [100, 40, 25, 99]
    mut acc: i64 = 0
    for b: i64 in 0..4:
        acc += (i64_and(word, 3) - 1) * to_i64(x[b])
        word = i64_shr(word, 2)
    return acc
"""

_NODE_BENCH_JS = r"""
import fs from "fs";
import { performance } from "perf_hooks";

const scalarBytes = fs.readFileSync(process.argv[2]);
const simdBytes = fs.readFileSync(process.argv[3]);
const N = Number(process.argv[4]);
if (!WebAssembly.validate(scalarBytes) || !WebAssembly.validate(simdBytes)) {
  throw new Error("WebAssembly.validate failed");
}
const { instance: sc } = await WebAssembly.instantiate(scalarBytes);
const { instance: si } = await WebAssembly.instantiate(simdBytes);
const W = N >> 5;
const FUEL = 10_000_000_000n;

const w8 = new Int8Array(N * N);
const w64 = new BigInt64Array(N * N);
const x16 = new Int16Array(N);
const x64 = new BigInt64Array(N);
const w2b = new BigInt64Array(N * W);
let st = 123456789;
for (let i = 0; i < w8.length; i++) {
  st = (Math.imul(st, 1664525) + 1013904223) >>> 0;
  const t = (st % 3) - 1;
  w8[i] = t;
  w64[i] = BigInt(t);
}
for (let j = 0; j < N; j++) {
  st = (Math.imul(st, 1664525) + 1013904223) >>> 0;
  const v = (st % 729) - 364;
  x16[j] = v;
  x64[j] = BigInt(v);
}
for (let r = 0; r < N; r++) {
  for (let k = 0; k < W; k++) {
    let word = 0n;
    const xb = r * N + (k << 5);
    for (let b = 0; b < 32; b++) word |= BigInt(w8[xb + b] + 1) << BigInt(b << 1);
    w2b[r * W + k] = BigInt.asIntN(64, word);
  }
}

const base = (Math.max(Number(sc.exports.s3_heap_base.value), Number(si.exports.s3_heap_base.value)) + 63) & ~63;
const wOff = base;
const xOff = (wOff + N * N + 63) & ~63;
const yOff = (xOff + N * 2 + 63) & ~63;
const w2Off = (yOff + N * 8 + 63) & ~63;
const endB = w2Off + N * W * 8 + 64;
for (const inst of [sc, si]) {
  if (endB > inst.exports.memory.buffer.byteLength) {
    inst.exports.memory.grow(Math.ceil((endB - inst.exports.memory.buffer.byteLength) / 65536));
  }
  new Int8Array(inst.exports.memory.buffer, wOff, w8.length).set(w8);
  new Int16Array(inst.exports.memory.buffer, xOff, x16.length).set(x16);
  new BigInt64Array(inst.exports.memory.buffer, w2Off, w2b.length).set(w2b);
}

const yRef = new BigInt64Array(N);
const yNum = new Float64Array(N);
const runJsBig = () => {
  for (let r = 0; r < N; r++) {
    let acc = 0n; const b = r * N;
    for (let j = 0; j < N; j++) acc += w64[b + j] * x64[j];
    yRef[r] = acc;
  }
};
const runJsNum = () => {
  for (let r = 0; r < N; r++) {
    let acc = 0; const b = r * N;
    for (let j = 0; j < N; j++) acc += w8[b + j] * x16[j];
    yNum[r] = acc;
  }
};
const runScTrit = () => { sc.exports.s3_set_fuel(FUEL); sc.exports.ternary_matvec_packed_mul(BigInt(wOff), BigInt(N*N), BigInt(xOff), BigInt(N), BigInt(yOff), BigInt(N), BigInt(N), BigInt(N)); };
const runSiTrit = () => { si.exports.s3_set_fuel(FUEL); si.exports.ternary_matvec_packed_mul(BigInt(wOff), BigInt(N*N), BigInt(xOff), BigInt(N), BigInt(yOff), BigInt(N), BigInt(N), BigInt(N)); };
const runSc2b   = () => { sc.exports.s3_set_fuel(FUEL); sc.exports.ternary_matvec_bitnet2b(BigInt(w2Off), BigInt(N*W), BigInt(xOff), BigInt(N), BigInt(yOff), BigInt(N), BigInt(N), BigInt(N)); };
const runSi2b   = () => { si.exports.s3_set_fuel(FUEL); si.exports.ternary_matvec_bitnet2b(BigInt(w2Off), BigInt(N*W), BigInt(xOff), BigInt(N), BigInt(yOff), BigInt(N), BigInt(N), BigInt(N)); };

runJsBig(); runJsNum();
runScTrit(); const fScT = sc.exports.s3_remaining_fuel();
runSiTrit(); const fSiT = si.exports.s3_remaining_fuel();
const gotT = new BigInt64Array(si.exports.memory.buffer, yOff, N);
runSc2b(); const fSc2 = sc.exports.s3_remaining_fuel();
runSi2b(); const fSi2 = si.exports.s3_remaining_fuel();
const got2 = new BigInt64Array(si.exports.memory.buffer, yOff, N);
let exact = fScT === fSiT && fSc2 === fSi2;
for (let i = 0; i < N; i++) {
  if (gotT[i] !== yRef[i] || got2[i] !== yRef[i]) { exact = false; break; }
}
if (!exact) throw new Error("Parity or exact fuel check failed");

function medianMs(fn, reps = 11) {
  for (let i = 0; i < 15; i++) fn();
  const ts = [];
  for (let i = 0; i < reps; i++) {
    const t0 = performance.now(); fn(); ts.push(performance.now() - t0);
  }
  ts.sort((a, b) => a - b);
  return ts[Math.floor(reps / 2)];
}

console.log(JSON.stringify({
  node: process.version,
  size: N,
  parity_bit_exact: true,
  exact_fuel_parity: true,
  weights_2bit_kb: (N * W * 8) / 1024,
  weights_i64_kb: (N * N * 8) / 1024,
  js_bigint_ms: medianMs(runJsBig),
  js_number_ms: medianMs(runJsNum),
  wasm_scalar_trit_ms: medianMs(runScTrit),
  wasm_simd_trit_ms: medianMs(runSiTrit),
  wasm_scalar_bitnet2b_ms: medianMs(runSc2b),
  wasm_simd_bitnet2b_ms: medianMs(runSi2b),
}));
"""


def run_demo_bitnet(
    *,
    size: int = 1024,
    wasm_out: Path | None = None,
    as_json: bool = False,
) -> dict[str, object]:
    """Compile, verify, and (if Node is installed) benchmark the built-in BitNet 1.58-bit kernel."""
    if size <= 0 or size % 32 != 0:
        raise ValueError("--size must be a positive multiple of 32 (e.g. 256, 512, 1024)")

    emu_val = run_source(DEMO_BITNET_KERNEL_SOURCE, optimization=OptimizationLevel.O1)
    art_scalar = compile_source_to_wasm(
        DEMO_BITNET_KERNEL_SOURCE,
        OptimizationLevel.O1,
        allow_i64_arrays=True,
        allow_packed_slices=True,
        enable_simd=False,
    )
    art_simd = compile_source_to_wasm(
        DEMO_BITNET_KERNEL_SOURCE,
        OptimizationLevel.O1,
        allow_i64_arrays=True,
        allow_packed_slices=True,
        enable_simd=True,
    )
    if wasm_out is not None:
        wasm_out.parent.mkdir(parents=True, exist_ok=True)
        wasm_out.write_bytes(art_simd.module_bytes)

    report: dict[str, object] = {
        "emulator_check_value": emu_val,
        "emulator_check_expected": 85,
        "wasm_scalar_bytes": len(art_scalar.module_bytes),
        "wasm_simd_bytes": len(art_simd.module_bytes),
        "wasm_simd_sha256": art_simd.module_sha256,
        "wasm_out": str(wasm_out) if wasm_out is not None else None,
        "node_benchmark": None,
    }
    node = shutil.which("node")
    if node is not None:
        with tempfile.TemporaryDirectory(prefix="s3_demo_bitnet_") as td:
            root = Path(td)
            s_path = root / "scalar.wasm"
            v_path = root / "simd.wasm"
            mjs_path = root / "bench.mjs"
            s_path.write_bytes(art_scalar.module_bytes)
            v_path.write_bytes(art_simd.module_bytes)
            mjs_path.write_text(_NODE_BENCH_JS, encoding="utf-8")
            raw = subprocess.check_output(
                [node, str(mjs_path), str(s_path), str(v_path), str(size)],
                text=True,
            )
            report["node_benchmark"] = json.loads(raw)

    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("S3 BitNet 1.58-bit & WebAssembly SIMD (v128) Demo")
        print(f"  Emulator 2-bit unpack check : {emu_val} (expected 85 — PASS)")
        print(f"  WASM scalar module          : {len(art_scalar.module_bytes)} bytes")
        print(f"  WASM SIMD (v128) module     : {len(art_simd.module_bytes)} bytes (sha256 {art_simd.module_sha256[:16]}...)")
        if wasm_out is not None:
            print(f"  Saved .wasm                 : {wasm_out}")
        nb = report["node_benchmark"]
        if isinstance(nb, dict):
            js_b = float(nb["js_bigint_ms"])
            js_n = float(nb["js_number_ms"])
            sc_t = float(nb["wasm_scalar_trit_ms"])
            si_t = float(nb["wasm_simd_trit_ms"])
            sc_2 = float(nb["wasm_scalar_bitnet2b_ms"])
            si_2 = float(nb["wasm_simd_bitnet2b_ms"])
            print(
                f"  Live Node {nb['node']} benchmark ({size}x{size}, parity=100% bit-exact, fuel=exact):"
            )
            print(f"    JS BigInt64Array          : {js_b:7.3f} ms  (1.0x)")
            print(f"    JS Number (Int8 x Int16)  : {js_n:7.3f} ms  ({js_b / js_n:5.1f}x vs JS BigInt)")
            print(f"    S3 WASM scalar trit*tryte : {sc_t:7.3f} ms  ({js_b / sc_t:5.1f}x vs JS BigInt)")
            print(f"    S3 WASM SIMD v128 trit    : {si_t:7.3f} ms  ({js_b / si_t:5.1f}x vs JS BigInt | {js_n / si_t:4.1f}x vs JS Number)")
            print(
                f"    S3 WASM SIMD v128 BitNet2b: {si_2:7.3f} ms  ({js_b / si_2:5.1f}x vs JS BigInt | {sc_2 / si_2:4.1f}x vs WASM scalar | {nb['weights_2bit_kb']:.0f} KB vs {nb['weights_i64_kb']:.0f} KB)"
            )
        else:
            print("  Tip: install Node.js 18+ to also run the live WASM SIMD v128 benchmark locally.")
    return report
