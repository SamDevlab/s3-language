// Honest v1.8.0 WASM bench: SIMD vs scalar WASM and vs a JS Number 2-bit kernel.
// JS BigInt is intentionally omitted from headline ratios (weak baseline).
import fs from "fs";
import { performance } from "perf_hooks";

const cfg = JSON.parse(fs.readFileSync(process.argv[2], "utf-8"));
const FUEL = 10_000_000_000n;

function median(values) {
  const v = [...values].sort((a, b) => a - b);
  return v[v.length >> 1];
}

async function load(path) {
  const bytes = fs.readFileSync(path);
  if (!WebAssembly.validate(bytes)) throw new Error("invalid wasm " + path);
  return (await WebAssembly.instantiate(bytes)).instance;
}

function ensure(inst, n) {
  const mem = inst.exports.memory;
  if (n > mem.buffer.byteLength) mem.grow(Math.ceil((n - mem.buffer.byteLength) / 65536));
}

function gen(rows, cols, maxAbs, seed = 123456789) {
  let st = seed >>> 0;
  const words = cols >> 5;
  const w2b = new BigInt64Array(rows * words);
  const x16 = new Int16Array(cols);
  const dense = Array.from({ length: rows }, () => new Int8Array(cols));
  for (let r = 0; r < rows; r++) {
    for (let k = 0; k < words; k++) {
      let word = 0n;
      for (let b = 0; b < 32; b++) {
        st = (Math.imul(st, 1664525) + 1013904223) >>> 0;
        const code = st % 3;
        word |= BigInt(code) << BigInt(b << 1);
        dense[r][k * 32 + b] = code - 1;
      }
      w2b[r * words + k] = BigInt.asIntN(64, word);
    }
  }
  for (let c = 0; c < cols; c++) {
    st = (Math.imul(st, 1664525) + 1013904223) >>> 0;
    x16[c] = (st % (2 * maxAbs + 1)) - maxAbs;
  }
  return { w2b, x16, dense, words };
}

function jsNumber2b(dense, x16, y, rows, cols) {
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const row = dense[r];
    for (let c = 0; c < cols; c++) acc += row[c] * x16[c];
    y[r] = acc;
  }
}

function bindMatvec(inst, rows, cols, packed, x16) {
  const base = (Number(inst.exports.s3_heap_base.value) + 63) & ~63;
  const wOff = base;
  const xOff = base + packed.byteLength + 64;
  const yOff = xOff + x16.byteLength + 64;
  ensure(inst, yOff + rows * 8 + 64);
  new BigInt64Array(inst.exports.memory.buffer, wOff, packed.length).set(packed);
  new Int16Array(inst.exports.memory.buffer, xOff, x16.length).set(x16);
  return () => {
    inst.exports.s3_set_fuel(FUEL);
    const rc = inst.exports.ternary_matvec_bitnet2b(
      BigInt(wOff), BigInt(packed.length), BigInt(xOff), BigInt(x16.length),
      BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols),
    );
    if (rc !== 0n) throw new Error("matvec rc " + rc);
  };
}

function timeMs(fn, warmups, samples, reps) {
  for (let i = 0; i < warmups; i++) fn();
  const out = [];
  for (let s = 0; s < samples; s++) {
    const t0 = performance.now();
    for (let r = 0; r < reps; r++) fn();
    out.push((performance.now() - t0) / reps);
  }
  return out;
}

const simd170 = cfg.wasm_v170_simd ? await load(cfg.wasm_v170_simd) : null;
const simd180 = await load(cfg.wasm_v180_simd);
const scalar180 = await load(cfg.wasm_v180_scalar);
const block180 = await load(cfg.wasm_v180_ffn);
const block170 = cfg.wasm_v170_ffn ? await load(cfg.wasm_v170_ffn) : null;

const result = { node_version: process.version, matvec: {}, ffn: {} };

for (const [rows, cols] of cfg.matvec_shapes) {
  const { w2b, x16, dense } = gen(rows, cols, 364);
  const yJs = new Float64Array(rows);
  const runSimd180 = bindMatvec(simd180, rows, cols, w2b, x16);
  const runScalar = bindMatvec(scalar180, rows, cols, w2b, x16);
  const runSimd170 = simd170 ? bindMatvec(simd170, rows, cols, w2b, x16) : null;
  runSimd180();
  const y = (() => {
    const base = (Number(simd180.exports.s3_heap_base.value) + 63) & ~63;
    const yOff = base + w2b.byteLength + 64 + x16.byteLength + 64;
    return new BigInt64Array(simd180.exports.memory.buffer, yOff, rows);
  })();
  let exact = true;
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    for (let c = 0; c < cols; c++) acc += dense[r][c] * x16[c];
    if (Number(y[r]) !== acc) exact = false;
  }
  const reps = rows * cols >= 2048 * 2048 ? 8 : 20;
  const samples = {
    wasm_v180_simd: timeMs(runSimd180, cfg.warmups, cfg.samples, reps),
    wasm_v180_scalar: timeMs(runScalar, cfg.warmups, cfg.samples, Math.max(2, reps >> 2)),
    js_number_2b: timeMs(() => jsNumber2b(dense, x16, yJs, rows, cols), cfg.warmups, cfg.samples, Math.max(2, reps >> 2)),
  };
  if (runSimd170) samples.wasm_v170_simd = timeMs(runSimd170, cfg.warmups, cfg.samples, reps);
  result.matvec[`${rows}x${cols}`] = { parity_exact: exact, samples_ms: samples };
}

function packBlock(inst, d, ff, x, gamma, wg, wu, wd) {
  const base = (Number(inst.exports.s3_heap_base.value) + 63) & ~63;
  let cur = base;
  const alloc = (n) => { const off = cur; cur = (cur + n + 63) & ~63; return off; };
  const xOff = alloc(d * 8), gOff = alloc(d * 8);
  const wgOff = alloc(wg.byteLength), wuOff = alloc(wu.byteLength), wdOff = alloc(wd.byteLength);
  const outOff = alloc(d * 8), sfOff = alloc(Math.max(d, ff) * 8), sqOff = alloc(Math.max(d, ff) * 2);
  const gaOff = alloc(ff * 8), uaOff = alloc(ff * 8);
  ensure(inst, cur + 64);
  new Float64Array(inst.exports.memory.buffer, xOff, d).set(x);
  new Float64Array(inst.exports.memory.buffer, gOff, d).set(gamma);
  new BigInt64Array(inst.exports.memory.buffer, wgOff, wg.length).set(wg);
  new BigInt64Array(inst.exports.memory.buffer, wuOff, wu.length).set(wu);
  new BigInt64Array(inst.exports.memory.buffer, wdOff, wd.length).set(wd);
  return {
    outOff,
    run: () => {
      inst.exports.s3_set_fuel(FUEL);
      const rc = inst.exports.bitnet_ffn_block(
        BigInt(xOff), BigInt(d), BigInt(gOff), BigInt(d),
        BigInt(wgOff), BigInt(wg.length), BigInt(wuOff), BigInt(wu.length), BigInt(wdOff), BigInt(wd.length),
        BigInt(outOff), BigInt(d), BigInt(sfOff), BigInt(Math.max(d, ff)), BigInt(sqOff), BigInt(Math.max(d, ff)),
        BigInt(gaOff), BigInt(ff), BigInt(uaOff), BigInt(ff),
        BigInt(d), BigInt(ff), 1e-6, 0.05, 0.04, 0.03,
      );
      if (rc !== 0n) throw new Error("ffn rc " + rc);
    },
  };
}

for (const blk of cfg.ffn_blocks) {
  const d = blk.d_model, ff = blk.d_ff;
  const x = Float64Array.from({ length: d }, (_, i) => Math.sin(i * 0.37) * 1.5);
  const gamma = Float64Array.from({ length: d }, (_, i) => 0.8 + 0.01 * (i % 17));
  const wg = gen(ff, d, 364, 111).w2b;
  const wu = gen(ff, d, 364, 222).w2b;
  const wd = gen(d, ff, 364, 333).w2b;
  const b180 = packBlock(block180, d, ff, x, gamma, wg, wu, wd);
  b180.run();
  const out180 = Array.from(new Float64Array(block180.exports.memory.buffer, b180.outOff, d));
  const samples = {
    wasm_v180_ffn: timeMs(b180.run, cfg.warmups, cfg.samples, 8),
  };
  let out170 = null;
  if (block170) {
    const b170 = packBlock(block170, d, ff, x, gamma, wg, wu, wd);
    b170.run();
    out170 = Array.from(new Float64Array(block170.exports.memory.buffer, b170.outOff, d));
    samples.wasm_v170_ffn = timeMs(b170.run, cfg.warmups, cfg.samples, 8);
  }
  result.ffn[blk.name] = { sample_out0: out180[0], out170_0: out170 ? out170[0] : null, samples_ms: samples };
}

process.stdout.write(JSON.stringify(result));
