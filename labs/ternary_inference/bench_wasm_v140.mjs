// Paired v1.4.0 WebAssembly SIMD (v128) & BitNet Transformer Block benchmark runner (Node v24+).
import fs from "fs";
import { performance } from "perf_hooks";

const cfg = JSON.parse(fs.readFileSync(process.argv[2], "utf-8"));
const FUEL = 10_000_000_000n;

function makeWeightsAndX(rows, cols) {
  const w8 = new Int8Array(rows * cols);
  const w64 = new BigInt64Array(rows * cols);
  const x16 = new Int16Array(cols);
  const x64 = new BigInt64Array(cols);
  const words = cols >> 5;
  const w2b = new BigInt64Array(rows * words);
  let state = 123456789;
  for (let i = 0; i < w8.length; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const t = (state % 3) - 1;
    w8[i] = t;
    w64[i] = BigInt(t);
  }
  for (let j = 0; j < cols; j++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const v = (state % 729) - 364;
    x16[j] = v;
    x64[j] = BigInt(v);
  }
  for (let r = 0; r < rows; r++) {
    const rbase = r * cols;
    const wbase = r * words;
    for (let k = 0; k < words; k++) {
      let word = 0n;
      const xbase = rbase + (k << 5);
      for (let b = 0; b < 32; b++) {
        word |= BigInt(w8[xbase + b] + 1) << BigInt(b << 1);
      }
      w2b[wbase + k] = BigInt.asIntN(64, word);
    }
  }
  return { w8, w64, x16, x64, w2b, words };
}

function jsMatvecBigInt(w64, x64, y, rows, cols) {
  for (let r = 0; r < rows; r++) {
    let acc = 0n;
    const base = r * cols;
    for (let j = 0; j < cols; j++) acc += w64[base + j] * x64[j];
    y[r] = acc;
  }
}

function jsMatvecNumber(w8, x16, y, rows, cols) {
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const base = r * cols;
    for (let j = 0; j < cols; j++) acc += w8[base + j] * x16[j];
    y[r] = acc;
  }
}

function ensureMem(mem, endByte) {
  if (endByte > mem.buffer.byteLength) {
    mem.grow(Math.ceil((endByte - mem.buffer.byteLength) / 65536));
  }
}

// ---------- Part A: Paired matvec WASM SIMD vs WASM scalar vs JS ----------
const scalarBytes = fs.readFileSync(cfg.wasm_packed_scalar);
const simdBytes = fs.readFileSync(cfg.wasm_packed_simd);
if (!WebAssembly.validate(scalarBytes) || !WebAssembly.validate(simdBytes)) {
  throw new Error("Invalid packed wasm artifact");
}
const { instance: sc } = await WebAssembly.instantiate(scalarBytes);
const { instance: si } = await WebAssembly.instantiate(simdBytes);

const matvecResults = {};
for (const [rows, cols] of cfg.matvec_shapes) {
  const key = `${rows}x${cols}`;
  const { w8, w64, x16, x64, w2b, words } = makeWeightsAndX(rows, cols);
  const yJsBig = new BigInt64Array(rows);
  const yJsNum = new Float64Array(rows);

  const base = (Math.max(Number(sc.exports.s3_heap_base.value), Number(si.exports.s3_heap_base.value)) + 63) & ~63;
  const wOff = base;
  const xOff = (wOff + rows * cols + 63) & ~63;
  const yOff = (xOff + cols * 2 + 63) & ~63;
  const w2Off = (yOff + rows * 8 + 63) & ~63;
  const endByte = w2Off + rows * words * 8 + 64;
  ensureMem(sc.exports.memory, endByte);
  ensureMem(si.exports.memory, endByte);

  for (const inst of [sc, si]) {
    new Int8Array(inst.exports.memory.buffer, wOff, w8.length).set(w8);
    new Int16Array(inst.exports.memory.buffer, xOff, x16.length).set(x16);
    new BigInt64Array(inst.exports.memory.buffer, w2Off, w2b.length).set(w2b);
  }

  const impls = {
    js_bigint: () => jsMatvecBigInt(w64, x64, yJsBig, rows, cols),
    js_number: () => jsMatvecNumber(w8, x16, yJsNum, rows, cols),
    wasm_scalar_trit_mul: () => {
      sc.exports.s3_set_fuel(FUEL);
      sc.exports.ternary_matvec_packed_mul(BigInt(wOff), BigInt(rows * cols), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
    },
    wasm_simd_trit_mul: () => {
      si.exports.s3_set_fuel(FUEL);
      si.exports.ternary_matvec_packed_mul(BigInt(wOff), BigInt(rows * cols), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
    },
    wasm_simd_trit_match: () => {
      si.exports.s3_set_fuel(FUEL);
      si.exports.ternary_matvec_packed_match(BigInt(wOff), BigInt(rows * cols), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
    },
    wasm_scalar_bitnet2b: () => {
      sc.exports.s3_set_fuel(FUEL);
      sc.exports.ternary_matvec_bitnet2b(BigInt(w2Off), BigInt(rows * words), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
    },
    wasm_simd_bitnet2b: () => {
      si.exports.s3_set_fuel(FUEL);
      si.exports.ternary_matvec_bitnet2b(BigInt(w2Off), BigInt(rows * words), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
    },
  };

  // Parity + exact fuel verification
  impls.js_bigint();
  impls.js_number();
  const refStr = Array.from(yJsBig).map((v) => v.toString());
  for (let i = 0; i < rows; i++) {
    if (BigInt(yJsNum[i]) !== yJsBig[i]) throw new Error(`js_number mismatch at ${i}`);
  }
  const fuelSnap = {};
  for (const [name, inst] of [
    ["wasm_scalar_trit_mul", sc],
    ["wasm_simd_trit_mul", si],
    ["wasm_simd_trit_match", si],
    ["wasm_scalar_bitnet2b", sc],
    ["wasm_simd_bitnet2b", si],
  ]) {
    impls[name]();
    const got = Array.from(new BigInt64Array(inst.exports.memory.buffer, yOff, rows)).map((v) => v.toString());
    if (got.length !== refStr.length || got.some((v, i) => v !== refStr[i])) {
      throw new Error(`Parity mismatch for ${name} on ${key}`);
    }
    fuelSnap[name] = inst.exports.s3_remaining_fuel().toString();
  }
  if (fuelSnap.wasm_scalar_trit_mul !== fuelSnap.wasm_simd_trit_mul) {
    throw new Error(`Fuel mismatch trit_mul: ${fuelSnap.wasm_scalar_trit_mul} vs ${fuelSnap.wasm_simd_trit_mul}`);
  }
  if (fuelSnap.wasm_scalar_bitnet2b !== fuelSnap.wasm_simd_bitnet2b) {
    throw new Error(`Fuel mismatch bitnet2b: ${fuelSnap.wasm_scalar_bitnet2b} vs ${fuelSnap.wasm_simd_bitnet2b}`);
  }

  // Paired randomized samples
  const names = Object.keys(impls);
  const samples = Object.fromEntries(names.map((n) => [n, []]));
  for (let w = 0; w < cfg.warmups; w++) {
    for (const n of names) impls[n]();
  }
  for (let s = 0; s < cfg.samples; s++) {
    const order = names.slice();
    // Deterministic permutation per sample
    for (let i = order.length - 1; i > 0; i--) {
      const j = (s * 31 + i * 17) % (i + 1);
      [order[i], order[j]] = [order[j], order[i]];
    }
    for (const n of order) {
      const t0 = performance.now();
      impls[n]();
      samples[n].push(performance.now() - t0);
    }
  }
  matvecResults[key] = {
    samples_ms: samples,
    parity_exact: true,
    exact_fuel_parity: true,
    wasm_scalar_bytes: scalarBytes.length,
    wasm_simd_bytes: simdBytes.length,
  };
}

// ---------- Part B: BitNet Transformer FFN Block (WASM SIMD vs JS) ----------
const ffnBytes = fs.readFileSync(cfg.wasm_bitnet_block);
if (!WebAssembly.validate(ffnBytes)) throw new Error("Invalid BitNet block wasm");
const { instance: ffnInst } = await WebAssembly.instantiate(ffnBytes);

function quantAbsTryteJs(v) {
  if (v >= 364.0) return 364;
  let q = 0;
  if (v >= 256.0) { q += 256; v -= 256.0; }
  if (v >= 128.0) { q += 128; v -= 128.0; }
  if (v >= 64.0)  { q += 64;  v -= 64.0;  }
  if (v >= 32.0)  { q += 32;  v -= 32.0;  }
  if (v >= 16.0)  { q += 16;  v -= 16.0;  }
  if (v >= 8.0)   { q += 8;   v -= 8.0;   }
  if (v >= 4.0)   { q += 4;   v -= 4.0;   }
  if (v >= 2.0)   { q += 2;   v -= 2.0;   }
  if (v >= 1.0)   { q += 1; }
  return q;
}

function jsBitnetLinear2b(wPacked32, xq, yAcc, rows, cols) {
  const words = cols >> 5;
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const wbase = r * words;
    for (let k = 0; k < words; k++) {
      const idx = (wbase + k) << 1;
      let lo = wPacked32[idx] >>> 0;
      let hi = wPacked32[idx + 1] >>> 0;
      const xb = k << 5;
      for (let b = 0; b < 16; b++) { acc += ((lo & 3) - 1) * xq[xb + b]; lo >>>= 2; }
      for (let b = 0; b < 16; b++) { acc += ((hi & 3) - 1) * xq[xb + 16 + b]; hi >>>= 2; }
    }
    yAcc[r] = acc;
  }
}

function jsBitnetFfnBlock(x, gamma, wg32, wu32, wd32, out, sf, sq, ga, ua, dModel, dFf, eps, ag, au, ad) {
  let ss = 0.0;
  for (let i = 0; i < dModel; i++) ss += x[i] * x[i];
  const invRms = 1.0 / Math.sqrt(ss / dModel + eps);
  let am = 0.0;
  for (let i = 0; i < dModel; i++) {
    const v = x[i] * invRms * gamma[i];
    sf[i] = v;
    const av = v < 0 ? -v : v;
    if (av > am) am = av;
  }
  const scIn = am > 0 ? am / 364.0 : 0.0;
  if (am <= 0) sq.fill(0, 0, dModel);
  else {
    const invS = 364.0 / am;
    for (let i = 0; i < dModel; i++) {
      const s = sf[i] * invS;
      sq[i] = s >= 0 ? quantAbsTryteJs(s + 0.5) : -quantAbsTryteJs(-s + 0.5);
    }
  }
  jsBitnetLinear2b(wg32, sq, ga, dFf, dModel);
  jsBitnetLinear2b(wu32, sq, ua, dFf, dModel);
  const sg = scIn * ag, su = scIn * au;
  let am2 = 0.0;
  for (let j = 0; j < dFf; j++) {
    const g = ga[j] * sg;
    const v = g > 0.0 ? g * g * (ua[j] * su) : 0.0;
    sf[j] = v;
    const av = v < 0 ? -v : v;
    if (av > am2) am2 = av;
  }
  const scMid = am2 > 0 ? am2 / 364.0 : 0.0;
  if (am2 <= 0) sq.fill(0, 0, dFf);
  else {
    const invS2 = 364.0 / am2;
    for (let j = 0; j < dFf; j++) {
      const s = sf[j] * invS2;
      sq[j] = s >= 0 ? quantAbsTryteJs(s + 0.5) : -quantAbsTryteJs(-s + 0.5);
    }
  }
  jsBitnetLinear2b(wd32, sq, ga, dModel, dFf);
  const sd = scMid * ad;
  for (let i = 0; i < dModel; i++) out[i] = x[i] + ga[i] * sd;
}

const ffnResults = {};
for (const blockCfg of cfg.ffn_blocks) {
  const { name, d_model, d_ff, eps, alpha_gate, alpha_up, alpha_down } = blockCfg;
  const maxD = Math.max(d_model, d_ff);
  const x = new Float64Array(d_model);
  const gamma = new Float64Array(d_model);
  for (let i = 0; i < d_model; i++) {
    x[i] = Math.sin(i * 0.37) * 1.5;
    gamma[i] = 0.8 + 0.01 * (i % 17);
  }
  function genPacked(rows, cols, seed) {
    const words = cols >> 5;
    const arr = new BigInt64Array(rows * words);
    let st = seed >>> 0;
    for (let r = 0; r < rows; r++) {
      for (let k = 0; k < words; k++) {
        let word = 0n;
        for (let b = 0; b < 32; b++) {
          st = (Math.imul(st, 1664525) + 1013904223) >>> 0;
          word |= BigInt(st % 3) << BigInt(b << 1);
        }
        arr[r * words + k] = BigInt.asIntN(64, word);
      }
    }
    return arr;
  }
  const wg = genPacked(d_ff, d_model, 111);
  const wu = genPacked(d_ff, d_model, 222);
  const wd = genPacked(d_model, d_ff, 333);
  const wg32 = new Uint32Array(wg.buffer);
  const wu32 = new Uint32Array(wu.buffer);
  const wd32 = new Uint32Array(wd.buffer);

  const mem = ffnInst.exports.memory;
  let cur = (Number(ffnInst.exports.s3_heap_base.value) + 63) & ~63;
  function alloc(bytes) {
    const off = cur;
    cur = (cur + bytes + 63) & ~63;
    ensureMem(mem, cur);
    return off;
  }
  const xOff = alloc(d_model * 8);
  const gOff = alloc(d_model * 8);
  const wgOff = alloc(wg.length * 8);
  const wuOff = alloc(wu.length * 8);
  const wdOff = alloc(wd.length * 8);
  const outOff = alloc(d_model * 8);
  const sfOff = alloc(maxD * 8);
  const sqOff = alloc(maxD * 2);
  const gaOff = alloc(d_ff * 8);
  const uaOff = alloc(d_ff * 8);

  new Float64Array(mem.buffer, xOff, d_model).set(x);
  new Float64Array(mem.buffer, gOff, d_model).set(gamma);
  new BigInt64Array(mem.buffer, wgOff, wg.length).set(wg);
  new BigInt64Array(mem.buffer, wuOff, wu.length).set(wu);
  new BigInt64Array(mem.buffer, wdOff, wd.length).set(wd);

  const jsOut = new Float64Array(d_model);
  const jsSf = new Float64Array(maxD);
  const jsSq = new Int16Array(maxD);
  const jsGa = new Float64Array(d_ff);
  const jsUa = new Float64Array(d_ff);

  const runWasm = () => {
    ffnInst.exports.s3_set_fuel(FUEL);
    ffnInst.exports.bitnet_ffn_block(
      BigInt(xOff), BigInt(d_model),
      BigInt(gOff), BigInt(d_model),
      BigInt(wgOff), BigInt(wg.length),
      BigInt(wuOff), BigInt(wu.length),
      BigInt(wdOff), BigInt(wd.length),
      BigInt(outOff), BigInt(d_model),
      BigInt(sfOff), BigInt(maxD),
      BigInt(sqOff), BigInt(maxD),
      BigInt(gaOff), BigInt(d_ff),
      BigInt(uaOff), BigInt(d_ff),
      BigInt(d_model), BigInt(d_ff),
      eps, alpha_gate, alpha_up, alpha_down
    );
  };
  const runJs = () => jsBitnetFfnBlock(
    x, gamma, wg32, wu32, wd32, jsOut, jsSf, jsSq, jsGa, jsUa,
    d_model, d_ff, eps, alpha_gate, alpha_up, alpha_down
  );

  runWasm();
  runJs();
  const wasmOut = new Float64Array(mem.buffer, outOff, d_model);
  let maxErr = 0.0;
  for (let i = 0; i < d_model; i++) {
    const e = Math.abs(wasmOut[i] - jsOut[i]);
    if (e > maxErr) maxErr = e;
  }
  if (!(maxErr < 1e-11)) throw new Error(`FFN parity error ${name}: ${maxErr}`);

  const sWasm = [], sJs = [];
  for (let w = 0; w < cfg.warmups; w++) { runWasm(); runJs(); }
  for (let s = 0; s < cfg.samples; s++) {
    if (s % 2 === 0) {
      let t0 = performance.now(); runWasm(); sWasm.push(performance.now() - t0);
      t0 = performance.now(); runJs(); sJs.push(performance.now() - t0);
    } else {
      let t0 = performance.now(); runJs(); sJs.push(performance.now() - t0);
      t0 = performance.now(); runWasm(); sWasm.push(performance.now() - t0);
    }
  }
  ffnResults[name] = {
    d_model,
    d_ff,
    max_abs_err_vs_js: maxErr,
    sample_out0: wasmOut[0],
    wasm_bitnet_block_bytes: ffnBytes.length,
    samples_ms: { wasm_simd_ffn: sWasm, js_ffn_2b: sJs },
  };
}

console.log(JSON.stringify({ node_version: process.version, matvec: matvecResults, ffn: ffnResults }));
