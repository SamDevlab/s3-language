// Paired v1.5.0 Causal BitNet b1.58 Transformer LM benchmark (WASM SIMD v128 vs JS 2-bit) + live generation check.
import fs from "fs";
import { performance } from "perf_hooks";

const cfg = JSON.parse(fs.readFileSync(process.argv[2], "utf-8"));
const FUEL = 10_000_000_000n;

function decodeTokens(arr) {
  let s = "";
  for (const t of arr) {
    if (t === 0) s += "\n";
    else if (t >= 1 && t <= 95) s += String.fromCharCode(t + 31);
  }
  return s;
}
function encodeText(str) {
  const out = [];
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    if (ch === 10) out.push(0);
    else if (ch >= 32 && ch <= 126) out.push(ch - 31);
  }
  return out;
}

function parseS3BN(buf) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const magic = String.fromCharCode(buf[0], buf[1], buf[2], buf[3]);
  if (magic !== "S3BN") throw new Error("Bad S3BN magic: " + magic);
  const version = dv.getUint32(4, true);
  const nLayers = dv.getUint32(8, true);
  const dModel = dv.getUint32(12, true);
  const nHeads = dv.getUint32(16, true);
  const dFf = dv.getUint32(20, true);
  const vocabSize = dv.getUint32(24, true);
  const maxSeq = dv.getUint32(28, true);
  const wWords = dv.getUint32(32, true);
  const eps = dv.getFloat32(36, true);

  let off = 40;
  function readF32AsF64(n) {
    const f32 = new Float32Array(buf.buffer, buf.byteOffset + off, n);
    off += n * 4;
    return Float64Array.from(f32);
  }
  const tokEmb = readF32AsF64(vocabSize * dModel);
  const posEmb = readF32AsF64(maxSeq * dModel);
  const gammas = readF32AsF64((2 * nLayers + 1) * dModel);
  const alphas = readF32AsF64(nLayers * 7);
  const w2b = new BigInt64Array(wWords);
  for (let i = 0; i < wWords; i++) {
    w2b[i] = dv.getBigInt64(off + i * 8, true);
  }
  return { version, nLayers, dModel, nHeads, dFf, vocabSize, maxSeq, wWords, eps, tokEmb, posEmb, gammas, alphas, w2b };
}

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

function createJsRunner(m) {
  const { nLayers, dModel, nHeads, dFf, vocabSize, maxSeq, eps, tokEmb, posEmb, gammas, alphas, w2b } = m;
  const w32 = new Uint32Array(w2b.buffer);
  const headDim = dModel / nHeads;
  const invSqrtHd = 1.0 / Math.sqrt(headDim);
  const wordsD = dModel >> 5;
  const wordsFf = dFf >> 5;
  const wDd = dModel * wordsD;
  const wFd = dFf * wordsD;
  const wDf = dModel * wordsFf;
  const layerWords = 4 * wDd + 2 * wFd + wDf;

  const kCache = new Float64Array(nLayers * maxSeq * dModel);
  const vCache = new Float64Array(nLayers * maxSeq * dModel);
  const x = new Float64Array(dModel);
  const norm = new Float64Array(dModel);
  const q = new Float64Array(dModel);
  const attnOut = new Float64Array(dModel);
  const mid = new Float64Array(dFf);
  const scores = new Float64Array(maxSeq);
  const sq = new Int16Array(Math.max(dModel, dFf));
  const acc1 = new Float64Array(dFf);
  const acc2 = new Float64Array(dFf);
  const logits = new Float64Array(vocabSize);

  function rmsnorm(inp, gOff, out) {
    let ss = 0.0;
    for (let i = 0; i < dModel; i++) ss += inp[i] * inp[i];
    const inv = 1.0 / Math.sqrt(ss / dModel + eps);
    for (let i = 0; i < dModel; i++) out[i] = inp[i] * inv * gammas[gOff + i];
  }
  function quantTryte(inp, d) {
    let am = 0.0;
    for (let i = 0; i < d; i++) { const a = inp[i] < 0 ? -inp[i] : inp[i]; if (a > am) am = a; }
    if (am <= 0.0) { sq.fill(0, 0, d); return 0.0; }
    const inv = 364.0 / am;
    for (let i = 0; i < d; i++) {
      const s = inp[i] * inv;
      sq[i] = s >= 0 ? quantAbsTryteJs(s + 0.5) : -quantAbsTryteJs(-s + 0.5);
    }
    return am / 364.0;
  }
  function linear2b(wWordOff, yOut, rows, cols) {
    const words = cols >> 5;
    for (let r = 0; r < rows; r++) {
      let acc = 0;
      const wb = wWordOff + r * words;
      for (let k = 0; k < words; k++) {
        const idx = (wb + k) << 1;
        let lo = w32[idx] >>> 0, hi = w32[idx + 1] >>> 0;
        const xb = k << 5;
        for (let b = 0; b < 16; b++) { acc += ((lo & 3) - 1) * sq[xb + b]; lo >>>= 2; }
        for (let b = 0; b < 16; b++) { acc += ((hi & 3) - 1) * sq[xb + 16 + b]; hi >>>= 2; }
      }
      yOut[r] = acc;
    }
  }

  return function step(tokenId, pos) {
    const tb = tokenId * dModel, pb = pos * dModel;
    for (let i = 0; i < dModel; i++) x[i] = tokEmb[tb + i] + posEmb[pb + i];
    for (let l = 0; l < nLayers; l++) {
      const lwb = l * layerWords, lab = l * 7, lkv = l * maxSeq * dModel, kvPos = lkv + pos * dModel;
      rmsnorm(x, (l * 2) * dModel, norm);
      const sca = quantTryte(norm, dModel);
      linear2b(lwb, acc1, dModel, dModel);
      linear2b(lwb + wDd, acc2, dModel, dModel);
      const sqs = sca * alphas[lab], sks = sca * alphas[lab + 1];
      for (let i = 0; i < dModel; i++) { q[i] = acc1[i] * sqs; kCache[kvPos + i] = acc2[i] * sks; }
      linear2b(lwb + 2 * wDd, acc1, dModel, dModel);
      const svs = sca * alphas[lab + 2];
      for (let i = 0; i < dModel; i++) vCache[kvPos + i] = acc1[i] * svs;

      const seqLen = pos + 1;
      for (let h = 0; h < nHeads; h++) {
        const ho = h * headDim;
        let maxS = -1e9;
        for (let t = 0; t < seqLen; t++) {
          let dot = 0.0; const kb = lkv + t * dModel + ho;
          for (let di = 0; di < headDim; di++) dot += q[ho + di] * kCache[kb + di];
          const sc = dot * invSqrtHd;
          scores[t] = sc;
          if (sc > maxS) maxS = sc;
        }
        let sumE = 0.0;
        for (let t = 0; t < seqLen; t++) { const e = Math.exp(scores[t] - maxS); scores[t] = e; sumE += e; }
        const invSum = 1.0 / sumE;
        for (let di = 0; di < headDim; di++) attnOut[ho + di] = 0.0;
        for (let t = 0; t < seqLen; t++) {
          const p = scores[t] * invSum; const vb = lkv + t * dModel + ho;
          for (let di = 0; di < headDim; di++) attnOut[ho + di] += p * vCache[vb + di];
        }
      }
      const sco = quantTryte(attnOut, dModel);
      linear2b(lwb + 3 * wDd, acc1, dModel, dModel);
      const sos = sco * alphas[lab + 3];
      for (let i = 0; i < dModel; i++) x[i] += acc1[i] * sos;

      rmsnorm(x, (l * 2 + 1) * dModel, norm);
      const scf = quantTryte(norm, dModel);
      linear2b(lwb + 4 * wDd, acc1, dFf, dModel);
      linear2b(lwb + 4 * wDd + wFd, acc2, dFf, dModel);
      const sgs = scf * alphas[lab + 4], sus = scf * alphas[lab + 5];
      for (let j = 0; j < dFf; j++) {
        const gv = acc1[j] * sgs;
        mid[j] = gv > 0.0 ? gv * gv * (acc2[j] * sus) : 0.0;
      }
      const scm = quantTryte(mid, dFf);
      linear2b(lwb + 4 * wDd + 2 * wFd, acc1, dModel, dFf);
      const sds = scm * alphas[lab + 6];
      for (let i = 0; i < dModel; i++) x[i] += acc1[i] * sds;
    }
    rmsnorm(x, (nLayers * 2) * dModel, norm);
    for (let v = 0; v < vocabSize; v++) {
      let d = 0.0; const eb = v * dModel;
      for (let k = 0; k < dModel; k++) d += norm[k] * tokEmb[eb + k];
      logits[v] = d;
    }
    return logits;
  };
}

async function createWasmRunner(wasmBytes, m) {
  if (!WebAssembly.validate(wasmBytes)) throw new Error("Invalid WASM");
  const { instance } = await WebAssembly.instantiate(wasmBytes);
  const mem = instance.exports.memory;
  let cur = (Number(instance.exports.s3_heap_base.value) + 63) & ~63;
  function alloc(bytes) {
    const off = cur; cur = (cur + bytes + 63) & ~63;
    if (cur > mem.buffer.byteLength) mem.grow(Math.ceil((cur - mem.buffer.byteLength) / 65536));
    return off;
  }
  const { nLayers, dModel, nHeads, dFf, vocabSize, maxSeq, eps, tokEmb, posEmb, gammas, alphas, w2b } = m;
  const tokO = alloc(tokEmb.length * 8), posO = alloc(posEmb.length * 8), gamO = alloc(gammas.length * 8);
  const wO = alloc(w2b.length * 8), alpO = alloc(alphas.length * 8);
  const kvLen = nLayers * maxSeq * dModel;
  const kO = alloc(kvLen * 8), vO = alloc(kvLen * 8);
  const sfLen = 4 * dModel + dFf + maxSeq;
  const sfO = alloc(sfLen * 8), sqO = alloc(Math.max(dModel, dFf) * 2), saO = alloc(2 * dFf * 8), loO = alloc(vocabSize * 8);

  new Float64Array(mem.buffer, tokO, tokEmb.length).set(tokEmb);
  new Float64Array(mem.buffer, posO, posEmb.length).set(posEmb);
  new Float64Array(mem.buffer, gamO, gammas.length).set(gammas);
  new BigInt64Array(mem.buffer, wO, w2b.length).set(w2b);
  new Float64Array(mem.buffer, alpO, alphas.length).set(alphas);

  return function step(tokenId, pos) {
    instance.exports.s3_set_fuel(FUEL);
    const rc = instance.exports.bitnet_lm_forward_token(
      BigInt(tokO), BigInt(tokEmb.length), BigInt(posO), BigInt(posEmb.length), BigInt(gamO), BigInt(gammas.length),
      BigInt(wO), BigInt(w2b.length), BigInt(alpO), BigInt(alphas.length),
      BigInt(kO), BigInt(kvLen), BigInt(vO), BigInt(kvLen),
      BigInt(sfO), BigInt(sfLen), BigInt(sqO), BigInt(Math.max(dModel, dFf)),
      BigInt(saO), BigInt(2 * dFf), BigInt(loO), BigInt(vocabSize),
      BigInt(tokenId), BigInt(pos), BigInt(nLayers), BigInt(dModel), BigInt(nHeads),
      BigInt(dFf), BigInt(vocabSize), BigInt(maxSeq), eps
    );
    if (rc !== 0n) throw new Error("rc=" + rc);
    return new Float64Array(mem.buffer, loO, vocabSize);
  };
}

function argmax(arr) {
  let bi = 0, bv = arr[0];
  for (let i = 1; i < arr.length; i++) if (arr[i] > bv) { bv = arr[i]; bi = i; }
  return bi;
}

const wasmBytes = fs.readFileSync(cfg.wasm_lm_simd);
const results = {};

for (const modelCfg of cfg.models) {
  const m = parseS3BN(fs.readFileSync(modelCfg.weights_path));
  const runWasm = await createWasmRunner(wasmBytes, m);
  const runJs = createJsRunner(m);

  // 1. Verify exact parity & sample greedy generations
  const samplesOut = {};
  let maxErr = 0.0;
  for (const prompt of modelCfg.prompts || []) {
    const ids = encodeText(prompt);
    const genW = ids.slice(), genJ = ids.slice();
    let lastW, lastJ;
    for (let pos = 0; pos < ids.length; pos++) {
      lastW = runWasm(ids[pos], pos);
      lastJ = runJs(ids[pos], pos);
      for (let v = 0; v < m.vocabSize; v++) {
        const e = Math.abs(lastW[v] - lastJ[v]);
        if (e > maxErr) maxErr = e;
      }
    }
    const maxGen = Math.min(modelCfg.gen_tokens || 64, m.maxSeq - ids.length);
    for (let g = 0; g < maxGen; g++) {
      const nxtW = argmax(lastW), nxtJ = argmax(lastJ);
      if (nxtW !== nxtJ) throw new Error(`Token divergence at gen ${g}: ${nxtW} vs ${nxtJ}`);
      genW.push(nxtW); genJ.push(nxtJ);
      const pos = ids.length + g;
      if (pos + 1 >= m.maxSeq) break;
      lastW = runWasm(nxtW, pos);
      lastJ = runJs(nxtJ, pos);
      for (let v = 0; v < m.vocabSize; v++) {
        const e = Math.abs(lastW[v] - lastJ[v]);
        if (e > maxErr) maxErr = e;
      }
    }
    samplesOut[prompt] = decodeTokens(genW);
  }

  // 2. Paired timing of full 64-token autoregressive sequence with KV-cache
  const seqN = modelCfg.bench_tokens || 64;
  const benchWasm = () => {
    let tok = 12;
    for (let pos = 0; pos < seqN; pos++) {
      const lo = runWasm(tok, pos);
      tok = argmax(lo);
    }
    return tok;
  };
  const benchJs = () => {
    let tok = 12;
    for (let pos = 0; pos < seqN; pos++) {
      const lo = runJs(tok, pos);
      tok = argmax(lo);
    }
    return tok;
  };

  for (let w = 0; w < cfg.warmups; w++) { benchWasm(); benchJs(); }
  const sWasm = [], sJs = [];
  for (let s = 0; s < cfg.samples; s++) {
    if (s % 2 === 0) {
      let t0 = performance.now(); benchWasm(); sWasm.push((performance.now() - t0) / seqN);
      t0 = performance.now(); benchJs(); sJs.push((performance.now() - t0) / seqN);
    } else {
      let t0 = performance.now(); benchJs(); sJs.push((performance.now() - t0) / seqN);
      t0 = performance.now(); benchWasm(); sWasm.push((performance.now() - t0) / seqN);
    }
  }
  results[modelCfg.name] = {
    max_abs_err_wasm_vs_js: maxErr,
    bench_tokens: seqN,
    generations: samplesOut,
    samples_ms_per_token: { wasm_simd_lm: sWasm, js_2b_lm: sJs },
  };
}

console.log(JSON.stringify({ node_version: process.version, wasm_bytes: wasmBytes.length, models: results }));
