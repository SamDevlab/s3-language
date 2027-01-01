// Paired Node (V8) benchmark for all S3 v1.3.0 WebAssembly ternary kernels
// (i64, packed trit/tryte, 2-bit BitNet) against plain JS BigInt64Array and JS Number.
import { readFileSync } from "node:fs";

const [wasmI64Path, wasmPackedPath, dataDir, rowsStr, colsStr, warmStr, sampStr] = process.argv.slice(2);
const rows = Number(rowsStr), cols = Number(colsStr);
const warmups = Number(warmStr), samples = Number(sampStr);

const load64 = (name) => {
  const buf = readFileSync(`${dataDir}/${name}.bin`);
  return new BigInt64Array(buf.buffer, buf.byteOffset, buf.byteLength / 8);
};
const w = load64("w"), x = load64("x"), expected = load64("y");
const w8 = Int8Array.from(w, Number);
const x16 = Int16Array.from(x, Number);
const wpr = Math.floor(cols / 32);
const w2b = new BigInt64Array(rows * wpr);
for (let r = 0; r < rows; r++) {
  for (let k = 0; k < wpr; k++) {
    let word = 0n;
    for (let b = 0; b < 32; b++) {
      word |= BigInt(w8[r * cols + k * 32 + b] + 1) << BigInt(2 * b);
    }
    w2b[r * wpr + k] = BigInt.asIntN(64, word);
  }
}

const { instance: instI64 } = await WebAssembly.instantiate(readFileSync(wasmI64Path));
const ex1 = instI64.exports;
const b1 = ex1.s3_heap_base.value;
const wOff = b1, xOff = wOff + 8 * rows * cols, yOff = xOff + 8 * cols;
const grow1 = (yOff + 8 * rows) - ex1.memory.buffer.byteLength;
if (grow1 > 0) ex1.memory.grow(Math.ceil(grow1 / 65536));
new BigInt64Array(ex1.memory.buffer, wOff, rows * cols).set(w);
new BigInt64Array(ex1.memory.buffer, xOff, cols).set(x);

const { instance: instPk } = await WebAssembly.instantiate(readFileSync(wasmPackedPath));
const ex2 = instPk.exports;
const b2 = ex2.s3_heap_base.value;
const align8 = (v) => (v + 7) & ~7;
const w8Off = b2;
const x16Off = align8(w8Off + rows * cols);
const w2bOff = align8(x16Off + 2 * cols);
const y2Off = align8(w2bOff + 8 * rows * wpr);
const grow2 = (y2Off + 8 * rows) - ex2.memory.buffer.byteLength;
if (grow2 > 0) ex2.memory.grow(Math.ceil(grow2 / 65536));
new Int8Array(ex2.memory.buffer, w8Off, rows * cols).set(w8);
new Int16Array(ex2.memory.buffer, x16Off, cols).set(x16);
new BigInt64Array(ex2.memory.buffer, w2bOff, rows * wpr).set(w2b);

const jsBigY = new BigInt64Array(rows);
const jsBigCall = () => {
  for (let r = 0; r < rows; r++) {
    let acc = 0n;
    const base = r * cols;
    for (let j = 0; j < cols; j++) acc += w[base + j] * x[j];
    jsBigY[r] = acc;
  }
  return 0n;
};

const jsNumY = new Float64Array(rows);
const jsNumCall = () => {
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const base = r * cols;
    for (let j = 0; j < cols; j++) acc += w8[base + j] * x16[j];
    jsNumY[r] = acc;
  }
  return 0n;
};

const impls = [
  { id: "wasm_s3_mul", ex: ex1, yOff, run: () => ex1.ternary_matvec_mul(BigInt(wOff), BigInt(rows * cols), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols)) },
  { id: "wasm_s3_match", ex: ex1, yOff, run: () => ex1.ternary_matvec_match(BigInt(wOff), BigInt(rows * cols), BigInt(xOff), BigInt(cols), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols)) },
  { id: "wasm_s3_trit_mul", ex: ex2, yOff: y2Off, run: () => ex2.ternary_matvec_packed_mul(BigInt(w8Off), BigInt(rows * cols), BigInt(x16Off), BigInt(cols), BigInt(y2Off), BigInt(rows), BigInt(rows), BigInt(cols)) },
  { id: "wasm_s3_trit_match", ex: ex2, yOff: y2Off, run: () => ex2.ternary_matvec_packed_match(BigInt(w8Off), BigInt(rows * cols), BigInt(x16Off), BigInt(cols), BigInt(y2Off), BigInt(rows), BigInt(rows), BigInt(cols)) },
  { id: "wasm_s3_bitnet2b", ex: ex2, yOff: y2Off, run: () => ex2.ternary_matvec_bitnet2b(BigInt(w2bOff), BigInt(rows * wpr), BigInt(x16Off), BigInt(cols), BigInt(y2Off), BigInt(rows), BigInt(rows), BigInt(cols)) },
  { id: "js", ex: null, run: jsBigCall },
  { id: "js_num", ex: null, run: jsNumCall },
];

const parity = {};
for (const impl of impls) {
  if (impl.ex) {
    if (impl.ex.s3_reset_fuel) impl.ex.s3_reset_fuel();
    new BigInt64Array(impl.ex.memory.buffer, impl.yOff, rows).fill(0n);
  } else {
    jsBigY.fill(0n);
    jsNumY.fill(0);
  }
  const rc = impl.run();
  let ok = rc === 0n;
  if (impl.ex) {
    const got = new BigInt64Array(impl.ex.memory.buffer, impl.yOff, rows);
    for (let i = 0; ok && i < rows; i++) ok = got[i] === expected[i];
  } else if (impl.id === "js") {
    for (let i = 0; ok && i < rows; i++) ok = jsBigY[i] === expected[i];
  } else {
    for (let i = 0; ok && i < rows; i++) ok = BigInt(jsNumY[i]) === expected[i];
  }
  parity[impl.id] = ok;
}

const ns = Object.fromEntries(impls.map((i) => [i.id, []]));
for (let k = 0; k < warmups; k++) {
  for (const impl of impls) {
    if (impl.ex && impl.ex.s3_reset_fuel) impl.ex.s3_reset_fuel();
    impl.run();
  }
}
for (let s = 0; s < samples; s++) {
  const order = impls.slice(s % impls.length).concat(impls.slice(0, s % impls.length));
  for (const impl of order) {
    if (impl.ex && impl.ex.s3_reset_fuel) impl.ex.s3_reset_fuel();
    const t0 = process.hrtime.bigint();
    impl.run();
    ns[impl.id].push(Number(process.hrtime.bigint() - t0));
  }
}
console.log(JSON.stringify({
  node: process.version,
  wasm_i64_bytes: readFileSync(wasmI64Path).length,
  wasm_packed_bytes: readFileSync(wasmPackedPath).length,
  parity,
  ns,
}));
