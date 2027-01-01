// Runs the S3-compiled .wasm and a plain-JS baseline on the same inputs,
// inside one Node (V8) process. Inputs and the expected y come from
// campaign.py as little-endian int64 files. Prints one JSON object.
import { readFileSync } from "node:fs";

const [wasmPath, dataDir, rowsStr, colsStr, warmStr, sampStr] = process.argv.slice(2);
const rows = Number(rowsStr), cols = Number(colsStr);
const warmups = Number(warmStr), samples = Number(sampStr);

const load = (name) => {
  const buf = readFileSync(`${dataDir}/${name}.bin`);
  return new BigInt64Array(buf.buffer, buf.byteOffset, buf.byteLength / 8);
};
const w = load("w"), x = load("x"), expected = load("y");

const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath));
const ex = instance.exports;
const base = ex.s3_heap_base.value;
const wOff = base, xOff = wOff + 8 * rows * cols, yOff = xOff + 8 * cols;
const need = yOff + 8 * rows;
const grow = need - ex.memory.buffer.byteLength;
if (grow > 0) ex.memory.grow(Math.ceil(grow / 65536));
new BigInt64Array(ex.memory.buffer, wOff, rows * cols).set(w);
new BigInt64Array(ex.memory.buffer, xOff, cols).set(x);

const wasmCall = (name) => () =>
  ex[name](BigInt(wOff), BigInt(rows * cols), BigInt(xOff), BigInt(cols),
           BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
const wasmOut = () => new BigInt64Array(ex.memory.buffer, yOff, rows);

// Plain JS on the same BigInt64Array layout (what a browser developer writes).
const jsY = new BigInt64Array(rows);
const jsCall = () => {
  for (let r = 0; r < rows; r++) {
    let acc = 0n;
    const base = r * cols;
    for (let j = 0; j < cols; j++) acc += w[base + j] * x[j];
    jsY[r] = acc;
  }
  return 0n;
};

const impls = [
  { id: "wasm_s3_match", run: wasmCall("ternary_matvec_match"), out: wasmOut },
  { id: "wasm_s3_mul", run: wasmCall("ternary_matvec_mul"), out: wasmOut },
  { id: "js", run: jsCall, out: () => jsY },
];

const parity = {};
for (const impl of impls) {
  if (ex.s3_reset_fuel) ex.s3_reset_fuel();
  wasmOut().fill(0n);
  jsY.fill(0n);
  const rc = impl.run();
  const got = impl.out();
  let ok = rc === 0n && got.length === expected.length;
  for (let i = 0; ok && i < expected.length; i++) ok = got[i] === expected[i];
  parity[impl.id] = ok;
}

const ns = Object.fromEntries(impls.map((i) => [i.id, []]));
for (let k = 0; k < warmups; k++) for (const impl of impls) { ex.s3_reset_fuel(); impl.run(); }
for (let s = 0; s < samples; s++) {
  const order = impls.slice(s % impls.length).concat(impls.slice(0, s % impls.length));
  for (const impl of order) {
    ex.s3_reset_fuel();
    const t0 = process.hrtime.bigint();
    impl.run();
    ns[impl.id].push(Number(process.hrtime.bigint() - t0));
  }
}
console.log(JSON.stringify({ node: process.version, wasm_bytes: readFileSync(wasmPath).length, parity, ns }));
