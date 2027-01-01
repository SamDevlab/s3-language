// Runs the playground's Python side inside Pyodide under Node, as the browser does.
//   python tools/playground/build.py
//   npm install pyodide@0.27.8   (in any folder, then run with NODE_PATH pointing at its node_modules)
//   node tools/playground/smoke.mjs
import { loadPyodide } from "pyodide";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const manifest = JSON.parse(fs.readFileSync(path.join(here, "dist", "manifest.json"), "utf8"));
const pyodide = await loadPyodide();
pyodide.unpackArchive(new Uint8Array(fs.readFileSync(path.join(here, "dist", manifest.wheel))), "wheel");
pyodide.FS.writeFile("/home/pyodide/playground.py", fs.readFileSync(path.join(here, "playground.py"), "utf8"));
const run = pyodide.runPython("import playground; playground.run");
let failures = 0;
for (const [name, source] of Object.entries(manifest.examples)) {
  const output = run(source, "O0").toJs({ dict_converter: Object.fromEntries });
  console.log(`${name}: ${output.ok ? output.result : output.error}`);
  if (!output.ok && name !== "overflow.s3") failures += 1;
}
process.exit(failures ? 1 : 0);
