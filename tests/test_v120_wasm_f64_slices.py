"""v1.2.0: f64, TCVT and host slices in the experimental WebAssembly Core backend,
plus the `s3 build-wasm` command and the ternary 1.58-bit workload."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from bootstrap.s3.emulator import Emulator
from bootstrap.s3.pipeline import compile_source
from bootstrap.s3.backends.wasm_core import (
    WasmUnsupportedType,
    compile_source_to_wasm,
    wasm_build_manifest,
)

REPO = Path(__file__).resolve().parents[1]
NODE = shutil.which("node") or (
    "/usr/local/bin/node" if Path("/usr/local/bin/node").exists() else None
)
TERNARY_SOURCE = REPO / "labs" / "ternary_inference" / "ternary_matvec.s3"
FUEL = 10**12

_PRELUDE = r"""
const fs = require('node:fs');
(async () => {
  const bytes = fs.readFileSync(process.argv[1]);
  if (!WebAssembly.validate(bytes)) throw new Error('invalid module');
  const { instance } = await WebAssembly.instantiate(bytes);
  const ex = instance.exports;
  const out = (value) => process.stdout.write(JSON.stringify(value, (k, v) => typeof v === 'bigint' ? v.toString() : v));
  const trap = (fn) => { try { fn(); return 'no-trap'; } catch (e) { return e.name; } };
  const place = (values, offset) => {
    const need = offset + 8 * values.length;
    const grow = need - ex.memory.buffer.byteLength;
    if (grow > 0) ex.memory.grow(Math.ceil(grow / 65536));
    new BigInt64Array(ex.memory.buffer, offset, values.length).set(values.map(BigInt));
    return offset;
  };
"""
_EPILOGUE = "\n})().catch((e) => { console.error(e); process.exit(2); });\n"


def _node(module: bytes, body: str) -> object:
    if NODE is None:
        pytest.skip("Node.js is required for real WebAssembly Core execution")
    with tempfile.TemporaryDirectory(prefix="s3-v120-wasm-") as temporary:
        module_path = Path(temporary) / "module.wasm"
        module_path.write_bytes(module)
        done = subprocess.run(
            [NODE, "-e", _PRELUDE + body + _EPILOGUE, str(module_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    return json.loads(done.stdout)


def test_f64_scalar_arithmetic_matches_the_emulator() -> None:
    source = (
        "fn poly(x: f64) -> f64:\n"
        "    mut acc: f64 = 0.5\n"
        "    acc = acc * x + 1.25\n"
        "    acc = acc - x / 4.0\n"
        "    return -acc\n\n"
        "fn main() -> f64:\n"
        "    return poly(3.0)\n"
    )
    for optimization in ("O0", "O1"):
        compiled = compile_source(source, optimization)
        expected = Emulator().execute(compiled.assembly)
        artifact = compile_source_to_wasm(source, optimization)
        assert "f64" in artifact.supported_types
        got = _node(artifact.module_bytes, "out({main: ex.main(), poly: ex.poly(-2.5)});")
        assert got["main"] == expected
        assert got["poly"] == -((0.5 * -2.5 + 1.25) - (-2.5) / 4.0)


def test_f64_division_and_comparisons_follow_ieee_like_the_emulator() -> None:
    source = (
        "fn div(a: f64, b: f64) -> f64:\n"
        "    return a / b\n\n"
        "fn sign(a: f64) -> i64:\n"
        "    match a <=> 0.0:\n"
        "        -1:\n"
        "            return -1\n"
        "        0:\n"
        "            return 0\n"
        "        1:\n"
        "            return 1\n\n"
        "fn main() -> i64:\n"
        "    return sign(div(1.0, 0.0))\n"
    )
    artifact = compile_source_to_wasm(source, "O1")
    got = _node(
        artifact.module_bytes,
        "out({inf: ex.div(1, 0), ninf: ex.div(-1, 0), nan: Number.isNaN(ex.div(0, 0)),"
        " s1: ex.sign(-0.5), s0: ex.sign(0), s2: ex.sign(7), snan: ex.sign(NaN), main: ex.main()});",
    )
    assert got["inf"] is None and got["ninf"] is None  # JSON has no Infinity
    assert got["nan"] is True
    assert (got["s1"], got["s0"], got["s2"], got["snan"], got["main"]) == ("-1", "0", "1", "0", "1")


def test_i64_to_f64_conversion_rounds_like_the_emulator() -> None:
    # The language exposes only the widening direction (to_f64); to_i64 rejects f64.
    source = (
        "fn widen(x: i64) -> f64:\n"
        "    return to_f64(x)\n\n"
        "fn main() -> f64:\n"
        "    return widen(41) + 1.5\n"
    )
    artifact = compile_source_to_wasm(source, "O1")
    compiled = compile_source(source, "O1")
    got = _node(
        artifact.module_bytes,
        "out({main: ex.main(), big: ex.widen(9007199254740993n), neg: ex.widen(-7n)});",
    )
    assert got["main"] == Emulator().execute(compiled.assembly) == 42.5
    assert got["big"] == float(9007199254740993)  # round to nearest, like float(int)
    assert got["neg"] == -7.0


def _ternary_artifact():
    return compile_source_to_wasm(TERNARY_SOURCE.read_text(encoding="utf-8"), "O1", instruction_limit=FUEL)


@pytest.mark.parametrize("export", ["ternary_matvec_match", "ternary_matvec_mul"])
def test_ternary_matvec_wasm_is_exact(export: str) -> None:
    rows, cols = 5, 7
    w = [((r * 7 + c * 3) % 3) - 1 for r in range(rows) for c in range(cols)]
    x = [((c * 37) % 255) - 127 for c in range(cols)]
    expected = [sum(w[r * cols + c] * x[c] for c in range(cols)) for r in range(rows)]
    artifact = _ternary_artifact()
    assert artifact.slice_heap_base is not None
    body = f"""
    const base = ex.s3_heap_base.value;
    const w = place({w}, base), x = place({x}, base + 8 * {rows * cols});
    const y = base + 8 * ({rows * cols} + {cols});
    place(new Array({rows}).fill(0), y);
    const rc = ex.{export}(BigInt(w), {rows * cols}n, BigInt(x), {cols}n, BigInt(y), {rows}n, {rows}n, {cols}n);
    out({{rc, y: Array.from(new BigInt64Array(ex.memory.buffer, y, {rows}))}});
    """
    got = _node(artifact.module_bytes, body)
    assert got["rc"] == "0"
    assert [int(v) for v in got["y"]] == expected


def test_scaled_export_writes_f64_slice() -> None:
    artifact = _ternary_artifact()
    body = """
    const base = ex.s3_heap_base.value;
    const w = place([1, -1, 0, 1], base), x = place([10, 3], base + 32);
    const y = base + 48;
    place([0, 0], y);
    const rc = ex.ternary_matvec_scaled(BigInt(w), 4n, BigInt(x), 2n, BigInt(y), 2n, 2n, 2n, 0.5);
    out({rc, y: Array.from(new Float64Array(ex.memory.buffer, y, 2))});
    """
    got = _node(artifact.module_bytes, body)
    assert got["rc"] == "0"
    assert got["y"] == [3.5, 1.5]


def test_slice_bounds_and_heap_window_trap() -> None:
    source = (
        "export fn pick(v: &[i64], i: i64) -> i64:\n"
        "    states: trit[3] = [-1, 0, 1]\n"
        "    return v[i] + to_i64(states[i])\n\n"
        "fn main() -> i64:\n"
        "    return 0\n"
    )
    artifact = compile_source_to_wasm(source, "O0")
    heap = artifact.slice_heap_base
    assert heap is not None and heap > 0, "the trit array must live in the arena"
    body = f"""
    const base = {heap};
    const v = place([5, 6, 7], base);
    out({{
      ok: ex.pick(BigInt(v), 3n, 1n),
      oob: trap(() => ex.pick(BigInt(v), 3n, 3n)),
      neg: trap(() => ex.pick(BigInt(v), 3n, -1n)),
      arena: trap(() => ex.pick(0n, 1n, 0n)),
      misaligned: trap(() => ex.pick(BigInt(v + 4), 1n, 0n)),
      badLen: trap(() => ex.pick(BigInt(v), -1n, 0n)),
      pastMemory: trap(() => ex.pick(BigInt(v), BigInt(ex.memory.buffer.byteLength), 0n)),
    }});
    """
    got = _node(artifact.module_bytes, body)
    assert got["ok"] == "6"
    for key in ("oob", "neg", "arena", "misaligned", "badLen", "pastMemory"):
        assert got[key] == "RuntimeError", key


def test_trit_slices_are_rejected_with_a_clear_error() -> None:
    source = (
        "export fn first(v: &[trit]) -> trit:\n"
        "    return v[0]\n\n"
        "fn main() -> i64:\n"
        "    return 0\n"
    )
    try:
        compile_source(source, "O0")
    except Exception:
        pytest.skip("the frontend does not accept trit slices in this build")
    with pytest.raises(WasmUnsupportedType, match="slices support i64 and f64"):
        compile_source_to_wasm(source, "O0")


def test_build_manifest_describes_slices_and_f64() -> None:
    source = TERNARY_SOURCE.read_text(encoding="utf-8")
    compiled = compile_source(source, "O1")
    artifact = _ternary_artifact()
    manifest = wasm_build_manifest(artifact, compiled.assembly)
    assert manifest["slice_abi"]["heap_base"] == artifact.slice_heap_base
    scaled = next(f for f in manifest["functions"] if f["name"] == "ternary_matvec_scaled")
    kinds = [p["kind"] for p in scaled["parameters"]]
    assert kinds == ["slice", "slice-length", "slice", "slice-length", "slice", "slice-length", "scalar", "scalar", "scalar"]
    assert scaled["parameters"][4]["mutable"] is True and scaled["parameters"][4]["element"] == "f64"
    assert scaled["parameters"][-1]["host_type"] == "f64"


def test_cli_build_wasm_writes_module_and_manifest(tmp_path: Path) -> None:
    output = tmp_path / "ternary.wasm"
    done = subprocess.run(
        [sys.executable, "-m", "bootstrap.s3.cli", "build-wasm", "-O", "1", "--fuel", str(FUEL),
         "-o", str(output), str(TERNARY_SOURCE)],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert output.read_bytes().startswith(b"\x00asm\x01\x00\x00\x00")
    manifest = json.loads((tmp_path / "ternary.wasm.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "s3.wasm-build-manifest.v1"
    assert manifest["instruction_limit"] == FUEL
    assert {f["name"] for f in manifest["functions"]} >= {
        "ternary_matvec_match",
        "ternary_matvec_mul",
        "ternary_matvec_scaled",
    }


def test_cli_build_wasm_reports_unsupported_programs(tmp_path: Path) -> None:
    source = tmp_path / "bad.s3"
    source.write_text(
        "export fn first(v: &mut i64) -> i64:\n"
        "    return 0\n\n"
        "fn main() -> i64:\n"
        "    return 0\n",
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, "-m", "bootstrap.s3.cli", "build-wasm", "-o", str(tmp_path / "bad.wasm"), str(source)],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0
    assert not (tmp_path / "bad.wasm").exists()
