from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import pytest

from labs.wasm.backends.wasm_core import WasmUnsupportedType, compile_source_to_wasm
from bootstrap.s3.diagnostics import SemanticError
from bootstrap.s3.emulator import Emulator
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import compile_source


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "examples" / "wasm" / "aggregate_record_array.s3"
BATCH_SOURCE_PATH = ROOT / "examples" / "wasm" / "aggregate_record_array_batch.s3"
NODE = shutil.which("node")


def _source() -> str:
    return SOURCE_PATH.read_text(encoding="utf-8")


def _batch_source() -> str:
    return BATCH_SOURCE_PATH.read_text(encoding="utf-8")


def _run_wasm(module_bytes: bytes) -> dict[str, object]:
    if NODE is None:
        pytest.skip("Node.js is required for real WebAssembly execution")
    script = r"""
const fs = require('node:fs');
(async () => {
  const bytes = fs.readFileSync(process.argv[1]);
  if (!WebAssembly.validate(bytes)) throw new Error('invalid WebAssembly module');
  const module = new WebAssembly.Module(bytes);
  const instance = await WebAssembly.instantiate(module);
  const e = instance.exports;
  e.s3_set_fuel(10_000_000n);
  const main = e.main().toString();
  const arguments = [1n, 2n, 1n, 3n, 2n, 4n, 1n, 5n];
  e.s3_set_fuel(10_000_000n);
  let outOfBoundsTrap = false;
  try {
    e.update_batch(...arguments, 2n);
  } catch (error) {
    outOfBoundsTrap = error instanceof WebAssembly.RuntimeError;
  }
  e.s3_set_fuel(10_000_000n);
  const returned = e.update_batch(...arguments, 1n);
  const values = Array.isArray(returned) ? returned : [returned];
  process.stdout.write(JSON.stringify({
    main,
    outOfBoundsTrap,
    returned: values.map(String),
    valid: WebAssembly.validate(bytes),
    imports: WebAssembly.Module.imports(module).length,
    memoryExports: WebAssembly.Module.exports(module).filter(item => item.kind === 'memory').length,
  }));
})().catch(error => { console.error(error); process.exit(1); });
"""
    with tempfile.TemporaryDirectory(prefix="s3-m47-record-array-") as temporary:
        module_path = Path(temporary) / "program.wasm"
        module_path.write_bytes(module_bytes)
        completed = subprocess.run(
            [NODE, "-e", script, str(module_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    return json.loads(completed.stdout)


def _run_fixed_buffer(
    module_bytes: bytes,
    abi: object,
    inputs: list[int],
    *,
    invalid_input_index: int = -1,
) -> dict[str, object]:
    if NODE is None:
        pytest.skip("Node.js is required for real WebAssembly execution")
    script = r"""
const fs = require('node:fs');
(async () => {
  const bytes = fs.readFileSync(process.argv[1]);
  const abi = JSON.parse(process.argv[2]);
  const inputs = JSON.parse(process.argv[3]).map(BigInt);
  const invalidInputIndex = Number(process.argv[4]);
  if (!WebAssembly.validate(bytes)) throw new Error('invalid WebAssembly module');
  const module = new WebAssembly.Module(bytes);
  const instance = await WebAssembly.instantiate(module);
  const e = instance.exports;
  const view = new DataView(e[abi.memory_export].buffer);
  const writeCell = (offset, value) => abi.cell_bytes === 4
    ? view.setInt32(offset, Number(value), true)
    : view.setBigInt64(offset, value, true);
  const readCell = offset => abi.cell_bytes === 4
    ? String(view.getInt32(offset, true))
    : view.getBigInt64(offset, true).toString();
  const writeInputs = values => values.forEach((value, index) =>
    writeCell(abi.input_offset + index * abi.cell_bytes, value));
  const readOutputs = () => Array.from({ length: abi.output_cells }, (_, index) =>
    readCell(abi.output_offset + index * abi.cell_bytes));
  e.s3_set_fuel(10_000_000n);
  const directValues = e[abi.function](...inputs);
  const direct = (Array.isArray(directValues) ? directValues : [directValues]).map(String);
  e.s3_set_fuel(10_000_000n);
  writeInputs(inputs);
  const status = e[abi.export_name]();
  const output = readOutputs();
  let invalidStatus = null;
  let invalidPreservedOutput = null;
  let recoveredStatus = null;
  if (invalidInputIndex >= 0) {
    for (let index = 0; index < abi.output_cells; index++)
      writeCell(abi.output_offset + index * abi.cell_bytes, 777n);
    const invalid = inputs.slice();
    invalid[invalidInputIndex] = 2n;
    writeInputs(invalid);
    invalidStatus = e[abi.export_name]();
    invalidPreservedOutput = readOutputs().every(value => value === '777');
    writeInputs(inputs);
    recoveredStatus = e[abi.export_name]();
  }
  let growthRejected = false;
  try { e[abi.memory_export].grow(1); }
  catch (error) { growthRejected = error instanceof RangeError; }
  process.stdout.write(JSON.stringify({
    valid: WebAssembly.validate(bytes),
    imports: WebAssembly.Module.imports(module).length,
    exports: WebAssembly.Module.exports(module).map(item => ({ name: item.name, kind: item.kind })),
    memoryBytes: e[abi.memory_export].buffer.byteLength,
    growthRejected,
    direct,
    status,
    output,
    invalidStatus,
    invalidPreservedOutput,
    recoveredStatus,
  }));
})().catch(error => { console.error(error); process.exit(1); });
"""
    with tempfile.TemporaryDirectory(prefix="s3-m47-fixed-buffer-") as temporary:
        module_path = Path(temporary) / "program.wasm"
        module_path.write_bytes(module_bytes)
        completed = subprocess.run(
            [
                NODE,
                "-e",
                script,
                str(module_path),
                json.dumps(asdict(abi)),
                json.dumps(inputs),
                str(invalid_input_index),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            pytest.fail(f"real WebAssembly execution failed: {completed.stderr}")
    return json.loads(completed.stdout)


@pytest.mark.parametrize("optimization", ["O0", "O1"])
def test_record_arrays_keep_value_semantics_through_ir_assembly_and_real_wasm(
    optimization: str,
) -> None:
    source = _source()
    compiled = compile_source(source, optimization=optimization)
    expected = execute_ir(compiled.ir)
    assert Emulator().execute(compiled.assembly) == expected == 112

    artifact = compile_source_to_wasm(source, optimization=optimization)
    observation = _run_wasm(artifact.module_bytes)
    assert observation == {
        "main": "112",
        "outOfBoundsTrap": True,
        "returned": ["1", "2", "1", "3", "2", "4", "1", "6"],
        "valid": True,
        "imports": 0,
        "memoryExports": 0,
    }


def test_record_array_constant_out_of_bounds_is_rejected_during_semantics() -> None:
    source = _source().replace(
        "return original[0].state + original[1].state + output[0].state + output[1].state",
        "return original[2].state",
    )
    with pytest.raises(SemanticError, match="outside array.*bounds"):
        compile_source_to_wasm(source)


@pytest.mark.parametrize("optimization", ["O0", "O1"])
@pytest.mark.parametrize(
    ("encoding", "cell_bytes"),
    [("i64", 8), ("i32", 4)],
)
def test_fixed_buffer_abi_batches_record_arrays_without_changing_legacy_exports(
    optimization: str,
    encoding: str,
    cell_bytes: int,
) -> None:
    source = _source()
    legacy = compile_source_to_wasm(source, optimization=optimization)
    artifact = compile_source_to_wasm(
        source,
        optimization=optimization,
        fixed_buffer_function="update_batch",
        fixed_buffer_encoding=encoding,
    )
    abi = artifact.fixed_buffer_abi
    assert abi is not None
    assert abi.identifier == "s3-fixed-buffer"
    assert abi.version == 1
    assert abi.export_name == "s3_fixed_buffer_v1__update_batch"
    assert abi.cell_bytes == cell_bytes
    assert abi.cell_encoding == f"signed-{encoding}-little-endian"
    assert abi.input_cells == 9
    assert abi.output_cells == 8
    assert abi.input_types == (
        "tryte", "tryte", "trit", "tryte",
        "tryte", "tryte", "trit", "tryte", "tryte",
    )
    assert abi.output_types == (
        "tryte", "tryte", "trit", "tryte",
        "tryte", "tryte", "trit", "tryte",
    )
    assert abi.input_offset % abi.cell_bytes == 0
    assert abi.output_offset % abi.cell_bytes == 0
    assert abi.input_offset >= abi.activation_arena_bytes
    assert abi.input_offset + abi.input_bytes <= abi.output_offset
    assert abi.output_offset + abi.output_bytes <= abi.memory_bytes
    assert artifact.wasm_memory_bytes == abi.memory_bytes

    observation = _run_fixed_buffer(
        artifact.module_bytes,
        abi,
        [1, 2, 1, 3, 2, 4, 1, 5, 1],
        invalid_input_index=2,
    )
    assert observation["valid"] is True
    assert observation["imports"] == 0
    assert observation["memoryBytes"] == abi.memory_bytes
    assert observation["growthRejected"] is True
    assert observation["status"] == abi.success_status
    assert observation["direct"] == observation["output"] == [
        "1", "2", "1", "3", "2", "4", "1", "6"
    ]
    assert observation["invalidStatus"] == abi.invalid_input_status
    assert observation["invalidPreservedOutput"] is True
    assert observation["recoveredStatus"] == abi.success_status

    export_names = {entry["name"] for entry in observation["exports"]}
    assert abi.memory_export in export_names
    assert abi.export_name in export_names

    legacy_exports = _run_wasm(legacy.module_bytes)
    assert legacy_exports["memoryExports"] == 0
    assert legacy_exports["imports"] == 0


def test_fixed_buffer_i32_rejects_i64_signatures() -> None:
    source = """fn identity(value: i64) -> i64:
    return value

fn main() -> tryte:
    return 0
"""
    with pytest.raises(WasmUnsupportedType, match="only trit and tryte"):
        compile_source_to_wasm(
            source,
            fixed_buffer_function="identity",
            fixed_buffer_encoding="i32",
        )


@pytest.mark.parametrize("optimization", ["O0", "O1"])
def test_32_record_array_batches_match_references_and_fixed_i32_transport(
    optimization: str,
) -> None:
    source = _batch_source()
    compilation = compile_source(source, optimization=optimization)
    assert compilation.ir is not None and compilation.assembly is not None
    assert execute_ir(compilation.ir) == Emulator().execute(compilation.assembly) == 133

    artifact = compile_source_to_wasm(
        source,
        optimization=optimization,
        fixed_buffer_function="transform",
        fixed_buffer_encoding="i32",
    )
    abi = artifact.fixed_buffer_abi
    assert abi is not None
    assert abi.input_cells == 65
    assert abi.output_cells == 64
    assert abi.cell_bytes == 4
    assert abi.activation_arena_bytes > 0
    values = [cell for index in range(32) for cell in (index, index % 2)] + [3]
    expected = [cell for index in range(32) for cell in (index + 3, index % 2)]
    observation = _run_fixed_buffer(
        artifact.module_bytes,
        abi,
        values,
        invalid_input_index=1,
    )
    assert observation["status"] == abi.success_status
    assert observation["direct"] == observation["output"] == [
        str(value) for value in expected
    ]
    assert observation["invalidStatus"] == abi.invalid_input_status
    assert observation["invalidPreservedOutput"] is True
    assert observation["recoveredStatus"] == abi.success_status
