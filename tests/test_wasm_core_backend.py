from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from labs.wasm.backends.wasm_core import backend as wasm_core_backend
from bootstrap.s3.assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyMemoryObject,
    AssemblyParameter,
    AssemblyOpcode,
    AssemblyProgram,
    AssemblyType,
)
from labs.wasm.backends.wasm_core import (
    DEFAULT_WASM_INSTRUCTION_LIMIT,
    EXPERIMENTAL_WASM_CORE_TARGET,
    WasmUnsupportedOpcode,
    WasmUnsupportedType,
    compile_assembly_to_wasm,
    compile_source_to_wasm,
)
from bootstrap.s3 import ast
from bootstrap.s3.assembly_verifier import AssemblyVerifierError
from bootstrap.s3.diagnostics import SemanticError
from bootstrap.s3.emulator import Emulator, EmulatorError
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.lexer import SyntaxMode
from bootstrap.s3.numeric import NumericError
from bootstrap.s3.pipeline import compile_source, compile_sources
from bootstrap.s3.semantic import ValueLayoutKind
from bootstrap.s3.ternary import TernaryRangeError


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "examples" / "wasm"
NODE = shutil.which("node")


def _source(name: str) -> str:
    return (FIXTURES / f"{name}.s3").read_text(encoding="utf-8")


def _run_node(
    module: bytes,
    function: str,
    calls: list[list[int]],
    *,
    fuel: int | list[int] | None = DEFAULT_WASM_INSTRUCTION_LIMIT,
) -> list[dict[str, object]]:
    if NODE is None:
        pytest.skip("Node.js is required for real WebAssembly Core execution")
    script = r"""
const fs = require('node:fs');
const modulePath = process.argv[1];
const request = JSON.parse(process.argv[2]);
(async () => {
  const bytes = fs.readFileSync(modulePath);
  if (!WebAssembly.validate(bytes)) throw new Error('WebAssembly.validate rejected the module');
  const { instance } = await WebAssembly.instantiate(bytes);
  const exports = instance.exports;
  const results = [];
  for (let index = 0; index < request.calls.length; index += 1) {
    const input = request.calls[index];
    const fuel = Array.isArray(request.fuel) ? request.fuel[index] : request.fuel;
    if (fuel !== null) exports.s3_set_fuel(BigInt(fuel));
    try {
      const value = exports[request.function](...input.map(BigInt));
      results.push({
        value: value.toString(),
        remaining: exports.s3_remaining_fuel().toString(),
        exhausted: exports.s3_instruction_limit_exhausted(),
        frameLimitExceeded: exports.s3_frame_limit_exhausted(),
      });
    } catch (error) {
      results.push({
        trap: error.name,
        message: error.message,
        remaining: exports.s3_remaining_fuel().toString(),
        exhausted: exports.s3_instruction_limit_exhausted(),
        frameLimitExceeded: exports.s3_frame_limit_exhausted(),
      });
    }
  }
  process.stdout.write(JSON.stringify(results));
})().catch((error) => { console.error(error); process.exit(2); });
"""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="s3-m35-wasm-") as directory:
        module_path = Path(directory) / "program.wasm"
        module_path.write_bytes(module)
        completed = subprocess.run(
            [
                NODE,
                "-e",
                script,
                str(module_path),
                json.dumps(
                    {
                        "function": function,
                        "calls": [[str(value) for value in call] for call in calls],
                        "fuel": fuel,
                    }
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    return json.loads(completed.stdout)


def _run_node_value_calls(
    module: bytes,
    calls: list[tuple[str, list[int]]],
    *,
    fuel: int | None = DEFAULT_WASM_INSTRUCTION_LIMIT,
) -> dict[str, object]:
    """Execute exported scalar or multi-value functions in a real Wasm runtime."""
    if NODE is None:
        pytest.skip("Node.js is required for real WebAssembly Core execution")
    script = r"""
const fs = require('node:fs');
const modulePath = process.argv[1];
const request = JSON.parse(process.argv[2]);
(async () => {
  const bytes = fs.readFileSync(modulePath);
  const compiled = new WebAssembly.Module(bytes);
  const moduleInfo = {
    valid: WebAssembly.validate(bytes),
    imports: WebAssembly.Module.imports(compiled).length,
    memoryExports: WebAssembly.Module.exports(compiled).filter((item) => item.kind === 'memory').length,
  };
  const instance = await WebAssembly.instantiate(compiled);
  const results = [];
  for (const call of request.calls) {
    if (request.fuel !== null) instance.exports.s3_set_fuel(BigInt(request.fuel));
    try {
      const result = instance.exports[call.function](...call.arguments.map(BigInt));
      const values = Array.isArray(result) ? result : [result];
      results.push({
        values: values.map((value) => value.toString()),
        remaining: instance.exports.s3_remaining_fuel().toString(),
        exhausted: instance.exports.s3_instruction_limit_exhausted(),
        frameLimitExceeded: instance.exports.s3_frame_limit_exhausted(),
      });
    } catch (error) {
      results.push({
        trap: error.name,
        message: error.message,
        remaining: instance.exports.s3_remaining_fuel().toString(),
        exhausted: instance.exports.s3_instruction_limit_exhausted(),
        frameLimitExceeded: instance.exports.s3_frame_limit_exhausted(),
      });
    }
  }
  process.stdout.write(JSON.stringify({ ...moduleInfo, calls: results }));
})().catch((error) => { console.error(error); process.exit(2); });
"""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="s3-m37-wasm-") as directory:
        module_path = Path(directory) / "program.wasm"
        module_path.write_bytes(module)
        completed = subprocess.run(
            [
                NODE,
                "-e",
                script,
                str(module_path),
                json.dumps(
                    {
                        "calls": [
                            {"function": name, "arguments": [str(value) for value in values]}
                            for name, values in calls
                        ],
                        "fuel": fuel,
                    }
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    return json.loads(completed.stdout)


def _reference(source: str, function: str, arguments: list[int]) -> tuple[object, object]:
    call = ", ".join(str(value) for value in arguments)
    wrapper = f"fn main() -> i64:\n    return {function}({call})\n"
    base = source[: source.rfind("fn main()")]
    result = compile_source(base + wrapper, mode=SyntaxMode.V0_6)
    assert result.ir is not None and result.assembly is not None
    return execute_ir(result.ir), Emulator().execute(result.assembly)


def _reference_typed(
    source: str,
    function: str,
    arguments: list[int],
    return_type: str,
) -> tuple[object, object]:
    call = ", ".join(str(value) for value in arguments)
    base = source[: source.rfind("fn main()")]
    wrapper = f"fn main() -> {return_type}:\n    return {function}({call})\n"
    result = compile_source(base + wrapper, mode=SyntaxMode.V0_6)
    assert result.ir is not None and result.assembly is not None
    return execute_ir(result.ir), Emulator().execute(result.assembly)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_source_compiles_to_real_wasm_and_sum_to_matches_both_references() -> None:
    source = _source("sum_to")
    artifact = compile_source_to_wasm(source)
    assert artifact.target == EXPERIMENTAL_WASM_CORE_TARGET
    assert artifact.module_bytes.startswith(b"\x00asm\x01\x00\x00\x00")
    assert {item.lowering for item in artifact.analyses} >= {"native-natural-loop", "linear"}
    analysis = next(item for item in artifact.analyses if item.name == "sum_to")
    assert analysis.natural_loop_headers
    assert set(analysis.promoted_memory_cells) == {"m0:i64[1]", "m1:i64[1]", "m2:trit[1]"}

    inputs = [0, 1, 2, 9, 100, 999, -3]
    wasm = _run_node(artifact.module_bytes, "sum_to", [[value] for value in inputs])
    assert [int(item["value"]) for item in wasm] == [0, 0, 1, 36, 4950, 498501, 0]
    assert [int(item["exhausted"]) for item in wasm] == [0] * len(inputs)
    for value, observation in zip(inputs, wasm, strict=True):
        ir_value, assembly_value = _reference(source, "sum_to", [value])
        assert ir_value == assembly_value == int(observation["value"])


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_direct_recursion_has_bounded_depth_and_recovers_after_trap() -> None:
    source = (
        "fn sum_down(n: i64) -> i64:\n"
        "    match n <=> 0:\n"
        "        -1:\n"
        "            return 0\n"
        "        0:\n"
        "            return 0\n"
        "        else:\n"
        "            return n + sum_down(n - 1)\n"
        "fn main() -> i64:\n"
        "    return sum_down(4)\n"
    )
    for optimization in ("O0", "O1"):
        compiled = compile_source(source, optimization=optimization)
        assert compiled.ir is not None and compiled.assembly is not None
        assert any(
            instruction.callee == "sum_down"
            for instruction in compiled.assembly.functions[0].instructions
        )
        artifact = compile_source_to_wasm(
            source,
            optimization=optimization,
            maximum_activation_frames=8,
        )
        assert artifact.maximum_activation_frames == 8
        assert execute_ir(compiled.ir) == Emulator().execute(compiled.assembly) == 10
        assert _run_node(artifact.module_bytes, "main", [[]])[0]["value"] == "10"
        calls = _run_node(
            artifact.module_bytes,
            "sum_down",
            [[0], [1], [7], [8], [3], [-2]],
        )
        assert calls[0]["value"] == "0"
        assert calls[1]["value"] == "1"
        assert calls[2]["value"] == "28"  # exactly eight active frames
        assert calls[2]["frameLimitExceeded"] == 0
        assert calls[3]["trap"] == "RuntimeError"
        assert calls[3]["frameLimitExceeded"] == 1
        assert calls[4]["value"] == "6"  # wrapper clears the trapped frame stack
        assert calls[4]["frameLimitExceeded"] == 0
        assert calls[5]["value"] == "0"

        # A fuel trap also leaves no live arena state for the next host call.
        fuel_calls = _run_node(
            artifact.module_bytes,
            "sum_down",
            [[4], [3]],
            fuel=[2, 1_000],
        )
        assert fuel_calls[0]["trap"] == "RuntimeError"
        assert fuel_calls[0]["exhausted"] == 1
        assert fuel_calls[0]["frameLimitExceeded"] == 0
        assert fuel_calls[1]["value"] == "6"

    maximum = compile_source_to_wasm(source, maximum_activation_frames=64)
    assert _run_node(maximum.module_bytes, "sum_down", [[63]])[0]["value"] == "2016"
    with pytest.raises(ValueError, match=r"maximum_activation_frames must be in \[1, 64\]"):
        compile_source_to_wasm(source, maximum_activation_frames=65)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_recursive_local_arrays_are_isolated_per_activation() -> None:
    source = (
        "fn descend(level: tryte) -> tryte:\n"
        "    mut values: tryte[2] = [level, level + 1]\n"
        "    match level <=> 0:\n"
        "        -1:\n"
        "            return values[0] + values[1]\n"
        "        0:\n"
        "            return values[0] + values[1]\n"
        "        else:\n"
        "            child: tryte = descend(level - 1)\n"
        "            values[0] = values[0] + 2\n"
        "            return child + values[0] + values[1]\n"
        "fn main() -> tryte:\n"
        "    return descend(2)\n"
    )
    for optimization in ("O0", "O1"):
        compiled = compile_source(source, optimization=optimization)
        assert compiled.ir is not None and compiled.assembly is not None
        assert any(
            instruction.callee == "descend"
            for instruction in compiled.assembly.functions[0].instructions
        )
        expected = execute_ir(compiled.ir)
        assert expected == Emulator().execute(compiled.assembly) == 13
        artifact = compile_source_to_wasm(source, optimization=optimization)
        result = _run_node(artifact.module_bytes, "main", [[]])[0]
        assert result["value"] == str(expected)
        assert result["frameLimitExceeded"] == 0
        assert artifact.activation_arena_bytes == (
            artifact.maximum_frame_bytes * artifact.maximum_activation_frames
        )


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_recursive_record_results_remain_complete_and_copy_by_value() -> None:
    source = (
        "record Score:\n"
        "    total: tryte\n"
        "    depth: tryte\n"
        "fn fold(level: tryte) -> Score:\n"
        "    mut values: tryte[3] = [level, level + 1, level + 2]\n"
        "    match level <=> 0:\n"
        "        -1:\n"
        "            return Score(total=values[0] + values[1], depth=0)\n"
        "        0:\n"
        "            return Score(total=values[0] + values[1], depth=0)\n"
        "        else:\n"
        "            child: Score = fold(level - 1)\n"
        "            values[0] = values[0] + 1\n"
        "            return Score(total=child.total + values[0] + values[2], depth=child.depth + 1)\n"
        "fn main() -> tryte:\n"
        "    result: Score = fold(3)\n"
        "    return result.total + result.depth\n"
    )
    for optimization in ("O0", "O1"):
        compiled = compile_source(source, optimization=optimization)
        assert compiled.ir is not None and compiled.assembly is not None
        assert any(
            instruction.callee == "fold"
            for instruction in compiled.assembly.functions[0].instructions
        )
        expected = execute_ir(compiled.ir)
        assert expected == Emulator().execute(compiled.assembly) == 25
        artifact = compile_source_to_wasm(source, optimization=optimization)
        result = _run_node(artifact.module_bytes, "main", [[]])[0]
        assert result["value"] == str(expected)
        fold = next(item for item in artifact.analyses if item.name == "fold")
        assert any(item.length == 3 and item.storage == "linear-memory" for item in fold.memory_layout)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_mutual_recursion_uses_the_same_bounded_activation_stack() -> None:
    source = (
        "fn even(n: tryte) -> tryte:\n"
        "    match n <=> 0:\n"
        "        -1:\n"
        "            return 1\n"
        "        0:\n"
        "            return 1\n"
        "        else:\n"
        "            return odd(n - 1)\n"
        "fn odd(n: tryte) -> tryte:\n"
        "    match n <=> 0:\n"
        "        -1:\n"
        "            return 0\n"
        "        0:\n"
        "            return 0\n"
        "        else:\n"
        "            return even(n - 1)\n"
        "fn main() -> tryte:\n"
        "    return even(10)\n"
    )
    for optimization in ("O0", "O1"):
        compiled = compile_source(source, optimization=optimization)
        assert compiled.ir is not None and compiled.assembly is not None
        expected = execute_ir(compiled.ir)
        assert expected == Emulator().execute(compiled.assembly) == 1
        artifact = compile_source_to_wasm(source, optimization=optimization)
        assert _run_node(artifact.module_bytes, "main", [[]])[0]["value"] == str(expected)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_recursive_array_bounds_trap_and_next_host_call_recovers() -> None:
    source = (
        "fn read_deep(depth: tryte, index: tryte) -> tryte:\n"
        "    values: tryte[2] = [11, 22]\n"
        "    match depth <=> 0:\n"
        "        -1:\n"
        "            return values[index]\n"
        "        0:\n"
        "            return values[index]\n"
        "        else:\n"
        "            child: tryte = read_deep(depth - 1, index)\n"
        "            return child + values[0]\n"
        "fn main() -> tryte:\n"
        "    return read_deep(2, 1)\n"
    )
    artifact = compile_source_to_wasm(source)
    calls = _run_node(artifact.module_bytes, "read_deep", [[2, -1], [2, 1]])
    assert calls[0]["trap"] == "RuntimeError"
    assert calls[0]["frameLimitExceeded"] == 0
    assert calls[1]["value"] == "44"
    assert calls[1]["frameLimitExceeded"] == 0


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_recursive_checked_overflow_trap_recovers_on_same_instance() -> None:
    maximum = (1 << 63) - 1
    source = (
        "fn add_repeated(remaining: i64, term: i64) -> i64:\n"
        "    match remaining <=> 0:\n"
        "        -1:\n"
        "            return term\n"
        "        0:\n"
        "            return term\n"
        "        else:\n"
        "            child: i64 = add_repeated(remaining - 1, term)\n"
        "            return term + child\n"
        "fn main() -> i64:\n"
        "    return add_repeated(1, 1)\n"
    )
    artifact = compile_source_to_wasm(source)
    calls = _run_node(
        artifact.module_bytes,
        "add_repeated",
        [[1, maximum], [1, 1]],
    )
    assert calls[0]["trap"] == "RuntimeError"
    assert calls[0]["exhausted"] == 0
    assert calls[0]["frameLimitExceeded"] == 0
    assert calls[1]["value"] == "2"
    assert calls[1]["frameLimitExceeded"] == 0


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_recursive_uninitialized_array_trap_recovers_on_same_instance() -> None:
    probe = AssemblyFunction(
        name="probe",
        return_type=AssemblyType.TRYTE,
        parameters=(AssemblyParameter(0, AssemblyType.TRYTE),),
        register_types=tuple(
            (index, AssemblyType.TRIT if index == 4 else AssemblyType.TRYTE)
            for index in range(1, 11)
        ),
        memory_objects=(AssemblyMemoryObject(0, AssemblyType.TRYTE, 2, True),),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TCONST, (2,), immediate=1),
                    AssemblyInstruction(AssemblyOpcode.TCONST, (3,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TCMP, (4, 0, 3)),
                    AssemblyInstruction(
                        AssemblyOpcode.TBR3,
                        (4,),
                        labels=("negative", "zero", "positive"),
                    ),
                ),
            ),
            AssemblyBlock(
                "negative",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (5,), immediate=7),
                    AssemblyInstruction(AssemblyOpcode.TRET, (5,)),
                ),
            ),
            AssemblyBlock(
                "zero",
                (
                    AssemblyInstruction(AssemblyOpcode.TLOAD, (6, 2), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TRET, (6,)),
                ),
            ),
            AssemblyBlock(
                "positive",
                (
                    AssemblyInstruction(AssemblyOpcode.TSTORE, (1, 0), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TCONST, (7,), immediate=-1),
                    AssemblyInstruction(AssemblyOpcode.TADD, (8, 0, 7)),
                    AssemblyInstruction(
                        AssemblyOpcode.TCALL,
                        (9, 8),
                        callee="probe",
                    ),
                    AssemblyInstruction(AssemblyOpcode.TRET, (9,)),
                ),
            ),
        ),
    )
    main = AssemblyFunction(
        name="main",
        return_type=AssemblyType.TRYTE,
        parameters=(),
        register_types=((0, AssemblyType.TRYTE), (1, AssemblyType.TRYTE)),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=1),
                    AssemblyInstruction(
                        AssemblyOpcode.TCALL,
                        (1, 0),
                        callee="probe",
                    ),
                    AssemblyInstruction(AssemblyOpcode.TRET, (1,)),
                ),
            ),
        ),
    )
    program = AssemblyProgram((probe, main))
    artifact = compile_assembly_to_wasm(program)
    with pytest.raises(EmulatorError, match="uninitialized"):
        Emulator().execute(program)
    calls = _run_node(artifact.module_bytes, "probe", [[2], [-1]])
    assert calls[0]["trap"] == "RuntimeError"
    assert calls[0]["frameLimitExceeded"] == 0
    assert calls[1]["value"] == "7"
    assert calls[1]["frameLimitExceeded"] == 0


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_imported_record_with_fixed_array_field_crosses_wasm_boundary() -> None:
    sources = {
        "main.s3": (
            "module main\n"
            "from models import Packet\n"
            "from models import translate\n"
            "fn main() -> tryte:\n"
            "    codes: tryte[3] = [2, 3, 4]\n"
            "    packet: Packet = Packet(code=4, values=codes)\n"
            "    result: Packet = translate(packet)\n"
            "    return result.code + result.values[0] + result.values[1] + result.values[2]\n"
        ),
        "models.s3": (
            "module models\n"
            "export record Packet:\n"
            "    code: tryte\n"
            "    values: tryte[3]\n"
            "export fn translate(packet: Packet) -> Packet:\n"
            "    values: tryte[3] = [packet.values[0] + 1, packet.values[1] + 2, packet.values[2] + 3]\n"
            "    return Packet(code=packet.code + 1, values=values)\n"
        ),
    }
    for optimization in ("O0", "O1"):
        compiled = compile_sources(sources, optimization=optimization)
        assert compiled.ir is not None and compiled.assembly is not None
        expected = execute_ir(compiled.ir)
        assert expected == Emulator().execute(compiled.assembly) == 20
        artifact = compile_assembly_to_wasm(
            compiled.assembly,
            source_bytes="\n".join(sources.values()).encode("utf-8"),
        )
        result = _run_node(artifact.module_bytes, "main", [[]])[0]
        assert result["value"] == str(expected)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_ternary_classifier_preserves_negative_neutral_and_positive_paths() -> None:
    source = _source("classify")
    artifact = compile_source_to_wasm(source)
    analysis = next(item for item in artifact.analyses if item.name == "classify")
    assert analysis.lowering == "structured-conditional"
    inputs = [-10, 0, 9]
    wasm = _run_node(artifact.module_bytes, "classify", [[value] for value in inputs])
    expected = [-1, 0, 1]
    assert [int(item["value"]) for item in wasm] == expected
    for value, wasm_value in zip(inputs, expected, strict=True):
        ir_value, assembly_value = _reference(source, "classify", [value])
        assert ir_value == assembly_value == int(wasm_value)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_joined_ternary_region_uses_the_verified_dispatcher_fallback() -> None:
    source = _source("joined_match")
    artifact = compile_source_to_wasm(source)
    analysis = next(item for item in artifact.analyses if item.name == "choose")
    assert analysis.lowering == "dispatcher"
    inputs = [-7, 0, 8]
    wasm = _run_node(artifact.module_bytes, "choose", [[value] for value in inputs])
    expected = [11, 22, 33]
    assert [int(item["value"]) for item in wasm] == expected
    for value, wasm_value in zip(inputs, expected, strict=True):
        ir_value, assembly_value = _reference(source, "choose", [value])
        assert ir_value == assembly_value == int(wasm_value)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_checked_i64_addition_and_overflow_trap_match_the_reference() -> None:
    source = _source("checked_add")
    artifact = compile_source_to_wasm(source)
    ordinary = _run_node(artifact.module_bytes, "checked_add", [[40, 2]])[0]
    assert ordinary["value"] == "42"
    assert _reference(source, "checked_add", [40, 2]) == (42, 42)

    maximum = (1 << 63) - 1
    trapped = _run_node(artifact.module_bytes, "checked_add", [[maximum, 1]])[0]
    assert trapped["trap"] == "RuntimeError"
    assert trapped["exhausted"] == 0
    result = compile_source(
        source[: source.rfind("fn main()")]
        + f"fn main() -> i64:\n    return checked_add({maximum}, 1)\n",
        mode=SyntaxMode.V0_6,
    )
    assert result.assembly is not None
    with pytest.raises(NumericError, match="outside|overflow"):
        Emulator().execute(result.assembly)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_checked_negation_is_source_emitted_and_preserves_i64_overflow() -> None:
    source = _source("checked_negate")
    artifact = compile_source_to_wasm(source)
    negate_analysis = next(item for item in artifact.analyses if item.name == "negate")
    assert negate_analysis.lowering == "linear"
    values = [-7, 0, 5]
    wasm = _run_node(artifact.module_bytes, "negate", [[value] for value in values])
    assert [int(item["value"]) for item in wasm] == [7, 0, -5]
    for value, result in zip(values, [7, 0, -5], strict=True):
        ir_value, assembly_value = _reference(source, "negate", [value])
        assert ir_value == assembly_value == result

    minimum = -(1 << 63)
    overflow = _run_node(artifact.module_bytes, "negate", [[minimum]])[0]
    assert overflow["trap"] == "RuntimeError"
    assert overflow["exhausted"] == 0
    source_result = compile_source(source, mode=SyntaxMode.V0_6)
    assert source_result.assembly is not None
    functions = []
    for function in source_result.assembly.functions:
        if function.name != "main":
            functions.append(function)
            continue
        blocks = tuple(
            replace(
                block,
                instructions=tuple(
                    replace(instruction, immediate=minimum)
                    if instruction.opcode is AssemblyOpcode.TCONST
                    and instruction.immediate == 7
                    else instruction
                    for instruction in block.instructions
                ),
            )
            for block in function.blocks
        )
        functions.append(replace(function, blocks=blocks))
    invalid_reference = replace(source_result.assembly, functions=tuple(functions))
    with pytest.raises(NumericError, match="outside|overflow"):
        Emulator().execute(invalid_reference)


@pytest.mark.s3_contract
def test_instruction_fuel_matches_assembly_opcode_boundary_and_tags_exhaustion() -> None:
    source = _source("sum_to")
    artifact = compile_source_to_wasm(source)
    one_iteration = _run_node(artifact.module_bytes, "sum_to", [[1]], fuel=47)[0]
    assert one_iteration["value"] == "0"
    assert one_iteration["remaining"] == "0"
    one_short = _run_node(artifact.module_bytes, "sum_to", [[1]], fuel=46)[0]
    assert one_short["trap"] == "RuntimeError"
    assert one_short["exhausted"] == 1

    reference = compile_source(
        source[: source.rfind("fn main()")]
        + "fn main() -> i64:\n    return sum_to(1)\n",
        mode=SyntaxMode.V0_6,
    )
    assert reference.assembly is not None
    assert Emulator(max_instructions=50).execute(reference.assembly) == 0
    with pytest.raises(EmulatorError, match="instruction limit"):
        Emulator(max_instructions=49).execute(reference.assembly)

    compiled_limit = compile_source_to_wasm(source, instruction_limit=46)
    initial_limit = _run_node(compiled_limit.module_bytes, "sum_to", [[1]], fuel=None)[0]
    assert initial_limit["exhausted"] == 1


@pytest.mark.s3_contract
def test_infinite_natural_loop_exhausts_fuel_instead_of_hanging() -> None:
    source = """\
fn stay() -> i64:
    mut i: i64 = 0
    while i == 0:
        i = 0
    return i

fn main() -> i64:
    return stay()
"""
    artifact = compile_source_to_wasm(source)
    assert next(item for item in artifact.analyses if item.name == "stay").lowering == "native-natural-loop"
    result = _run_node(artifact.module_bytes, "stay", [[]], fuel=32)[0]
    assert result["trap"] == "RuntimeError"
    assert result["exhausted"] == 1


@pytest.mark.s3_contract
def test_promoted_uninitialized_memory_still_traps() -> None:
    function = AssemblyFunction(
        name="main",
        return_type=AssemblyType.I64,
        parameters=(),
        register_types=((0, AssemblyType.TRYTE), (1, AssemblyType.I64)),
        memory_objects=(AssemblyMemoryObject(0, AssemblyType.I64, 1, True),),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TLOAD, (1, 0), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TRET, (1,)),
                ),
            ),
        ),
    )
    program = AssemblyProgram((function,))
    artifact = compile_assembly_to_wasm(program)
    runtime = _run_node(artifact.module_bytes, "main", [[]])[0]
    assert runtime["trap"] == "RuntimeError"
    assert runtime["exhausted"] == 0
    with pytest.raises(EmulatorError, match="uninitialized"):
        Emulator().execute(program)


@pytest.mark.s3_contract
def test_low_level_tmov_tndiff_and_trel_are_verified_separately_from_source_claims() -> None:
    arithmetic = AssemblyProgram(
        (
            AssemblyFunction(
                name="main",
                return_type=AssemblyType.I64,
                parameters=(),
                register_types=(
                    (0, AssemblyType.I64),
                    (1, AssemblyType.I64),
                    (2, AssemblyType.I64),
                    (3, AssemblyType.I64),
                ),
                blocks=(
                    AssemblyBlock(
                        "entry",
                        (
                            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=8),
                            AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=3),
                            AssemblyInstruction(AssemblyOpcode.TNDIFF, (2, 0, 1)),
                            AssemblyInstruction(AssemblyOpcode.TMOV, (3, 2)),
                            AssemblyInstruction(AssemblyOpcode.TRET, (3,)),
                        ),
                    ),
                ),
            ),
        )
    )
    arithmetic_wasm = compile_assembly_to_wasm(arithmetic)
    assert _run_node(arithmetic_wasm.module_bytes, "main", [[]])[0]["value"] == "5"
    assert Emulator().execute(arithmetic) == 5

    relation = AssemblyProgram(
        (
            AssemblyFunction(
                name="main",
                return_type=AssemblyType.TRIT,
                parameters=(),
                register_types=((0, AssemblyType.I64), (1, AssemblyType.I64), (2, AssemblyType.TRIT)),
                blocks=(
                    AssemblyBlock(
                        "entry",
                        (
                            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=4),
                            AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=9),
                            AssemblyInstruction(AssemblyOpcode.TREL, (2, 0, 1), immediate=2),
                            AssemblyInstruction(AssemblyOpcode.TRET, (2,)),
                        ),
                    ),
                ),
            ),
        )
    )
    relation_wasm = compile_assembly_to_wasm(relation)
    assert _run_node(relation_wasm.module_bytes, "main", [[]])[0]["value"] == "-1"
    assert Emulator().execute(relation) == -1


@pytest.mark.s3_contract
def test_module_builds_are_byte_deterministic_and_unsupported_ops_are_rejected() -> None:
    source = _source("sum_to")
    first = compile_source_to_wasm(source)
    second = compile_source_to_wasm(source)
    assert first.module_bytes == second.module_bytes
    assert first.module_sha256 == second.module_sha256
    assert first.compiler_sha256 == second.compiler_sha256

    optimized = compile_source_to_wasm(source, optimization="O1")
    optimized_run = _run_node(optimized.module_bytes, "sum_to", [[100]])[0]
    assert optimized_run["value"] == "4950"
    assert optimized.analyses[0].lowering == "native-natural-loop"

    multiply = (
        "fn multiply(left: i64, right: i64) -> i64:\n"
        "    return left * right\n\n"
        "fn main() -> i64:\n"
        "    return multiply(3, 7)\n"
    )
    multiply_artifact = compile_source_to_wasm(multiply)
    assert _run_node(multiply_artifact.module_bytes, "main", [[]])[0]["value"] == "21"

    # v1.2.0: TCVT is part of the subset (tryte -> i64 widening here).
    widen = (
        "fn widen(x: tryte) -> i64:\n"
        "    return to_i64(x)\n\n"
        "fn main() -> i64:\n"
        "    return widen(7)\n"
    )
    widen_artifact = compile_source_to_wasm(widen)
    assert "TCVT" in widen_artifact.supported_opcodes
    assert _run_node(widen_artifact.module_bytes, "main", [[]])[0]["value"] == "7"


@pytest.mark.s3_contract
@pytest.mark.s3_differential
@pytest.mark.parametrize(
    ("fixture", "expected"),
    (("fixed_array_sum", 24), ("fixed_array_transform", 30)),
)
def test_fixed_array_source_workloads_match_ir_assembly_and_real_wasm(
    fixture: str,
    expected: int,
) -> None:
    source = _source(fixture)
    compiled = compile_source(source, "O0", mode=SyntaxMode.V0_6)
    assert compiled.ir is not None and compiled.assembly is not None
    ir_value = execute_ir(compiled.ir)
    assembly_value = Emulator().execute(compiled.assembly)
    artifact = compile_source_to_wasm(source)
    analysis = next(item for item in artifact.analyses if item.name == "main")
    result = _run_node(artifact.module_bytes, "main", [[]])[0]

    assert (ir_value, assembly_value, result["value"]) == (
        expected,
        expected,
        str(expected),
    )
    assert result["exhausted"] == 0
    assert analysis.lowering == "native-natural-loop"
    assert analysis.logical_memory_trits <= 6561
    assert any(
        item.storage == "linear-memory" and item.length > 1
        for item in analysis.memory_layout
    )
    assert analysis.promoted_memory_cells  # M35 scalar promotion remains active.
    assert artifact.wasm_memory_pages == 1
    assert artifact.wasm_memory_bytes == 65_536
    assert artifact.supported_memory_element_types == ("trit", "tryte")
    assert artifact.maximum_fixed_array_length == 365
    array_layout = next(item for item in analysis.memory_layout if item.length > 1)
    assert array_layout.initialization_tracking == (
        "activation-arena-init-byte-reset-per-entry"
    )
    assert array_layout.lifetime == "function-activation"
    assert not array_layout.promotion_eligible
    assert {instruction.opcode.value for instruction in compiled.assembly.functions[0].instructions} >= {
        "TLOAD",
        "TSTORE",
    }
    optimized = compile_source_to_wasm(source, optimization="O1")
    optimized_result = _run_node(optimized.module_bytes, "main", [[]])[0]
    assert optimized_result["value"] == str(expected)
    assert optimized_result["exhausted"] == 0


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_dynamic_array_bounds_and_immutable_frame_reset_match_reference_traps() -> None:
    source = _source("fixed_array_access")
    artifact = compile_source_to_wasm(source)
    read_calls = [[-1], [3], [4], [0], [2]]
    reads = _run_node(artifact.module_bytes, "read_at", read_calls)
    assert [item.get("trap") for item in reads] == [
        "RuntimeError",
        "RuntimeError",
        "RuntimeError",
        None,
        None,
    ]
    assert [reads[index]["value"] for index in (3, 4)] == ["10", "30"]
    assert all(item["exhausted"] == 0 for item in reads)

    write_calls = [[-1, 40], [2, 41], [3, 42], [0, 43], [1, 77]]
    writes = _run_node(artifact.module_bytes, "write_at", write_calls)
    assert [item.get("trap") for item in writes] == [
        "RuntimeError",
        "RuntimeError",
        "RuntimeError",
        None,
        None,
    ]
    assert [writes[index]["value"] for index in (3, 4)] == ["43", "77"]
    assert all(item["exhausted"] == 0 for item in writes)
    assert _reference_typed(source, "read_at", [2], "tryte") == (30, 30)
    assert _reference_typed(source, "write_at", [1, 77], "tryte") == (77, 77)
    base = source[: source.rfind("fn main()")]
    for function, arguments in (("read_at", [-1]), ("read_at", [3]), ("write_at", [2, 41])):
        call = ", ".join(str(value) for value in arguments)
        invalid_source = (
            base
            + "fn main() -> tryte:\n"
            + f"    return {function}({call})\n"
        )
        invalid = compile_source(invalid_source, mode=SyntaxMode.V0_6)
        assert invalid.ir is not None and invalid.assembly is not None
        with pytest.raises(IRExecutionError, match="memory index is out of bounds"):
            execute_ir(invalid.ir)
        with pytest.raises(EmulatorError, match="outside"):
            Emulator().execute(invalid.assembly)

    one_cell = next(item for item in artifact.analyses if item.name == "read_one")
    assert one_cell.memory_layout[0].length == 1
    assert one_cell.memory_layout[0].storage == "linear-memory"
    one_cell_reads = _run_node(
        artifact.module_bytes, "read_one", [[-1], [0], [1]]
    )
    assert [item.get("trap") for item in one_cell_reads] == [
        "RuntimeError",
        None,
        "RuntimeError",
    ]
    assert one_cell_reads[1]["value"] == "7"


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_array_load_store_instructions_preserve_the_s3_fuel_boundary() -> None:
    source = _source("fixed_array_transform")
    compiled = compile_source(source, "O0", mode=SyntaxMode.V0_6)
    assert compiled.assembly is not None
    artifact = compile_source_to_wasm(source)
    generous = _run_node(artifact.module_bytes, "main", [[]], fuel=100_000)[0]
    executed = 100_000 - int(generous["remaining"])
    assert executed > 0

    exact = _run_node(artifact.module_bytes, "main", [[]], fuel=executed)[0]
    short = _run_node(artifact.module_bytes, "main", [[]], fuel=executed - 1)[0]
    assert exact["value"] == "30"
    assert exact["remaining"] == "0"
    assert exact["exhausted"] == 0
    assert short["trap"] == "RuntimeError"
    assert short["exhausted"] == 1
    assert Emulator(max_instructions=executed).execute(compiled.assembly) == 30
    with pytest.raises(EmulatorError, match="instruction limit"):
        Emulator(max_instructions=executed - 1).execute(compiled.assembly)


def test_experimental_wasm_keeps_main_scalar_for_verified_assembly() -> None:
    program = AssemblyProgram(
        (
            AssemblyFunction(
                "main",
                AssemblyType.TRYTE,
                (),
                ((0, AssemblyType.TRYTE), (1, AssemblyType.TRYTE)),
                (
                    AssemblyBlock(
                        "entry",
                        (
                            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=1),
                            AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=2),
                            AssemblyInstruction(AssemblyOpcode.TRET, (0, 1)),
                        ),
                    ),
                ),
                result_types=(AssemblyType.TRYTE, AssemblyType.TRYTE),
            ),
        )
    )

    with pytest.raises(WasmUnsupportedType, match="main.*must return one scalar"):
        compile_assembly_to_wasm(program)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_array_operations_execute_through_the_cfg_dispatcher() -> None:
    source = _source("fixed_array_dispatcher")
    compiled = compile_source(source, "O0", mode=SyntaxMode.V0_6)
    assert compiled.ir is not None and compiled.assembly is not None
    artifact = compile_source_to_wasm(source)
    choose = next(item for item in artifact.analyses if item.name == "choose")
    assert choose.lowering == "dispatcher"
    assert any(item.storage == "linear-memory" for item in choose.memory_layout)
    assert execute_ir(compiled.ir) == Emulator().execute(compiled.assembly) == 36
    assert _run_node(artifact.module_bytes, "main", [[]])[0]["value"] == "36"
    assert [
        item["value"]
        for item in _run_node(
            artifact.module_bytes, "choose", [[-1], [0], [1]]
        )
    ] == ["11", "12", "13"]


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_array_regions_are_isolated_across_nested_and_repeated_calls() -> None:
    source = _source("fixed_array_frames")
    compiled = compile_source(source, "O0", mode=SyntaxMode.V0_6)
    assert compiled.ir is not None and compiled.assembly is not None
    artifact = compile_source_to_wasm(source)
    by_name = {item.name: item for item in artifact.analyses}
    leaf_offset = by_name["leaf"].memory_layout[0].physical_data_offset
    middle_offset = by_name["middle"].memory_layout[0].physical_data_offset

    assert leaf_offset is not None and middle_offset is not None
    assert leaf_offset == middle_offset  # offsets are relative to separate activations
    assert artifact.maximum_activation_frames == 32
    assert artifact.activation_arena_bytes == (
        artifact.maximum_frame_bytes * artifact.maximum_activation_frames
    )
    assert execute_ir(compiled.ir) == Emulator().execute(compiled.assembly) == 84
    assert _run_node(artifact.module_bytes, "main", [[]])[0]["value"] == "84"


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_maximum_tryte_array_and_signed_physical_loads_are_supported() -> None:
    program = AssemblyProgram(
        (
            AssemblyFunction(
                name="main",
                return_type=AssemblyType.TRYTE,
                parameters=(),
                register_types=(
                    (0, AssemblyType.TRYTE),
                    (1, AssemblyType.TRYTE),
                    (2, AssemblyType.TRYTE),
                    (3, AssemblyType.TRYTE),
                    (4, AssemblyType.TRYTE),
                ),
                memory_objects=(
                    AssemblyMemoryObject(0, AssemblyType.TRYTE, 365, True),
                ),
                blocks=(
                    AssemblyBlock(
                        "entry",
                        (
                            AssemblyInstruction(AssemblyOpcode.TCONST, (3,), immediate=0),
                            AssemblyInstruction(AssemblyOpcode.TCONST, (4,), immediate=364),
                            AssemblyInstruction(AssemblyOpcode.TSTORE, (3, 4), memory=0),
                            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=364),
                            AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=-364),
                            AssemblyInstruction(AssemblyOpcode.TSTORE, (0, 1), memory=0),
                            AssemblyInstruction(AssemblyOpcode.TLOAD, (2, 0), memory=0),
                            AssemblyInstruction(AssemblyOpcode.TRET, (2,)),
                        ),
                    ),
                ),
            ),
        )
    )
    artifact = compile_assembly_to_wasm(program)
    layout = artifact.analyses[0].memory_layout[0]

    assert layout.length == 365
    assert layout.logical_trits == 2190
    assert layout.physical_element_bytes == 2
    assert layout.initialization_offset == 730
    assert _run_node(artifact.module_bytes, "main", [[]])[0]["value"] == "-364"
    assert Emulator().execute(program) == -364

    trit_program = AssemblyProgram(
        (
            AssemblyFunction(
                name="main",
                return_type=AssemblyType.TRIT,
                parameters=(),
                register_types=(
                    (0, AssemblyType.TRYTE),
                    (1, AssemblyType.TRIT),
                    (2, AssemblyType.TRIT),
                ),
                memory_objects=(AssemblyMemoryObject(0, AssemblyType.TRIT, 3, True),),
                blocks=(
                    AssemblyBlock(
                        "entry",
                        (
                            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=2),
                            AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=-1),
                            AssemblyInstruction(AssemblyOpcode.TSTORE, (0, 1), memory=0),
                            AssemblyInstruction(AssemblyOpcode.TLOAD, (2, 0), memory=0),
                            AssemblyInstruction(AssemblyOpcode.TRET, (2,)),
                        ),
                    ),
                ),
            ),
        )
    )
    trit_wasm = compile_assembly_to_wasm(trit_program)
    assert trit_wasm.analyses[0].memory_layout[0].physical_element_bytes == 1
    assert _run_node(trit_wasm.module_bytes, "main", [[]])[0]["value"] == "-1"
    assert Emulator().execute(trit_program) == -1


@pytest.mark.s3_contract
@pytest.mark.s3_differential
@pytest.mark.parametrize("scenario", ("uninitialized", "partial", "immutable"))
def test_array_initialization_and_immutability_trap_like_the_emulator(
    scenario: str,
) -> None:
    memory = AssemblyMemoryObject(0, AssemblyType.TRYTE, 2, scenario != "immutable")
    if scenario == "uninitialized":
        registers = ((0, AssemblyType.TRYTE), (1, AssemblyType.TRYTE))
        instructions = (
            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
            AssemblyInstruction(AssemblyOpcode.TLOAD, (1, 0), memory=0),
            AssemblyInstruction(AssemblyOpcode.TRET, (1,)),
        )
        expected_error = "uninitialized"
    elif scenario == "partial":
        registers = (
            (0, AssemblyType.TRYTE),
            (1, AssemblyType.TRYTE),
            (2, AssemblyType.TRYTE),
        )
        instructions = (
            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
            AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=7),
            AssemblyInstruction(AssemblyOpcode.TSTORE, (0, 1), memory=0),
            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=1),
            AssemblyInstruction(AssemblyOpcode.TLOAD, (2, 0), memory=0),
            AssemblyInstruction(AssemblyOpcode.TRET, (2,)),
        )
        expected_error = "uninitialized"
    else:
        registers = ((0, AssemblyType.TRYTE), (1, AssemblyType.TRYTE))
        instructions = (
            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
            AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=7),
            AssemblyInstruction(AssemblyOpcode.TSTORE, (0, 1), memory=0),
            AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=8),
            AssemblyInstruction(AssemblyOpcode.TSTORE, (0, 1), memory=0),
            AssemblyInstruction(AssemblyOpcode.TRET, (1,)),
        )
        expected_error = "already initialized"
    program = AssemblyProgram(
        (
            AssemblyFunction(
                "main",
                AssemblyType.TRYTE,
                (),
                registers,
                (AssemblyBlock("entry", instructions),),
                (memory,),
            ),
        )
    )
    artifact = compile_assembly_to_wasm(program)
    runtime = _run_node(artifact.module_bytes, "main", [[]])[0]

    assert runtime["trap"] == "RuntimeError"
    assert runtime["exhausted"] == 0
    with pytest.raises(EmulatorError, match=expected_error):
        Emulator().execute(program)


@pytest.mark.s3_contract
def test_fixed_arrays_reject_unsupported_i64_elements_and_logical_over_budget() -> None:
    one_cell_i64_array = """\
fn main() -> i64:
    values: i64[1] = [1]
    return values[0]
"""
    with pytest.raises(WasmUnsupportedType, match="unsupported i64 elements"):
        compile_source_to_wasm(one_cell_i64_array)

    i64_array = AssemblyProgram(
        (
            AssemblyFunction(
                "main",
                AssemblyType.I64,
                (),
                ((0, AssemblyType.I64),),
                (
                    AssemblyBlock(
                        "entry",
                        (
                            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
                            AssemblyInstruction(AssemblyOpcode.TRET, (0,)),
                        ),
                    ),
                ),
                (AssemblyMemoryObject(0, AssemblyType.I64, 2, True),),
            ),
        )
    )
    with pytest.raises(WasmUnsupportedType, match="fixed arrays support trit and tryte"):
        compile_assembly_to_wasm(i64_array)

    oversized = AssemblyProgram(
        (
            AssemblyFunction(
                "main",
                AssemblyType.TRYTE,
                (),
                ((0, AssemblyType.TRYTE),),
                (
                    AssemblyBlock(
                        "entry",
                        (
                            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
                            AssemblyInstruction(AssemblyOpcode.TRET, (0,)),
                        ),
                    ),
                ),
                tuple(
                    AssemblyMemoryObject(index, AssemblyType.TRYTE, 365, True)
                    for index in range(3)
                ),
            ),
        )
    )
    with pytest.raises(EmulatorError, match="6570 logical trits.*6561"):
        compile_assembly_to_wasm(oversized)


@pytest.mark.s3_contract
def test_fixed_array_physical_memory_capacity_failure_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = AssemblyProgram(
        (
            AssemblyFunction(
                "main",
                AssemblyType.TRYTE,
                (),
                ((0, AssemblyType.TRYTE),),
                (
                    AssemblyBlock(
                        "entry",
                        (
                            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
                            AssemblyInstruction(AssemblyOpcode.TRET, (0,)),
                        ),
                    ),
                ),
                (AssemblyMemoryObject(0, AssemblyType.TRYTE, 2, True),),
            ),
        )
    )
    monkeypatch.setattr(wasm_core_backend, "_WASM32_MAX_PAGES", 0)
    with pytest.raises(WasmUnsupportedType, match="exceeding wasm32"):
        compile_assembly_to_wasm(program)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
@pytest.mark.parametrize(
    ("fixture", "expected"),
    (
        ("aggregate_copy_call", 10),
        ("aggregate_copy_by_value", 3),
        ("aggregate_argument_groups", 30),
        ("aggregate_nested_transform", 24),
        ("aggregate_control_flow", 24),
        ("aggregate_dispatcher_result", 11),
        ("aggregate_ignored_result", 5),
        ("aggregate_parameter_access", 8),
        ("aggregate_trit_values", 10),
    ),
)
def test_source_aggregate_calls_match_ir_assembly_and_real_wasm(
    fixture: str,
    expected: int,
) -> None:
    source = _source(fixture)
    for optimization in ("O0", "O1"):
        compilation = compile_source(source, optimization=optimization)
        assert compilation.ir is not None and compilation.assembly is not None
        ir_value = execute_ir(compilation.ir)
        assembly_value = Emulator().execute(compilation.assembly)
        artifact = compile_source_to_wasm(source, optimization=optimization)
        runtime = _run_node(artifact.module_bytes, "main", [[]])[0]

        assert ir_value == assembly_value == int(runtime["value"]) == expected
        assert any(
            function.result_width > 1 or len(function.parameters) > 1
            for function in compilation.assembly.functions
        )
        assert runtime["exhausted"] == 0
        if fixture == "aggregate_nested_transform":
            assert next(item for item in artifact.analyses if item.name == "transform").lowering == "native-natural-loop"
        if fixture == "aggregate_dispatcher_result":
            assert next(item for item in artifact.analyses if item.name == "select").lowering == "dispatcher"


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_m38_simple_point_record_crosses_source_ir_assembly_and_wasm() -> None:
    source = (
        "record Point:\n"
        "    x: tryte\n"
        "    y: tryte\n"
        "fn translate(point: Point) -> Point:\n"
        "    return Point(x=point.x + 2, y=point.y + 3)\n"
        "fn main() -> tryte:\n"
        "    point: Point = Point(x=4, y=5)\n"
        "    result: Point = translate(point)\n"
        "    return result.x + result.y\n"
    )
    for optimization in ("O0", "O1"):
        compilation = compile_source(source, optimization=optimization)
        artifact = compile_source_to_wasm(source, optimization=optimization)
        assert execute_ir(compilation.ir) == Emulator().execute(compilation.assembly) == 14
        runtime = _run_node(artifact.module_bytes, "main", [[]])[0]
        assert runtime["value"] == "14"
        assert runtime["exhausted"] == 0


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_m38_imported_record_and_enum_groups_execute_in_wasm() -> None:
    sources = {
        "main.s3": (
            "module main\n"
            "from models import Point\n"
            "from models import Result\n"
            "from consumer import change\n"
            "from consumer import score\n"
            "fn main() -> tryte:\n"
            "    point: Point = Point(x=4, y=5)\n"
            "    result: Result = change(point)\n"
            "    return score(result)\n"
        ),
        "models.s3": (
            "module models\n"
            "export record Point:\n"
            "    x: tryte\n"
            "    y: tryte\n"
            "export enum Result:\n"
            "    Rejected(code: tryte)\n"
            "    Ok(point: Point)\n"
            "export fn translate(point: Point) -> Point:\n"
            "    return Point(x=point.x + 2, y=point.y + 3)\n"
        ),
        "consumer.s3": (
            "module consumer\n"
            "from models import Point\n"
            "from models import Result\n"
            "from models import translate\n"
            "export fn change(point: Point) -> Result:\n"
            "    return Result.Ok(point=translate(point))\n"
            "export fn score(result: Result) -> tryte:\n"
            "    match result:\n"
            "        Result.Rejected(code):\n"
            "            return 0 - code\n"
            "        Result.Ok(point):\n"
            "            return point.x + point.y\n"
        ),
    }
    for optimization in ("O0", "O1"):
        compilation = compile_sources(sources, optimization=optimization)
        assert compilation.ir is not None and compilation.assembly is not None
        assert execute_ir(compilation.ir) == Emulator().execute(compilation.assembly) == 14
        artifact = compile_assembly_to_wasm(
            compilation.assembly,
            source_bytes="\n".join(sources.values()).encode("utf-8"),
        )
        runtime = _run_node_value_calls(
            artifact.module_bytes,
            (
                ("__s3mod_consumer__change", [4, 5]),
                ("__s3mod_consumer__score", [1, 6, 8]),
                ("main", []),
            ),
        )
        assert runtime["valid"] is True
        assert runtime["imports"] == 0
        assert runtime["memoryExports"] == 0
        assert [call["values"] for call in runtime["calls"]] == [
            ["1", "6", "8"],
            ["14"],
            ["14"],
        ]


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_m38_nominal_composites_packet_processor_execute_in_real_wasm_o0_o1() -> None:
    source = _source("m38_packet_processor")
    result_calls = (
        ("process_packet", [1, 7, 3, 1, 2, 3, 0, 6]),
        ("process_packet", [1, 8, 0, 3, 3, 3, 3, 0]),
        ("process_packet", [1, 9, 2, 1, 7, 0, 0, 8]),
        ("process_packet", [1, 10, 2, 1, 2, 0, 0, 0]),
        ("process_packet", [1, 11, -1, 1, 0, 0, 0, 1]),
        ("process_packet", [1, 12, 5, 1, 2, 3, 0, 6]),
        ("process_packet", [1, 13, 4, 0, 1, 2, 3, 6]),
        ("process_packet", [1, 14, 1, -364, 0, 0, 0, 0]),
        ("process_packet", [1, 15, 1, 364, 0, 0, 0, 0]),
        ("make_signal", [-1]),
        ("inspect_result", [3, 1, 7, 3, 2, 3, 4, 0, 9, 6]),
        ("inspect_result", [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("inspect_result", [1, -1, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("inspect_result", [2, 1, 2, 9, 0, 0, 0, 0, 0, 0]),
        ("discard_packet_result", [1, 13, 4, 0, 1, 2, 3, 6]),
    )
    expected_values = (
        [3, 1, 7, 3, 2, 3, 4, 0, 9, 6],
        [0] * 10,
        [2, 1, 2, 9, 0, 0, 0, 0, 0, 0],
        [2, 1, 3, 10, 0, 0, 0, 0, 0, 0],
        [2, 1, 1, 11, 0, 0, 0, 0, 0, 0],
        [2, 1, 1, 12, 0, 0, 0, 0, 0, 0],
        [3, 1, 13, 4, 1, 2, 3, 4, 10, 6],
        [2, 1, 2, 14, 0, 0, 0, 0, 0, 0],
        [2, 1, 2, 15, 0, 0, 0, 0, 0, 0],
        [1, -1, 0, 0, 0, 0, 0, 0, 0, 0],
        [25],
        [70],
        [-1],
        [-12],
        [13],
    )

    for optimization in ("O0", "O1"):
        compilation = compile_source(source, optimization=optimization)
        assert compilation.ir is not None and compilation.assembly is not None
        assert execute_ir(compilation.ir) == Emulator().execute(compilation.assembly) == 85

        layouts = {
            name: compilation.semantic_model.fixed_value_layout(
                ast.NominalType(name, compilation.ast.location)
            )
            for name in ("Meta", "Packet", "PacketError", "PacketResult")
        }
        assert all(
            layout.kind is ValueLayoutKind.RECORD
            for name, layout in layouts.items()
            if name != "PacketResult"
        )
        assert [(cell.path, cell.type_name.value) for cell in layouts["Packet"].cells] == [
            (("meta", "packet_source"), "trit"),
            (("meta", "id"), "tryte"),
            (("length",), "tryte"),
            (("data", "index0"), "tryte"),
            (("data", "index1"), "tryte"),
            (("data", "index2"), "tryte"),
            (("data", "index3"), "tryte"),
            (("checksum",), "tryte"),
        ]
        assert [(cell.path, cell.type_name.value) for cell in layouts["PacketError"].cells] == [
            (("packet_source",), "trit"),
            (("code",), "tryte"),
            (("packet_id",), "tryte"),
        ]
        enum_layout = layouts["PacketResult"]
        assert enum_layout.kind is ValueLayoutKind.ENUM
        assert [(cell.path, cell.type_name.value) for cell in enum_layout.cells] == [
            (("tag",), "tryte"),
            (("payload", "cell0"), "trit"),
            *(((("payload", f"cell{index}"), "tryte") for index in range(1, 9))),
        ]
        variants = compilation.semantic_model.enum_layout("PacketResult").variants
        assert [
            (variant.name, variant.discriminant, len(variant.payload_leaves))
            for variant in variants
        ] == [
            ("Empty", 0, 0),
            ("Signal", 1, 1),
            ("Rejected", 2, 3),
            ("Ok", 3, 9),
        ]
        assert (
            compilation.semantic_model.enum_layout(
                "PacketResult"
            ).inactive_slot_policy
            == "zero-equivalent scalar cells"
        )

        discarded = next(
            function
            for function in compilation.assembly.functions
            if function.name == "discard_packet_result"
        )
        discarded_calls = [
            instruction
            for instruction in discarded.instructions
            if instruction.opcode is AssemblyOpcode.TCALL
        ]
        assert len(discarded_calls) == 1
        assert discarded_calls[0].callee == "process_packet"
        assert discarded_calls[0].result_width == 0
        discarded_ir = next(
            function
            for function in compilation.ir.functions
            if function.name == "discard_packet_result"
        )
        discarded_ir_calls = [
            instruction
            for instruction in discarded_ir.instructions
            if instruction.callee == "process_packet"
        ]
        assert len(discarded_ir_calls) == 1
        assert discarded_ir_calls[0].results == ()

        artifact = compile_source_to_wasm(source, optimization=optimization)
        runtime = _run_node_value_calls(artifact.module_bytes, list(result_calls))
        assert runtime["valid"] is True
        assert runtime["imports"] == 0
        assert runtime["memoryExports"] == 0
        assert [
            [int(value) for value in call["values"]]
            for call in runtime["calls"]
        ] == list(expected_values)
        assert all(call["exhausted"] == 0 for call in runtime["calls"])
        processor_analysis = next(
            item for item in artifact.analyses if item.name == "process_packet"
        )
        assert processor_analysis.lowering == "dispatcher"

        bounds = _run_node_value_calls(
            artifact.module_bytes,
            (
                ("read_packet_data", [1, 7, 3, 1, 2, 3, 0, 6, 2]),
                ("read_packet_data", [1, 7, 3, 1, 2, 3, 0, 6, 0]),
                ("read_packet_data", [1, 7, 3, 1, 2, 3, 0, 6, -1]),
                ("read_packet_data", [1, 7, 3, 1, 2, 3, 0, 6, 4]),
                ("read_packet_data", [1, 7, 3, 1, 2, 3, 0, 6, 2]),
            ),
        )
        bound_calls = bounds["calls"]
        assert bound_calls[0]["values"] == ["3"]
        assert bound_calls[1]["values"] == ["1"]
        assert bound_calls[2]["trap"] == bound_calls[3]["trap"] == "RuntimeError"
        assert bound_calls[2]["exhausted"] == bound_calls[3]["exhausted"] == 0
        assert bound_calls[4]["values"] == ["3"]

        rebuilt = compile_source_to_wasm(source, optimization=optimization)
        assert rebuilt.module_sha256 == artifact.module_sha256

        measured = Emulator(enable_metrics=True)
        assert measured.execute(compilation.assembly) == 85
        assert measured.metrics is not None
        fuel = measured.metrics.executed_s3_opcodes
        exact = compile_source_to_wasm(
            source, optimization=optimization, instruction_limit=fuel
        )
        exact_result = _run_node(exact.module_bytes, "main", [[]], fuel=fuel)[0]
        short_result = _run_node(exact.module_bytes, "main", [[]], fuel=fuel - 1)[0]
        assert exact_result["value"] == "85"
        assert exact_result["remaining"] == "0"
        assert exact_result["exhausted"] == 0
        assert short_result["trap"] == "RuntimeError"
        assert short_result["exhausted"] == 1


@pytest.mark.s3_contract
def test_m38_nominal_types_with_identical_layout_keep_distinct_identity() -> None:
    source = (
        "record PacketId:\n"
        "    value: tryte\n"
        "record Checksum:\n"
        "    value: tryte\n"
        "fn read_id(value: PacketId) -> tryte:\n"
        "    return value.value\n"
        "fn main() -> tryte:\n"
        "    return read_id(Checksum(value=7))\n"
    )
    with pytest.raises(
        SemanticError, match="nominal literal 'Checksum'.*expected PacketId"
    ):
        compile_source(source)


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_m38_tryte_overflow_traps_consistently_and_instance_recovers() -> None:
    source = (
        "fn add(left: tryte, right: tryte) -> tryte:\n"
        "    return left + right\n"
        "fn main() -> tryte:\n"
        "    return add(364, 364)\n"
    )
    for optimization in ("O0", "O1"):
        compilation = compile_source(source, optimization=optimization)
        assert compilation.ir is not None and compilation.assembly is not None
        with pytest.raises(TernaryRangeError, match="tryte overflow"):
            execute_ir(compilation.ir)
        with pytest.raises(AssemblyVerifierError, match="tryte overflow"):
            Emulator().execute(compilation.assembly)

        artifact = compile_source_to_wasm(source, optimization=optimization)
        runtime = _run_node_value_calls(
            artifact.module_bytes,
            (("add", [364, 364]), ("add", [-364, -364]), ("add", [4, 5])),
        )
        calls = runtime["calls"]
        assert calls[0]["trap"] == calls[1]["trap"] == "RuntimeError"
        assert calls[0]["exhausted"] == calls[1]["exhausted"] == 0
        assert calls[2]["values"] == ["9"]


def test_multivalue_results_preserve_order_on_repeated_runtime_calls() -> None:
    source = _source("aggregate_copy_call")
    artifact = compile_source_to_wasm(source)
    runtime = _run_node_value_calls(
        artifact.module_bytes,
        (("copy", [4, 5, 6]), ("copy", [6, 5, 4])),
    )

    assert runtime["valid"] is True
    assert runtime["imports"] == 0
    assert runtime["memoryExports"] == 0
    calls = runtime["calls"]
    assert [call["values"] for call in calls] == [
        ["4", "5", "6"],
        ["6", "5", "4"],
    ]
    assert all(call["exhausted"] == 0 for call in calls)


def test_dispatcher_and_loop_return_ordered_array_values() -> None:
    dispatcher = compile_source_to_wasm(_source("aggregate_dispatcher_result"))
    branch_results = _run_node_value_calls(
        dispatcher.module_bytes,
        (
            ("select", [-1, 3, 8]),
            ("select", [0, 3, 8]),
            ("select", [1, 3, 8]),
        ),
    )
    assert [call["values"] for call in branch_results["calls"]] == [
        ["4", "9"],
        ["8", "3"],
        ["3", "8"],
    ]

    nested = compile_source_to_wasm(_source("aggregate_nested_transform"))
    loop_results = _run_node_value_calls(
        nested.module_bytes,
        (
            ("transform", [1, 2, 3, 2]),
            ("transform", [10, 11, 12, -2]),
        ),
    )
    assert [call["values"] for call in loop_results["calls"]] == [
        ["3", "4", "5"],
        ["8", "9", "10"],
    ]


def test_array_parameter_bounds_trap_and_next_call_reinitializes_the_frame() -> None:
    artifact = compile_source_to_wasm(_source("aggregate_parameter_access"))
    runtime = _run_node_value_calls(
        artifact.module_bytes,
        (
            ("read", [3, 8, 1]),
            ("read", [3, 8, -1]),
            ("read", [3, 8, 2]),
            ("read", [3, 8, 0]),
        ),
    )

    assert runtime["valid"] is True
    assert runtime["imports"] == 0
    assert runtime["memoryExports"] == 0
    calls = runtime["calls"]
    assert calls[0]["values"] == ["8"]
    assert calls[1]["trap"] == calls[2]["trap"] == "RuntimeError"
    assert calls[1]["exhausted"] == calls[2]["exhausted"] == 0
    assert calls[3]["values"] == ["3"]


@pytest.mark.s3_contract
@pytest.mark.s3_differential
def test_wasm_multivalue_signatures_scale_to_the_fixed_array_limit() -> None:
    widths = (1, 2, 3, 8, 16, 64, 128, 365)
    declarations = [
        f"fn identity_{width}(values: tryte[{width}]) -> tryte[{width}]:\n"
        "    return values"
        for width in widths
    ]
    source = "\n\n".join(
        (*declarations, "fn main() -> tryte:\n    return 0", "")
    )
    compilation = compile_source(source)
    assert compilation.assembly is not None
    artifact = compile_source_to_wasm(source)
    calls = [
        (
            f"identity_{width}",
            [((index * 13) % 729) - 364 for index in range(width)],
        )
        for width in widths
    ]
    runtime = _run_node_value_calls(artifact.module_bytes, calls)

    assert runtime["valid"] is True
    assert runtime["imports"] == 0
    assert runtime["memoryExports"] == 0
    assembly_functions = {
        function.name: function for function in compilation.assembly.functions
    }
    for width, (_, expected), call in zip(
        widths, calls, runtime["calls"], strict=True
    ):
        function = assembly_functions[f"identity_{width}"]
        assert len(function.parameters) == width
        assert function.result_width == width
        assert call["values"] == [str(value) for value in expected]
    rebuilt = compile_source_to_wasm(source)
    assert rebuilt.module_sha256 == artifact.module_sha256


def test_discarded_multivalue_tcall_executes_once_and_keeps_fuel_parity() -> None:
    program = AssemblyProgram(
        (
            AssemblyFunction(
                "produce",
                AssemblyType.TRYTE,
                (),
                ((0, AssemblyType.TRYTE), (1, AssemblyType.TRIT)),
                (
                    AssemblyBlock(
                        "entry",
                        (
                            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=7),
                            AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=-1),
                            AssemblyInstruction(AssemblyOpcode.TRET, (0, 1)),
                        ),
                    ),
                ),
                result_types=(AssemblyType.TRYTE, AssemblyType.TRIT),
            ),
            AssemblyFunction(
                "main",
                AssemblyType.TRYTE,
                (),
                ((0, AssemblyType.TRYTE),),
                (
                    AssemblyBlock(
                        "entry",
                        (
                            AssemblyInstruction(
                                AssemblyOpcode.TCALL,
                                (),
                                callee="produce",
                                result_width=0,
                            ),
                            AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=3),
                            AssemblyInstruction(AssemblyOpcode.TRET, (0,)),
                        ),
                    ),
                ),
            ),
        )
    )
    emulator = Emulator(enable_metrics=True)
    assert emulator.execute(program) == 3
    assert emulator.metrics is not None
    assert emulator.metrics.function_call_count == 1
    exact_fuel = emulator.metrics.executed_s3_opcodes
    assert exact_fuel == 6

    artifact = compile_assembly_to_wasm(program, instruction_limit=exact_fuel)
    exact = _run_node(artifact.module_bytes, "main", [[]], fuel=exact_fuel)[0]
    short = _run_node(artifact.module_bytes, "main", [[]], fuel=exact_fuel - 1)[0]
    assert exact["value"] == "3"
    assert exact["remaining"] == "0"
    assert exact["exhausted"] == 0
    assert short["trap"] == "RuntimeError"
    assert short["exhausted"] == 1
