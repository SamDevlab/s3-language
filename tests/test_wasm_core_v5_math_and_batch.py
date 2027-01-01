"""Tests for V5 wasm_core checked TMUL/TDIV, s3_reset_fuel, and BatchBufferABI."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from labs.wasm.backends.wasm_core import (
    BatchBufferABI,
    WasmCoreError,
    WasmUnsupportedType,
    compile_source_to_wasm,
    pack_batch_cells,
    unpack_batch_cells,
)
from bootstrap.s3.emulator import Emulator
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.numeric import I64_MAX, I64_MIN
from bootstrap.s3.pipeline import compile_source

NODE_EXECUTABLE = shutil.which("node") or (
    "/usr/local/bin/node" if Path("/usr/local/bin/node").exists() else None
)
if NODE_EXECUTABLE is None:
    pytest.skip("node executable not found", allow_module_level=True)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ELITE_LAB_S3_DIR = _REPO_ROOT.parent / "s3-external-lab" / "s3"


def _run_node(script: str, payload: dict) -> dict:
    assert NODE_EXECUTABLE is not None
    proc = subprocess.run(
        [NODE_EXECUTABLE, "-e", script],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    return json.loads(proc.stdout)


def test_tmul_and_tdiv_match_s3_emulators_and_trap_on_overflow_or_zero() -> None:
    source = """fn mul_div(a: i64, b: i64, c: i64) -> i64:
    return (a * b) / c

fn mul_only(a: i64, b: i64) -> i64:
    return a * b

fn div_only(a: i64, b: i64) -> i64:
    return a / b

fn main() -> i64:
    return mul_div(-1000000, 42, 7)
"""
    compilation = compile_source(source, optimization="O1")
    assert compilation.ir is not None and compilation.assembly is not None
    assert execute_ir(compilation.ir) == Emulator().execute(compilation.assembly) == -6000000
    artifact = compile_source_to_wasm(source, optimization="O1")
    assert "TMUL" in artifact.supported_opcodes
    assert "TDIV" in artifact.supported_opcodes

    valid_mul_cases = [
        (0, 0),
        (0, I64_MIN),
        (I64_MIN, 0),
        (1, I64_MIN),
        (I64_MIN, 1),
        (1, I64_MAX),
        (-7, 9),
        (-9, -7),
        (1_000_000_000, 3_000_000_000),
        (-1_000_000_000, 3_000_000_000),
        (1 << 31, (1 << 32) - 1),
        (-(1 << 32), 1 << 31),  # exact I64_MIN (-2^63), valid
    ]
    trap_mul_cases = [
        (I64_MIN, -1),
        (-1, I64_MIN),
        (I64_MAX, 2),
        (I64_MIN, 2),
        (1 << 32, 1 << 31),        # +2^63 (overflows I64_MAX)
        (-(1 << 32), -(1 << 31)),  # +2^63 (overflows I64_MAX)
        (-(1 << 32) - 1, 1 << 31),
    ]
    valid_div_cases = [
        (-7, 2),   # trunc toward zero == -3
        (7, -2),   # trunc toward zero == -3
        (-7, -2),  # 3
        (0, -9),
        (I64_MIN, 2),
        (I64_MIN, -2),
        (I64_MAX, -1),
    ]
    trap_div_cases = [
        (10, 0),
        (0, 0),
        (I64_MIN, -1),
    ]

    from bootstrap.s3.ir_emulator import IRExecutionError
    from bootstrap.s3.numeric import NumericError

    for a, b in valid_mul_cases:
        execute_ir(compilation.ir, "mul_only", arguments=(a, b))
    for a, b in trap_mul_cases:
        with pytest.raises((IRExecutionError, NumericError)):
            execute_ir(compilation.ir, "mul_only", arguments=(a, b))

    for a, b in valid_div_cases:
        execute_ir(compilation.ir, "div_only", arguments=(a, b))
    for a, b in trap_div_cases:
        with pytest.raises((IRExecutionError, NumericError)):
            execute_ir(compilation.ir, "div_only", arguments=(a, b))

    script = """
const payload = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const bytes = Buffer.from(payload.wasmHex, 'hex');
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  function run(fn, args) {
    e.s3_reset_fuel();
    try {
      const value = e[fn](...args.map(BigInt));
      return { ok: true, value: value.toString() };
    } catch (err) {
      return { ok: false, error: String(err && err.message || err) };
    }
  }
  const out = {
    mulValid: payload.mulValid.map(([a, b]) => run('mul_only', [a, b])),
    mulTrap: payload.mulTrap.map(([a, b]) => run('mul_only', [a, b])),
    divValid: payload.divValid.map(([a, b]) => run('div_only', [a, b])),
    divTrap: payload.divTrap.map(([a, b]) => run('div_only', [a, b])),
    combined: run('mul_div', ['-1000000', '42', '7']),
  };
  process.stdout.write(JSON.stringify(out));
})();
"""
    res = _run_node(
        script,
        {
            "wasmHex": artifact.module_bytes.hex(),
            "mulValid": [[str(a), str(b)] for a, b in valid_mul_cases],
            "mulTrap": [[str(a), str(b)] for a, b in trap_mul_cases],
            "divValid": [[str(a), str(b)] for a, b in valid_div_cases],
            "divTrap": [[str(a), str(b)] for a, b in trap_div_cases],
        },
    )
    for (a, b), got in zip(valid_mul_cases, res["mulValid"], strict=True):
        assert got["ok"] is True
        assert int(got["value"]) == execute_ir(compilation.ir, "mul_only", arguments=(a, b))
    for got in res["mulTrap"]:
        assert got["ok"] is False
    for (a, b), got in zip(valid_div_cases, res["divValid"], strict=True):
        assert got["ok"] is True
        assert int(got["value"]) == execute_ir(compilation.ir, "div_only", arguments=(a, b))
    for got in res["divTrap"]:
        assert got["ok"] is False
    assert res["combined"] == {"ok": True, "value": "-6000000"}


def test_reset_fuel_and_batch_buffer_abi_i32_and_combined_fixed() -> None:
    source = """record Pair:
    a: tryte
    b: tryte

fn step_pair(a: tryte, b: tryte) -> Pair:
    return Pair(a=a + b, b=a - b)

fn main() -> tryte:
    return 0
"""
    artifact = compile_source_to_wasm(
        source,
        optimization="O1",
        instruction_limit=200,
        fixed_buffer_function="step_pair",
        fixed_buffer_encoding="i32",
        batch_buffer_function="step_pair",
        batch_buffer_encoding="i32",
        max_batch_size=16,
    )
    fixed_abi = artifact.fixed_buffer_abi
    batch_abi = artifact.batch_buffer_abi
    assert fixed_abi is not None and isinstance(batch_abi, BatchBufferABI)
    assert fixed_abi.output_offset + fixed_abi.output_bytes <= batch_abi.input_offset
    assert batch_abi.input_offset + 16 * batch_abi.input_stride_bytes <= batch_abi.output_offset

    inputs = [1, 2, -3, 4, 10, -3]
    packed_in = pack_batch_cells(batch_abi, inputs)

    script = """
const payload = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const bytes = Buffer.from(payload.wasmHex, 'hex');
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  const memBytes = new Uint8Array(e.memory.buffer);
  const view = new Int32Array(e.memory.buffer);

  // Run fixed buffer first
  view[payload.fixed.inOff >> 2] = 5;
  view[(payload.fixed.inOff >> 2) + 1] = -2;
  const fixedStatus = e[payload.fixed.export]();
  const fixedOut = [view[payload.fixed.outOff >> 2], view[(payload.fixed.outOff >> 2) + 1]];

  // Write batch inputs & execute batch
  memBytes.set(Buffer.from(payload.packedHex, 'hex'), payload.batch.inOff);
  e.s3_reset_fuel();
  const statusOk = e[payload.batch.export](3);
  const outBytes = Buffer.from(
    memBytes.slice(payload.batch.outOff, payload.batch.outOff + 3 * payload.batch.outStrideBytes)
  ).toString('hex');

  // Test invalid count
  const statusNeg = e[payload.batch.export](-1);
  const statusOver = e[payload.batch.export](payload.batch.maxBatch + 1);
  const statusZero = e[payload.batch.export](0);

  // Test invalid tryte preserves previous output buffer bytes
  const prevFirst = view[payload.batch.outOff >> 2];
  view[payload.batch.inOff >> 2] = 999; // outside tryte [-13, 13]
  view[(payload.batch.inOff >> 2) + 1] = 1;
  const statusBadIn = e[payload.batch.export](2);
  const afterFirst = view[payload.batch.outOff >> 2];

  // Restore valid input before testing fuel exhaustion mid-execution
  memBytes.set(Buffer.from(payload.packedHex, 'hex'), payload.batch.inOff);
  e.s3_set_fuel(1n);
  let fuelTrapped = false;
  try {
    e[payload.batch.export](3);
  } catch (_) {
    fuelTrapped = e.s3_instruction_limit_exhausted() === 1;
  }
  e.s3_reset_fuel();
  const recoveredRemaining = e.s3_remaining_fuel().toString();

  process.stdout.write(JSON.stringify({
    fixedStatus, fixedOut, statusOk, outBytes,
    statusNeg, statusOver, statusZero,
    statusBadIn, preservedOnBadIn: prevFirst === afterFirst,
    fuelTrapped, recoveredRemaining,
    afterClearExhausted: e.s3_instruction_limit_exhausted(),
  }));
})();
"""
    res = _run_node(
        script,
        {
            "wasmHex": artifact.module_bytes.hex(),
            "packedHex": packed_in.hex(),
            "fixed": {
                "export": fixed_abi.export_name,
                "inOff": fixed_abi.input_offset,
                "outOff": fixed_abi.output_offset,
            },
            "batch": {
                "export": batch_abi.export_name,
                "inOff": batch_abi.input_offset,
                "outOff": batch_abi.output_offset,
                "outStrideBytes": batch_abi.output_stride_bytes,
                "maxBatch": batch_abi.max_batch_size,
            },
        },
    )
    assert res["fixedStatus"] == 0
    assert res["fixedOut"] == [3, 7]
    assert res["statusOk"] == 0
    assert unpack_batch_cells(batch_abi, bytes.fromhex(res["outBytes"])) == (
        3, -1, 1, -7, 7, 13
    )
    assert res["statusNeg"] == batch_abi.invalid_count_status
    assert res["statusOver"] == batch_abi.invalid_count_status
    assert res["statusZero"] == 0
    assert res["statusBadIn"] == batch_abi.invalid_input_status
    assert res["preservedOnBadIn"] is True
    assert res["fuelTrapped"] is True
    assert res["recoveredRemaining"] == "200"
    assert res["afterClearExhausted"] == 0


def test_batch_buffer_i32_rejects_i64_signatures() -> None:
    source = """fn id64(x: i64) -> i64:
    return x

fn main() -> tryte:
    return 0
"""
    with pytest.raises(WasmUnsupportedType, match="only trit and tryte"):
        compile_source_to_wasm(
            source,
            batch_buffer_function="id64",
            batch_buffer_encoding="i32",
        )
    with pytest.raises(WasmCoreError, match="does not exist"):
        compile_source_to_wasm(source, batch_buffer_function="missing_fn")


@pytest.mark.skipif(
    not _ELITE_LAB_S3_DIR.exists(),
    reason="s3-external-lab sibling repo not present",
)
def test_compile_and_execute_doom_m55_m48_m50_with_batch_abi() -> None:
    # 1. DOOM M55 line trace with Op.TMUL + BatchBufferABI (fits in 1 Wasm page!)
    m55_source = (_ELITE_LAB_S3_DIR / "doom_line_trace_m55.s3").read_text(encoding="utf-8")
    m55_artifact = compile_source_to_wasm(
        m55_source,
        optimization="O1",
        instruction_limit=50_000_000,
        batch_buffer_function="m55_intersection",
        batch_buffer_encoding="i64",
        max_batch_size=256,
    )
    m55_abi = m55_artifact.batch_buffer_abi
    assert m55_abi is not None
    assert m55_artifact.wasm_memory_pages == 1

    # Segment (0, 0) -> (100, 0) against wall line (50, -50) -> (50, 50)
    # Intersects cleanly at t = 1/2 (hit=1, num=5000? Let's compare batch vs scalar export!)
    m55_cases = [
        0, 0, 100, 0, 50, -50, 50, 50,
        0, 0, 100, 0, 200, -50, 200, 50,  # miss
        10, 20, 110, 70, 60, -20, 60, 120,
    ]
    m55_packed = pack_batch_cells(m55_abi, m55_cases)

    # 2. DOOM M48 monster chase with i32 fixed + batch buffers
    m48_source = (_ELITE_LAB_S3_DIR / "doom_simulation_m48.s3").read_text(encoding="utf-8")
    m48_artifact = compile_source_to_wasm(
        m48_source,
        optimization="O1",
        instruction_limit=50_000_000,
        fixed_buffer_function="doom_monster_chase_decision_m48_source_v1",
        fixed_buffer_encoding="i32",
        batch_buffer_function="doom_monster_chase_decision_m48_source_v1",
        batch_buffer_encoding="i32",
        max_batch_size=256,
    )
    assert m48_artifact.wasm_memory_pages == 1
    assert m48_artifact.fixed_buffer_abi is not None
    assert m48_artifact.batch_buffer_abi is not None

    # 3. DOOM M50 multi-function acquisition + attack plan in single module
    m50_source = (_ELITE_LAB_S3_DIR / "doom_simulation_m50.s3").read_text(encoding="utf-8")
    m50_artifact = compile_source_to_wasm(
        m50_source,
        optimization="O1",
        instruction_limit=50_000_000,
        fixed_buffer_functions=(
            "doom_monster_acquisition_decision_m50_source_v1",
            "doom_monster_attack_plan_m50_source_v1",
        ),
        fixed_buffer_encoding="i64",
        batch_buffer_functions=(
            "doom_monster_acquisition_decision_m50_source_v1",
            "doom_monster_attack_plan_m50_source_v1",
        ),
        batch_buffer_encoding="i64",
        max_batch_size=128,
    )
    assert len(m50_artifact.fixed_buffer_abis) == 2
    assert len(m50_artifact.batch_buffer_abis) == 2
    assert m50_artifact.wasm_memory_pages == 1

    script = """
const payload = JSON.parse(require('fs').readFileSync(0, 'utf8'));
async function load(hex) {
  const { instance } = await WebAssembly.instantiate(Buffer.from(hex, 'hex'));
  return instance.exports;
}
(async () => {
  const m55 = await load(payload.m55Hex);
  const m55Mem = new Uint8Array(m55.memory.buffer);
  const m55Buf = Buffer.from(payload.m55PackedHex, 'hex');
  m55Mem.set(m55Buf, payload.m55Abi.inOff);
  m55.s3_reset_fuel();
  const m55Status = m55[payload.m55Abi.export](3);
  const m55OutView = new BigInt64Array(
    m55.memory.buffer,
    payload.m55Abi.outOff,
    3 * payload.m55Abi.outCells
  );
  const m55Batch = Array.from(m55OutView, x => x.toString());
  const m55Scalar = [];
  for (let i = 0; i < 3; i++) {
    const args = [];
    for (let j = 0; j < 8; j++) args.push(BigInt(payload.m55Cases[i * 8 + j]));
    m55Scalar.push(...m55.m55_intersection(...args).map(x => x.toString()));
  }

  const m48 = await load(payload.m48Hex);
  const m48In = new Array(payload.m48Abi.inCells).fill(0);
  m48In[2] = 1; // monster_type
  m48In[3] = 2; // reactiontime
  m48In[11] = 1; // move_success
  const m48FixedView = new Int32Array(m48.memory.buffer);
  for (let i = 0; i < m48In.length; i++) {
    m48FixedView[(payload.m48Abi.inOff >> 2) + i] = m48In[i];
  }
  const m48Status = m48[payload.m48Abi.export]();
  const m48Fixed = [];
  for (let i = 0; i < payload.m48Abi.outCells; i++) {
    m48Fixed.push(m48FixedView[(payload.m48Abi.outOff >> 2) + i]);
  }
  const m48Scalar = m48.doom_monster_chase_decision_m48_source_v1(...m48In.map(BigInt)).map(Number);

  const m50 = await load(payload.m50Hex);
  const m50AcqIn = payload.m50AcqVals;
  const m50ScalarAcq = m50.doom_monster_acquisition_decision_m50_source_v1(...m50AcqIn.map(BigInt)).map(Number);
  const m50View = new BigInt64Array(m50.memory.buffer);
  const acqInIdx = payload.m50AcqAbi.inOff >> 3;
  for (let i = 0; i < m50AcqIn.length; i++) m50View[acqInIdx + i] = BigInt(m50AcqIn[i]);
  const m50AcqStatus = m50[payload.m50AcqAbi.export]();
  const acqOutIdx = payload.m50AcqAbi.outOff >> 3;
  const m50FixedAcq = [];
  for (let i = 0; i < payload.m50AcqAbi.outCells; i++) m50FixedAcq.push(Number(m50View[acqOutIdx + i]));

  const m50AtkIn = payload.m50AtkVals;
  const m50ScalarAtk = m50.doom_monster_attack_plan_m50_source_v1(...m50AtkIn.map(BigInt)).map(x => x.toString());
  const atkInIdx = payload.m50AtkAbi.inOff >> 3;
  for (let i = 0; i < m50AtkIn.length; i++) m50View[atkInIdx + i] = BigInt(m50AtkIn[i]);
  const m50AtkStatus = m50[payload.m50AtkAbi.export]();
  const atkOutIdx = payload.m50AtkAbi.outOff >> 3;
  const m50FixedAtk = [];
  for (let i = 0; i < payload.m50AtkAbi.outCells; i++) m50FixedAtk.push(m50View[atkOutIdx + i].toString());

  process.stdout.write(JSON.stringify({
    m55Status, m55Batch, m55Scalar,
    m48Status, m48Fixed, m48Scalar,
    m50AcqStatus, m50FixedAcq, m50ScalarAcq,
    m50AtkStatus, m50FixedAtk, m50ScalarAtk,
  }));
})();
"""
    acq_abi = m50_artifact.fixed_buffer_abis[0]
    atk_abi = m50_artifact.fixed_buffer_abis[1]
    acq_vals = [0] * acq_abi.input_cells
    acq_vals[2] = 1  # state / visibility etc.
    atk_vals = [0] * atk_abi.input_cells
    atk_vals[2] = 2
    atk_vals[3] = 2
    atk_vals[5] = 1
    atk_vals[6] = 1
    atk_vals[7] = 1
    atk_vals[8] = 1
    out = _run_node(
        script,
        {
            "m55Hex": m55_artifact.module_bytes.hex(),
            "m55PackedHex": m55_packed.hex(),
            "m55Cases": m55_cases,
            "m55Abi": {
                "export": m55_abi.export_name,
                "inOff": m55_abi.input_offset,
                "outOff": m55_abi.output_offset,
                "outCells": m55_abi.output_stride_cells,
            },
            "m48Hex": m48_artifact.module_bytes.hex(),
            "m48Abi": {
                "export": m48_artifact.fixed_buffer_abi.export_name,
                "inOff": m48_artifact.fixed_buffer_abi.input_offset,
                "inCells": m48_artifact.fixed_buffer_abi.input_cells,
                "outOff": m48_artifact.fixed_buffer_abi.output_offset,
                "outCells": m48_artifact.fixed_buffer_abi.output_cells,
            },
            "m50Hex": m50_artifact.module_bytes.hex(),
            "m50AcqVals": acq_vals,
            "m50AcqAbi": {
                "export": acq_abi.export_name,
                "inOff": acq_abi.input_offset,
                "outOff": acq_abi.output_offset,
                "outCells": acq_abi.output_cells,
            },
            "m50AtkVals": atk_vals,
            "m50AtkAbi": {
                "export": atk_abi.export_name,
                "inOff": atk_abi.input_offset,
                "outOff": atk_abi.output_offset,
                "outCells": atk_abi.output_cells,
            },
        },
    )
    assert out["m55Status"] == 0
    assert out["m55Batch"] == out["m55Scalar"]
    assert out["m48Status"] == 0
    assert out["m48Fixed"] == out["m48Scalar"]
    assert out["m50AcqStatus"] == 0
    assert out["m50FixedAcq"] == out["m50ScalarAcq"]
    assert out["m50AtkStatus"] == 0
    assert out["m50FixedAtk"] == out["m50ScalarAtk"]
