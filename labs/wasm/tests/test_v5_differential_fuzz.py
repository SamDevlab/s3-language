from __future__ import annotations

import ctypes
import json
import platform
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from labs.wasm.backends.wasm_core import (
    compile_source_to_wasm,
    pack_batch_cells,
    unpack_batch_cells,
)
from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.numeric import I64_MAX, I64_MIN, NumericError
from bootstrap.s3.pipeline import OptimizationLevel, compile_source

NODE_EXECUTABLE = shutil.which("node") or (
    "/usr/local/bin/node" if Path("/usr/local/bin/node").exists() else None
)


def test_fuzz_crchain_native_differential() -> None:
    src = """
export fn sum_i2(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + i * i
        i = i + 1
    return acc

export fn poly_acc(n: i64, a: i64, b: i64, c: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + a * i * i + b * i + c
        i = i + 1
    return acc

export fn triangular_cubic(n: i64) -> i64:
    mut i: i64 = 0
    mut s1: i64 = 0
    mut s2: i64 = 0
    while i < n:
        s1 = s1 + i * i
        s2 = s2 + s1
        i = i + 1
    return s2

export fn strided_inclusive(n: i64, start: i64, coeff: i64) -> i64:
    mut i: i64 = start
    mut acc: i64 = 0
    while i <= n:
        acc = acc + (coeff + i) * i
        i = i + 3
    return acc

fn main() -> i64:
    return 0
"""
    c_off = compile_source(src, optimization="O1", predictive_exact=False, predictive_small_t_cutoff=4)
    c_on = compile_source(src, optimization="O1", predictive_exact=True, predictive_small_t_cutoff=4)
    assert c_off.ir is not None and c_on.ir is not None
    assert {"sum_i2", "poly_acc", "triangular_cubic", "strided_inclusive"} <= set(
        c_on.predictive_lowered_functions
    )

    rng = random.Random(20260501)
    for _ in range(40):
        n = rng.choice([-4, 0, 1, 2, 3, 4, 5, 11, rng.randint(-5, 60)])
        a = rng.randint(-15, 15)
        b = rng.randint(-50, 50)
        c = rng.randint(-100, 100)
        start = rng.randint(-10, 10)
        for entry, args in (
            ("sum_i2", [n]),
            ("poly_acc", [n, a, b, c]),
            ("triangular_cubic", [n]),
            ("strided_inclusive", [n, start, a]),
        ):
            assert execute_ir(c_on.ir, entry=entry, arguments=args) == execute_ir(
                c_off.ir, entry=entry, arguments=args
            )

    # Overflow/trap equivalence fuzzing on extreme inputs
    for ovf_n, ovf_a in ((40, 10**15), (25, -(2 * 10**15)), (60, 10**15)):
        with pytest.raises((NumericError, IRExecutionError)):
            execute_ir(c_off.ir, entry="poly_acc", arguments=[ovf_n, ovf_a, 0, 0])
        with pytest.raises((NumericError, IRExecutionError)):
            execute_ir(c_on.ir, entry="poly_acc", arguments=[ovf_n, ovf_a, 0, 0])


def test_fuzz_wasm_core_tmul_tdiv_and_batch_differential() -> None:
    if NODE_EXECUTABLE is None:
        pytest.skip("node executable not found")

    math_src = """record Pair:
    a: tryte
    b: tryte

fn mul_only(a: i64, b: i64) -> i64:
    return a * b

fn div_only(a: i64, b: i64) -> i64:
    return a / b

fn step_pair(a: tryte, b: tryte) -> Pair:
    return Pair(a=a + b, b=a - b)

fn main() -> tryte:
    return 0
"""
    comp = compile_source(math_src, optimization="O1")
    assert comp.ir is not None
    artifact = compile_source_to_wasm(
        math_src,
        optimization="O1",
        instruction_limit=2000,
        batch_buffer_function="step_pair",
        batch_buffer_encoding="i32",
        max_batch_size=32,
    )
    batch_abi = artifact.batch_buffer_abi
    assert batch_abi is not None

    rng = random.Random(20260502)
    edge_vals = [0, 1, -1, 2, -2, 7, -9, (1 << 31), -(1 << 31), (1 << 32), -(1 << 32), I64_MAX, I64_MIN]
    mul_cases: list[tuple[int, int]] = []
    div_cases: list[tuple[int, int]] = []
    for _ in range(60):
        a = rng.choice(edge_vals) if rng.random() < 0.4 else rng.randint(-(1 << 40), 1 << 40)
        b = rng.choice(edge_vals) if rng.random() < 0.4 else rng.randint(-(1 << 40), 1 << 40)
        mul_cases.append((a, b))
        div_cases.append((a, b))

    def _ref_eval(fn_name: str, a: int, b: int) -> tuple[bool, str | None]:
        try:
            v = execute_ir(comp.ir, entry=fn_name, arguments=(a, b))
            return True, str(v)
        except (IRExecutionError, NumericError):
            return False, None

    mul_refs = [_ref_eval("mul_only", a, b) for a, b in mul_cases]
    div_refs = [_ref_eval("div_only", a, b) for a, b in div_cases]

    batch_trials: list[dict[str, object]] = []
    for _ in range(25):
        n_items = rng.randint(1, 16)
        pairs = [(rng.randint(-6, 6), rng.randint(-6, 6)) for _ in range(n_items)]
        flat = [x for pair in pairs for x in pair]
        expected_out = [x for a, b in pairs for x in (a + b, a - b)]
        batch_trials.append(
            {
                "count": n_items,
                "packedHex": pack_batch_cells(batch_abi, flat).hex(),
                "expected": expected_out,
            }
        )

    script = """
const payload = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const bytes = Buffer.from(payload.wasmHex, 'hex');
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  function run2(fn, a, b) {
    e.s3_reset_fuel();
    try {
      const value = e[fn](BigInt(a), BigInt(b));
      return { ok: true, value: value.toString() };
    } catch (_) {
      return { ok: false, value: null };
    }
  }
  const mulRes = payload.mulCases.map(([a, b]) => run2('mul_only', a, b));
  const divRes = payload.divCases.map(([a, b]) => run2('div_only', a, b));
  const memBytes = new Uint8Array(e.memory.buffer);
  const batchRes = payload.batchTrials.map((tr) => {
    memBytes.set(Buffer.from(tr.packedHex, 'hex'), payload.batch.inOff);
    e.s3_reset_fuel();
    const status = e[payload.batch.export](tr.count);
    const outHex = Buffer.from(
      memBytes.slice(payload.batch.outOff, payload.batch.outOff + tr.count * payload.batch.outStride)
    ).toString('hex');
    return { status, outHex };
  });
  process.stdout.write(JSON.stringify({ mulRes, divRes, batchRes }));
})();
"""
    proc = subprocess.run(
        [NODE_EXECUTABLE, "-e", script],
        input=json.dumps(
            {
                "wasmHex": artifact.module_bytes.hex(),
                "mulCases": [[str(a), str(b)] for a, b in mul_cases],
                "divCases": [[str(a), str(b)] for a, b in div_cases],
                "batchTrials": batch_trials,
                "batch": {
                    "export": batch_abi.export_name,
                    "inOff": batch_abi.input_offset,
                    "outOff": batch_abi.output_offset,
                    "outStride": batch_abi.output_stride_bytes,
                },
            }
        ),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    res = json.loads(proc.stdout)

    for (ref_ok, ref_val), got in zip(mul_refs, res["mulRes"], strict=True):
        assert got["ok"] is ref_ok
        if ref_ok:
            assert got["value"] == ref_val

    for (ref_ok, ref_val), got in zip(div_refs, res["divRes"], strict=True):
        assert got["ok"] is ref_ok
        if ref_ok:
            assert got["value"] == ref_val

    for tr, got in zip(batch_trials, res["batchRes"], strict=True):
        assert got["status"] == 0
        assert list(unpack_batch_cells(batch_abi, bytes.fromhex(got["outHex"]))) == tr["expected"]


def test_fuzz_x86_64_slice_and_axpy_kernels_differential(tmp_path: Path) -> None:
    src = """
export fn weighted_dot_i64(a: &[i64], b: &[i64], n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

export fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64], n: i64) -> f64:
    mut i: i64 = 0
    mut acc: f64 = 0.0
    while i < n:
        v: f64 = y[i] + alpha * x[i]
        y[i] = v
        acc = acc + v
        i = i + 1
    return acc

fn main() -> i64:
    return 0
"""
    _, ap_o1 = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    asm_o1 = X8664Backend(register_allocation=True)._generate_ffi(ap_o1)
    assert "weighted_dot_i64" in asm_o1 and "axpy_f64" in asm_o1

    if platform.system() != "Linux":
        return

    so_path = tmp_path / "libfuzz_slice_v5.so"
    NativeToolchain.detect().build_shared(asm_o1, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.weighted_dot_i64.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.weighted_dot_i64.restype = ctypes.c_int64
    lib.axpy_f64.argtypes = [
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.axpy_f64.restype = ctypes.c_double

    rng = random.Random(20260503)
    for n in (0, 1, 2, 3, 7, 16, 33, 65):
        n_alloc = max(1, n)
        ai = [rng.randint(-1000, 1000) for _ in range(n_alloc)]
        bi = [rng.randint(-1000, 1000) for _ in range(n_alloc)]
        ca = (ctypes.c_int64 * n_alloc)(*ai)
        cb = (ctypes.c_int64 * n_alloc)(*bi)
        got_dot = lib.weighted_dot_i64(ca, n, cb, n, n)
        assert got_dot == sum(ai[k] * bi[k] for k in range(n))

        alpha = rng.uniform(-3.0, 3.0)
        xf = [rng.uniform(-10.0, 10.0) for _ in range(n_alloc)]
        yf = [rng.uniform(-10.0, 10.0) for _ in range(n_alloc)]
        ref_y = [yf[k] + alpha * xf[k] for k in range(n)]
        cx = (ctypes.c_double * n_alloc)(*xf)
        cy = (ctypes.c_double * n_alloc)(*yf)
        got_sum = lib.axpy_f64(alpha, cx, n, cy, n, n)
        assert got_sum == pytest.approx(sum(ref_y), rel=1e-12, abs=1e-12)
        for k in range(n):
            assert cy[k] == pytest.approx(ref_y[k], rel=1e-12, abs=1e-12)
