from __future__ import annotations

import ctypes
import time
from pathlib import Path

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.cost_model import evaluate_function_cost_model
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


_TEST_SRC = """
export fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    mut one: i64 = 1
    while i < n:
        y[i] = alpha * x[i] + y[i]
        i = i + one
    return n

fn main() -> i64:
    return 0
"""


def test_v3_selective_cost_model_and_explicit_flags(tmp_path: Path) -> None:
    _, ap = compile_source(_TEST_SRC, OptimizationLevel.O1).require_ordinary_artifacts()
    axpy_fn = next(f for f in ap.functions if f.name == "axpy_f64")
    decision = evaluate_function_cost_model(axpy_fn)
    assert decision.metrics["loop_blocks"] >= 1
    assert decision.apply_hp02 is True
    assert decision.apply_hp03 is True
    assert decision.apply_hp10 is False

    # Each variant gets its own file: two variants can emit identical text,
    # and rebuilding a shared object that is already loaded with ctypes
    # rewrites a mapped file and crashes the interpreter.
    for variant, kwargs in enumerate((
        {"selective_hp_cost_model": True},
        {"enable_hp02": False, "enable_hp03": False, "enable_hp10": False},
        {"enable_hp02": True, "enable_hp03": True, "enable_hp10": True},
    )):
        asm = X8664Backend(register_allocation=True, **kwargs)._generate_ffi(ap)
        so = NativeToolchain.detect().build_shared(asm, tmp_path / f"m_{variant}.so")
        lib = ctypes.CDLL(str(so))
        lib.axpy_f64.argtypes = [
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
        ]
        lib.axpy_f64.restype = ctypes.c_int64
        x = (ctypes.c_double * 4)(1.0, 2.0, 3.0, 4.0)
        y = (ctypes.c_double * 4)(10.0, 20.0, 30.0, 40.0)
        assert lib.axpy_f64(2.0, x, 4, y, 4, 4) == 4
        assert [y[i] for i in range(4)] == [12.0, 24.0, 36.0, 48.0]


def test_v3_s3_num_toolkit_dataflow_converges_fast() -> None:
    toolkit_path = Path(__file__).resolve().parents[1] / "examples" / "expansion_v2" / "s3_num_toolkit.s3"
    _, ap = compile_source(toolkit_path.read_text(encoding="utf-8"), OptimizationLevel.O1).require_ordinary_artifacts()
    t0 = time.perf_counter()
    asm = X8664Backend(register_allocation=True, selective_hp_cost_model=True).generate(ap)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
    assert "ternary_consensus_score" in asm

