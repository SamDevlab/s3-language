"""S3 V8: differential & performance tests for opt-in post-lowering IR cleanup."""

from __future__ import annotations

import pathlib
import random
import time

from bootstrap.s3 import OptimizationLevel, compile_source
from bootstrap.s3.backends.x86_64 import InstructionBudgetMode, X8664Backend
from labs.compiler_research.ir_cleanup import CleanupStats, simplify_lowered_ir
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.numeric import NumericError


def _call_ir(module, fn: str, args: tuple[int, ...]):
    try:
        return ("ok", execute_ir(module, entry=fn, arguments=list(args)))
    except (NumericError, IRExecutionError):
        return ("trap",)


def test_ir_cleanup_preserves_semantics_and_traps_on_v8_corpus() -> None:
    corpus_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "S3-Benchmarks"
        / "benchmarks"
        / "v8_dual_backend"
        / "corpus_v8.s3"
    )
    if not corpus_path.exists():
        src = """
export fn sum_i2(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + i * i
        i = i + 1
    return acc

export fn sum_quasi_parity(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 5
    while i < n:
        num: i64 = i * i + 3 * i + 1
        acc = acc + (num / 2)
        i = i + 1
    return acc

export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        nxt: i64 = 3 * x + 5
        x = nxt - (nxt / m) * m
        i = i + 1
    return x

fn main() -> i64:
    return sum_quasi_parity(100)
"""
        cases = {
            "sum_i2": [(0,), (-1,), (10,), (100,)],
            "sum_quasi_parity": [(0,), (-5,), (17,), (100,)],
            "lcg_mod": [(10, 3, 97), (50, 1, 0), (10, -5, 7)],
        }
    else:
        src = corpus_path.read_text(encoding="utf-8")
        cases = {
            "sum_i2": [(-3,), (0,), (1,), (17,), (100,)],
            "sum_quasi_parity": [(-2,), (0,), (1,), (17,), (100,)],
            "triangular_cubic": [(0, 7, 1), (-1, 7, 1), (20, 7, 1), (50, 7, 1), (1_000_000, (1 << 63) - 1, 1)],
            "coupled_exchange": [(0, 3, -5), (-1, 3, -5), (17, 3, -5), (50, 3, -5)],
            "lcg_mod": [(0, 3, 97), (1, 3, 97), (50, 3, 97), (10, 3, 0), (10, -5, 97)],
            "fib_mod": [(0, 1000000007), (1, 1000000007), (50, 1000000007), (10, 0)],
        }

    compiled = compile_source(src, OptimizationLevel.O1, predictive_exact=True)
    t0 = time.perf_counter()
    cleaned, stats = simplify_lowered_ir(compiled.ir)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert isinstance(stats, CleanupStats)
    assert stats.blocks_after < stats.blocks_before
    assert stats.instructions_after < stats.instructions_before
    assert elapsed_ms < 200.0, f"ir_cleanup regression: {elapsed_ms:.1f} ms"

    for fn, arg_list in cases.items():
        for args in arg_list:
            assert _call_ir(cleaned, fn, args) == _call_ir(compiled.ir, fn, args), (fn, args)


def test_ir_cleanup_preserves_i64_traps_on_overflow_and_divzero() -> None:
    src = """
export fn add_id(x: i64) -> i64:
    z: i64 = 0
    return (x + z) - z

export fn mul_id(x: i64) -> i64:
    o: i64 = 1
    return (x * o) / o

export fn must_trap_divzero(x: i64) -> i64:
    z: i64 = 0
    return x / z

export fn must_trap_min_div_m1(x: i64) -> i64:
    m1: i64 = -1
    return x / m1

fn main() -> i64:
    return add_id(5)
"""
    compiled = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
    cleaned, _ = simplify_lowered_ir(compiled.ir)
    for x in (-(1 << 63), -(1 << 63) + 1, -1, 0, 1, (1 << 63) - 1):
        for fn in ("add_id", "mul_id", "must_trap_divzero", "must_trap_min_div_m1"):
            assert _call_ir(cleaned, fn, (x,)) == _call_ir(compiled.ir, fn, (x,))


def test_emitter_supports_const_tdiv_and_expanded_folded_consts_x86_parity(tmp_path: pathlib.Path) -> None:
    from bootstrap.s3.backends.x86_64 import NativeToolchain, generate_ffi_assembly
    from bootstrap.s3.codegen import generate_assembly
    import ctypes, os, faulthandler, signal

    src = """
export fn div_const(x: i64) -> i64:
    d2: i64 = 2
    d3: i64 = 3
    dm4: i64 = -4
    d7: i64 = 7
    dm3: i64 = -3
    d1: i64 = 1
    a: i64 = x / d2
    b: i64 = a / d3
    c: i64 = b / dm4
    d: i64 = c / d7
    e: i64 = d / dm3
    return e / d1

export fn div_m1(x: i64) -> i64:
    m1: i64 = -1
    return x / m1

export fn div_min(x: i64) -> i64:
    mmax: i64 = -9223372036854775807
    one: i64 = 1
    dmin: i64 = mmax - one
    return x / dmin

export fn cmp_mov_const(x: i64) -> i64:
    ten: i64 = 10
    seven: i64 = 7
    m5: i64 = -5
    match x <=> ten:
        -1:
            return seven
        0:
            return m5
        1:
            return m5

fn main() -> i64:
    return div_const(1000)
"""
    res = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
    cleaned_div, _ = simplify_lowered_ir(res.ir)
    asm = generate_ffi_assembly(
        generate_assembly(cleaned_div),
        instruction_budget_mode=InstructionBudgetMode.EXACT_SEGMENT,
    )
    user_asm = asm.split("__s3_tryte_max:")[0]
    assert "idiv" not in user_asm
    so = NativeToolchain.detect().build_shared(asm, tmp_path / "tdiv.so")
    import json
    import subprocess
    import sys

    rng = random.Random(20261114)
    vals = [
        -(1 << 63),
        -(1 << 63) + 1,
        -(1 << 63) + 7,
        -1000000007,
        -25,
        -10,
        -7,
        -3,
        -1,
        0,
        1,
        3,
        7,
        10,
        25,
        1000000007,
        (1 << 63) - 1,
        *[rng.randint(-(1 << 62), (1 << 62)) for _ in range(25)],
    ]
    calls = [(fn, v) for v in vals for fn in ("div_const", "div_m1", "div_min", "cmp_mov_const")]
    helper = (
        "import ctypes, faulthandler, json, os, sys\n"
        "lib = ctypes.CDLL(sys.argv[1])\n"
        "calls = json.loads(sys.stdin.read())\n"
        "out = []\n"
        "for name, val in calls:\n"
        "    r, w = os.pipe()\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        "        try:\n"
        "            os.close(r)\n"
        "            faulthandler.disable()\n"
        "            devnull = os.open(os.devnull, os.O_WRONLY)\n"
        "            os.dup2(devnull, 2)\n"
        "            fn = getattr(lib, name)\n"
        "            fn.argtypes = [ctypes.c_int64]\n"
        "            fn.restype = ctypes.c_int64\n"
        "            res = fn(val)\n"
        "            os.write(w, str(res).encode())\n"
        "            os._exit(0)\n"
        "        finally:\n"
        "            os._exit(99)\n"
        "    os.close(w)\n"
        "    _, status = os.waitpid(pid, 0)\n"
        "    raw = os.read(r, 64)\n"
        "    os.close(r)\n"
        "    if os.WIFSIGNALED(status) or os.WEXITSTATUS(status) != 0:\n"
        "        out.append(['trap'])\n"
        "    else:\n"
        "        out.append(['ok', int(raw)])\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", helper, str(so)],
        input=json.dumps(calls),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    native_results = [tuple(item) for item in json.loads(proc.stdout)]
    for (fn, v), got in zip(calls, native_results):
        assert got == _call_ir(res.ir, fn, (v,)), (fn, v)
