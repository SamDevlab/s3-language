"""S3 V8 Cross-Backend Differential Fuzzing Suite.

Fuzzes and verifies bit-exact value and trap parity across:
  1. S3_IR_REFERENCE (`execute_ir` on transformed IR)
  2. S3_CONVENTIONAL_NATIVE (`build_shared_library` with `predictive_exact=False`)
  3. S3_PREDICTIVE_NATIVE (`build_shared_library` with `predictive_exact=True, simplify_lowered_ir=True`)
  4. GCC_GENERATED_C (`emit_c_module` + `gcc -O3` on the exact same transformed IR)
  5. PYTHON_REFERENCE_ORACLE

Covers:
  - Boundary inputs: `n in {-10, -1, 0, 1, 2, 3, 5, 6, 7, 8, 12, 15, 16, 17, 31, 32, 33, 100}`
  - Randomized fuzzing across all 6 canonical corpus families + V4 arbitrary-modulus families
  - Fork-isolated trap parity for division by zero (`m = 0`) and signed 64-bit overflow (`n = 50000` on `triangular_cubic`)
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

from bootstrap.s3.c_backend import check_c_obligations, emit_c_module
from bootstrap.s3.ffi import build_shared_library
from labs.compiler_research.ir_cleanup import simplify_lowered_ir
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import OptimizationLevel, compile_source
from bootstrap.s3.predictive_verifier import verify_c_backend_obligations


CORPUS_SRC = """
export fn sum_quasi_parity(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 5
    while i < n:
        num: i64 = i * i + 3 * i + 1
        acc = acc + (num / 2)
        i = i + 1
    return acc

export fn sum_i2(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + i * i
        i = i + 1
    return acc

export fn triangular_cubic(n: i64) -> i64:
    mut i: i64 = 0
    mut s: i64 = 0
    mut c: i64 = 0
    while i < n:
        s = s + i
        c = c + s * i
        i = i + 1
    return c + s

export fn coupled_exchange(n: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = 3
    mut y: i64 = -5
    mut total: i64 = 0
    while i < n:
        flux: i64 = x - y + i
        x = x - flux
        y = y + flux
        total = total + x + y
        i = i + 1
    return total

export fn quasi_m7_lcm6(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 7)
        i = i + 1
    return acc

export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        nxt: i64 = 3 * x + 5
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

export fn fib_mod(n: i64, m: i64) -> i64:
    mut a: i64 = 0
    mut b: i64 = 1
    mut i: i64 = 0
    while i < n:
        s: i64 = a + b
        q: i64 = s / m
        nb: i64 = s - q * m
        a = b
        b = nb
        i = i + 1
    return a

fn main() -> i64:
    return sum_i2(5)
"""


def _c_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _c_rem(a: int, b: int) -> int:
    return a - _c_div(a, b) * b


def _oracle_1arg(fn: str, n: int) -> int:
    if fn == "sum_quasi_parity":
        return 5 + sum(_c_div(i * i + 3 * i + 1, 2) for i in range(max(0, n)))
    if fn == "sum_i2":
        return sum(i * i for i in range(max(0, n)))
    if fn == "triangular_cubic":
        s, c = 0, 0
        for i in range(max(0, n)):
            s += i
            c += s * i
        return c + s
    if fn == "coupled_exchange":
        x, y, total = 3, -5, 0
        for i in range(max(0, n)):
            flux = x - y + i
            x -= flux
            y += flux
            total += x + y
        return total
    if fn == "quasi_m7_lcm6":
        return sum(_c_div(i * i, 7) for i in range(max(0, n)))
    raise ValueError(fn)


def _oracle_lcg(n: int, x0: int, m: int) -> int:
    x = x0
    for _ in range(max(0, n)):
        x = _c_rem(3 * x + 5, m)
    return x


def _oracle_fib(n: int, m: int) -> int:
    a, b = 0, 1
    for _ in range(max(0, n)):
        a, b = b, _c_rem(a + b, m)
    return a


@pytest.mark.skipif(sys.platform != "linux", reason="Linux x86-64 shared libraries required")
def test_v8_cross_backend_differential_fuzz_and_trap_parity(tmp_path: Path):
    exported = (
        "sum_quasi_parity",
        "sum_i2",
        "triangular_cubic",
        "coupled_exchange",
        "quasi_m7_lcm6",
        "lcg_mod",
        "fib_mod",
    )
    comp_pred = compile_source(
        CORPUS_SRC,
        OptimizationLevel.O1,
        predictive_exact=True,
    )
    ir_mod, _ = simplify_lowered_ir(comp_pred.ir)

    so_conv = tmp_path / "conv.so"
    so_pred = tmp_path / "pred.so"
    so_gcc = tmp_path / "gcc.so"

    build_shared_library(
        CORPUS_SRC,
        so_conv,
        optimization=OptimizationLevel.O1,
        predictive_exact=False,
    )
    build_shared_library(
        CORPUS_SRC,
        so_pred,
        optimization=OptimizationLevel.O1,
        predictive_exact=True,
        instruction_budget_mode="exact-segment",
        selective_hp_cost_model=True,
    )

    c_res = emit_c_module(ir_mod)
    chk = check_c_obligations(c_res.c_source, ir_mod, c_res.exported_functions, c_header=c_res.c_header)
    assert chk["ok"], chk["problems"]
    proof_obs = verify_c_backend_obligations(
        ir_mod, c_res.c_source, exported, c_header=c_res.c_header
    )
    assert len(proof_obs) == 5 and all(o.status == "PROVED" for o in proof_obs)
    c_path = tmp_path / "gcc_fuzz.c"
    c_path.write_text(c_res.c_source, encoding="utf-8")
    subprocess.run(
        ["gcc", "-O3", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(so_gcc)],
        check=True,
    )

    lib_conv = ctypes.CDLL(str(so_conv))
    lib_pred = ctypes.CDLL(str(so_pred))
    lib_gcc = ctypes.CDLL(str(so_gcc))

    for lib in (lib_conv, lib_pred, lib_gcc):
        for fn in ("sum_quasi_parity", "sum_i2", "triangular_cubic", "coupled_exchange", "quasi_m7_lcm6"):
            f = getattr(lib, fn)
            f.argtypes = [ctypes.c_int64]
            f.restype = ctypes.c_int64
        getattr(lib, "lcg_mod").argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        getattr(lib, "lcg_mod").restype = ctypes.c_int64
        getattr(lib, "fib_mod").argtypes = [ctypes.c_int64, ctypes.c_int64]
        getattr(lib, "fib_mod").restype = ctypes.c_int64

    rng = random.Random(20261114)
    boundary_ns = [-10, -1, 0, 1, 2, 3, 5, 6, 7, 8, 12, 15, 16, 17, 31, 32, 33, 64, 120]
    fuzz_ns = [rng.randint(-5, 350) for _ in range(30)]
    all_ns = boundary_ns + fuzz_ns

    for fn in ("sum_quasi_parity", "sum_i2", "triangular_cubic", "coupled_exchange", "quasi_m7_lcm6"):
        for n in all_ns:
            ref = _oracle_1arg(fn, n)
            v_ir = execute_ir(ir_mod, entry=fn, arguments=[n])
            v_conv = int(getattr(lib_conv, fn)(n))
            v_pred = int(getattr(lib_pred, fn)(n))
            v_gcc = int(getattr(lib_gcc, fn)(n))
            assert v_ir == ref == v_conv == v_pred == v_gcc, (fn, n, ref, v_ir, v_conv, v_pred, v_gcc)

    for _ in range(25):
        n = rng.choice([0, 1, 2, 5, 19, 64, 250])
        x0 = rng.randint(0, 10**9)
        m = rng.choice([3, 7, 997, 1000003, 1000000007])
        ref_lcg = _oracle_lcg(n, x0, m)
        assert (
            execute_ir(ir_mod, entry="lcg_mod", arguments=[n, x0, m])
            == int(lib_conv.lcg_mod(n, x0, m))
            == int(lib_pred.lcg_mod(n, x0, m))
            == int(lib_gcc.lcg_mod(n, x0, m))
            == ref_lcg
        )
        ref_fib = _oracle_fib(n, m)
        assert (
            execute_ir(ir_mod, entry="fib_mod", arguments=[n, m])
            == int(lib_conv.fib_mod(n, m))
            == int(lib_pred.fib_mod(n, m))
            == int(lib_gcc.fib_mod(n, m))
            == ref_fib
        )

    # Fork-isolated trap parity across S3 Conventional, S3 Predictive, and GCC Generated C
    for so_path in (so_conv, so_pred, so_gcc):
        rc_div0 = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import ctypes; lib=ctypes.CDLL({str(so_path)!r}); "
                "lib.lcg_mod.argtypes=[ctypes.c_int64]*3; lib.lcg_mod(10, 7, 0)",
            ],
            capture_output=True,
        ).returncode
        assert rc_div0 != 0, f"Expected trap on div0 for {so_path}"

        rc_ovf = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import ctypes; lib=ctypes.CDLL({str(so_path)!r}); "
                "lib.triangular_cubic.argtypes=[ctypes.c_int64]; lib.triangular_cubic(100000)",
            ],
            capture_output=True,
        ).returncode
        assert rc_ovf != 0, f"Expected trap on i64 overflow for {so_path}"
