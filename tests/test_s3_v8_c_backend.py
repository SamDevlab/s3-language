"""S3 V8: translation validation + cross-backend differential tests for the C emitter.

The IR emulator (``execute_ir``) is the semantic reference.  Native S3 and GCC
results are compared against it.  Trap behaviour is compared too (emulator raises,
generated C aborts with SIGABRT).
"""

from __future__ import annotations

import ctypes
import faulthandler
import json
import os
import pathlib
import random
import shutil
import signal
import subprocess
import sys
import tempfile

import pytest

from bootstrap.s3 import OptimizationLevel, compile_source
from bootstrap.s3.c_backend import check_c_obligations, emit_c_module
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.numeric import NumericError

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("gcc") is None, reason="needs linux + gcc"
)

CORPUS = """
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
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

export fn arith(a: i64, b: i64) -> i64:
    q: i64 = a / b
    r: i64 = a - q * b
    return q * 1000 + r

export fn addo(a: i64, b: i64) -> i64:
    return a + b

export fn mulo(a: i64, b: i64) -> i64:
    return a * b

export fn negate(a: i64) -> i64:
    return 0 - a

fn main() -> i64:
    return sum_quasi_parity(10)
"""

I64_MIN = -(2**63)
I64_MAX = 2**63 - 1


@pytest.fixture(scope="module")
def built():
    out = {}
    d = pathlib.Path(tempfile.mkdtemp(prefix="s3v8t_"))
    for tag, pe in (("conv", False), ("pred", True)):
        c = compile_source(CORPUS, OptimizationLevel.O1, predictive_exact=pe)
        res = emit_c_module(c.ir)
        cp = d / f"{tag}.c"
        cp.write_text(res.c_source)
        r = subprocess.run(
            ["gcc", "-O3", "-fPIC", "-shared", "-Wall", "-Werror", "-o", str(d / f"{tag}.so"), str(cp)],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stderr[:2000]
        out[tag] = (c, res, str(d / f"{tag}.so"))
    return out


_BATCH_CALL_HELPER = """
import ctypes, faulthandler, json, os, signal, sys

so_path = sys.argv[1]
calls = json.loads(sys.stdin.read())
lib = ctypes.CDLL(so_path)
results = []
for name, args in calls:
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r)
            faulthandler.disable()
            signal.signal(signal.SIGABRT, signal.SIG_DFL)
            f = getattr(lib, name)
            f.restype = ctypes.c_int64
            f.argtypes = [ctypes.c_int64] * len(args)
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 2)
            v = f(*args)
            os.write(w, str(v).encode())
            os._exit(0)
        finally:
            os._exit(99)
    os.close(w)
    _, status = os.waitpid(pid, 0)
    data = os.read(r, 64)
    os.close(r)
    if os.WIFSIGNALED(status):
        results.append(["trap", os.WTERMSIG(status)])
    elif os.WEXITSTATUS(status) != 0:
        results.append(["exit", os.WEXITSTATUS(status)])
    else:
        results.append(["ok", int(data)])
print(json.dumps(results))
"""


def _call_c_batch(so_path: str, calls: list[tuple[str, tuple[int, ...]]]) -> list[tuple[str, int]]:
    """Run calls inside a dedicated single-threaded subprocess to avoid fork-in-multithreaded deadlocks."""
    proc = subprocess.run(
        [sys.executable, "-c", _BATCH_CALL_HELPER, so_path],
        input=json.dumps([[name, list(args)] for name, args in calls]),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return [tuple(item) for item in json.loads(proc.stdout)]


def _call_ir(c, name, args):
    try:
        return ("ok", execute_ir(c.ir, entry=name, arguments=list(args)))
    except NumericError:
        return ("trap", signal.SIGABRT)


@pytest.mark.parametrize("tag", ["conv", "pred"])
def test_emitted_functions_and_obligations(built, tag):
    c, res, _ = built[tag]
    assert {"sum_i2", "sum_quasi_parity", "lcg_mod", "arith", "addo", "mulo", "negate"} <= set(res.exported_functions)
    chk = check_c_obligations(res.c_source, c.ir, res.exported_functions)
    assert chk["ok"], chk["problems"]


def test_predictive_c_comes_from_transformed_ir(built):
    c, res, _ = built["pred"]
    assert any(n.startswith("__s3_pred") for n in res.emitted_functions) or "s3i___s3_pred" in res.c_source or "__s3_pred" in str(res.manifest)
    assert "__s3_pred_disc_dispatch" in res.c_source.replace("L___s3_pred", "__s3_pred") or "L___s3_pred_disc_dispatch" in res.c_source


@pytest.mark.parametrize("tag", ["conv", "pred"])
def test_differential_vs_ir_emulator_edge_and_random(built, tag):
    c, _, so_path = built[tag]
    rng = random.Random(8)
    cases = []
    for n in (-5, -1, 0, 1, 2, 3, 15, 16, 17, 31, 64, 129, 1000):
        cases += [("sum_i2", (n,)), ("sum_quasi_parity", (n,))]
    for _ in range(25):
        n = rng.randint(0, 400)
        cases.append(("lcg_mod", (n, rng.randint(0, 10**6), rng.choice([2, 3, 7, 97, 1000000007]))))
    for _ in range(25):
        n = rng.randint(-10, 300)
        cases.append(("sum_quasi_parity", (n,)))
    got_list = _call_c_batch(so_path, cases)
    for (name, args), got in zip(cases, got_list):
        assert got == _call_ir(c, name, args), (tag, name, args)


@pytest.mark.parametrize("tag", ["conv", "pred"])
def test_division_modulo_negative_and_limits(built, tag):
    c, _, so_path = built[tag]
    pairs = [(7, 2), (-7, 2), (7, -2), (-7, -2), (0, 5), (I64_MAX, 1), (I64_MAX, -1), (I64_MIN, 1), (I64_MIN, -1), (5, 0), (I64_MIN, 2)]
    calls = [("arith", (a, b)) for a, b in pairs]
    got_list = _call_c_batch(so_path, calls)
    for (a, b), got in zip(pairs, got_list):
        assert got == _call_ir(c, "arith", (a, b)), (a, b)


@pytest.mark.parametrize("tag", ["conv", "pred"])
def test_overflow_traps_match_emulator(built, tag):
    c, _, so_path = built[tag]
    calls = [
        ("addo", (I64_MAX, 1)),
        ("addo", (I64_MIN, -1)),
        ("addo", (I64_MAX, 0)),
        ("mulo", (I64_MAX, 2)),
        ("mulo", (I64_MIN, -1)),
        ("mulo", (3037000500, 3037000500)),
        ("mulo", (3037000499, 3037000499)),
        ("negate", (I64_MIN,)),
        ("negate", (I64_MAX,)),
    ]
    got_list = _call_c_batch(so_path, calls)
    for (name, args), got in zip(calls, got_list):
        assert got == _call_ir(c, name, args), (name, args, got)


def test_predictive_guard_falls_back_and_traps_like_conventional(built):
    # n so large the closed form (and the loop) overflow i64: both must trap, never return garbage.
    c, _, so_path = built["pred"]
    calls = [("sum_i2", (n,)) for n in (3_000_000_000, 10**12)]
    got_list = _call_c_batch(so_path, calls)
    for (_, (n,)), got in zip(calls, got_list):
        assert got[0] == "trap", n


def test_unsupported_f64_is_rejected_not_miscompiled():
    src = """
export fn fadd(a: f64, b: f64) -> f64:
    return a + b

export fn ok(a: i64) -> i64:
    return a + 1

fn main() -> i64:
    return ok(1)
"""
    c = compile_source(src, OptimizationLevel.O1)
    res = emit_c_module(c.ir)
    assert "fadd" in res.skipped_functions and "f64" in res.skipped_functions["fadd"].lower()
    assert "ok" in res.exported_functions
    assert "fadd" not in res.c_source
