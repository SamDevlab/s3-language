"""Tests for S3 V7 real native predictive compilation (ELF + FFI .so), parity, and trap preservation."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import pytest

from bootstrap.s3 import OptimizationLevel, compile_source
from bootstrap.s3.backends.x86_64 import generate_native_assembly, NativeToolchain
from bootstrap.s3.ffi import build_shared_library
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.numeric import NumericError
from bootstrap.s3.predictive_native_lowering import apply_predictive_native_lowering
from bootstrap.s3.predictive_verifier import fast_doubling_fib

V7_PREDICTIVE_CORPUS = """
export fn linear_aff(n: i64, x0: i64, a: i64, b: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = a * x + b
        i = i + 1
    return x

export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        nxt: i64 = 3 * x + 5
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

export fn fib(n: i64) -> i64:
    mut a: i64 = 0
    mut b: i64 = 1
    mut i: i64 = 0
    while i < n:
        nb: i64 = a + b
        a = b
        b = nb
        i = i + 1
    return a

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

export fn sum_i2(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + i * i
        i = i + 1
    return acc

export fn triangular_cubic(n: i64, acc0: i64, s0: i64) -> i64:
    mut i: i64 = 0
    mut s1: i64 = s0
    mut s2: i64 = acc0
    while i < n:
        s1 = s1 + i * i
        s2 = s2 + s1
        i = i + 1
    return s2

export fn sum_quasi_parity(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 5
    while i < n:
        num: i64 = i * i + 3 * i + 1
        acc = acc + (num / 2)
        i = i + 1
    return acc

export fn coupled_exchange(n: i64, x0: i64, y0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    mut y: i64 = y0
    mut total: i64 = 0
    while i < n:
        flux: i64 = x - y + i
        x = x - flux
        y = y + flux
        total = total + x + y
        i = i + 1
    return total

fn main() -> i64:
    return __MAIN_CALL__
"""

MOD = 1_000_000_007
T_SWEEP = (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100, 1000, 10000, 100000)


def _math_lcg_mod(n: int, x0: int, m: int) -> int:
    if n <= 0:
        return x0
    x = x0
    if x < 0:
        # Step once sequentially via truncated division if negative init triggers fallback
        nxt = 3 * x + 5
        x = nxt - int(nxt / m) * m if nxt != 0 else 0
        # For non-negative tests below x0 >= 0; exact step loop used for tiny negative checks
        for _ in range(n - 1):
            nxt = 3 * x + 5
            x = nxt - int(nxt / m) * m
        return x
    p = pow(3, n, m)
    inv2 = (m + 1) // 2
    return (p * (x0 % m) + 5 * (p - 1) * inv2) % m


def _sum_quasi_parity(n: int) -> int:
    if n <= 0:
        return 5
    q, r = divmod(n, 2)
    return 5 + (
        4 * (q - 1) * q * (2 * q - 1) // 6
        + 4 * q * (q - 1)
        + 2 * q
        + r * (2 * q * q + 3 * q)
    )


def test_default_off_invariant_across_compile_and_ffi(tmp_path: Path) -> None:
    src = V7_PREDICTIVE_CORPUS.replace("__MAIN_CALL__", "sum_quasi_parity(100)")
    comp_def = compile_source(src, OptimizationLevel.O1)
    assert comp_def.predictive_lowered_functions == ()
    assert comp_def.predictive_certificates == ()

    # Explicitly opted-in native compilation lowers all 8 verified families
    comp_pred = compile_source(src, OptimizationLevel.O1, predictive_exact=True)
    expected_lowered = {
        "linear_aff",
        "lcg_mod",
        "fib",
        "fib_mod",
        "sum_i2",
        "triangular_cubic",
        "sum_quasi_parity",
        "coupled_exchange",
    }
    assert expected_lowered <= set(comp_pred.predictive_lowered_functions)
    for cert in comp_pred.predictive_certificates:
        assert cert.checker_result in ("ACCEPTED", "STATIC_GUARDED")

    # Direct FFI build accepts predictive_exact kwarg while keeping default OFF
    so_def = build_shared_library(src, tmp_path / "ffi_def.so", optimization="O1")
    so_pred = build_shared_library(
        src,
        tmp_path / "ffi_pred.so",
        optimization="O1",
        predictive_exact=True,
        predictive_small_t_cutoff=6,
    )
    assert so_def.read_bytes() != so_pred.read_bytes()


def test_native_so_and_ir_parity_full_sweep(tmp_path: Path) -> None:
    src = V7_PREDICTIVE_CORPUS.replace("__MAIN_CALL__", "sum_quasi_parity(10000)")
    comp_conv = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
    comp_pred = compile_source(src, OptimizationLevel.O1, predictive_exact=True)
    assert comp_conv.ir is not None and comp_pred.ir is not None

    so_conv = build_shared_library(
        src,
        tmp_path / "lib_conv.so",
        optimization="O1",
        predictive_exact=False,
        max_instructions=50_000_000,
    )
    so_pred = build_shared_library(
        src,
        tmp_path / "lib_pred.so",
        optimization="O1",
        predictive_exact=True,
        max_instructions=50_000_000,
    )
    lib_c = ctypes.CDLL(str(so_conv))
    lib_p = ctypes.CDLL(str(so_pred))

    def bind(lib, name: str, argc: int):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_int64] * argc
        fn.restype = ctypes.c_int64
        return fn

    c_lcg, p_lcg = bind(lib_c, "lcg_mod", 3), bind(lib_p, "lcg_mod", 3)
    c_fibm, p_fibm = bind(lib_c, "fib_mod", 2), bind(lib_p, "fib_mod", 2)
    c_s2, p_s2 = bind(lib_c, "sum_i2", 1), bind(lib_p, "sum_i2", 1)
    c_qp, p_qp = bind(lib_c, "sum_quasi_parity", 1), bind(lib_p, "sum_quasi_parity", 1)
    c_cp, p_cp = bind(lib_c, "coupled_exchange", 3), bind(lib_p, "coupled_exchange", 3)
    c_tri, p_tri = bind(lib_c, "triangular_cubic", 3), bind(lib_p, "triangular_cubic", 3)
    c_lin, p_lin = bind(lib_c, "linear_aff", 4), bind(lib_p, "linear_aff", 4)
    c_fib, p_fib = bind(lib_c, "fib", 1), bind(lib_p, "fib", 1)

    for t in T_SWEEP:
        # 1. LCG modular
        exp_lcg = _math_lcg_mod(t, 7, MOD)
        assert p_lcg(t, 7, MOD) == exp_lcg
        assert c_lcg(t, 7, MOD) == exp_lcg

        # 2. Fibonacci modular
        exp_fm = 0 if t <= 0 else fast_doubling_fib(t, mod=MOD)[0]
        assert p_fibm(t, MOD) == exp_fm
        assert c_fibm(t, MOD) == exp_fm

        # 3. sum_i2
        exp_s2 = 0 if t <= 0 else (t - 1) * t * (2 * t - 1) // 6
        assert p_s2(t) == exp_s2
        assert c_s2(t) == exp_s2

        # 4. sum_quasi_parity: acc0=5 + sum_{i=0}^{n-1} ((i^2 + 3i + 1) // 2)
        exp_qp = _sum_quasi_parity(t)
        assert p_qp(t) == exp_qp
        assert c_qp(t) == exp_qp

        # 5. coupled_exchange: (x - flux) + (y + flux) == x + y (invariant = x0 + y0) => total = t*(x0+y0)
        exp_cp = 0 if t <= 0 else t * (10 + (-3))
        assert p_cp(t, 10, -3) == exp_cp
        assert c_cp(t, 10, -3) == exp_cp

        # Check execute_ir parity on edge points and medium T
        if t in (-1, 0, 1, 5, 10, 100):
            assert execute_ir(comp_pred.ir, entry="sum_quasi_parity", arguments=[t]) == exp_qp
            assert execute_ir(comp_pred.ir, entry="coupled_exchange", arguments=[t, 10, -3]) == exp_cp

    # Preserve a T=10^6 check for optimized execution while keeping the
    # conventional native sweep below its 50M instruction budget.
    t_large = 1_000_000
    assert p_lcg(t_large, 7, MOD) == _math_lcg_mod(t_large, 7, MOD)
    assert p_fibm(t_large, MOD) == fast_doubling_fib(t_large, mod=MOD)[0]
    assert p_s2(t_large) == (t_large - 1) * t_large * (2 * t_large - 1) // 6
    assert p_qp(t_large) == _sum_quasi_parity(t_large)
    assert p_cp(t_large, 10, -3) == t_large * 7

    # Triangular cubic with non-zero initializers (acc0=13, s0=-7)
    for t in (-1, 0, 1, 2, 5, 10, 100, 1000, 10000):
        vc = c_tri(t, 13, -7)
        vp = p_tri(t, 13, -7)
        assert vp == vc
        if t <= 100:
            assert execute_ir(comp_pred.ir, entry="triangular_cubic", arguments=[t, 13, -7]) == vc

    # Linear affine with negative & non-unit multipliers and non-zero x0
    for t in (-1, 0, 1, 2, 7, 25):
        for x0 in (-11, 0, 17):
            for a, b in ((1, -5), (-2, 3), (3, -4)):
                vc = c_lin(t, x0, a, b)
                vp = p_lin(t, x0, a, b)
                vi = execute_ir(comp_pred.ir, entry="linear_aff", arguments=[t, x0, a, b])
                assert vc == vp == vi

    # Unmodular Fibonacci near boundary (fib(91) fits, fib(92) traps)
    for n in (-2, 0, 1, 2, 10, 50, 91):
        vc = c_fib(n)
        vp = p_fib(n)
        exp = 0 if n <= 0 else fast_doubling_fib(n)[0]
        assert vc == vp == exp


def test_standalone_native_elf_parity_and_overflow_trap_preservation(tmp_path: Path) -> None:
    toolchain = NativeToolchain.detect()

    # Compare conventional and predictive ELF output within the documented
    # runtime budget, then keep the T=10^6 check on the accelerated path.
    t_parity = 100_000
    src_parity = V7_PREDICTIVE_CORPUS.replace(
        "__MAIN_CALL__", f"sum_quasi_parity({t_parity})"
    )
    c_conv = compile_source(src_parity, OptimizationLevel.O1, predictive_exact=False)
    c_pred = compile_source(src_parity, OptimizationLevel.O1, predictive_exact=True)
    elf_conv = toolchain.build(
        generate_native_assembly(c_conv.assembly, max_instructions=50_000_000),
        tmp_path / "elf_conv_parity",
    )
    elf_pred = toolchain.build(
        generate_native_assembly(c_pred.assembly, max_instructions=50_000_000),
        tmp_path / "elf_pred_parity",
    )
    r_conv = subprocess.run([str(elf_conv)], capture_output=True, text=True, check=False)
    r_pred = subprocess.run([str(elf_pred)], capture_output=True, text=True, check=False)
    expected_parity = f"program returned: {_sum_quasi_parity(t_parity)}"
    assert r_conv.returncode == 0
    assert r_pred.returncode == 0
    assert r_pred.stdout.strip() == r_conv.stdout.strip() == expected_parity

    src_large = V7_PREDICTIVE_CORPUS.replace(
        "__MAIN_CALL__", "sum_quasi_parity(1000000)"
    )
    c_pred_large = compile_source(src_large, OptimizationLevel.O1, predictive_exact=True)
    elf_pred_large = toolchain.build(
        generate_native_assembly(c_pred_large.assembly, max_instructions=50_000_000),
        tmp_path / "elf_pred_large",
    )
    r_pred_large = subprocess.run(
        [str(elf_pred_large)], capture_output=True, text=True, check=False
    )
    assert r_pred_large.returncode == 0
    assert r_pred_large.stdout.strip() == (
        f"program returned: {_sum_quasi_parity(1_000_000)}"
    )

    # Keep native ELF trap checks to constant-time overflow paths. Running
    # conventional multi-million-iteration loops here only reaches the 50M
    # instruction budget; polynomial overflow/fallback is covered by the
    # dedicated S3 predictive IR contract tests.
    overflow_calls = (
        ("linear_aff", [80, 1, 2, 1]),
        ("fib", [92]),
    )
    for fn_name, args in overflow_calls:
        call_str = f"{fn_name}({', '.join(str(x) for x in args)})"
        src_ovf = V7_PREDICTIVE_CORPUS.replace("__MAIN_CALL__", call_str)
        c_c = compile_source(src_ovf, OptimizationLevel.O1, predictive_exact=False)
        c_p = compile_source(src_ovf, OptimizationLevel.O1, predictive_exact=True)
        e_c = toolchain.build(
            generate_native_assembly(c_c.assembly, max_instructions=50_000_000),
            tmp_path / f"{fn_name}_c",
        )
        e_p = toolchain.build(
            generate_native_assembly(c_p.assembly, max_instructions=50_000_000),
            tmp_path / f"{fn_name}_p",
        )
        out_c = subprocess.run([str(e_c)], capture_output=True, text=True, check=False)
        out_p = subprocess.run([str(e_p)], capture_output=True, text=True, check=False)
        assert out_c.returncode != 0, f"{call_str}: conventional ELF unexpectedly succeeded"
        assert out_p.returncode != 0, f"{call_str}: predictive ELF unexpectedly succeeded"
        assert "overflow" in (out_p.stderr + out_p.stdout).lower()
        with pytest.raises((IRExecutionError, NumericError)):
            execute_ir(c_p.ir, entry=fn_name, arguments=args)
