"""Wave 2-3 E2E tests for S3 Native Mathematical Optimization Engine (Front A, V3)."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

from bootstrap.s3.backends.x86_64.backend import generate_ffi_assembly, generate_native_assembly
from bootstrap.s3.backends.x86_64.toolchain import NativeToolchain
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.numeric import NumericError
from bootstrap.s3.pipeline import CompilationCache, compile_source
from bootstrap.s3.predictive_verifier import CorrectnessClass, eval_affine_matrix, fast_doubling_fib

NATIVE_MATH_SRC = """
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

export fn sum_i(n: i64) -> i64:
    mut i: i64 = 0
    mut s: i64 = 0
    while i < n:
        s = s + i
        i = i + 1
    return s

export fn coupled2(n: i64, x0: i64, y0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    mut y: i64 = y0
    while i < n:
        tx: i64 = 2 * x + y + 1
        qx: i64 = tx / m
        nx: i64 = tx - qx * m
        ty: i64 = x + 3 * y + 2
        qy: i64 = ty / m
        ny: i64 = ty - qy * m
        x = nx
        y = ny
        i = i + 1
    return x

export fn stride_sum(n: i64, x0: i64, b: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = x + b
        i = i + 1
    return x

export fn neg_ctrl_nonlinear(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        nxt: i64 = x * x + 1
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

fn main() -> i64:
    return lcg_mod(1000000000000, 7, 1000000007)
"""


def test_default_off_cache_isolation_and_env_opt_in(monkeypatch) -> None:
    # 1. Default compile_source leaves predictive lowering OFF
    default_comp = compile_source(NATIVE_MATH_SRC, optimization="O1")
    assert default_comp.predictive_lowered_functions == ()
    assert default_comp.predictive_certificates == ()
    assert default_comp.ir is not None
    default_blocks = [b.name for b in default_comp.ir.functions[0].blocks]
    assert not any("__s3_pred" in b for b in default_blocks)

    # 2. Cache keeps default OFF and opt-in ON strictly separate
    cache = CompilationCache()
    c_off = cache.compile(NATIVE_MATH_SRC, optimization="O1", predictive_exact=False)
    c_on = cache.compile(NATIVE_MATH_SRC, optimization="O1", predictive_exact=True)
    assert c_off.predictive_lowered_functions == ()
    assert set(c_on.predictive_lowered_functions) == {
        "lcg_mod", "fib", "fib_mod", "sum_i", "coupled2", "stride_sum"
    }
    assert "neg_ctrl_nonlinear" not in c_on.predictive_lowered_functions
    assert cache.info().misses == 2
    cache.compile(NATIVE_MATH_SRC, optimization="O1", predictive_exact=True)
    assert cache.info().hits == 1

    # 3. Every lowered certificate passed independent translation checker
    for cert in c_on.predictive_certificates:
        if cert.transformation_id.startswith("predictive_native_ir_"):
            if cert.correctness_class != CorrectnessClass.REJECTED:
                assert cert.correctness_class == CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED
                assert cert.checker_result == "STATIC_GUARDED"

    # 4. Env activation works when explicit, overridden by predictive_exact=False
    monkeypatch.setenv("PREDICTIVE_EXACT_OPTIMIZATION", "ON")
    env_on = compile_source(NATIVE_MATH_SRC, optimization="O1")
    assert "lcg_mod" in env_on.predictive_lowered_functions
    override_off = compile_source(NATIVE_MATH_SRC, optimization="O1", predictive_exact=False)
    assert override_off.predictive_lowered_functions == ()


def test_native_elf_and_shared_so_exact_execution_up_to_1e12(tmp_path: Path) -> None:
    comp = compile_source(NATIVE_MATH_SRC, optimization="O1", predictive_exact=True)
    assert comp.ir is not None and comp.assembly is not None

    toolchain = NativeToolchain.detect()

    # 1. Standalone ELF binary executing lcg_mod(10^12, 7, 1_000_000_007) with zero Python
    elf_path = tmp_path / "lcg_1e12_bin"
    elf_asm = generate_native_assembly(comp.assembly, max_instructions=50_000_000)
    toolchain.build(elf_asm, elf_path)
    out_txt = subprocess.check_output([str(elf_path)], text=True).strip()
    m_prime = 1_000_000_007
    t12 = 10**12
    p3 = pow(3, t12, m_prime)
    expected_1e12 = (p3 * 7 + 5 * (p3 - 1) * ((m_prime + 1) // 2)) % m_prime
    assert out_txt == f"program returned: {expected_1e12}"

    # 2. Standalone FFI .so covering all lowered functions & runtime edge cases T=0..1e12
    so_path = tmp_path / "libpred_math.so"
    ffi_asm = generate_ffi_assembly(comp.assembly, max_instructions=50_000_000)
    toolchain.build_shared(ffi_asm, so_path)
    lib = ctypes.CDLL(str(so_path))

    for name, argtypes in (
        ("lcg_mod", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
        ("fib", [ctypes.c_int64]),
        ("fib_mod", [ctypes.c_int64, ctypes.c_int64]),
        ("sum_i", [ctypes.c_int64]),
        ("coupled2", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
        ("stride_sum", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
        ("neg_ctrl_nonlinear", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
    ):
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int64

    # LCG modular: fast path (m <= 3.037e9) and Peasant mulmod path (m = 10^15 + 37)
    for t_val in (0, 1, 2, 10, 10**3, 10**6, 10**9, 10**12):
        pt = pow(3, t_val, m_prime)
        exp_val = (pt * 7 + 5 * (pt - 1) * ((m_prime + 1) // 2)) % m_prime
        assert lib.lcg_mod(t_val, 7, m_prime) == exp_val

    big_m = 1_000_000_000_000_037  # > sqrt(I64_MAX): triggers pure-IR __s3_pred_mulmod_i64
    pt_big = pow(3, 10**9, big_m)
    inv2_big = (big_m + 1) // 2
    exp_big = (pt_big * 11 + 5 * (pt_big - 1) * inv2_big) % big_m
    assert lib.lcg_mod(10**9, 11, big_m) == exp_big

    # T=0 and negative fallback parity (including T=0 with m=0 and negative x0)
    assert lib.lcg_mod(0, 42, 0) == 42
    assert lib.lcg_mod(-5, 42, 97) == 42
    assert lib.lcg_mod(6, -5, 97) == execute_ir(comp.ir, entry="lcg_mod", arguments=[6, -5, 97])

    # Fibonacci checked i64 (0..91) & Fibonacci modular (up to 10^12, plus m=1 fallback parity)
    for n in (-3, 0, 1, 2, 10, 40, 91):
        exp_fib = 0 if n <= 0 else fast_doubling_fib(n)[0]
        assert lib.fib(n) == exp_fib
    assert lib.fib_mod(1, 1) == 1
    assert lib.fib_mod(5, 1) == 0
    for t_val in (0, 1, 2, 10, 10**6, 10**12):
        assert lib.fib_mod(t_val, m_prime) == fast_doubling_fib(t_val, mod=m_prime)[0]

    # Unmodular sum_i & stride_sum at T=10^9 / 10^12
    for n in (-2, 0, 1, 2, 10, 10**6, 10**9):
        exp_sum = 0 if n <= 0 else n * (n - 1) // 2
        assert lib.sum_i(n) == exp_sum
    assert lib.stride_sum(10**12, 100, 3) == 100 + 3 * (10**12)
    assert lib.stride_sum(10**12, 100, -5) == 100 - 5 * (10**12)

    # Coupled 2x2 modular affine up to T=10^12
    mat_a = [[2, 1], [1, 3]]
    vec_b = [1, 2]
    for t_val in (0, 1, 2, 10, 10**6, 10**12):
        exp_c = eval_affine_matrix(mat_a, vec_b, [1, 3], t_val, mod=m_prime)[0]
        assert lib.coupled2(t_val, 1, 3, m_prime) == exp_c

    # Negative control: nonlinear loop untouched & exact
    assert lib.neg_ctrl_nonlinear(10, 3, 97) == execute_ir(
        comp.ir, entry="neg_ctrl_nonlinear", arguments=[10, 3, 97]
    )

    # Overflow trap preservation: fib(92) in native ELF must trap just like conventional ELF!
    src_fib92 = NATIVE_MATH_SRC.replace("return lcg_mod(1000000000000, 7, 1000000007)", "return fib(92)")
    c_ovf = compile_source(src_fib92, optimization="O1", predictive_exact=True)
    assert c_ovf.assembly is not None
    ovf_bin = tmp_path / "fib92_ovf_bin"
    toolchain.build(generate_native_assembly(c_ovf.assembly), ovf_bin)
    proc = subprocess.run([str(ovf_bin)], capture_output=True, text=True)
    assert proc.returncode != 0
    assert "overflow" in (proc.stderr + proc.stdout).lower()
    # And execute_ir traps identically on fib(92)
    try:
        execute_ir(c_ovf.ir, entry="fib", arguments=[92])
        raise AssertionError("Expected NumericError overflow for fib(92)")
    except (IRExecutionError, NumericError):
        pass
