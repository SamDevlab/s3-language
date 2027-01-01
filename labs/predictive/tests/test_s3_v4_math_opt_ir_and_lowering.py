"""Tests for S3 Predictive Compute V4 Wave 3: MathOptIR & generalized native lowering."""

from __future__ import annotations

import ctypes
from pathlib import Path

from bootstrap.s3.backends.x86_64 import (
    NativeToolchain,
    generate_ffi_assembly,
)
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.numeric import I64_MAX, NumericError
from bootstrap.s3.pipeline import compile_source
from labs.predictive.predictive_compute_v2 import predictive_analyze, predictive_execute_ir, predictive_verify
from bootstrap.s3.predictive_math_ir import (
    ArithmeticDomain,
    MathematicalOptimizationPlan,
    MathOptIR,
    canonicalize_arithmetic_domain,
)
from bootstrap.s3.predictive_verifier import CorrectnessClass


def _mat_mul_mod(a: list[list[int]], b: list[list[int]], m: int) -> list[list[int]]:
    n = len(a)
    out = [[0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = a[i][k]
            if aik == 0:
                continue
            for j in range(n):
                out[i][j] = (out[i][j] + aik * b[k][j]) % m
    return out


def _eval_mat_pow_mod(mat: list[list[int]], vec: list[int], steps: int, m: int) -> list[int]:
    if m <= 0 or steps <= 0:
        return list(vec)
    n = len(vec)
    res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = [[v % m for v in row] for row in mat]
    e = steps
    while e > 0:
        if e & 1:
            res = _mat_mul_mod(res, base, m)
        e >>= 1
        if e > 0:
            base = _mat_mul_mod(base, base, m)
    out = [0] * n
    for i in range(n):
        acc = 0
        for j in range(n):
            acc = (acc + res[i][j] * vec[j]) % m
        out[i] = acc
    return out


MATH_OPT_V4_SRC = """
record Pair:
    a: i64
    b: i64

export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        raw: i64 = 3 * x + 5
        x = raw - (raw / m) * m
        i = i + 1
    return x

export fn fib_mod(n: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut a: i64 = 0
    mut b: i64 = 1
    while i < n:
        raw: i64 = a + b
        t: i64 = raw - (raw / m) * m
        a = b
        b = t
        i = i + 1
    return a

export fn tribonacci_mod(n: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut a: i64 = 0
    mut b: i64 = 1
    mut c: i64 = 1
    while i < n:
        raw: i64 = a + b + c
        nxt: i64 = raw - (raw / m) * m
        a = b
        b = c
        c = nxt
        i = i + 1
    return a

export fn tetranacci_mod(n: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut a: i64 = 0
    mut b: i64 = 0
    mut c: i64 = 0
    mut d: i64 = 1
    while i < n:
        raw: i64 = a + b + c + d
        nxt: i64 = raw - (raw / m) * m
        a = b
        b = c
        c = d
        d = nxt
        i = i + 1
    return a

export fn coupled3_mod(n: i64, x0: i64, y0: i64, z0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    mut y: i64 = y0
    mut z: i64 = z0
    while i < n:
        rx: i64 = 2 * x + y + 1
        ry: i64 = x + 3 * y + z + 2
        rz: i64 = y + 2 * z + 3
        nx: i64 = rx - (rx / m) * m
        ny: i64 = ry - (ry / m) * m
        nz: i64 = rz - (rz / m) * m
        x = nx
        y = ny
        z = nz
        i = i + 1
    return x + y + z

export fn lcg_dyn(n: i64, a: i64, b: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        raw: i64 = a * x + b
        x = raw - (raw / m) * m
        i = i + 1
    return x

export fn lcg_dyn_shifted(n: i64, a: i64, b: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        raw: i64 = a * (x + 1) + b
        x = raw - (raw / m) * m
        i = i + 1
    return x

export fn sum_mod_ind(n: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut s: i64 = 0
    while i < n:
        raw: i64 = 3 * s + 2 * i + 1
        s = raw - (raw / m) * m
        i = i + 1
    return s

export fn for_fib_pair(n: tryte) -> Pair:
    mut a: i64 = 0
    mut b: i64 = 1
    for i: tryte in range(0, n):
        t: i64 = a + b
        a = b
        b = t
    return Pair(a=a, b=b)

export fn call_for_fib_pair(n: tryte) -> i64:
    p: Pair = for_fib_pair(n)
    return p.a * 100000 + p.b

export fn sum_range(start: i64, end_v: i64, s0: i64, d: i64) -> i64:
    mut i: i64 = start
    mut s: i64 = s0
    while i < end_v:
        s = s + i + d
        i = i + 1
    return s

export fn scalar_zero_slope(n: i64, x0: i64, c: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = c
        i = i + 1
    return x

export fn scalar_neg_one(n: i64, x0: i64, c: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = c - x
        i = i + 1
    return x

export fn scalar_pow2_checked(n: i64, x0: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        x = 2 * x + 1
        i = i + 1
    return x

export fn fib_shifted(n: i64) -> i64:
    mut i: i64 = 0
    mut a: i64 = 1
    mut b: i64 = 0
    while i < n:
        t: i64 = a + b
        a = b
        b = t
        i = i + 1
    return a

export fn main() -> i64:
    return tribonacci_mod(10, 1000000007)
"""


def test_math_opt_ir_structure_domain_canonicalization_and_sha_binding() -> None:
    assert canonicalize_arithmetic_domain(ArithmeticDomain.INT_UNBOUNDED) == ArithmeticDomain.MATHEMATICAL_INTEGER
    assert canonicalize_arithmetic_domain(ArithmeticDomain.I64_CHECKED) == ArithmeticDomain.SIGNED_I64_CHECKED
    assert canonicalize_arithmetic_domain(ArithmeticDomain.I64_WRAPPING) == ArithmeticDomain.UNSIGNED_FIXED_WIDTH
    assert canonicalize_arithmetic_domain(ArithmeticDomain.MODULAR) == ArithmeticDomain.MODULAR_ARITHMETIC
    assert canonicalize_arithmetic_domain(ArithmeticDomain.F64) == ArithmeticDomain.STRICT_F64
    assert (
        canonicalize_arithmetic_domain(ArithmeticDomain.F64, allow_fp_reassociation=True)
        == ArithmeticDomain.RELAXED_F64
    )
    assert MathOptIR is MathematicalOptimizationPlan

    comp = compile_source(MATH_OPT_V4_SRC, optimization="O1", predictive_exact=True)
    assert comp.ir is not None

    expected_lowered = {
        "lcg_mod",
        "fib_mod",
        "tribonacci_mod",
        "tetranacci_mod",
        "coupled3_mod",
        "lcg_dyn",
        "lcg_dyn_shifted",
        "sum_mod_ind",
        "for_fib_pair",
        "sum_range",
        "scalar_zero_slope",
        "scalar_neg_one",
        "scalar_pow2_checked",
    }
    assert expected_lowered.issubset(set(comp.predictive_lowered_functions))
    assert "fib_shifted" not in comp.predictive_lowered_functions

    base_mod = compile_source(MATH_OPT_V4_SRC, optimization="O1", predictive_exact=False).ir
    assert base_mod is not None

    rec_sh = predictive_analyze(base_mod, "fib_shifted")[0]
    assert rec_sh.specialization != "FIBONACCI_FAST_DOUBLING"

    cert_by_fn: dict[str, object] = {}
    for cert in comp.predictive_certificates:
        if cert.transformation_id.startswith("predictive_native_ir_"):
            fname = cert.transformation_id.removeprefix("predictive_native_ir_").removesuffix("_v3")
            cert_by_fn[fname] = cert

    required_keys = {
        "STATE_VECTOR",
        "TRANSITION_OPERATOR",
        "ARITHMETIC_DOMAIN",
        "INITIAL_STATE",
        "ITERATION_COUNT",
        "PRECONDITIONS",
        "VERIFICATION_EVIDENCE",
    }
    for fname in ("lcg_mod", "fib_mod", "tribonacci_mod", "tetranacci_mod", "sum_mod_ind", "for_fib_pair"):
        recs = predictive_analyze(base_mod, fname)
        assert recs and recs[0].recognized is True
        plan = recs[0].math_opt_plan
        assert isinstance(plan, MathOptIR)
        plan_dict = plan.to_dict()
        assert required_keys.issubset(plan_dict.keys())
        sha = plan.plan_sha256()
        assert len(sha) == 64
        cert = cert_by_fn[fname]
        assert cert.correctness_class == CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED
        assert f"math_opt_ir_sha={sha}" in cert.preconditions

    rec_trib = predictive_analyze(base_mod, "tribonacci_mod")[0]
    assert rec_trib.math_opt_plan is not None
    assert rec_trib.math_opt_plan.verification_evidence.lowering_strategy == "MODULAR_3X3_GENERAL_MATPOW"
    assert rec_trib.math_opt_plan.arithmetic_domain.canonical_domain == ArithmeticDomain.MODULAR_ARITHMETIC

    rec_ind = predictive_analyze(base_mod, "sum_mod_ind")[0]
    assert rec_ind.unreduced_induction_state_index is not None
    assert rec_ind.math_opt_plan is not None
    assert "INDUCTION" in (rec_ind.math_opt_plan.verification_evidence.lowering_strategy or "")

    rec_for = predictive_analyze(base_mod, "for_fib_pair")[0]
    assert rec_for.loop_kind == "for"
    assert len(rec_for.output_state_indices) == 2
    assert rec_for.math_opt_plan is not None
    assert rec_for.math_opt_plan.arithmetic_domain.canonical_domain == ArithmeticDomain.SIGNED_I64_CHECKED


def test_generalized_recurrences_ir_parity_and_fallbacks() -> None:
    base_comp = compile_source(MATH_OPT_V4_SRC, optimization="O1", predictive_exact=False)
    opt_comp = compile_source(
        MATH_OPT_V4_SRC,
        optimization="O1",
        predictive_exact=True,
    )
    assert base_comp.ir is not None and opt_comp.ir is not None

    # 1. k=3 Tribonacci mod m & k=4 Tetranacci mod m & coupled 3x3 mod m parity + edge fallbacks
    for t_val in (-3, 0, 1, 2, 10, 64):
        for mod_val in (97, 1_000_000_007):
            for fn_name, args in (
                ("tribonacci_mod", [t_val, mod_val]),
                ("tetranacci_mod", [t_val, mod_val]),
                ("coupled3_mod", [t_val, 3, 5, 7, mod_val]),
            ):
                assert execute_ir(opt_comp.ir, entry=fn_name, arguments=args) == execute_ir(
                    base_comp.ir, entry=fn_name, arguments=args
                )

    # Edge fallback: m=1 (initial state c=1 >= m -> pure shift fallback needed!)
    for fn_name, args in (
        ("tribonacci_mod", [0, 1]),
        ("tribonacci_mod", [5, 1]),
        ("tetranacci_mod", [0, 1]),
        ("tetranacci_mod", [5, 1]),
        ("tribonacci_mod", [0, 0]),
    ):
        assert execute_ir(opt_comp.ir, entry=fn_name, arguments=args) == execute_ir(
            base_comp.ir, entry=fn_name, arguments=args
        )

    # Negative modulus must fall back cleanly to identical result as conventional IR;
    # zero modulus must trap identically in lowered IR and conventional IR
    assert execute_ir(opt_comp.ir, entry="tribonacci_mod", arguments=[5, -7]) == execute_ir(
        base_comp.ir, entry="tribonacci_mod", arguments=[5, -7]
    )
    for fn_name, args in (("tribonacci_mod", [5, 0]), ("tetranacci_mod", [5, 0])):
        for label, mod_ir in (("opt", opt_comp.ir), ("base", base_comp.ir)):
            try:
                execute_ir(mod_ir, entry=fn_name, arguments=args)
                raise AssertionError(f"Expected error for {label} {fn_name}({args})")
            except (IRExecutionError, NumericError):
                pass

    # 2. 5-param dynamic coefficients lcg_dyn & lcg_dyn_shifted
    for args in (
        [-2, 5, 7, 11, 97],
        [0, 5, 7, 11, 97],
        [1, 5, 7, 11, 97],
        [17, 5, 7, 11, 97],
        [65, -3, 9, -4, 1_000_000_007],
        [6, 3, 5, 0, 0],
    ):
        for fn_name in ("lcg_dyn", "lcg_dyn_shifted"):
            if args[-1] == 0:
                try:
                    execute_ir(opt_comp.ir, entry=fn_name, arguments=args)
                    raise AssertionError("Expected modulo-by-zero trap")
                except (IRExecutionError, NumericError):
                    continue
            assert execute_ir(opt_comp.ir, entry=fn_name, arguments=args) == execute_ir(
                base_comp.ir, entry=fn_name, arguments=args
            )

    # 3. Modular recurrence with unreduced induction: parity + near-I64_MAX fallback/guard
    for n in (-2, 0, 1, 2, 10, 64, 100):
        assert execute_ir(opt_comp.ir, entry="sum_mod_ind", arguments=[n, 1_000_000_007]) == execute_ir(
            base_comp.ir, entry="sum_mod_ind", arguments=[n, 1_000_000_007]
        )
    # Near-I64_MAX modulus forces conservative matpow fallback -> matches baseline
    huge_m = (1 << 62) + 3
    assert execute_ir(opt_comp.ir, entry="sum_mod_ind", arguments=[10, huge_m]) == execute_ir(
        base_comp.ir, entry="sum_mod_ind", arguments=[10, huge_m]
    )
    cert_ovf = predictive_verify(base_comp.ir, "sum_mod_ind", arguments=[10, huge_m])
    assert cert_ovf.correctness_class == CorrectnessClass.REJECTED

    # 4. S3 for-loop + multi-return record Pair
    for n in (-3, 0, 1, 2, 10, 40, 80):
        got = execute_ir(opt_comp.ir, entry="for_fib_pair", arguments=[n])
        exp = execute_ir(base_comp.ir, entry="for_fib_pair", arguments=[n])
        assert got == exp
        pred = predictive_execute_ir(base_comp.ir, "for_fib_pair", [n])
        assert pred.final_state == exp

    # 5. Dynamic unmodular sum_range, scalar a==0, scalar a==-1, scalar a==2, and shifted fib [1,0]
    for args in (
        [5, 5, 10, 3],
        [8, 3, 10, 3],
        [-5, 25, 100, -4],
        [10, 75, -7, 2],
    ):
        assert execute_ir(opt_comp.ir, entry="sum_range", arguments=args) == execute_ir(
            base_comp.ir, entry="sum_range", arguments=args
        )

    for fn_name in ("scalar_zero_slope", "scalar_neg_one"):
        for n in (-1, 0, 1, 2, 15, 64, 65):
            for x0, c in ((7, 42), (-9, 13)):
                assert execute_ir(opt_comp.ir, entry=fn_name, arguments=[n, x0, c]) == execute_ir(
                    base_comp.ir, entry=fn_name, arguments=[n, x0, c]
                )

    for n in (-1, 0, 1, 5, 30, 61):
        assert execute_ir(opt_comp.ir, entry="scalar_pow2_checked", arguments=[n, 0]) == execute_ir(
            base_comp.ir, entry="scalar_pow2_checked", arguments=[n, 0]
        )
    # Overflow check at n=63 for 2*x + 1 starting at 0 -> 2^63 - 1 succeeds, n=64 overflows
    assert execute_ir(opt_comp.ir, entry="scalar_pow2_checked", arguments=[63, 0]) == I64_MAX
    try:
        execute_ir(opt_comp.ir, entry="scalar_pow2_checked", arguments=[64, 0])
        raise AssertionError("Expected overflow for scalar_pow2_checked(64, 0)")
    except (IRExecutionError, NumericError):
        pass

    # Shifted fib starting (1, 0) must not misclassify as standard (0, 1) fast-doubling
    for n in (-2, 0, 1, 2, 3, 10, 40, 91):
        assert execute_ir(opt_comp.ir, entry="fib_shifted", arguments=[n]) == execute_ir(
            base_comp.ir, entry="fib_shifted", arguments=[n]
        )


def test_generalized_native_so_execution_up_to_1e12(tmp_path: Path) -> None:
    comp = compile_source(
        MATH_OPT_V4_SRC,
        optimization="O1",
        predictive_exact=True,
    )
    assert comp.assembly is not None

    toolchain = NativeToolchain.detect()
    so_path = tmp_path / "libpred_v4_general.so"
    ffi_asm = generate_ffi_assembly(comp.assembly, max_instructions=50_000_000)
    toolchain.build_shared(ffi_asm, so_path)
    lib = ctypes.CDLL(str(so_path))

    specs = (
        ("tribonacci_mod", [ctypes.c_int64, ctypes.c_int64]),
        ("tetranacci_mod", [ctypes.c_int64, ctypes.c_int64]),
        ("coupled3_mod", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
        ("lcg_dyn", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
        ("lcg_dyn_shifted", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
        ("sum_mod_ind", [ctypes.c_int64, ctypes.c_int64]),
        ("call_for_fib_pair", [ctypes.c_int64]),
        ("sum_range", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
        ("scalar_zero_slope", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
        ("scalar_neg_one", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
        ("scalar_pow2_checked", [ctypes.c_int64, ctypes.c_int64]),
        ("fib_shifted", [ctypes.c_int64]),
    )
    for name, argtypes in specs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int64

    m_prime = 1_000_000_007

    # 1. k=3 Tribonacci & k=4 Tetranacci & coupled 3x3 up to T=10^12
    trib_mat = [[0, 1, 0], [0, 0, 1], [1, 1, 1]]
    tetra_mat = [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 1, 1]]
    c3_mat = [
        [2, 1, 0, 1],
        [1, 3, 1, 2],
        [0, 1, 2, 3],
        [0, 0, 0, 1],
    ]
    for t_val in (0, 1, 2, 10, 10**6, 10**9, 10**12):
        assert lib.tribonacci_mod(t_val, m_prime) == _eval_mat_pow_mod(trib_mat, [0, 1, 1], t_val, m_prime)[0]
        assert lib.tetranacci_mod(t_val, m_prime) == _eval_mat_pow_mod(tetra_mat, [0, 0, 0, 1], t_val, m_prime)[0]
        c3_out = _eval_mat_pow_mod(c3_mat, [3, 5, 7, 1], t_val, m_prime)
        assert lib.coupled3_mod(t_val, 3, 5, 7, m_prime) == c3_out[0] + c3_out[1] + c3_out[2]

    # 2. 5-param dynamic coefficient LCG up to T=10^12 (including 64-bit peasant mulmod path)
    big_m = 1_000_000_000_000_037
    for m_val in (m_prime, big_m):
        for t_val in (0, 1, 10**6, 10**12):
            exp_dyn = _eval_mat_pow_mod([[5, 7], [0, 1]], [11, 1], t_val, m_val)[0]
            assert lib.lcg_dyn(t_val, 5, 7, 11, m_val) == exp_dyn
            exp_sh = _eval_mat_pow_mod([[5, 5 + 7], [0, 1]], [11, 1], t_val, m_val)[0]
            assert lib.lcg_dyn_shifted(t_val, 5, 7, 11, m_val) == exp_sh

    # 3. Modular + unreduced induction up to T=10^9
    ind_mat = [
        [3, 2, 1],
        [0, 1, 1],
        [0, 0, 1],
    ]
    for t_val in (0, 1, 2, 64, 10**6, 10**9):
        assert lib.sum_mod_ind(t_val, m_prime) == _eval_mat_pow_mod(ind_mat, [0, 0, 1], t_val, m_prime)[0]

    # 4. S3 for-loop + record Pair wrapper
    assert lib.call_for_fib_pair(20) == 6765 * 100000 + 10946

    # 5. Unmodular sum_range, scalar_zero_slope, scalar_neg_one, scalar_pow2_checked, fib_shifted up to T=10^12
    assert lib.sum_range(-100, 1_000_000, 50, 3) == (
        50 + (1_000_000 + 100) * (-100 + 999_999) // 2 + 3 * (1_000_000 + 100)
    )
    assert lib.scalar_zero_slope(10**12, 7, 99) == 99
    assert lib.scalar_neg_one(10**12, 7, 42) == 7
    assert lib.scalar_neg_one(10**12 + 1, 7, 42) == 35
    assert lib.scalar_pow2_checked(63, 0) == I64_MAX
    assert lib.fib_shifted(10) == 34
