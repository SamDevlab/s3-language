from __future__ import annotations

import ctypes
import platform
import subprocess
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64.backend import generate_ffi_assembly, generate_native_assembly
from bootstrap.s3.backends.x86_64.toolchain import NativeToolchain
from bootstrap.s3.ir_emulator import IRExecutionError, execute_ir
from bootstrap.s3.numeric import NumericError
from bootstrap.s3.pipeline import compile_source
from bootstrap.s3.predictive_verifier import CorrectnessClass

SCEV_CRCHAIN_SRC = """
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
        acc = acc + a * i * i + b * i + c + i * i + 2 * i + 1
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

export fn strided_inclusive_temp(n: i64, a: i64) -> i64:
    mut i: i64 = 1
    mut acc: i64 = 0
    while i <= n:
        tmp: i64 = (a + i) * i
        acc = acc + tmp
        i = i + 3
    return acc

export fn neg_ctrl_div(n: i64) -> i64:
    mut i: i64 = 1
    mut acc: i64 = 0
    while i < n:
        acc = acc + n / i
        i = i + 1
    return acc

export fn neg_ctrl_cyclic_mul(n: i64) -> i64:
    mut i: i64 = 1
    mut acc: i64 = 1
    while i < n:
        acc = acc * i
        i = i + 1
    return acc

export fn neg_ctrl_live_temp(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    mut last_sq: i64 = 0
    while i < n:
        last_sq = i * i
        acc = acc + last_sq
        i = i + 1
    return acc + last_sq

fn main() -> i64:
    return sum_i2(100000)
"""


def _fn_ir(comp, name: str):
    assert comp.ir is not None
    return next(f for f in comp.ir.functions if f.name == name)


def test_scev_crchain_lowering_certifies_and_skips_negative_controls() -> None:
    c_off = compile_source(SCEV_CRCHAIN_SRC, optimization="O1", predictive_exact=False, predictive_small_t_cutoff=4)
    c_on = compile_source(SCEV_CRCHAIN_SRC, optimization="O1", predictive_exact=True, predictive_small_t_cutoff=4)
    assert c_off.predictive_lowered_functions == ()
    assert c_off.predictive_certificates == ()
    assert c_on.ir is not None and c_off.ir is not None

    lowered = set(c_on.predictive_lowered_functions)
    assert {"sum_i2", "poly_acc", "triangular_cubic", "strided_inclusive_temp"} <= lowered
    assert "neg_ctrl_div" not in lowered
    assert "neg_ctrl_cyclic_mul" not in lowered
    assert "neg_ctrl_live_temp" not in lowered

    scev_certs = [c for c in c_on.predictive_certificates if c.transformation_id.endswith("_scev_v5")]
    assert len(scev_certs) >= 4
    for cert in scev_certs:
        assert cert.correctness_class == CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED
        assert cert.checker_result in ("ACCEPTED", "STATIC_GUARDED")
        assert cert.allows_execution(allow_static_guarded=True)


def test_scev_crchain_boundary_cutoff_and_large_t_ir_parity() -> None:
    cutoff = 8
    c_off = compile_source(SCEV_CRCHAIN_SRC, optimization="O1", predictive_exact=False, predictive_small_t_cutoff=cutoff)
    c_on = compile_source(SCEV_CRCHAIN_SRC, optimization="O1", predictive_exact=True, predictive_small_t_cutoff=cutoff)
    assert c_off.ir is not None and c_on.ir is not None

    # Exact parity across T=0, T=1, T=cutoff-1, T=cutoff, negative n, positive params
    for n in (-5, 0, 1, 2, cutoff - 1, cutoff, cutoff + 5, 25):
        assert execute_ir(c_on.ir, entry="sum_i2", arguments=[n]) == execute_ir(
            c_off.ir, entry="sum_i2", arguments=[n]
        )
        assert execute_ir(c_on.ir, entry="triangular_cubic", arguments=[n]) == execute_ir(
            c_off.ir, entry="triangular_cubic", arguments=[n]
        )
        for a in (-7, 0, 5):
            assert execute_ir(c_on.ir, entry="poly_acc", arguments=[n, a, -3, 11]) == execute_ir(
                c_off.ir, entry="poly_acc", arguments=[n, a, -3, 11]
            )
            assert execute_ir(c_on.ir, entry="strided_inclusive_temp", arguments=[n, a]) == execute_ir(
                c_off.ir, entry="strided_inclusive_temp", arguments=[n, a]
            )

    # Large-T closed-form O(1) IR execution matches exact closed-form math for T=100_000
    n_large = 100_000
    expected_sum_i2 = (n_large - 1) * n_large * (2 * n_large - 1) // 6
    assert execute_ir(c_on.ir, entry="sum_i2", arguments=[n_large]) == expected_sum_i2

    n_cub = 5_000
    # s1 updates to sum_{j=0}^{k} j^2 BEFORE s2 += s1, so j^2 contributes (n_cub - j) times
    expected_tri = sum((n_cub - j) * j * j for j in range(n_cub))
    assert execute_ir(c_on.ir, entry="triangular_cubic", arguments=[n_cub]) == expected_tri


def test_scev_crchain_overflow_fallback_and_intermediate_trap_parity() -> None:
    ovf_src = """
export fn neg_static_overflow() -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < 10000000:
        acc = acc + i * i
        i = i + 1
    return acc

export fn scaled_sq_ovf(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    mut huge: i64 = 1000000000000000
    while i < n:
        acc = acc + huge * i * i
        i = i + 1
    return acc

export fn cancel_overflow(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    mut huge: i64 = 1000000000000000
    while i < n:
        tmp: i64 = huge * i * i
        acc = acc + tmp - huge * i * i + i * i
        i = i + 1
    return acc

fn main() -> i64:
    return cancel_overflow(10)
"""
    c_off = compile_source(ovf_src, optimization="O1", predictive_exact=False, predictive_small_t_cutoff=4)
    c_on = compile_source(ovf_src, optimization="O1", predictive_exact=True, predictive_small_t_cutoff=4)
    assert c_on.ir is not None and c_off.ir is not None
    assert "neg_static_overflow" not in c_on.predictive_lowered_functions
    assert "scaled_sq_ovf" in c_on.predictive_lowered_functions
    assert "cancel_overflow" in c_on.predictive_lowered_functions

    # Safe small input works
    assert execute_ir(c_on.ir, entry="scaled_sq_ovf", arguments=[10]) == 285_000_000_000_000_000
    assert execute_ir(c_on.ir, entry="cancel_overflow", arguments=[10]) == 285

    # Overflowing scaled_sq_ovf(50) falls back to unmodified loop and raises identical NumericError
    with pytest.raises((NumericError, IRExecutionError)):
        execute_ir(c_off.ir, entry="scaled_sq_ovf", arguments=[50])
    with pytest.raises((NumericError, IRExecutionError)):
        execute_ir(c_on.ir, entry="scaled_sq_ovf", arguments=[50])

    # Intermediate term huge * i * i overflows at n=150 even though net delta is i*i; guard falls back & traps!
    with pytest.raises((NumericError, IRExecutionError)):
        execute_ir(c_off.ir, entry="cancel_overflow", arguments=[150])
    with pytest.raises((NumericError, IRExecutionError)):
        execute_ir(c_on.ir, entry="cancel_overflow", arguments=[150])


def test_scev_crchain_selector_static_small_t_gating() -> None:
    src = """
export fn small_static_sq() -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < 5:
        acc = acc + i * i
        i = i + 1
    return acc

fn main() -> i64:
    return small_static_sq()
"""
    c_gated = compile_source(src, optimization="O1", predictive_exact=True)
    assert "small_static_sq" not in c_gated.predictive_lowered_functions
    assert execute_ir(c_gated.ir, entry="small_static_sq", arguments=[]) == 30

    c_forced = compile_source(src, optimization="O1", predictive_exact=True, predictive_small_t_cutoff=4)
    assert "small_static_sq" in c_forced.predictive_lowered_functions
    assert execute_ir(c_forced.ir, entry="small_static_sq", arguments=[]) == 30


def test_scev_crchain_native_elf_and_so_parity(tmp_path: Path) -> None:
    comp = compile_source(SCEV_CRCHAIN_SRC, optimization="O1", predictive_exact=True, predictive_small_t_cutoff=4)
    assert comp.ir is not None and comp.assembly is not None
    assert "sum_i2" in comp.predictive_lowered_functions

    ffi_asm = generate_ffi_assembly(comp.assembly, max_instructions=50_000_000)
    elf_asm = generate_native_assembly(comp.assembly, max_instructions=50_000_000)
    assert len(ffi_asm) > 0 and len(elf_asm) > 0

    if platform.system() != "Linux":
        return

    toolchain = NativeToolchain.detect()
    elf_path = tmp_path / "scev_crchain_bin"
    toolchain.build(elf_asm, elf_path)
    out_txt = subprocess.check_output([str(elf_path)], text=True).strip()
    n_large = 100_000
    assert out_txt == f"program returned: {(n_large - 1) * n_large * (2 * n_large - 1) // 6}"

    so_path = tmp_path / "libscev_crchain.so"
    toolchain.build_shared(ffi_asm, so_path)
    lib = ctypes.CDLL(str(so_path))

    for name, argtypes in (
        ("sum_i2", [ctypes.c_int64]),
        ("poly_acc", [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
        ("triangular_cubic", [ctypes.c_int64]),
        ("strided_inclusive_temp", [ctypes.c_int64, ctypes.c_int64]),
        ("neg_ctrl_live_temp", [ctypes.c_int64]),
    ):
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int64

    assert lib.sum_i2(-5) == 0
    assert lib.sum_i2(0) == 0
    assert lib.sum_i2(3) == 5
    assert lib.sum_i2(100_000) == 333328333350000
    assert lib.poly_acc(50, 3, -4, 7) == execute_ir(comp.ir, entry="poly_acc", arguments=[50, 3, -4, 7])
    assert lib.triangular_cubic(1000) == execute_ir(comp.ir, entry="triangular_cubic", arguments=[1000])
    assert lib.strided_inclusive_temp(100, -10) == execute_ir(comp.ir, entry="strided_inclusive_temp", arguments=[100, -10])
    assert lib.neg_ctrl_live_temp(10) == execute_ir(comp.ir, entry="neg_ctrl_live_temp", arguments=[10])
