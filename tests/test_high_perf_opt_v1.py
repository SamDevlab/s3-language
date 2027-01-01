from __future__ import annotations

import ctypes
from pathlib import Path

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


_KERNEL_SRC = """
export fn sum_slice(a: &[i64], n: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    mut one: i64 = 1
    while i < n:
        acc = acc + a[i]
        i = i + one
    return acc

fn main() -> i64:
    return 0
"""


def test_hp_v1_o1_reduces_bounds_init_checks_and_preserves_parity(tmp_path: Path) -> None:
    _, ap_o0 = compile_source(_KERNEL_SRC, OptimizationLevel.O0).require_ordinary_artifacts()
    _, ap_o1 = compile_source(_KERNEL_SRC, OptimizationLevel.O1).require_ordinary_artifacts()

    asm_o0 = X8664Backend(register_allocation=False)._generate_ffi(ap_o0)
    asm_o1 = X8664Backend(register_allocation=True)._generate_ffi(ap_o1)

    # HP-06: coalesced prologue zeroing uses dword/qword stores in O1
    assert "mov qword ptr" in asm_o1 or "mov dword ptr" in asm_o1
    # HP-01 + HP-08-local: significantly fewer failure jumps than O0
    assert asm_o1.count(".L__s3_failure_site_") < asm_o0.count(".L__s3_failure_site_")

    so_o1 = NativeToolchain.detect().build_shared(asm_o1, tmp_path / "sum_o1.so")
    lib = ctypes.CDLL(str(so_o1))
    lib.sum_slice.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64]
    lib.sum_slice.restype = ctypes.c_int64
    arr = (ctypes.c_int64 * 10)(*range(1, 11))
    assert lib.sum_slice(arr, 10, 10) == 55
