from __future__ import annotations

import ctypes
from pathlib import Path

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


_SLICE_SRC = """
export fn sum_f64(b: &[f64], n: i64) -> f64:
    mut acc: f64 = 0.0
    mut i: i64 = 0
    mut one: i64 = 1
    while i < n:
        acc = acc + b[i]
        i = i + one
    return acc

export fn sum_i64(a: &[i64], n: i64) -> i64:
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


def test_hp10_direct_tsload_addressing_and_parity(tmp_path: Path) -> None:
    _, ap_o1 = compile_source(_SLICE_SRC, OptimizationLevel.O1).require_ordinary_artifacts()
    asm_o1 = X8664Backend(register_allocation=True)._generate_ffi(ap_o1)

    # HP-10: TSLOAD uses direct physical SIB addressing [base + idx * 8] instead of scratch r10/rax staging
    assert any(
        "* 8]" in line and "[r10 +" not in line and "[r11 +" not in line
        for line in asm_o1.splitlines()
        if line.lstrip().startswith("mov")
    )

    so_o1 = NativeToolchain.detect().build_shared(asm_o1, tmp_path / "hp10_o1.so")
    lib = ctypes.CDLL(str(so_o1))
    lib.sum_f64.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    lib.sum_f64.restype = ctypes.c_double
    lib.sum_i64.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64]
    lib.sum_i64.restype = ctypes.c_int64

    a = (ctypes.c_int64 * 6)(1, -2, 3, 0, 5, -1)
    b = (ctypes.c_double * 6)(1.5, 2.5, 3.25, 4.0, 5.75, 6.0)
    assert lib.sum_f64(b, 6, 6) == 23.0
    assert lib.sum_f64(b, 6, 0) == 0.0
    assert lib.sum_i64(a, 6, 6) == 6
    assert lib.sum_i64(a, 6, 1) == 1

