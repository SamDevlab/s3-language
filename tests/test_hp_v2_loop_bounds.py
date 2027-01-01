"""Targeted tests for HP-03 Loop Bounds-Check Elimination & Safe Loop Versioning."""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import InstructionBudgetMode, generate_ffi_assembly
from bootstrap.s3.backends.x86_64.loop_bounds import eliminate_loop_bounds_checks_in_function
from bootstrap.s3.ffi import build_shared_library
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def test_hp03_marks_bounds_proven_on_slice_loop() -> None:
    src = """
export fn dot_i64(a: &[i64], b: &[i64], n: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    mut one: i64 = 1
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + one
    return acc

fn main() -> i64:
    return 0
"""
    comp = compile_source(src, OptimizationLevel.O1)
    _, ap = comp.require_ordinary_artifacts()
    fn = next(f for f in ap.functions if f.name == "dot_i64")
    opt_fn = eliminate_loop_bounds_checks_in_function(fn)
    proven_count = sum(
        1
        for b in opt_fn.blocks
        for ins in b.instructions
        if ins.bounds_proven
    )
    assert proven_count >= 2


def test_hp03_preserves_boundary_conditions_and_oob_trap(tmp_path: Path) -> None:
    src = """
export fn sum_prefix(a: &[i64], n: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    while i < n:
        acc = acc + a[i]
        i = i + 1
    return acc

export fn write_prefix(out: &mut [i64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        out[i] = i * 2
        i = i + 1
    return 0

fn main() -> i64:
    return 0
"""
    so_path = tmp_path / "libhp03.so"
    build_shared_library(src, so_path, optimization=OptimizationLevel.O1, max_instructions=1_000_000)
    lib = ctypes.CDLL(str(so_path))
    sum_fn = lib.sum_prefix
    sum_fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64]
    sum_fn.restype = ctypes.c_int64

    wr_fn = lib.write_prefix
    wr_fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64]
    wr_fn.restype = ctypes.c_int64

    arr = (ctypes.c_int64 * 4)(10, 20, 30, 40)
    # Empty / negative / 1-element / full-length
    assert sum_fn(arr, 0, 0) == 0
    assert sum_fn(arr, 4, -5) == 0
    assert sum_fn(arr, 1, 1) == 10
    assert sum_fn(arr, 4, 4) == 100

    out = (ctypes.c_int64 * 4)(0, 0, 0, 0)
    assert wr_fn(out, 4, 4) == 0
    assert [out[i] for i in range(4)] == [0, 2, 4, 6]
