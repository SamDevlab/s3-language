"""Targeted tests for HP-02 Assembly-level Scalar Promotion."""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

from bootstrap.s3.assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyMemoryObject,
    AssemblyOpcode,
    AssemblyType,
)
from bootstrap.s3.backends.x86_64.scalar_promotion import promote_function_scalars
from bootstrap.s3.ffi import build_shared_library
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def test_hp02_promotes_loop_scalars_and_preserves_escaping_or_uninit() -> None:
    src = """
export fn sum_diamond(n: i64, flag: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    while i < n:
        mut step: i64 = 1
        match flag <=> 0:
            1:
                step = 2
            0:
                step = 1
            -1:
                step = 1
        acc = acc + i * step
        i = i + 1
    return acc

fn main() -> i64:
    return 0
"""
    comp = compile_source(src, OptimizationLevel.O1)
    _, ap = comp.require_ordinary_artifacts()
    fn = next(f for f in ap.functions if f.name == "sum_diamond")
    assert len(fn.memory_objects) >= 3
    promoted = promote_function_scalars(fn)
    assert len(promoted.memory_objects) == 0


def test_hp02_forbids_promotion_on_uninitialized_branch() -> None:
    fn = AssemblyFunction(
        name="uninit_branch",
        return_type=AssemblyType.I64,
        parameters=(),
        register_types=(
            (0, AssemblyType.TRIT),
            (1, AssemblyType.I64),
            (2, AssemblyType.I64),
        ),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TBR3, (0,), labels=("then", "else", "else")),
                ),
            ),
            AssemblyBlock(
                "then",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (2,), immediate=7),
                    AssemblyInstruction(AssemblyOpcode.TSTORE, (1, 2), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TJMP, labels=("join",)),
                ),
            ),
            AssemblyBlock(
                "else",
                (
                    AssemblyInstruction(AssemblyOpcode.TJMP, labels=("join",)),
                ),
            ),
            AssemblyBlock(
                "join",
                (
                    AssemblyInstruction(AssemblyOpcode.TLOAD, (2, 1), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TRET, (2,)),
                ),
            ),
        ),
        memory_objects=(
            AssemblyMemoryObject(0, AssemblyType.I64, length=1, mutable=True),
        ),
    )
    promoted = promote_function_scalars(fn)
    assert len(promoted.memory_objects) == 1


def test_hp02_forbids_promotion_when_address_taken() -> None:
    fn = AssemblyFunction(
        name="addr_taken",
        return_type=AssemblyType.I64,
        parameters=(),
        register_types=(
            (0, AssemblyType.I64),
            (1, AssemblyType.I64),
            (2, AssemblyType.REFERENCE),
        ),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=5),
                    AssemblyInstruction(AssemblyOpcode.TSTORE, (0, 1), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TJMP, labels=("exit",)),
                ),
            ),
            AssemblyBlock(
                "exit",
                (
                    AssemblyInstruction(AssemblyOpcode.TADDR, (2, 0), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TLOAD, (1, 0), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TRET, (1,)),
                ),
            ),
        ),
        memory_objects=(
            AssemblyMemoryObject(0, AssemblyType.I64, length=1, mutable=True),
        ),
    )
    promoted = promote_function_scalars(fn)
    assert len(promoted.memory_objects) == 1


def test_hp02_native_execution_parity(tmp_path: Path) -> None:
    src = """
export fn sum_diamond(n: i64, flag: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    while i < n:
        mut step: i64 = 1
        match flag <=> 0:
            1:
                step = 2
            0:
                step = 1
            -1:
                step = 1
        acc = acc + i * step
        i = i + 1
    return acc

fn main() -> i64:
    return 0
"""
    so_path = tmp_path / "libhp02.so"
    build_shared_library(src, so_path, optimization=OptimizationLevel.O1, max_instructions=1_000_000)
    lib = ctypes.CDLL(str(so_path))
    fn = lib.sum_diamond
    fn.argtypes = [ctypes.c_int64, ctypes.c_int64]
    fn.restype = ctypes.c_int64
    assert fn(10, 0) == 45
    assert fn(10, 1) == 90
