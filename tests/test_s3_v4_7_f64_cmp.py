"""V4.7 F64 TCMP and relational comparison direct XMM load codegen and semantic tests."""

from __future__ import annotations

import ctypes
import math
import tempfile
from pathlib import Path

from bootstrap.s3.assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyOpcode,
    AssemblyParameter,
    AssemblyProgram,
    AssemblyType,
)
from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.emitter import X8664Emitter
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def _extract_fn_asm(asm: str, symbol: str) -> str:
    marker = f"{symbol}:"
    start = asm.index(marker)
    end_marker = f".size {symbol}, .-{symbol}"
    end = asm.index(end_marker, start)
    return asm[start:end]


def test_f64_tcmp_uses_direct_physical_xmm_loads_without_gpr_bounce() -> None:
    fn = AssemblyFunction(
        name="cmp_f64_phys",
        return_type=AssemblyType.TRIT,
        parameters=(
            AssemblyParameter(0, AssemblyType.F64),
            AssemblyParameter(1, AssemblyType.F64),
        ),
        register_types=((2, AssemblyType.TRIT),),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCMP, (2, 0, 1)),
                    AssemblyInstruction(AssemblyOpcode.TRET, (2,)),
                ),
            ),
        ),
        exported=True,
    )
    asm = X8664Emitter(
        AssemblyProgram((fn,)),
        max_frames=1024,
        max_instructions=1_000_000,
        register_allocation=True,
        include_standalone_entry=False,
    ).emit()
    body = _extract_fn_asm(asm, "cmp_f64_phys")
    entry_block = body[body.index(".L_s3_f12_cmp_f64_phys_b5_entry:") :]

    assert "ucomisd xmm0, xmm1" in entry_block
    assert "movq xmm0, rax" not in entry_block
    assert "movq xmm1, r10" not in entry_block
    assert any(
        f"movapd xmm0, xmm{n}" in entry_block or f"movq xmm0, {reg}" in entry_block
        for n in range(2, 16)
        for reg in ("rbx", "r12", "r13", "r14", "r15", "rdi", "rsi", "rdx", "rcx", "r8", "r9")
    )
    assert any(
        f"movapd xmm1, xmm{n}" in entry_block or f"movq xmm1, {reg}" in entry_block
        for n in range(2, 16)
        for reg in ("rbx", "r12", "r13", "r14", "r15", "rdi", "rsi", "rdx", "rcx", "r8", "r9")
    )


def test_f64_tcmp_uses_safe_stack_xmm_loads_when_unallocated() -> None:
    fn = AssemblyFunction(
        name="cmp_f64_stack",
        return_type=AssemblyType.TRIT,
        parameters=(
            AssemblyParameter(0, AssemblyType.F64),
            AssemblyParameter(1, AssemblyType.F64),
        ),
        register_types=((2, AssemblyType.TRIT),),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCMP, (2, 0, 1)),
                    AssemblyInstruction(AssemblyOpcode.TRET, (2,)),
                ),
            ),
        ),
        exported=True,
    )
    asm = X8664Emitter(
        AssemblyProgram((fn,)),
        max_frames=1024,
        max_instructions=1_000_000,
        register_allocation=False,
        include_standalone_entry=False,
    ).emit()
    body = _extract_fn_asm(asm, "cmp_f64_stack")
    entry_block = body[body.index(".L_s3_f13_cmp_f64_stack_b5_entry:") :]

    assert "movq xmm0, qword ptr [rbp - " in entry_block
    assert "movq xmm1, qword ptr [rbp - " in entry_block
    assert "movq xmm0, rax" not in entry_block
    assert "movq xmm1, r10" not in entry_block
    assert "ucomisd xmm0, xmm1" in entry_block


def test_f64_fused_tcmp_tbr3_and_trel_avoid_gpr_bounce() -> None:
    src = """
export fn classify_pair(a: f64, b: f64) -> i64:
    match a < b:
        -1:
            return -10
        else:
            match a > b:
                -1:
                    return 10
                else:
                    return 0

fn main() -> i64:
    return 0
"""
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    asm = X8664Backend.scientific()._generate_ffi(ap)
    body = _extract_fn_asm(asm, "classify_pair")
    entry_block = body[body.index(".L_s3_f13_classify_pair_b5_entry:") :]

    assert "ucomisd xmm0, xmm1" in entry_block
    assert "movq xmm0, rax" not in entry_block
    assert "movq xmm1, r10" not in entry_block


def test_f64_tcmp_and_relations_native_semantics() -> None:
    tc = NativeToolchain.detect()
    if tc is None:
        return

    fn_tcmp = AssemblyFunction(
        name="raw_tcmp_f64",
        return_type=AssemblyType.I64,
        parameters=(
            AssemblyParameter(0, AssemblyType.F64),
            AssemblyParameter(1, AssemblyType.F64),
        ),
        register_types=(
            (2, AssemblyType.TRIT),
            (3, AssemblyType.I64),
        ),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCMP, (2, 0, 1)),
                    AssemblyInstruction(AssemblyOpcode.TCVT, (3, 2)),
                    AssemblyInstruction(AssemblyOpcode.TRET, (3,)),
                ),
            ),
        ),
        exported=True,
    )

    fn_fused_tcmp = AssemblyFunction(
        name="fused_tcmp_branch_f64",
        return_type=AssemblyType.I64,
        parameters=(
            AssemblyParameter(0, AssemblyType.F64),
            AssemblyParameter(1, AssemblyType.F64),
        ),
        register_types=(
            (2, AssemblyType.TRIT),
            (3, AssemblyType.I64),
        ),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCMP, (2, 0, 1)),
                    AssemblyInstruction(AssemblyOpcode.TBR3, (2,), labels=("lt", "eq", "gt")),
                ),
            ),
            AssemblyBlock(
                "lt",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (3,), immediate=-100),
                    AssemblyInstruction(AssemblyOpcode.TRET, (3,)),
                ),
            ),
            AssemblyBlock(
                "eq",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (3,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TRET, (3,)),
                ),
            ),
            AssemblyBlock(
                "gt",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (3,), immediate=100),
                    AssemblyInstruction(AssemblyOpcode.TRET, (3,)),
                ),
            ),
        ),
        exported=True,
    )

    fn_trel_eq = AssemblyFunction(
        name="raw_trel_eq_f64",
        return_type=AssemblyType.I64,
        parameters=(
            AssemblyParameter(0, AssemblyType.F64),
            AssemblyParameter(1, AssemblyType.F64),
        ),
        register_types=(
            (2, AssemblyType.TRIT),
            (3, AssemblyType.I64),
        ),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TREL, (2, 0, 1), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TCVT, (3, 2)),
                    AssemblyInstruction(AssemblyOpcode.TRET, (3,)),
                ),
            ),
        ),
        exported=True,
    )

    asm = X8664Backend.scientific()._generate_ffi(
        AssemblyProgram((fn_tcmp, fn_fused_tcmp, fn_trel_eq))
    )
    with tempfile.TemporaryDirectory() as td:
        so = tc.build_shared(asm, Path(td) / "f64_cmp.so")
        lib = ctypes.CDLL(str(so))
        lib.raw_tcmp_f64.argtypes = [ctypes.c_double, ctypes.c_double]
        lib.raw_tcmp_f64.restype = ctypes.c_int64
        lib.fused_tcmp_branch_f64.argtypes = [ctypes.c_double, ctypes.c_double]
        lib.fused_tcmp_branch_f64.restype = ctypes.c_int64
        lib.raw_trel_eq_f64.argtypes = [ctypes.c_double, ctypes.c_double]
        lib.raw_trel_eq_f64.restype = ctypes.c_int64

        assert lib.raw_tcmp_f64(-3.5, 2.25) == -1
        assert lib.raw_tcmp_f64(2.25, 2.25) == 0
        assert lib.raw_tcmp_f64(7.5, -1.0) == 1
        assert lib.raw_tcmp_f64(-0.0, 0.0) == 0

        assert lib.fused_tcmp_branch_f64(-3.5, 2.25) == -100
        assert lib.fused_tcmp_branch_f64(2.25, 2.25) == 0
        assert lib.fused_tcmp_branch_f64(7.5, -1.0) == 100
        assert lib.fused_tcmp_branch_f64(-0.0, 0.0) == 0

        assert lib.raw_trel_eq_f64(2.25, 2.25) == -1
        assert lib.raw_trel_eq_f64(2.25, 3.25) == 0
        assert lib.raw_trel_eq_f64(math.nan, 2.25) == 0
