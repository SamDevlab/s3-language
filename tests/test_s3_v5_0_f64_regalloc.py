"""Tests for S3 V5.0 XMM register class allocation for non-call-crossing F64 values."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

from bootstrap.s3 import OptimizationLevel, compile_source
from bootstrap.s3.assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyOpcode,
    AssemblyParameter,
    AssemblyProgram,
    AssemblyType,
)
from bootstrap.s3.backends.x86_64 import X8664Backend
from bootstrap.s3.backends.x86_64.allocation import analyze_allocation
from bootstrap.s3.backends.x86_64.registers import (
    CALLEE_SAVED_ALLOCATABLE_REGISTERS,
    XMM_ALLOCATABLE_REGISTERS,
)


def test_f64_allocator_assigns_non_call_crossing_to_xmm_and_call_crossing_to_gpr() -> None:
    fn = AssemblyFunction(
        name="f64_alloc_split",
        return_type=AssemblyType.F64,
        parameters=(
            AssemblyParameter(0, AssemblyType.F64),
            AssemblyParameter(1, AssemblyType.F64),
        ),
        register_types=(
            (2, AssemblyType.F64),
            (3, AssemblyType.F64),
            (4, AssemblyType.F64),
        ),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    # r2 is live across TCALL -> must stay in callee-saved GPR
                    AssemblyInstruction(AssemblyOpcode.TADD, (2, 0, 1)),
                    AssemblyInstruction(AssemblyOpcode.TCALL, (3, 0), callee="helper_f64"),
                    # r4 is only live after TCALL -> non-call-crossing F64 -> gets xmm2..xmm15
                    AssemblyInstruction(AssemblyOpcode.TMUL, (4, 2, 3)),
                    AssemblyInstruction(AssemblyOpcode.TRET, (4,)),
                ),
            ),
        ),
        exported=True,
    )
    helper = AssemblyFunction(
        name="helper_f64",
        return_type=AssemblyType.F64,
        parameters=(AssemblyParameter(0, AssemblyType.F64),),
        register_types=(),
        blocks=(AssemblyBlock("entry", (AssemblyInstruction(AssemblyOpcode.TRET, (0,)),)),),
    )
    program = AssemblyProgram((fn, helper))
    plan = analyze_allocation(program.functions[0])

    assert plan.physical_register(2) in CALLEE_SAVED_ALLOCATABLE_REGISTERS
    assert plan.physical_register(4) in XMM_ALLOCATABLE_REGISTERS
    assert plan.has_any_allocations is True


def test_f64_xmm_regalloc_emits_direct_xmm_ops_and_executes(tmp_path: Path) -> None:
    assert shutil.which("gcc") is not None
    source = """
export fn fma_slice(a: &[f64], b: &[f64], out: &mut [f64], scale: f64, n: i64) -> f64:
    mut acc: f64 = 0.0
    mut i: i64 = 0
    while i < n:
        mut prod: f64 = a[i] * scale + b[i]
        out[i] = prod
        acc = acc + prod
        i = i + 1
    return acc

fn main() -> i64:
    return 0
"""
    comp = compile_source(source, optimization=OptimizationLevel.O1)
    _, asm_ir = comp.require_ordinary_artifacts()
    asm_text = X8664Backend.scientific()._generate_ffi(asm_ir)

    fn_start = asm_text.index("fma_slice:")
    fn_end = asm_text.find("\n.globl ", fn_start + 1)
    fn_asm = asm_text[fn_start : fn_end if fn_end != -1 else len(asm_text)]

    assert "movsd" in fn_asm
    assert re.search(r"(?:addsd|mulsd)\s+xmm\d+,\s+xmm(?:[2-9]|1[0-5])\b", fn_asm)
    assert not re.search(r"movq\s+xmm\d+,\s+r11\b", fn_asm)

    s_path = tmp_path / "fma_slice.s"
    so_path = tmp_path / "fma_slice.so"
    s_path.write_text(asm_text, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)

    lib = ctypes.CDLL(str(so_path))
    d_ptr = ctypes.POINTER(ctypes.c_double)
    lib.fma_slice.argtypes = [
        d_ptr, ctypes.c_int64,
        d_ptr, ctypes.c_int64,
        d_ptr, ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_int64,
    ]
    lib.fma_slice.restype = ctypes.c_double

    n = 15
    a = (ctypes.c_double * n)(*[float(i + 1) for i in range(n)])
    b = (ctypes.c_double * n)(*[float(i * 0.5) for i in range(n)])
    out = (ctypes.c_double * n)()
    acc = lib.fma_slice(a, n, b, n, out, n, 2.5, n)

    expected = [a[i] * 2.5 + b[i] for i in range(n)]
    for i in range(n):
        assert abs(out[i] - expected[i]) < 1e-12
    assert abs(acc - sum(expected)) < 1e-11


def test_cg_solve_csr_jacobi_xmm_regalloc_reduces_gpr_xmm_bounces() -> None:
    src_path = Path(__file__).resolve().parent.parent / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3"
    comp = compile_source(src_path.read_text(encoding="utf-8"), optimization=OptimizationLevel.O1)
    _, asm_ir = comp.require_ordinary_artifacts()
    asm_text = X8664Backend.scientific()._generate_ffi(asm_ir)

    cg_start = asm_text.index("cg_solve_csr_jacobi:")
    cg_end = asm_text.find("\n.globl ", cg_start + 1)
    cg_asm = asm_text[cg_start : cg_end if cg_end != -1 else len(asm_text)]

    movq_gpr = re.findall(r"movq\s+(?:xmm\d+,\s*r\w+|r\w+,\s*xmm\d+)", cg_asm)
    movsd_cnt = len(re.findall(r"\bmovsd\b", cg_asm))
    movapd_cnt = len(re.findall(r"\bmovapd\b", cg_asm))

    # V4.9 baseline had 131 movq GPR<->XMM bounces and 0 movsd in cg_solve_csr_jacobi.
    assert len(movq_gpr) <= 65
    assert movsd_cnt >= 10
    assert movapd_cnt >= 20
