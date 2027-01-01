"""Tests for S3 Autonomous V3 Front B: F64X2 memory/XMM residence, scalar promotion, REDUCTION_F64X2, codegen diagnostics, and AVX2+FMA."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bootstrap.s3.auto_vectorize import auto_vectorize_function
from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from labs.compiler_research.backends.x86_64.simd_features import compile_simd_lib
from bootstrap.s3.codegen import generate_assembly
from labs.tooling.codegen_report import build_codegen_report
from bootstrap.s3.ir import (
    IRBasicBlock,
    IRFunction,
    IRInstruction,
    IRMemoryObject,
    IRModule,
    IROpcode,
    IRRegister,
    IRType,
)
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source


def test_f64x2_memory_load_store_and_xmm_physical_residence(tmp_path: Path) -> None:
    NativeToolchain.detect()
    fn = IRFunction(
        name="vec_mem_probe",
        parameters=(),
        return_type=IRType.F64,
        exported=True,
        registers=(
            IRRegister(0, IRType.F64),
            IRRegister(1, IRType.F64),
            IRRegister(2, IRType.I64),
            IRRegister(3, IRType.F64X2),
            IRRegister(4, IRType.F64X2),
            IRRegister(5, IRType.F64X2),
            IRRegister(6, IRType.F64X2),
            IRRegister(7, IRType.F64X2),
            IRRegister(8, IRType.F64),
            IRRegister(9, IRType.I64),
            IRRegister(10, IRType.I64),
        ),
        memory_objects=(IRMemoryObject(0, IRType.F64X2, 2, True),),
        blocks=(
            IRBasicBlock(
                name="entry",
                instructions=(
                    IRInstruction(IROpcode.CONST, 0, (), immediate=1.25),
                    IRInstruction(IROpcode.CONST, 1, (), immediate=2.5),
                    IRInstruction(IROpcode.CONST, 2, (), immediate=0),
                    IRInstruction(IROpcode.CONST, 10, (), immediate=1),
                    IRInstruction(IROpcode.ADD, 9, (2, 10)),
                    IRInstruction(IROpcode.VEC_SPLAT_F64X2, 3, (0,)),
                    IRInstruction(IROpcode.VEC_SPLAT_F64X2, 4, (1,)),
                    IRInstruction(IROpcode.STORE, None, (2, 3), memory=0),
                    IRInstruction(IROpcode.STORE, None, (9, 4), memory=0),
                    IRInstruction(IROpcode.LOAD, 5, (2,), memory=0),
                    IRInstruction(IROpcode.LOAD, 6, (9,), memory=0),
                    IRInstruction(IROpcode.VEC_ADD_F64X2, 7, (5, 6)),
                    IRInstruction(IROpcode.VEC_REDUCE_ADD_F64X2, 8, (7,)),
                    IRInstruction(IROpcode.RETURN, None, (8,)),
                ),
            ),
        ),
    )
    asm_ir = generate_assembly(IRModule((fn,)))
    asm_text = X8664Backend.scientific()._generate_ffi(asm_ir)
    assert "xmmword ptr" in asm_text
    assert any(reg in asm_text for reg in ("xmm2", "xmm3", "xmm4"))

    s_path = tmp_path / "vec_mem.s"
    so_path = tmp_path / "vec_mem.so"
    s_path.write_text(asm_text, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.vec_mem_probe.restype = ctypes.c_double
    assert abs(lib.vec_mem_probe() - 7.5) < 1e-12


def test_opt_in_f64_reduction_autovec_native_parity_and_strict_default(tmp_path: Path) -> None:
    NativeToolchain.detect()
    src = """\
export fn dot_f64(a: &[f64], b: &[f64], n: i64) -> f64:
    mut zero: i64 = 0
    mut one: i64 = 1
    mut acc: f64 = 0.0
    mut i: i64 = zero
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + one
    return acc

fn main() -> i64:
    return 0
"""
    strict_res = compile_source(src, OptimizationLevel.O1)
    strict_ir, _ = strict_res.require_ordinary_artifacts()
    assert not any(
        "VEC_" in ins.opcode.name
        for f in strict_ir.functions
        for b in f.blocks
        for ins in b.instructions
    )

    reassoc_res = compile_source(src, OptimizationLevel.O1, allow_fp_reassociation=True)
    reassoc_ir, reassoc_asm = reassoc_res.require_ordinary_artifacts()
    assert any(
        ins.opcode is IROpcode.VEC_REDUCE_ADD_F64X2
        for f in reassoc_ir.functions
        for b in f.blocks
        for ins in b.instructions
    )

    asm_text = X8664Backend.scientific()._generate_ffi(reassoc_asm)
    s_path = tmp_path / "dot.s"
    so_path = tmp_path / "dot.so"
    s_path.write_text(asm_text, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    D_PTR = ctypes.POINTER(ctypes.c_double)
    lib.dot_f64.argtypes = [D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, ctypes.c_int64]
    lib.dot_f64.restype = ctypes.c_double

    for n in (0, 1, 2, 3, 17, 64):
        m = max(1, n)
        a = (ctypes.c_double * m)(*[float(i + 1) * 0.5 for i in range(m)])
        b = (ctypes.c_double * m)(*[float(2 * i + 1) * 0.25 for i in range(m)])
        got = lib.dot_f64(a, m, b, m, n)
        exp = sum((float(i + 1) * 0.5) * (float(2 * i + 1) * 0.25) for i in range(n))
        assert abs(got - exp) < 1e-10


def test_numerics_v5_cg_autovec_and_codegen_allocation_diagnostics() -> None:
    src = (REPO_ROOT / "examples" / "horizons_v4" / "s3_sci_numerics_v5.s3").read_text(encoding="utf-8")
    comp_strict = compile_source(src, OptimizationLevel.O1, allow_fp_reassociation=False)
    comp_fast = compile_source(src, OptimizationLevel.O1, allow_fp_reassociation=True)
    ir_strict, _ = comp_strict.require_ordinary_artifacts()
    ir_fast, asm_fast = comp_fast.require_ordinary_artifacts()

    cg_s = next(f for f in ir_strict.functions if f.name == "cg_solve_csr_jacobi")
    cg_f = next(f for f in ir_fast.functions if f.name == "cg_solve_csr_jacobi")
    vec_s = sum("VEC_" in ins.opcode.name for b in cg_s.blocks for ins in b.instructions)
    vec_f = sum("VEC_" in ins.opcode.name for b in cg_f.blocks for ins in b.instructions)
    assert vec_s > 0
    assert vec_f > vec_s

    native = X8664Backend.scientific()._generate_ffi(asm_fast)
    rep = build_codegen_report(
        asm_fast,
        native,
        source_sha256="0" * 64,
        optimization="O1",
        max_frames=128,
        max_instructions=50_000_000,
    )
    cg_rep = next(f for f in rep["functions"] if f["name"] == "cg_solve_csr_jacobi")
    diag = cg_rep["allocation"]["allocation_diagnostics"]
    assert diag["f64_xmm_allocated"] > 0
    assert diag["tmov_f64_same_color"] + diag["tmov_f64_diff_color"] == diag["tmov_f64_total"]


def test_compile_simd_lib_sse2_and_avx2_fma_parity() -> None:
    sse_so, _, isa_sse = compile_simd_lib(prefer_avx2=False)
    avx_so, feats, isa_avx = compile_simd_lib(prefer_avx2=True)
    assert isa_sse == "SSE2"
    if feats.get("avx2") and feats.get("fma"):
        assert isa_avx == "AVX2_FMA"
    else:
        assert isa_avx == "SSE2"

    D_PTR = ctypes.POINTER(ctypes.c_double)
    for so_path in (sse_so, avx_so):
        lib = ctypes.CDLL(str(so_path))
        lib.s3_simd_dot_f64.argtypes = [D_PTR, D_PTR, ctypes.c_int64]
        lib.s3_simd_dot_f64.restype = ctypes.c_double
        lib.s3_simd_axpy_f64.argtypes = [ctypes.c_double, D_PTR, D_PTR, ctypes.c_int64]
        lib.s3_simd_axpy_f64.restype = None
        for n in (0, 1, 3, 7, 15, 65):
            m = max(1, n)
            a = (ctypes.c_double * m)(*[float(i + 1) * 0.25 for i in range(m)])
            b = (ctypes.c_double * m)(*[float(i + 2) * 0.5 for i in range(m)])
            got_dot = lib.s3_simd_dot_f64(a, b, n)
            exp_dot = sum(a[i] * b[i] for i in range(n))
            assert abs(got_dot - exp_dot) < 1e-11
            y = (ctypes.c_double * m)(*[float(i) for i in range(m)])
            lib.s3_simd_axpy_f64(1.5, a, y, n)
            for i in range(n):
                assert abs(y[i] - (float(i) + 1.5 * a[i])) < 1e-12

