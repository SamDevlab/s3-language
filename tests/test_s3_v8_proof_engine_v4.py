"""V8 Proof Engine V4: C-backend obligation checks & adversarial negative controls."""

from __future__ import annotations

import re

from bootstrap.s3.c_backend import C_OBLIGATION_NAMES, check_c_obligations, emit_c_module
from bootstrap.s3.ir import (
    IRBasicBlock,
    IRFunction,
    IRInstruction,
    IRMemoryObject,
    IRModule,
    IROpcode,
    IRParameter,
    IRRegister,
    IRType,
)
from bootstrap.s3.pipeline import OptimizationLevel, compile_source
from bootstrap.s3.predictive_verifier import ProofObligation, verify_c_backend_obligations

PROOF_V4_SRC = """
fn helper_step(v: i64) -> i64:
    return (v * 3) + 1

export fn arith_mix(a: i64, b: i64) -> i64:
    mut t: i64 = helper_step(a)
    t = t - b
    t = -t
    match t <=> 0:
        -1:
            return t / (b | 1)
        0:
            return 0
        1:
            return t / (b + 1)

export fn quasi_m2(n: i64) -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < n:
        acc = acc + ((i * i) / 2)
        i = i + 1
    return acc

fn main() -> i64:
    return arith_mix(5, 2) + quasi_m2(10)
"""


def _build_mem_convert_module() -> IRModule:
    fn = IRFunction(
        name="mem_kernel",
        parameters=(IRParameter(name="idx", register=0, type=IRType.I64),),
        return_type=IRType.I64,
        registers=(
            IRRegister(index=0, type=IRType.I64),
            IRRegister(index=1, type=IRType.I64),
            IRRegister(index=2, type=IRType.I64),
            IRRegister(index=3, type=IRType.I64),
        ),
        memory_objects=(IRMemoryObject(index=0, element_type=IRType.I64, length=4, mutable=True),),
        blocks=(
            IRBasicBlock(
                name="entry",
                instructions=(
                    IRInstruction(opcode=IROpcode.CONST, result=1, immediate=42),
                    IRInstruction(opcode=IROpcode.STORE, operands=(0, 1), memory=0),
                    IRInstruction(opcode=IROpcode.LOAD, result=2, operands=(0,), memory=0),
                    IRInstruction(opcode=IROpcode.CONVERT, result=3, operands=(2,)),
                    IRInstruction(opcode=IROpcode.RETURN, operands=(3,)),
                ),
            ),
        ),
        exported=True,
    )
    return IRModule(functions=(fn,))


def test_proof_engine_v4_valid_c_obligations_conv_pred_and_mem() -> None:
    for predictive_exact in (False, True):
        src = PROOF_V4_SRC.replace("b | 1", "b + 2")
        comp = compile_source(
            src,
            OptimizationLevel.O1,
            predictive_exact=predictive_exact,
        )
        res = emit_c_module(comp.ir)
        chk = check_c_obligations(res.c_source, comp.ir, res.exported_functions, c_header=res.c_header)
        assert chk["ok"], chk["problems"]
        assert set(chk["obligations"].keys()) == set(C_OBLIGATION_NAMES)
        assert all(v == "PROVED" for v in chk["obligations"].values()), chk["obligations"]

        obs = verify_c_backend_obligations(
            comp.ir,
            res.c_source,
            res.exported_functions,
            c_header=res.c_header,
        )
        assert len(obs) == 5
        assert all(isinstance(o, ProofObligation) and o.status == "PROVED" for o in obs)
        assert tuple(o.name for o in obs) == C_OBLIGATION_NAMES

    mem_mod = _build_mem_convert_module()
    mem_res = emit_c_module(mem_mod)
    mem_chk = check_c_obligations(
        mem_res.c_source, mem_mod, mem_res.exported_functions, c_header=mem_res.c_header
    )
    assert mem_chk["ok"], mem_chk["problems"]
    assert all(v == "PROVED" for v in mem_chk["obligations"].values())


def test_proof_engine_v4_rejects_unchecked_signed_arithmetic_and_negation() -> None:
    src = PROOF_V4_SRC.replace("b | 1", "b + 2")
    comp = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
    res = emit_c_module(comp.ir)

    # 1. Replace checked add builtin with raw unchecked signed addition
    bad_add = re.sub(
        r"if \(S3_UNLIKELY\(__builtin_add_overflow\((r\d+), (r\d+), &(r\d+)\)\)\) s3_trap\([^\)]+\);",
        r"\3 = \1 + \2;",
        res.c_source,
        count=1,
    )
    assert bad_add != res.c_source
    chk_add = check_c_obligations(bad_add, comp.ir, res.exported_functions, c_header=res.c_header)
    assert not chk_add["ok"]
    assert chk_add["obligations"]["C_SIGNED_OVERFLOW_ABSENT"] == "FAILED"

    # 2. Remove INT64_MIN negation overflow guard
    bad_neg = res.c_source.replace('s3_trap("i64 negation overflow");', "/* removed */;")
    assert bad_neg != res.c_source
    chk_neg = check_c_obligations(bad_neg, comp.ir, res.exported_functions, c_header=res.c_header)
    assert not chk_neg["ok"]
    assert chk_neg["obligations"]["C_SIGNED_OVERFLOW_ABSENT"] == "FAILED"

    # 3. Widened arithmetic bypass (__int128)
    bad_widen = res.c_source.replace(
        "return ", "__int128 widen_tmp = (__int128)1;\n    return ", 1
    )
    chk_widen = check_c_obligations(bad_widen, comp.ir, res.exported_functions, c_header=res.c_header)
    assert not chk_widen["ok"]
    assert chk_widen["obligations"]["C_SIGNED_OVERFLOW_ABSENT"] == "FAILED"


def test_proof_engine_v4_rejects_division_tampering() -> None:
    src = PROOF_V4_SRC.replace("b | 1", "b + 2")
    comp = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
    res = emit_c_module(comp.ir)

    bad_div0 = res.c_source.replace('s3_trap("i64 division by zero");', "/* removed */;")
    chk_div0 = check_c_obligations(bad_div0, comp.ir, res.exported_functions, c_header=res.c_header)
    assert not chk_div0["ok"]
    assert chk_div0["obligations"]["C_DIVISION_EQUIVALENT"] == "FAILED"

    bad_div_min = res.c_source.replace('s3_trap("i64 division overflow");', "/* removed */;")
    chk_div_min = check_c_obligations(
        bad_div_min, comp.ir, res.exported_functions, c_header=res.c_header
    )
    assert not chk_div_min["ok"]
    assert chk_div_min["obligations"]["C_DIVISION_EQUIVALENT"] == "FAILED"


def test_proof_engine_v4_rejects_narrowing_casts_and_non_i64_convert() -> None:
    mem_mod = _build_mem_convert_module()
    mem_res = emit_c_module(mem_mod)

    # 1. Inject unproven narrowing cast
    bad_cast = re.sub(r"r3 = r2;", "r3 = (int32_t)r2;", mem_res.c_source)
    assert bad_cast != mem_res.c_source
    chk_cast = check_c_obligations(
        bad_cast, mem_mod, mem_res.exported_functions, c_header=mem_res.c_header
    )
    assert not chk_cast["ok"]
    assert chk_cast["obligations"]["C_CAST_EQUIVALENT"] == "FAILED"

    # 2. Inject non-i64 local variable declaration
    bad_local = mem_res.c_source.replace("int64_t r3 = 0;", "int32_t r3 = 0;")
    chk_local = check_c_obligations(
        bad_local, mem_mod, mem_res.exported_functions, c_header=mem_res.c_header
    )
    assert not chk_local["ok"]
    assert chk_local["obligations"]["C_CAST_EQUIVALENT"] == "FAILED"

    # 3. Synthesize non-i64 CONVERT in IR metadata alongside valid C source
    fn = mem_mod.functions[0]
    bad_ir_fn = IRFunction(
        name=fn.name,
        parameters=fn.parameters,
        return_type=fn.return_type,
        registers=(
            IRRegister(index=0, type=IRType.I64),
            IRRegister(index=1, type=IRType.I64),
            IRRegister(index=2, type=IRType.I64),
            IRRegister(index=3, type=IRType.TRIT),
        ),
        memory_objects=fn.memory_objects,
        blocks=fn.blocks,
        exported=True,
    )
    chk_ir_conv = check_c_obligations(
        mem_res.c_source, IRModule(functions=(bad_ir_fn,)), mem_res.exported_functions
    )
    assert not chk_ir_conv["ok"]
    assert chk_ir_conv["obligations"]["C_CAST_EQUIVALENT"] == "FAILED"


def test_proof_engine_v4_rejects_abi_and_runtime_guard_tampering() -> None:
    mem_mod = _build_mem_convert_module()
    mem_res = emit_c_module(mem_mod)

    # 1. Wrong return/param ABI in C source & header
    bad_abi_src = mem_res.c_source.replace("int64_t mem_kernel(int64_t r0)", "int32_t mem_kernel(int64_t r0)")
    chk_abi = check_c_obligations(
        bad_abi_src, mem_mod, mem_res.exported_functions, c_header=mem_res.c_header
    )
    assert not chk_abi["ok"]
    assert chk_abi["obligations"]["C_ABI_COMPATIBLE"] == "FAILED"

    # 2. Raw pointer parameter in C source
    bad_ptr_src = mem_res.c_source.replace("int64_t mem_kernel(int64_t r0)", "int64_t mem_kernel(int64_t *r0)")
    chk_ptr = check_c_obligations(
        bad_ptr_src, mem_mod, mem_res.exported_functions, c_header=mem_res.c_header
    )
    assert not chk_ptr["ok"]
    assert chk_ptr["obligations"]["C_ABI_COMPATIBLE"] == "FAILED"

    # 3. Corrupted header prototype
    bad_hdr = mem_res.c_header.replace("int64_t mem_kernel(int64_t r0);", "int64_t mem_kernel(int64_t r0, int64_t r1);")
    chk_hdr = check_c_obligations(mem_res.c_source, mem_mod, mem_res.exported_functions, c_header=bad_hdr)
    assert not chk_hdr["ok"]
    assert chk_hdr["obligations"]["C_ABI_COMPATIBLE"] == "FAILED"

    # 4. Removed memory bounds check
    bad_mem = mem_res.c_source.replace('s3_trap("memory index out of bounds");', "/* removed */;", 1)
    chk_mem = check_c_obligations(
        bad_mem, mem_mod, mem_res.exported_functions, c_header=mem_res.c_header
    )
    assert not chk_mem["ok"]
    assert chk_mem["obligations"]["C_RUNTIME_GUARDS_PRESENT"] == "FAILED"

    # 5. Removed branch3 trap guard
    src = PROOF_V4_SRC.replace("b | 1", "b + 2")
    comp = compile_source(src, OptimizationLevel.O1, predictive_exact=False)
    res = emit_c_module(comp.ir)
    bad_b3 = res.c_source.replace('s3_trap("branch3 on value outside {-1,0,1}");', "/* removed */;")
    chk_b3 = check_c_obligations(bad_b3, comp.ir, res.exported_functions, c_header=res.c_header)
    assert not chk_b3["ok"]
    assert chk_b3["obligations"]["C_RUNTIME_GUARDS_PRESENT"] == "FAILED"
    obs = verify_c_backend_obligations(comp.ir, bad_b3, res.exported_functions, c_header=res.c_header)
    by_name = {o.name: o for o in obs}
    assert by_name["C_RUNTIME_GUARDS_PRESENT"].status == "FAILED"
