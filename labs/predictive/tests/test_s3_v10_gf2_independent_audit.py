"""Independent adversarial review of the V10.1 IR GF(2) proof checker.

Tests run S3's IR emulator, which is independent of the certificate's
symbolic equation evaluator. Exhaustive widths 3/5/8 on generated sources,
signed shifts/masking, rejects for non-linear expressions and for deceptive
IR mutations. These tests are NOT a machine proof of the checker.
"""
from __future__ import annotations

from dataclasses import replace
import random

import pytest

from labs.predictive.gf2_ir_certificate import (
    GF2CertificationError, certify_gf2_ir, verify_gf2_certificate,
)
from bootstrap.s3.ir import IRModule, IROpcode
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def compile_update(body: str, level=OptimizationLevel.O1) -> IRModule:
    src = "export fn update(x: i64) -> i64:\n" + body
    src += "\nexport fn main() -> i64:\n    return 0\n"
    program = compile_source(src, optimization=level, predictive_exact=False)
    return program.require_ordinary_artifacts()[0]


def evaluate_columns(cols: tuple[int, ...], x: int) -> int:
    value = 0
    for i in range(len(cols)):
        if x & (1 << i):
            value ^= cols[i]
    return value


@pytest.mark.parametrize("width", (3, 5, 8))
@pytest.mark.parametrize("level", (OptimizationLevel.O0, OptimizationLevel.O1))
def test_generated_pure_linear_functions_prove_and_match_exhaustively(width, level):
    rng = random.Random(1001 + width * 17)
    mask = (1 << width) - 1
    for trial in range(7):
        s1 = rng.randrange(width)
        s2 = rng.randrange(width)
        m1 = rng.randrange(mask + 1)
        m2 = rng.randrange(mask + 1)
        # Nested shifts/masks and XOR, without source-level rule identities.
        body = (
            f"    mut a: i64 = i64_and(i64_shr(x, {s1}), {m1})\n"
            f"    mut b: i64 = i64_and(i64_shl(x, {s2}), {m2})\n"
            f"    return i64_and(i64_xor(i64_xor(a, b), x), {mask})\n"
        )
        ir = compile_update(body, level)
        cert = certify_gf2_ir(ir, "update", width)
        assert verify_gf2_certificate(ir, cert)
        assert cert.oracle_sampled is False
        for x in range(mask + 1):
            assert execute_ir(ir, entry="update", arguments=(x,), verify=False) == evaluate_columns(cert.columns, x)


@pytest.mark.parametrize("body", (
    "    return i64_and(i64_or(x, i64_shl(x, 1)), 255)\n",
    "    return i64_and(i64_and(x, i64_shr(x, 1)), 255)\n",
    "    return i64_xor(x, 1)\n",
    "    return i64_not(x)\n",
    "    return i64_shl(x, 8)\n",
    "    return i64_and(i64_shr(x, x), 255)\n",
    "    return i64_and(x + 1, 255)\n",
))
def test_varied_counterexamples_do_not_receive_certificates(body):
    ir = compile_update(body, OptimizationLevel.O0)
    with pytest.raises(GF2CertificationError):
        certify_gf2_ir(ir, "update", 8)


@pytest.mark.parametrize("source_kind", ("rare_branch", "foreign_helper"))
def test_control_or_call_deception_fails_closed(source_kind):
    if source_kind == "rare_branch":
        text = (
            "    match x == 173:\n"
            "        -1:\n"
            "            return i64_xor(x, 1)\n"
            "        else:\n"
            "            return x\n"
        )
        ir = compile_update(text)
    else:
        src = (
            "fn outside(x: i64) -> i64:\n    return i64_xor(x, 1)\n\n"
            "export fn update(x: i64) -> i64:\n    return outside(x)\n\n"
            "export fn main() -> i64:\n    return 0\n"
        )
        ir = compile_source(src, optimization=OptimizationLevel.O0).require_ordinary_artifacts()[0]
    with pytest.raises(GF2CertificationError):
        certify_gf2_ir(ir, "update", 8)


def test_adversarial_ir_mutation_cannot_reuse_old_certificate():
    ir = compile_update("    return i64_and(i64_xor(x, i64_shr(x, 1)), 255)\n")
    cert = certify_gf2_ir(ir, "update", 8)
    fidx = next(i for i, fn in enumerate(ir.functions) if fn.name == "update")
    fn = ir.functions[fidx]
    block = fn.blocks[0]
    instructions = list(block.instructions)
    call_index = next(
        i for i, instr in enumerate(instructions)
        if instr.opcode is IROpcode.CALL and instr.callee == "i64_xor"
    )
    instructions[call_index] = replace(instructions[call_index], callee="i64_and")
    mutated_fn = replace(fn, blocks=(replace(block, instructions=tuple(instructions)),))
    functions = list(ir.functions)
    functions[fidx] = mutated_fn
    altered = replace(ir, functions=tuple(functions))
    assert not verify_gf2_certificate(altered, cert)
    with pytest.raises(GF2CertificationError):
        certify_gf2_ir(altered, "update", 8)


def test_certificate_rejects_wrong_function_and_width():
    ir = compile_update("    return i64_and(i64_xor(x, i64_shr(x, 1)), 255)\n")
    cert = certify_gf2_ir(ir, "update", 8)
    assert not verify_gf2_certificate(ir, replace(cert, width=7))
    assert not verify_gf2_certificate(ir, replace(cert, function="main"))
    assert not verify_gf2_certificate(ir, replace(cert, certificate_sha256="0"*64))
