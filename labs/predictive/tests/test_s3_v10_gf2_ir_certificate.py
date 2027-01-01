"""V10: fail-closed source-aware GF(2) IR structural proof, not BLR sampling."""
from __future__ import annotations

from dataclasses import replace
import random
import pytest

from labs.predictive.gf2_ir_certificate import (
    GF2CertificationError,
    certify_gf2_ir,
    verify_gf2_certificate,
)
from bootstrap.s3.ir import IRModule
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import OptimizationLevel, compile_source

LINEAR_S3 = """
export fn update(x: i64) -> i64:
    mut l: i64 = i64_or(i64_shl(x, 1), i64_shr(x, 7))
    mut r: i64 = i64_or(i64_shl(x, 7), i64_shr(x, 1))
    return i64_and(i64_xor(l, r), 255)
"""

DENSE_S3 = """
export fn update(x: i64) -> i64:
    mut a: i64 = i64_xor(x, i64_shl(x, 3))
    mut b: i64 = i64_xor(i64_shr(x, 2), i64_shl(x, 5))
    mut c: i64 = i64_xor(a, b)
    return i64_and(i64_xor(c, i64_shr(a, 1)), 255)
"""

AFFINE_S3 = """
export fn update(x: i64) -> i64:
    return i64_and(i64_xor(x, 1), 255)
"""

NONLINEAR_S3 = """
export fn update(x: i64) -> i64:
    return i64_and(i64_and(x, i64_shr(x, 1)), 255)
"""

RARE_S3 = """
export fn update(x: i64) -> i64:
    match x == 173:
        -1:
            return i64_and(i64_xor(x, 1), 255)
        else:
            return i64_and(x, 255)
"""

ARITHMETIC_S3 = """
export fn update(x: i64) -> i64:
    return x + 1
"""

OUTSIDE_WIDTH_S3 = """
export fn update(x: i64) -> i64:
    return i64_shl(x, 1)
"""

NOT_S3 = """
export fn update(x: i64) -> i64:
    return i64_not(x)
"""

TWO_PARAM_S3 = """
export fn update(x: i64, amount: i64) -> i64:
    return i64_shr(x, amount)
"""

EXTERNAL_CALL_S3 = """
fn helper(x: i64) -> i64:
    return i64_xor(x, 3)

export fn update(x: i64) -> i64:
    return helper(x)
"""


def compile_ir(text: str, opt: OptimizationLevel = OptimizationLevel.O0) -> IRModule:
    source = text + "\nexport fn main() -> i64:\n    return 0\n"
    result = compile_source(source, optimization=opt, predictive_exact=False)
    return result.require_ordinary_artifacts()[0]


@pytest.mark.parametrize("source", [LINEAR_S3, DENSE_S3])
@pytest.mark.parametrize("optimization", [OptimizationLevel.O0, OptimizationLevel.O1])
def test_proves_all_inputs_in_bitvector_domain_and_certificate_rechecks(source, optimization):
    ir = compile_ir(source, optimization)
    cert = certify_gf2_ir(ir, "update", 8)
    assert cert.width == 8
    assert cert.proof_scope == "SINGLE_BLOCK_PURE_IR_WITH_LOCAL_SCALAR_MEMORY"
    assert cert.oracle_sampled is False
    assert verify_gf2_certificate(ir, cert)
    assert len(cert.columns) == 8
    # Differential test is additional corroboration, not the proof method.
    for x in range(256):
        expected = 0
        for bit, column in enumerate(cert.columns):
            if x & (1 << bit):
                expected ^= column
        assert execute_ir(ir, entry="update", arguments=(x,)) == expected


@pytest.mark.parametrize(("source","expected"), [
    (AFFINE_S3, "AFFINE_NOT_LINEAR"),
    (NONLINEAR_S3, "STATE_DEPENDENT_AND_NOT_PROVED_LINEAR"),
    (RARE_S3, "EFFECTS_MEMORY_OR_CONTROL_FLOW_UNSUPPORTED"),
    (ARITHMETIC_S3, "UNSUPPORTED_IR_OPCODE"),
    (OUTSIDE_WIDTH_S3, "OUTPUT_EXCEEDS_DECLARED_WIDTH"),
    (NOT_S3, "UNSUPPORTED_CALL"),
    (TWO_PARAM_S3, "REQUIRES_SINGLE_I64_STATE_PARAMETER"),
    (EXTERNAL_CALL_S3, "UNSUPPORTED_CALL"),
])
def test_fail_closed_known_adversaries(source, expected):
    ir = compile_ir(source, OptimizationLevel.O0)
    with pytest.raises(GF2CertificationError) as exc:
        certify_gf2_ir(ir, "update", 8)
    assert exc.value.code == expected


def test_counterfeit_certificates_rejected():
    ir = compile_ir(LINEAR_S3)
    cert = certify_gf2_ir(ir, "update", 8)
    tampered = replace(cert, columns=(0,)*8)
    assert not verify_gf2_certificate(ir, tampered)
    tampered_hash = replace(cert, ir_sha256="0"*64)
    assert not verify_gf2_certificate(ir, tampered_hash)
    tampered_id = replace(cert, certificate_sha256="1"*64)
    assert not verify_gf2_certificate(ir, tampered_id)


def test_ir_mutation_invalidates_old_certificate():
    ir = compile_ir(LINEAR_S3)
    old_cert = certify_gf2_ir(ir, "update", 8)
    other_ir = compile_ir(DENSE_S3)
    assert not verify_gf2_certificate(other_ir, old_cert)


@pytest.mark.parametrize("width", [0, 33, -1, 3.5, True])
def test_reject_unsupported_input_width(width):
    ir = compile_ir(LINEAR_S3)
    with pytest.raises(GF2CertificationError) as exc:
        certify_gf2_ir(ir, "update", width)
    assert exc.value.code == "UNSUPPORTED_WIDTH"


def test_no_default_predictive_compiler_activation():
    ir = compile_ir(LINEAR_S3)
    assert certify_gf2_ir(ir, "update", 8)
    # The opt-in checker analyzes IR without modifying it.
    assert ir == compile_ir(LINEAR_S3)



def test_proof_gated_fast_forward_matches_real_s3_ir():
    from labs.predictive.gf2_ir_certificate import certified_gf2_fast_forward
    rng = random.Random(20261114)
    for source in (LINEAR_S3, DENSE_S3):
        module = compile_ir(source)
        cert = certify_gf2_ir(module, "update", 8)
        for _ in range(30):
            state = rng.randrange(256)
            for generations in (0, 1, 2, 7, 31, 71, 257):
                direct = state
                for _ in range(generations):
                    direct = execute_ir(module, entry="update", arguments=(direct,), verify=False)
                computed = certified_gf2_fast_forward(module, cert, state, generations)
                assert computed == direct
        for n in (1_000_000, 2_147_483_647):
            for state in (0, 1, 137, 255):
                direct1 = certified_gf2_fast_forward(module, cert, state, n // 2)
                direct2 = certified_gf2_fast_forward(module, cert, direct1, n-n//2)
                assert certified_gf2_fast_forward(module, cert, state, n) == direct2


def test_proof_gate_rejects_tampered_certificate_and_inputs():
    from labs.predictive.gf2_ir_certificate import certified_gf2_fast_forward
    module = compile_ir(LINEAR_S3)
    cert = certify_gf2_ir(module, "update", 8)
    tampered = replace(cert, columns=(0,)*8)
    with pytest.raises(GF2CertificationError, match="CERTIFICATE_BINDING_INVALID"):
        certified_gf2_fast_forward(module, tampered, 1, 100)
    with pytest.raises(GF2CertificationError, match="CERTIFICATE_BINDING_INVALID"):
        certified_gf2_fast_forward(compile_ir(DENSE_S3), cert, 1, 100)
    for state, generations in ((-1,1),(256,1),(0,-1),(0,True),(0,2**63),(True,10)):
        with pytest.raises(GF2CertificationError, match="INPUT_OUTSIDE_CERTIFIED_DOMAIN"):
            certified_gf2_fast_forward(module, cert, state, generations)


def test_non_linear_source_can_never_produce_acceptable_certificate():
    from labs.predictive.gf2_ir_certificate import certified_gf2_fast_forward
    good_ir = compile_ir(LINEAR_S3)
    good = certify_gf2_ir(good_ir, "update", 8)
    for adversary in (RARE_S3, NONLINEAR_S3, AFFINE_S3):
        bad_ir = compile_ir(adversary)
        with pytest.raises(GF2CertificationError):
            certify_gf2_ir(bad_ir, "update", 8)
        with pytest.raises(GF2CertificationError, match="CERTIFICATE_BINDING_INVALID"):
            certified_gf2_fast_forward(bad_ir, good, 173, 1_000_000)


def test_32_bit_domain_sampled_corroboration_after_structural_proof():
    from labs.predictive.gf2_ir_certificate import certified_gf2_fast_forward
    source = """
export fn update(x: i64) -> i64:
    return i64_and(i64_xor(x, i64_shr(x, 7)), 4294967295)
"""
    ir = compile_ir(source, OptimizationLevel.O1)
    cert = certify_gf2_ir(ir, "update", 32)
    assert len(cert.columns)==32
    rng = random.Random(1944)
    for _ in range(120):
        state = rng.getrandbits(32)
        assert execute_ir(ir,entry="update",arguments=(state,),verify=False) == certified_gf2_fast_forward(ir,cert,state,1)
