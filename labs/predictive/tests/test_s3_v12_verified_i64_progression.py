"""V12: non-GF2 progression proof from actual S3 checked-i64 IR."""
from dataclasses import replace
import random
import pytest
from bootstrap.s3.pipeline import compile_source,OptimizationLevel
from bootstrap.s3.ir_emulator import execute_ir
from labs.predictive.verified_i64_progression import (
    MAX_I64,MIN_I64,I64ProgressionProofError,
    certify_i64_progression_ir,verify_i64_progression_certificate,
    calculate_checked_progression,
)


def module(body:str,opt=OptimizationLevel.O0):
    src=f"export fn update(x: i64) -> i64:\n{body}\nexport fn main() -> i64:\n    return 0\n"
    return compile_source(src,optimization=opt,predictive_exact=False).require_ordinary_artifacts()[0]


@pytest.mark.parametrize(("body","delta"),[
    ("    return x + 7\n",7),
    ("    return x - 3\n",-3),
    ("    return 4 + x\n",4),
    ("    return x + 0\n",0),
    ("    mut y: i64 = x + 7\n    return y + 5\n",12),
    ("    mut y: i64 = x - 3\n    return y - 8\n",-11),
])
@pytest.mark.parametrize("optimization",(OptimizationLevel.O0,OptimizationLevel.O1))
def test_proof_derives_exact_progression_from_source_ir(body,delta,optimization):
    ir=module(body,optimization)
    cert=certify_i64_progression_ir(ir,"update")
    assert cert.delta==delta
    assert not cert.statistically_inferred
    assert verify_i64_progression_certificate(ir,cert)
    rng=random.Random(123+abs(delta))
    for state in [MIN_I64+1000,-100,0,25,MAX_I64-1000]+[rng.randint(-10000,10000) for _ in range(30)]:
        for n in (0,1,2,3,7,100):
            try:
                expected=calculate_checked_progression(ir,cert,state,n)
            except I64ProgressionProofError as ex:
                assert ex.code=="CHECKED_I64_OVERFLOW"
                continue
            current=state
            for _ in range(n):
                current=execute_ir(ir,entry="update",arguments=(current,),verify=False)
            assert expected==current


@pytest.mark.parametrize(("body","error"),[
    ("    mut y: i64 = x + 7\n    return y - 5\n","MIXED_SIGN_GUARD_UNPROVED"),
    ("    return x + x\n","NONLINEAR_OR_CONSTANT_ADD"),
    ("    return x * 2\n","UNSUPPORTED_IR_OPCODE"),
    ("    return 13\n","NOT_AN_ARITHMETIC_PROGRESSION"),
    ("    mut y: i64 = x + 7\n    return x + 9\n","DEAD_CHECKED_ADD"),
    ("    match x == 173:\n        -1:\n            return x + 1\n        else:\n            return x\n","CONTROL_FLOW_OR_EXTERNAL_UNSUPPORTED"),
])
def test_fail_closed_out_of_scope(body,error):
    ir=module(body)
    with pytest.raises(I64ProgressionProofError) as e:
        certify_i64_progression_ir(ir,"update")
    assert e.value.code==error


def test_certificate_forgery_ir_change_and_input_validation():
    ir=module("    return x + 7\n")
    cert=certify_i64_progression_ir(ir,"update")
    assert not verify_i64_progression_certificate(ir,replace(cert,delta=8))
    assert not verify_i64_progression_certificate(ir,replace(cert,certificate_sha256="0"*64))
    altered=module("    return x + 8\n")
    assert not verify_i64_progression_certificate(altered,cert)
    for value,steps in ((True,1),(1,True),(0,-1),(0,2**63),(0,1.5)):
        with pytest.raises(I64ProgressionProofError,match="INPUT_OUT_OF_DOMAIN"):
            calculate_checked_progression(ir,cert,value,steps)
    with pytest.raises(I64ProgressionProofError,match="CHECKED_I64_OVERFLOW"):
        calculate_checked_progression(ir,cert,MAX_I64,1)
    assert calculate_checked_progression(ir,cert,MAX_I64-7,1)==MAX_I64
    assert calculate_checked_progression(ir,cert,MIN_I64+7,0)==MIN_I64+7
