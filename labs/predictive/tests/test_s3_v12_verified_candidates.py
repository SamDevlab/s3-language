"""IR-bound V12 candidate registry: second exact family beyond GF(2)."""
from __future__ import annotations

from dataclasses import replace
import ctypes
from pathlib import Path
import subprocess
import tempfile

import pytest

from labs.predictive.verified_candidates_v12 import (
    CandidateProofError, register_verified_candidates, select_verified_candidate,
)
from labs.predictive.gf2_ir_certificate import certify_gf2_ir
from bootstrap.s3.pipeline import compile_source, OptimizationLevel
from bootstrap.s3.backends.x86_64 import X8664Backend


def ir_for(expression: str):
    source = (f"export fn transform(x: i64) -> i64:\n"
              f"    return {expression}\n\n"
              "export fn main() -> i64:\n    return 0\n")
    result = compile_source(source, optimization=OptimizationLevel.O0)
    ir, _ = result.require_ordinary_artifacts()
    return ir


@pytest.mark.parametrize("expression", ("x * 1", "1 * x", "x / 1"))
def test_ir_proves_identity_not_sampled(expression):
    ir = ir_for(expression)
    choices = register_verified_candidates(ir, "transform", enable_experimental=True)
    assert [c.family for c in choices] == ["ORIGINAL_IR", "I64_EXACT"]
    candidate = select_verified_candidate(ir, "transform", enable_experimental=True)
    assert candidate.strategy == "I64_PURE_IDENTITY"
    assert candidate.proof_sha256 == candidate.source_ir_sha256
    assert candidate.proof_scope == "ALL_SIGNED_I64_INPUTS_PURE_STRAIGHT_LINE_IR"
    assert candidate.generated_s3_source is not None
    assert candidate.estimated_primitive_ops < choices[0].estimated_primitive_ops
    assert candidate.proven_machine_code is False
    preserve = select_verified_candidate(ir, "transform", enable_experimental=True,
                                         cost_hint="preserve")
    assert preserve.strategy == "UNMODIFIED"


@pytest.mark.parametrize("expression", ("x * 0", "x + 1", "x * 2", "x / 2"))
def test_reject_unproven_integer_rewrites(expression):
    ir = ir_for(expression)
    choices = register_verified_candidates(ir, "transform", enable_experimental=True)
    assert [c.strategy for c in choices] == ["UNMODIFIED"]


def test_opt_in_and_bad_cost_policy_fail_closed():
    ir = ir_for("x * 1")
    with pytest.raises(CandidateProofError, match="EXPERIMENTAL_OPT_IN_REQUIRED"):
        register_verified_candidates(ir, "transform")
    with pytest.raises(CandidateProofError, match="UNSUPPORTED_COST_POLICY"):
        select_verified_candidate(ir, "transform", enable_experimental=True,
                                  cost_hint="unproved")
    with pytest.raises(CandidateProofError, match="FUNCTION_NOT_UNIQUE"):
        register_verified_candidates(ir, "unknown", enable_experimental=True)


def test_generated_identity_is_real_s3_x86_native_over_signed_i64():
    ir = ir_for("x / 1")
    candidate = select_verified_candidate(ir, "transform", enable_experimental=True)
    result = compile_source(candidate.generated_s3_source, optimization=OptimizationLevel.O1)
    _, program = result.require_ordinary_artifacts()
    asm = X8664Backend.scientific(max_instructions=5000000)._generate_ffi(program)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "identity.s"
        target = root / "identity.so"
        source.write_text(asm, encoding="utf-8")
        subprocess.run(["gcc", "-shared", "-fPIC", str(source), "-o", str(target)],
                       check=True, capture_output=True, timeout=60)
        lib = ctypes.CDLL(str(target))
        lib.transform.argtypes = [ctypes.c_int64]
        lib.transform.restype = ctypes.c_int64
        for value in (-(1 << 63), -(1 << 62), -1, 0, 1, 37,
                      (1 << 62), (1 << 63) - 1):
            assert lib.transform(value) == value


def test_gf2_registry_retains_existing_source_ir_proof():
    width = 8
    src = ("export fn update(x: i64) -> i64:\n"
           "    mut a: i64 = i64_or(i64_shl(x, 1), i64_shr(x, 7))\n"
           "    mut b: i64 = i64_or(i64_shl(x, 7), i64_shr(x, 1))\n"
           "    return i64_and(i64_xor(a, b), 255)\n\n"
           "export fn main() -> i64:\n    return 0\n")
    ir, _ = compile_source(src, optimization=OptimizationLevel.O1).require_ordinary_artifacts()
    cert = certify_gf2_ir(ir, "update", width)
    choices = register_verified_candidates(
        ir, "update", gf2_certificate=cert, enable_experimental=True,
    )
    assert choices[-1].strategy == "GF2_CYCLIC_POLYNOMIAL"
    assert choices[-1].proof_sha256 == cert.certificate_sha256
    forged = replace(cert, columns=(0,) * width)
    with pytest.raises(CandidateProofError, match="GF2_CERTIFICATE_BINDING_INVALID"):
        register_verified_candidates(ir, "update", gf2_certificate=forged,
                                     enable_experimental=True)
