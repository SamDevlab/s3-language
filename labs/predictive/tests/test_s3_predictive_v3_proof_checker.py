"""V3 Proof System Audit & Independent Translation Validation Tests (AV3-002)."""

from __future__ import annotations

from dataclasses import replace

from bootstrap.s3.ir import IRInstruction, IROpcode
from bootstrap.s3.pipeline import compile_source
from labs.predictive.predictive_compute_v2 import (
    predictive_execute_ir,
    predictive_rewrite_constant_loop_ir,
    predictive_verify,
)
from bootstrap.s3.predictive_proof_checker import verify_translation_certificate
from bootstrap.s3.predictive_verifier import (
    CorrectnessClass,
    hash_ir_function,
    hash_source,
)

SRC = """
export fn lcg_mod(n: i64, x0: i64, m: i64) -> i64:
    mut i: i64 = 0
    mut x: i64 = x0
    while i < n:
        nxt: i64 = 3 * x + 5
        q: i64 = nxt / m
        x = nxt - q * m
        i = i + 1
    return x

export fn const_fold() -> i64:
    mut i: i64 = 0
    mut x: i64 = 2
    while i < 5:
        x = 3 * x + 1
        i = i + 1
    return x

export fn main() -> i64:
    return 0
"""


def test_v3_nine_tier_taxonomy_and_artifact_bound_certificates() -> None:
    expected_classes = {
        "MACHINE_CHECKED_FORMAL_PROOF",
        "MATHEMATICAL_PROOF_WITH_ASSUMPTIONS",
        "EXHAUSTIVE_FINITE_VERIFICATION",
        "STATIC_PRECONDITIONS_VERIFIED",
        "DIFFERENTIAL_TESTED",
        "EMPIRICALLY_SUPPORTED",
        "UNVERIFIED",
        "COUNTEREXAMPLE_FOUND",
        "REJECTED",
    }
    actual_classes = {
        getattr(CorrectnessClass, attr)
        for attr in dir(CorrectnessClass)
        if not attr.startswith("_") and isinstance(getattr(CorrectnessClass, attr), str)
    }
    assert actual_classes == expected_classes
    assert not hasattr(CorrectnessClass, "FORMALLY_PROVED")

    # Symbolic (no arguments) must be STATIC_PRECONDITIONS_VERIFIED, blocked on unguarded allows_execution()
    sym_cert = predictive_verify(SRC, "lcg_mod", arguments=None)
    assert sym_cert.correctness_class == CorrectnessClass.STATIC_PRECONDITIONS_VERIFIED
    assert sym_cert.allows_execution(allow_static_guarded=False) is False
    assert sym_cert.allows_execution(allow_static_guarded=True) is True

    d = sym_cert.to_dict()
    for required_key in (
        "CERTIFICATE_ID",
        "SOURCE_SHA",
        "SOURCE_IR_SHA",
        "TARGET_IR_SHA",
        "COMPILER_VERSION",
        "TRANSFORMATION_ID",
        "ARITHMETIC_DOMAIN",
        "PRECONDITIONS",
        "PROOF_OBLIGATIONS",
        "CHECKER_VERSION",
        "CHECKER_RESULT",
        "COUNTEREXAMPLE",
    ):
        assert required_key in d
    assert d["SOURCE_SHA"] == hash_source(SRC)

    # Concrete verification earns MATHEMATICAL_PROOF_WITH_ASSUMPTIONS (never MACHINE_CHECKED_FORMAL_PROOF)
    conc_cert = predictive_verify(SRC, "lcg_mod", arguments=[10**9, 7, 1_000_000_007])
    assert conc_cert.correctness_class == CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS
    comp = compile_source(SRC, optimization="O1")
    assert comp.ir is not None
    verdict = verify_translation_certificate(
        comp.ir,
        "lcg_mod",
        conc_cert,
        source_text=SRC,
    )
    assert verdict.accepted is True
    assert verdict.checker_result == "VERIFIED"

    # Constant loop fold produces artifact-bound target IR passing independent checker
    rewritten_mod, rw_cert = predictive_rewrite_constant_loop_ir(SRC, "const_fold")
    assert rw_cert is not None
    rw_fn = next(f for f in rewritten_mod.functions if f.name == "const_fold")
    assert rw_cert.target_ir_sha == hash_ir_function(rw_fn)
    rw_verdict = verify_translation_certificate(
        comp.ir,
        "const_fold",
        rw_cert,
        target_ir=rewritten_mod,
        source_text=SRC,
        differential_probes=[()],
    )
    assert rw_verdict.accepted is True
    assert rw_verdict.checker_result == "VERIFIED"


def test_independent_checker_rejects_tampered_and_unsound_certificates() -> None:
    comp = compile_source(SRC, optimization="O1")
    assert comp.ir is not None
    orig_mod = comp.ir
    rewritten_mod, rw_cert = predictive_rewrite_constant_loop_ir(SRC, "const_fold")
    assert rw_cert is not None

    # 1. Fake MACHINE_CHECKED_FORMAL_PROOF claim without real machine prover rejected
    fake_formal = replace(rw_cert, correctness_class=CorrectnessClass.MACHINE_CHECKED_FORMAL_PROOF)
    v_fake = verify_translation_certificate(
        orig_mod, "const_fold", fake_formal, target_ir=rewritten_mod, source_text=SRC
    )
    assert v_fake.accepted is False
    assert v_fake.rejection_reason == "UNSUBSTANTIATED_FORMAL_PROOF_CLAIM"
    assert v_fake.verified_class == CorrectnessClass.REJECTED

    # 2. Tampered source text hash mismatch rejected
    v_src = verify_translation_certificate(
        orig_mod, "const_fold", rw_cert, target_ir=rewritten_mod, source_text=SRC + "\n# tamper"
    )
    assert v_src.accepted is False
    assert v_src.rejection_reason == "SOURCE_SHA_MISMATCH"

    # 3. Tampered target IR (off-by-one constant in rewritten IR with recomputed hash) caught by differential checker
    bad_blk = replace(
        next(f for f in rewritten_mod.functions if f.name == "const_fold").blocks[0],
        instructions=(
            IRInstruction(opcode=IROpcode.CONST, result=0, immediate=999999),
            IRInstruction(opcode=IROpcode.RETURN, operands=(0,)),
        ),
    )
    bad_fn = replace(next(f for f in rewritten_mod.functions if f.name == "const_fold"), blocks=(bad_blk,))
    bad_mod = replace(
        rewritten_mod,
        functions=tuple(bad_fn if f.name == "const_fold" else f for f in rewritten_mod.functions),
    )
    # Without updating hash -> TARGET_IR_SHA_MISMATCH
    v_hash = verify_translation_certificate(
        orig_mod, "const_fold", rw_cert, target_ir=bad_mod, source_text=SRC, differential_probes=[()]
    )
    assert v_hash.accepted is False
    assert v_hash.rejection_reason == "TARGET_IR_SHA_MISMATCH"

    # Even if attacker updates target_ir_sha, differential IR equivalence catches mismatch -> COUNTEREXAMPLE_FOUND!
    att_cert = replace(rw_cert, target_ir_sha=hash_ir_function(bad_fn))
    v_diff = verify_translation_certificate(
        orig_mod, "const_fold", att_cert, target_ir=bad_mod, source_text=SRC, differential_probes=[()]
    )
    assert v_diff.accepted is False
    assert v_diff.verified_class == CorrectnessClass.COUNTEREXAMPLE_FOUND
    assert v_diff.rejection_reason == "DIFFERENTIAL_TRANSLATION_MISMATCH"
    assert v_diff.counterexample is not None
    assert v_diff.counterexample["tgt_val"] == 999999
    assert v_diff.counterexample["orig_val"] != 999999

