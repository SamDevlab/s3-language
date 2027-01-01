"""V10.2: a real S3 x86-64 fixed-horizon specialization from proven S3 IR."""
from __future__ import annotations

from dataclasses import replace
import random
import pytest

from labs.predictive.gf2_ir_certificate import (
    GF2CertificationError, certify_gf2_ir, certified_gf2_fast_forward,
)
from labs.predictive.gf2_certified_native import compile_certified_gf2_native
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import OptimizationLevel, compile_source

S3_RULE_8 = """
export fn update(x: i64) -> i64:
    mut l: i64 = i64_or(i64_shl(x, 1), i64_shr(x, 7))
    mut r: i64 = i64_or(i64_shl(x, 7), i64_shr(x, 1))
    return i64_and(i64_xor(l, r), 255)
"""

S3_OTHER_16 = """
export fn update(x: i64) -> i64:
    mut a: i64 = i64_xor(x, i64_shl(x, 3))
    mut b: i64 = i64_xor(i64_shr(x, 4), i64_shl(x, 9))
    return i64_and(i64_xor(a, b), 65535)
"""

S3_NONLINEAR = """
export fn update(x: i64) -> i64:
    return i64_and(i64_and(x, i64_shr(x, 1)), 255)
"""


def module(text):
    program = compile_source(
        text + "\nexport fn main() -> i64:\n    return 0\n",
        optimization=OptimizationLevel.O1, predictive_exact=False,
    )
    return program.require_ordinary_artifacts()[0]


@pytest.mark.parametrize(("width","text","n"), [
    (8, S3_RULE_8, 0),
    (8, S3_RULE_8, 31),
    (8, S3_RULE_8, 1_000_000),
    (16, S3_OTHER_16, 7),
    (16, S3_OTHER_16, 1_000_000),
])
def test_s3_compiled_fixed_horizon_native_correct(width, text, n):
    ir = module(text)
    cert = certify_gf2_ir(ir, "update", width)
    with compile_certified_gf2_native(ir, cert, n, enable_experimental=True) as kernel:
        assert kernel.manifest.fixed_generations == n
        assert kernel.manifest.width == width
        assert kernel.manifest.automatic_compiler_promotion is False
        assert kernel.manifest.compiler_integration_status == "S3_NATIVE_BACKEND_USED_NOT_PIPELINE_OPTIMIZER"
        assert kernel.manifest.generated_s3_sha256
        assert kernel.manifest.emitted_assembly_sha256
        assert kernel.manifest.native_shared_object_sha256
        assert kernel.manifest.native_smoke_checks >= 7
        assert kernel.manifest.compile_cold_end_to_end_ms > 0
        assert "export fn certified_step_n" in kernel.generated_s3_source
        rng = random.Random(n + width)
        states = list(range(256)) if width == 8 else [0, 1, 2, 3, 65535] + [
            rng.randrange(1 << width) for _ in range(65)
        ]
        for state in states:
            expected = certified_gf2_fast_forward(ir, cert, state, n)
            assert kernel.run(state) == expected
            if n <= 31:
                direct = state
                for _ in range(n):
                    direct = execute_ir(ir, entry="update", arguments=(direct,), verify=False)
                assert kernel.run(state) == direct
    with pytest.raises(GF2CertificationError, match="SPECIALIZATION_CLOSED"):
        kernel.run(0)


def test_refuse_without_opt_in_or_valid_ir_certificate():
    ir = module(S3_RULE_8)
    cert = certify_gf2_ir(ir, "update", 8)
    with pytest.raises(GF2CertificationError, match="EXPERIMENTAL_OPT_IN_REQUIRED"):
        compile_certified_gf2_native(ir, cert, 11)
    with pytest.raises(GF2CertificationError, match="CERTIFICATE_BINDING_INVALID"):
        compile_certified_gf2_native(ir, replace(cert, columns=(0,)*8), 11, enable_experimental=True)
    with pytest.raises(GF2CertificationError, match="CERTIFICATE_BINDING_INVALID"):
        compile_certified_gf2_native(module(S3_NONLINEAR), cert, 11, enable_experimental=True)
    for n in (-1, 2**63, 1.5, True):
        with pytest.raises(GF2CertificationError, match="GENERATIONS_OUTSIDE_CERTIFIED_DOMAIN"):
            compile_certified_gf2_native(ir, cert, n, enable_experimental=True)


def test_native_api_reverifies_original_proof_and_checks_inputs():
    ir = module(S3_RULE_8)
    cert = certify_gf2_ir(ir, "update", 8)
    with compile_certified_gf2_native(ir, cert, 13, enable_experimental=True) as kernel:
        for bad in (-1, 256, True, 1.5):
            with pytest.raises(GF2CertificationError, match="INPUT_OUTSIDE_CERTIFIED_DOMAIN"):
                kernel.run(bad)
        assert kernel.run(173) == certified_gf2_fast_forward(ir, cert, 173, 13)
        kernel._module = module(S3_NONLINEAR)
        with pytest.raises(GF2CertificationError, match="CERTIFICATE_BINDING_INVALID"):
            kernel.run(173)


def test_opt_in_specialization_does_not_change_default_compilation():
    source = S3_RULE_8 + "\nexport fn main() -> i64:\n    return 0\n"
    ordinary = compile_source(source, optimization=OptimizationLevel.O1, predictive_exact=False)
    original_ir = ordinary.require_ordinary_artifacts()[0]
    cert = certify_gf2_ir(original_ir, "update", 8)
    with compile_certified_gf2_native(original_ir, cert, 17, enable_experimental=True) as kernel:
        assert kernel.run(7) == certified_gf2_fast_forward(original_ir, cert, 7, 17)
    after = compile_source(source, optimization=OptimizationLevel.O1, predictive_exact=False)
    assert after.require_ordinary_artifacts()[0] == original_ir
    assert after.predictive_lowered_functions == ()
