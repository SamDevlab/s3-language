"""V12: proof-gated real S3 x86 checked-i64 progression specialization."""
from dataclasses import replace
import random
import pytest
from bootstrap.s3.pipeline import compile_source,OptimizationLevel
from bootstrap.s3.ir_emulator import execute_ir
from labs.predictive.verified_i64_progression import (
    MAX_I64,MIN_I64,I64ProgressionProofError,
    certify_i64_progression_ir,calculate_checked_progression,
)
from labs.predictive.verified_i64_native import compile_certified_i64_native


def module(body):
    source=f"export fn update(x: i64) -> i64:\n{body}\nexport fn main() -> i64:\n    return 0\n"
    return compile_source(source,optimization=OptimizationLevel.O0,predictive_exact=False).require_ordinary_artifacts()[0]


@pytest.mark.parametrize(("body","delta"),[
    ("    return x + 7\n",7),
    ("    return x - 3\n",-3),
    ("    return x + 0\n",0),
    ("    mut y: i64 = x + 7\n    return y + 5\n",12),
])
def test_actual_s3_native_progression_matches_original_ir_and_traps(body,delta):
    ir=module(body)
    cert=certify_i64_progression_ir(ir,"update")
    with compile_certified_i64_native(ir,cert,enable_experimental=True) as native:
        assert native.manifest.delta==delta
        assert native.manifest.smoke_checks>=10
        assert native.manifest.generated_s3_sha256
        assert native.manifest.assembly_sha256
        assert native.manifest.native_shared_object_sha256
        assert "S3_X86_64_NATIVE" in native.manifest.codegen_origin
        rng=random.Random(abs(delta)+937)
        states=[MIN_I64+10000,-5000,-1,0,1,5000,MAX_I64-10000]
        states.extend(rng.randint(-10000,10000) for _ in range(50))
        for state in states:
            for n in (0,1,2,3,7,31,1000,1000000):
                try:
                    expected=calculate_checked_progression(ir,cert,state,n)
                except I64ProgressionProofError as ex:
                    assert ex.code=="CHECKED_I64_OVERFLOW"
                    with pytest.raises(I64ProgressionProofError,match="CHECKED_I64_OVERFLOW"):
                        native.run(state,n)
                    continue
                assert native.run(state,n)==expected
                if n<=7:
                    actual=state
                    for _ in range(n):
                        actual=execute_ir(ir,entry="update",arguments=(actual,),verify=False)
                    assert actual==expected
        assert native.native_calls>0
    with pytest.raises(I64ProgressionProofError,match="NATIVE_KERNEL_CLOSED"):
        native.run(0,0)


def test_native_requires_optin_and_revalidates_original_source_certificate():
    ir=module("    return x + 7\n")
    cert=certify_i64_progression_ir(ir,"update")
    with pytest.raises(I64ProgressionProofError,match="EXPERIMENTAL_OPT_IN_REQUIRED"):
        compile_certified_i64_native(ir,cert)
    with pytest.raises(I64ProgressionProofError,match="CERTIFICATE_BINDING_INVALID"):
        compile_certified_i64_native(
            ir,replace(cert,delta=8),enable_experimental=True,
        )
    with compile_certified_i64_native(ir,cert,enable_experimental=True) as kernel:
        for state,n in ((True,1),(0,True),(0,-1),(0,2**63),(MAX_I64,1)):
            with pytest.raises(I64ProgressionProofError):
                kernel.run(state,n)
        kernel._module=module("    return x + 8\n")
        with pytest.raises(I64ProgressionProofError,match="CERTIFICATE_BINDING_INVALID"):
            kernel.run(0,10)


def test_wide_intermediate_product_falls_back_safely_to_python():
    ir=module(f"    return x + {MAX_I64}\n")
    cert=certify_i64_progression_ir(ir,"update")
    with compile_certified_i64_native(ir,cert,enable_experimental=True) as kernel:
        # Every original update is valid: -MAX -> 0 -> +MAX.
        assert kernel.run(-MAX_I64,2)==MAX_I64
        assert kernel.exact_python_fallback_calls>=1
        assert kernel.run(-MAX_I64,1)==0
        assert kernel.native_calls>=1
