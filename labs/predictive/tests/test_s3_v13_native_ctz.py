"""V13: source-certified and genuine native S3 CTZ candidate parity."""
from __future__ import annotations
from dataclasses import replace
import random
import pytest

from labs.predictive.gf2_ir_certificate import (
    GF2CertificationError, certify_gf2_ir, certified_gf2_fast_forward,
)
from labs.predictive.gf2_dynamic_native import compile_certified_gf2_dynamic
from labs.predictive.gf2_ctz_codegen_v13 import emit_cyclic_polynomial_ctz_dynamic_s3
from bootstrap.s3.pipeline import compile_source, OptimizationLevel


def source(width: int, offsets: tuple[int, ...]) -> str:
    def rot(k):
        if k == 0:
            return "x"
        return f"i64_or(i64_shl(x, {k}), i64_shr(x, {width-k}))"
    expr = rot(offsets[0])
    for off in offsets[1:]:
        expr = f"i64_xor({expr}, {rot(off)})"
    return (f"export fn update(x: i64) -> i64:\n"
            f"    return i64_and({expr}, {(1<<width)-1})\n\n"
            "export fn main() -> i64:\n    return 0\n")


def cert_for(w, offsets):
    ir, _ = compile_source(
        source(w, offsets), optimization=OptimizationLevel.O1,
        predictive_exact=False,
    ).require_ordinary_artifacts()
    return ir, certify_gf2_ir(ir, "update", w)


@pytest.mark.parametrize(("width", "offsets"), [
    (8, (1, 7)), (16, (0, 1, 3)), (32, (0, 1, 3)),
    (9, (0, 2, 3, 5, 7)), (23, (1, 11, 12, 16, 21)),
    (29, (11, 14, 19, 25, 27)), (31, (1,)),
])
def test_v13_ctz_genuine_native_matches_certificate(width, offsets):
    ir, cert = cert_for(width, offsets)
    with compile_certified_gf2_dynamic(
        ir, cert, enable_experimental=True,
        algorithm="auto", codegen_variant="v13_ctz",
    ) as kernel:
        assert kernel.manifest.selected_algorithm == "GF2_CYCLIC_POLYNOMIAL"
        assert kernel.manifest.codegen_variant == "v13_ctz"
        assert "i64_ctz" in kernel.generated_s3_source
        assert kernel.manifest.native_smoke_checks > width
        rng = random.Random(20261115+width)
        states = {0, 1, (1<<width)-1, 1<<(width-1)}
        states.update(rng.randrange(1<<width) for _ in range(24))
        for horizon in (0, 1, 2, 31, 64, 10001, 1000003):
            for state in states:
                assert kernel.run(state, horizon) == certified_gf2_fast_forward(
                    ir, cert, state, horizon,
                )


def test_v13_optin_and_tampering_fail_closed():
    ir, cert = cert_for(8, (0, 1, 3))
    with pytest.raises(GF2CertificationError, match="EXPERIMENTAL_OPT_IN_REQUIRED"):
        compile_certified_gf2_dynamic(ir, cert, algorithm="auto", codegen_variant="v13_ctz")
    with pytest.raises(GF2CertificationError, match="CERTIFICATE_BINDING_INVALID"):
        compile_certified_gf2_dynamic(
            ir, replace(cert, columns=(0,)*8),
            algorithm="auto", enable_experimental=True, codegen_variant="v13_ctz",
        )


def test_v13_ctz_emitter_rejects_invalid_width_polynomial():
    for p, w in ((0, 0), (0, 33), (256, 8), (-1, 8)):
        with pytest.raises(GF2CertificationError):
            emit_cyclic_polynomial_ctz_dynamic_s3(p, w)

@pytest.mark.parametrize(("width","offsets"), [
    (8,(1,7)),(16,(0,1,3)),(31,(0,1,3)),(32,(0,1,3))
])
def test_inline_rotation_candidate_real_native_parity(width, offsets):
    ir,cert=cert_for(width,offsets)
    with compile_certified_gf2_dynamic(
        ir,cert,algorithm="auto",enable_experimental=True,
        codegen_variant="v13_ctz_inline",
    ) as candidate:
        assert candidate.manifest.codegen_variant=="v13_ctz_inline"
        assert "gf2_rotl_w" not in candidate.generated_s3_source
        for n in (0,1,31,4096,1000003):
            for value in (0,1,3,(1<<width)-1,1<<(width-1)):
                assert candidate.run(value,n)==certified_gf2_fast_forward(
                    ir,cert,value,n)
