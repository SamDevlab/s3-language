"""V11: source-IR-proof-driven automatic GF(2) representation selection.

The test includes genuine S3 x86-64 compilation, never just a Python
implementation, and checks automatic specialist vs generic fallbacks.
"""
from __future__ import annotations

from dataclasses import replace
import random
import pytest

from labs.predictive.gf2_algorithm_selection import (
    rotate_width, circulant_polynomial_from_columns,
    select_certified_gf2_algorithm, emit_cyclic_polynomial_dynamic_s3,
)
from labs.predictive.gf2_dynamic_native import compile_certified_gf2_dynamic
from labs.predictive.gf2_ir_certificate import (
    GF2CertificationError, certify_gf2_ir, certified_gf2_fast_forward,
)
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def compile_cert(source: str, width: int):
    text = source + "\nexport fn main() -> i64:\n    return 0\n"
    c = compile_source(text,optimization=OptimizationLevel.O1,predictive_exact=False)
    ir, _ = c.require_ordinary_artifacts()
    return ir, certify_gf2_ir(ir,"update",width)


def cyclic_source(width: int):
    mask = (1 << width) - 1
    return f"""export fn update(x: i64) -> i64:
    mut left: i64 = i64_or(i64_shl(x, 1), i64_shr(x, {width-1}))
    mut right: i64 = i64_or(i64_shl(x, {width-1}), i64_shr(x, 1))
    return i64_and(i64_xor(left, right), {mask})
"""


def general_source(width: int):
    return f"""export fn update(x: i64) -> i64:
    return i64_and(i64_xor(x, i64_shr(x, 3)), {(1<<width)-1})
"""


@pytest.mark.parametrize("width", (8, 16, 32))
def test_proof_derived_cyclic_selection_is_rule_name_independent(width):
    ir, cert = compile_cert(cyclic_source(width),width)
    strategy = select_certified_gf2_algorithm(ir,cert,requested="auto")
    assert strategy.selected=="GF2_CYCLIC_POLYNOMIAL"
    assert strategy.circulant_polynomial == cert.columns[0]
    assert strategy.confidence == "EXACT_SOURCE_IR_STRUCTURAL_PROOF"
    assert strategy.algorithmic_novelty is False
    assert strategy.automatic_production_compiler_pass is False
    assert all(cert.columns[i] ==
               rotate_width(cert.columns[0],i,width) for i in range(width))
    assert select_certified_gf2_algorithm(
        ir,cert,requested="generic").selected=="GF2_GENERIC_MATRIX"


@pytest.mark.parametrize("width", (8,16,32))
def test_noncirculant_is_safely_left_generic(width):
    ir,cert=compile_cert(general_source(width),width)
    assert circulant_polynomial_from_columns(cert.columns,width) is None
    strategy=select_certified_gf2_algorithm(ir,cert,requested="auto")
    assert strategy.selected=="GF2_GENERIC_MATRIX"
    with pytest.raises(GF2CertificationError,match="CYCLIC_STRUCTURE_NOT_PROVED"):
        select_certified_gf2_algorithm(ir,cert,requested="cyclic")


def test_never_accept_tampered_ir_or_certificate_for_auto():
    ir, cert=compile_cert(cyclic_source(8),8)
    with pytest.raises(GF2CertificationError,match="CERTIFICATE_BINDING_INVALID"):
        select_certified_gf2_algorithm(ir,replace(cert,columns=(0,)*8),requested="auto")
    with pytest.raises(GF2CertificationError,match="INVALID_ALGORITHM_REQUEST"):
        select_certified_gf2_algorithm(ir,cert,requested="invent_algo")
    other_ir,_=compile_cert(general_source(8),8)
    with pytest.raises(GF2CertificationError,match="CERTIFICATE_BINDING_INVALID"):
        select_certified_gf2_algorithm(other_ir,cert,requested="auto")


@pytest.mark.parametrize("width", (8, 16))
def test_generated_specialist_is_actual_s3_native_and_matches_proof(width):
    ir,cert=compile_cert(cyclic_source(width),width)
    with compile_certified_gf2_dynamic(
        ir,cert,enable_experimental=True,algorithm="auto"
    ) as specialized:
        assert specialized.manifest.selected_algorithm=="GF2_CYCLIC_POLYNOMIAL"
        assert specialized.manifest.native_smoke_checks>width
        assert "gf2_mul_cyclic" in specialized.generated_s3_source
        assert "gf2_square_cyclic" in specialized.generated_s3_source
        rng=random.Random(20261114+width)
        states=(list(range(256)) if width==8 else
                [0,1,3,(1<<width)-1]+[rng.randrange(1<<width) for _ in range(50)])
        for n in (0,1,2,3,7,8,9,15,31,64,65,1000,1000000):
            for x in states:
                assert specialized.run(x,n)==certified_gf2_fast_forward(ir,cert,x,n)


def test_auto_fallback_to_generic_s3_backend_is_correct():
    ir,cert=compile_cert(general_source(8),8)
    with compile_certified_gf2_dynamic(
        ir,cert,enable_experimental=True,algorithm="auto"
    ) as generic:
        assert generic.manifest.selected_algorithm=="GF2_GENERIC_MATRIX"
        for n in (0,1,3,9,64,1000,1000000):
            for x in (0,1,3,173,255):
                assert generic.run(x,n)==certified_gf2_fast_forward(ir,cert,x,n)


def test_auto_requires_explicit_opt_in():
    ir,cert=compile_cert(cyclic_source(8),8)
    with pytest.raises(GF2CertificationError,match="EXPERIMENTAL_OPT_IN_REQUIRED"):
        compile_certified_gf2_dynamic(ir,cert,algorithm="auto")
