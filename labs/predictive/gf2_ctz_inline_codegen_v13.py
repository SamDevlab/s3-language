"""V13 experimental A/B candidate: inline rotation in CTZ multiplication.

All input comes from the certificate-gated V13 code generator; never rewrite
arbitrary user source. Preserves exact bounded GF(2) semantics for W<=32.
"""
from labs.predictive.gf2_ctz_codegen_v13 import emit_cyclic_polynomial_ctz_dynamic_s3


def emit_cyclic_polynomial_ctz_inline_dynamic_s3(polynomial: int, width: int) -> str:
    source = emit_cyclic_polynomial_ctz_dynamic_s3(polynomial, width)
    # Eliminate the generated helper-call boundary in the hot loop.
    body = "fn gf2_mul_cyclic" + source.split("fn gf2_mul_cyclic", 1)[1]
    old = "result = i64_xor(result, gf2_rotl_w(b, shift))"
    new = (
        "mut left: i64 = i64_shl(b, shift)\n"
        f"        mut right: i64 = i64_shr(b, {width} - shift)\n"
        f"        result = i64_xor(result, i64_and(i64_xor(left, right), {(1<<width)-1}))"
    )
    if body.count(old) != 1:
        raise AssertionError("GENERATED_CTz_HOT_LOOP_CHANGED")
    return body.replace(old, new, 1)
