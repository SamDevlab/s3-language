"""V13: opt-in source-proved GF(2) cyclic polynomial native S3 emitter.

Bitset iteration uses S3's existing i64_ctz builtin (x86 bsf + zero guard)
and clear-lowest-set-bit. This is a known technique, not a new algorithm.
Only used after the original IR certificate is verified by the caller.
"""
from __future__ import annotations
from labs.predictive.gf2_ir_certificate import GF2CertificationError


def emit_cyclic_polynomial_ctz_dynamic_s3(polynomial: int, width: int) -> str:
    if type(width) is not int or not 1 <= width <= 32:
        raise GF2CertificationError("INVALID_CYCLIC_WIDTH")
    if type(polynomial) is not int or not 0 <= polynomial < 1 << width:
        raise GF2CertificationError("INVALID_CYCLIC_POLYNOMIAL")
    mask = (1 << width) - 1
    return f"""fn gf2_rotl_w(x: i64, shift: i64) -> i64:
    mut left: i64 = i64_shl(x, shift)
    mut right: i64 = i64_shr(x, {width} - shift)
    return i64_and(i64_xor(left, right), {mask})

fn gf2_mul_cyclic(a: i64, b: i64) -> i64:
    mut result: i64 = 0
    mut remaining: i64 = a
    while remaining > 0:
        mut shift: i64 = i64_ctz(remaining)
        result = i64_xor(result, gf2_rotl_w(b, shift))
        remaining = i64_and(remaining, remaining - 1)
    return i64_and(result, {mask})

fn gf2_square_cyclic(a: i64) -> i64:
    mut result: i64 = 0
    mut remaining: i64 = a
    while remaining > 0:
        mut bit: i64 = i64_ctz(remaining)
        mut doubled: i64 = bit + bit
        while doubled >= {width}:
            doubled = doubled - {width}
        result = i64_xor(result, i64_shl(1, doubled))
        remaining = i64_and(remaining, remaining - 1)
    return i64_and(result, {mask})

export fn certified_step_dynamic(state: i64, generations: i64) -> i64:
    mut coeff: i64 = 1
    mut base: i64 = {polynomial}
    mut e: i64 = generations
    while e > 0:
        mut apply: i64 = i64_and(e, 1)
        while apply > 0:
            coeff = gf2_mul_cyclic(coeff, base)
            apply = 0
        e = e / 2
        mut square: i64 = e
        while square > 0:
            base = gf2_square_cyclic(base)
            square = 0
    return gf2_mul_cyclic(coeff, state)

export fn main() -> i64:
    return 0
"""
