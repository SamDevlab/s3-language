"""S3 V11 experimental *automatic algorithm representation selection*.

Given a deterministic source-aware V10.1 GF(2) IR certificate, discover
whether a binary linear transition is circulant (equivariant under cyclic
rotation) using exact reconstructed IR-derived columns, not source/name/rule
patterns. A circulant operator equals multiplication by its first column
in GF(2)[x]/(x**W-1), enabling faster specialized polynomial powering.

This is a proven, already known representation change on the strict subset.
It is NOT a new mathematical algorithm, not a global compiler pass, and
requires explicit opt-in in the S3 native runtime bridge.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from labs.predictive.gf2_ir_certificate import (
    GF2CertificationError, GF2IRCertificate, verify_gf2_certificate,
)
from bootstrap.s3.ir import IRModule


def rotate_width(value: int, shift: int, width: int) -> int:
    if type(width) is not int or not 1 <= width <= 32:
        raise ValueError("width must be in 1..32")
    if type(value) is not int or value < 0 or value >= (1 << width):
        raise ValueError("value outside declared width")
    if type(shift) is not int:
        raise ValueError("shift must be integer")
    shift %= width
    mask = (1 << width) - 1
    return ((value << shift) | (value >> (width - shift))) & mask if shift else value


def circulant_polynomial_from_columns(
    columns: tuple[int, ...], width: int,
) -> int | None:
    """Exact matrix theorem: A is cyclic convolution iff col[i] == R**i col[0].

    This consumes only a mathematically already-verified linear matrix.
    Calling it on untrusted black-box sampled columns DOES NOT certify a
    source program's semantics.
    """
    if type(width) is not int or not 1 <= width <= 32:
        raise GF2CertificationError("INVALID_MATRIX_WIDTH")
    mask = (1 << width) - 1
    if len(columns) != width or any(
        type(col) is not int or not 0 <= col <= mask for col in columns
    ):
        raise GF2CertificationError("INVALID_MATRIX_COLUMNS")
    first = columns[0]
    for i in range(width):
        if columns[i] != rotate_width(first, i, width):
            return None
    return first


@dataclass(frozen=True)
class GF2AlgorithmSelection:
    selected: str
    width: int
    certificate_sha256: str
    original_ir_sha256: str
    circulant_polynomial: int | None
    proof_basis: str
    confidence: str = "EXACT_SOURCE_IR_STRUCTURAL_PROOF"
    algorithmic_novelty: bool = False
    automatic_production_compiler_pass: bool = False

    def to_dict(self):
        return vars(self).copy()


def select_certified_gf2_algorithm(
    module: IRModule,
    cert: GF2IRCertificate,
    *,
    requested: Literal["auto", "generic", "cyclic"] = "auto",
) -> GF2AlgorithmSelection:
    if requested not in ("auto", "generic", "cyclic"):
        raise GF2CertificationError("INVALID_ALGORITHM_REQUEST")
    if not verify_gf2_certificate(module, cert):
        raise GF2CertificationError("CERTIFICATE_BINDING_INVALID")
    p = circulant_polynomial_from_columns(cert.columns, cert.width)
    if requested == "cyclic" and p is None:
        raise GF2CertificationError("CYCLIC_STRUCTURE_NOT_PROVED")
    selection = (
        "GF2_CYCLIC_POLYNOMIAL"
        if p is not None and requested != "generic"
        else "GF2_GENERIC_MATRIX"
    )
    reason = (
        "For every bit i, proven output column[i] is rotate(column[0],i), "
        "so the GF(2) linear map is multiplication by p=column[0] modulo x^W-1."
        if selection == "GF2_CYCLIC_POLYNOMIAL"
        else "Use generally correct source-proved W-column GF(2) matrix."
    )
    return GF2AlgorithmSelection(
        selected=selection,
        width=cert.width,
        certificate_sha256=cert.certificate_sha256,
        original_ir_sha256=cert.ir_sha256,
        circulant_polynomial=p if selection == "GF2_CYCLIC_POLYNOMIAL" else None,
        proof_basis=reason,
    )


def emit_cyclic_polynomial_dynamic_s3(polynomial: int, width: int) -> str:
    if type(width) is not int or not 1 <= width <= 32:
        raise GF2CertificationError("INVALID_CYCLIC_WIDTH")
    if type(polynomial) is not int or not 0 <= polynomial < (1 << width):
        raise GF2CertificationError("INVALID_CYCLIC_POLYNOMIAL")
    mask = (1 << width) - 1
    # Carefully avoid shifts >= 64 and any i64 intermediate beyond 2^63-1.
    # width<=32, b and result are W-bit, and shifts are masked after each
    # intermediate bit-operation; whole 64-bit intermediate never overflows.
    return f"""fn gf2_rotl_w(x: i64, shift: i64) -> i64:
    mut left: i64 = i64_shl(x, shift)
    mut right: i64 = i64_shr(x, {width} - shift)
    return i64_and(i64_xor(left, right), {mask})

fn gf2_mul_cyclic(a: i64, b: i64) -> i64:
    mut result: i64 = 0
    mut i: i64 = 0
    while i < {width}:
        mut bit: i64 = i64_and(i64_shr(a, i), 1)
        mut shifted: i64 = gf2_rotl_w(b, i)
        result = i64_xor(result, shifted * bit)
        i = i + 1
    return i64_and(result, {mask})

fn gf2_square_cyclic(a: i64) -> i64:
    mut result: i64 = 0
    mut i: i64 = 0
    while i < {width}:
        mut bit: i64 = i64_and(i64_shr(a, i), 1)
        mut doubled: i64 = i + i
        while doubled >= {width}:
            doubled = doubled - {width}
        result = i64_xor(result, i64_shl(bit, doubled))
        i = i + 1
    return i64_and(result, {mask})

export fn certified_step_dynamic(state: i64, generations: i64) -> i64:
    mut coeff: i64 = 1
    mut base: i64 = {polynomial}
    mut e: i64 = generations
    while e > 0:
        mut product: i64 = gf2_mul_cyclic(coeff, base)
        mut flag: i64 = i64_and(e, 1)
        coeff = coeff + (product - coeff) * flag
        e = e / 2
        base = gf2_square_cyclic(base)
    return gf2_mul_cyclic(coeff, state)

export fn main() -> i64:
    return 0
"""
