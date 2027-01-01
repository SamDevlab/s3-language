"""V12 source-proved sparse GF(2) codegen: independent native differential tests."""
from __future__ import annotations

import random
import pytest

from labs.predictive.gf2_dynamic_native import compile_certified_gf2_dynamic
from labs.predictive.gf2_ir_certificate import (
    GF2CertificationError, certify_gf2_ir, certified_gf2_fast_forward,
)
from labs.predictive.gf2_sparse_codegen_v12 import emit_cyclic_polynomial_sparse_dynamic_s3
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def source(width: int, family: str) -> str:
    mask = (1 << width) - 1
    rotations = [
        f"i64_or(i64_shl(x, {k}), i64_shr(x, {width-k}))"
        for k in (1, 3)
    ]
    if family == "invertible":
        expr = f"i64_xor(i64_xor(x, {rotations[0]}), {rotations[1]})"
    elif family == "rotation":
        expr = rotations[0]
    else:
        raise ValueError(family)
    return (f"export fn update(x: i64) -> i64:\n"
            f"    return i64_and({expr}, {mask})\n\n"
            "export fn main() -> i64:\n    return 0\n")


def certified(width: int, family: str):
    product = compile_source(
        source(width, family), optimization=OptimizationLevel.O1,
        predictive_exact=False,
    )
    module, _ = product.require_ordinary_artifacts()
    return module, certify_gf2_ir(module, "update", width)


@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize("family", ["rotation", "invertible"])
def test_native_sparse_matches_source_certificate(width: int, family: str):
    module, cert = certified(width, family)
    with compile_certified_gf2_dynamic(
        module, cert, algorithm="auto", enable_experimental=True,
        codegen_variant="v12_sparse",
    ) as kernel:
        assert kernel.manifest.selected_algorithm == "GF2_CYCLIC_POLYNOMIAL"
        assert kernel.manifest.codegen_variant == "v12_sparse"
        assert kernel.manifest.native_smoke_checks >= width
        rng = random.Random(12002026 + width)
        states = [0, 1, (1 << width) - 1]
        states += [rng.randrange(1 << width) for _ in range(32)]
        for horizon in (0, 1, 2, 3, 7, 16, 31, 256, 4096, 1_000_000):
            for state in states:
                assert kernel.run(state, horizon) == certified_gf2_fast_forward(
                    module, cert, state, horizon,
                )


def test_sparse_requires_proven_cyclic_matrix_and_explicit_opt_in():
    module, cert = certified(8, "invertible")
    with pytest.raises(GF2CertificationError, match="EXPERIMENTAL_OPT_IN_REQUIRED"):
        compile_certified_gf2_dynamic(
            module, cert, algorithm="auto", codegen_variant="v12_sparse",
        )
    with pytest.raises(GF2CertificationError, match="UNKNOWN_CODEGEN_VARIANT"):
        compile_certified_gf2_dynamic(
            module, cert, algorithm="auto", enable_experimental=True,
            codegen_variant="unknown",
        )


def test_sparse_emitter_validates_bounds():
    for width, poly in ((0, 0), (33, 0), (8, 256)):
        with pytest.raises(GF2CertificationError):
            emit_cyclic_polynomial_sparse_dynamic_s3(poly, width)


def test_rule90_nilpotent_on_power_of_two_widths():
    # In GF(2), (R + R^-1)^(W/2) = R^(W/2) + R^(-W/2) = 0.
    for width in (8, 16, 32):
        mask = (1 << width) - 1

        def step(x):
            return (((x << 1) | (x >> (width-1))) ^
                    ((x >> 1) | (x << (width-1)))) & mask

        for seed in (1, 3, mask, mask // 3):
            state = seed
            for _ in range(width // 2):
                state = step(state)
            assert state == 0
