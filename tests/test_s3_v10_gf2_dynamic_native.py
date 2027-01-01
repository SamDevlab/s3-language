"""Opt-in certified GF(2) variable-N, genuine S3 x86-64 kernel tests.

One binary must accept many different generation horizons, with no
recompilation per horizon. Check post-build proof and domain enforcement.
"""
from __future__ import annotations

from dataclasses import replace
import random

import pytest

from labs.predictive.gf2_dynamic_native import (
    compile_certified_gf2_dynamic, emit_dynamic_gf2_s3,
)
from labs.predictive.gf2_ir_certificate import (
    GF2CertificationError, certify_gf2_ir, certified_gf2_fast_forward,
)
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


RULE_90_8 = """
export fn update(x: i64) -> i64:
    mut left: i64 = i64_or(i64_shl(x, 1), i64_shr(x, 7))
    mut right: i64 = i64_or(i64_shl(x, 7), i64_shr(x, 1))
    return i64_and(i64_xor(left, right), 255)
"""

RULE_90_16 = """
export fn update(x: i64) -> i64:
    mut left: i64 = i64_or(i64_shl(x, 1), i64_shr(x, 15))
    mut right: i64 = i64_or(i64_shl(x, 15), i64_shr(x, 1))
    return i64_and(i64_xor(left, right), 65535)
"""

NONLINEAR = """
export fn update(x: i64) -> i64:
    return i64_and(i64_and(x, i64_shr(x, 1)), 255)
"""


def certified(source, width):
    full = source + "\nexport fn main() -> i64:\n    return 0\n"
    program = compile_source(full, optimization=OptimizationLevel.O1, predictive_exact=False)
    module = program.require_ordinary_artifacts()[0]
    return module, certify_gf2_ir(module, "update", width)


@pytest.mark.parametrize(("source","width"), [(RULE_90_8, 8), (RULE_90_16, 16)])
def test_one_native_binary_handles_many_runtime_horizons(source, width):
    module, cert = certified(source, width)
    with compile_certified_gf2_dynamic(module, cert, enable_experimental=True) as kernel:
        assert kernel.manifest.horizon_compiled_in is False
        assert kernel.manifest.s3_native_compiler_used is True
        assert kernel.manifest.gcc_role == "ASSEMBLER_AND_LINKER_ONLY"
        assert kernel.manifest.automatic_compiler_promotion is False
        assert kernel.manifest.compile_cold_end_to_end_ms > 0
        assert kernel.manifest.native_smoke_checks >= width * 9
        rng = random.Random(20261114 + width)
        states = [0, 1, 3, (1 << width) - 1, 173 & ((1 << width) - 1)]
        states.extend(rng.randrange(1 << width) for _ in range(40))
        horizons = (0, 1, 2, 3, 4, 7, 8, 31, 64, 65, 1000, 10000, 1000000)
        for state in states:
            for n in horizons:
                actual = kernel.run(state, n)
                expected = certified_gf2_fast_forward(module, cert, state, n)
                assert actual == expected, (width,state,n,actual,expected)
                if n <= 8:
                    direct = state
                    for _ in range(n):
                        direct = execute_ir(module,entry="update",arguments=(direct,),verify=False)
                    assert actual == direct
        assert kernel.run(173, 31) == kernel.run(173, 31)
    with pytest.raises(GF2CertificationError, match="DYNAMIC_KERNEL_CLOSED"):
        kernel.run(0, 0)


def test_dynamic_kernel_never_compiles_without_explicit_opt_in():
    module, cert = certified(RULE_90_8, 8)
    with pytest.raises(GF2CertificationError, match="EXPERIMENTAL_OPT_IN_REQUIRED"):
        compile_certified_gf2_dynamic(module, cert)
    with pytest.raises(GF2CertificationError, match="CERTIFICATE_BINDING_INVALID"):
        compile_certified_gf2_dynamic(module, replace(cert, columns=(0,)*8), enable_experimental=True)
    nonlinear_ir = compile_source(
        NONLINEAR + "\nexport fn main() -> i64:\n    return 0\n",
        optimization=OptimizationLevel.O1, predictive_exact=False,
    ).require_ordinary_artifacts()[0]
    with pytest.raises(GF2CertificationError, match="CERTIFICATE_BINDING_INVALID"):
        compile_certified_gf2_dynamic(nonlinear_ir, cert, enable_experimental=True)


def test_runtime_rejects_domain_errors_and_rechecks_certificate():
    module, cert = certified(RULE_90_8, 8)
    with compile_certified_gf2_dynamic(module, cert, enable_experimental=True) as kernel:
        for state, n in ((-1,1),(256,1),(0,-1),(0,2**63),(True,3),(0,True),(0,1.0)):
            with pytest.raises(GF2CertificationError):
                kernel.run(state,n)
        kernel._module = compile_source(
            NONLINEAR + "\nexport fn main() -> i64:\n    return 0\n",
            optimization=OptimizationLevel.O1, predictive_exact=False,
        ).require_ordinary_artifacts()[0]
        with pytest.raises(GF2CertificationError, match="CERTIFICATE_BINDING_INVALID"):
            kernel.run(173,100)


def test_generated_s3_source_is_validated_and_no_default_compiler_change():
    module, cert = certified(RULE_90_8, 8)
    src = emit_dynamic_gf2_s3(cert.columns,8)
    generated = compile_source(src,optimization=OptimizationLevel.O1,predictive_exact=False)
    assert generated.require_ordinary_artifacts()[0]
    with pytest.raises(GF2CertificationError):
        emit_dynamic_gf2_s3((1,2),8)
    regular_before = compile_source(
        RULE_90_8 + "\nexport fn main() -> i64:\n    return 0\n",
        optimization=OptimizationLevel.O1,predictive_exact=False
    )
    with compile_certified_gf2_dynamic(module,cert,enable_experimental=True) as kernel:
        assert kernel.run(23,127)==certified_gf2_fast_forward(module,cert,23,127)
    regular_after = compile_source(
        RULE_90_8 + "\nexport fn main() -> i64:\n    return 0\n",
        optimization=OptimizationLevel.O1,predictive_exact=False
    )
    assert regular_before.require_ordinary_artifacts()[0] == regular_after.require_ordinary_artifacts()[0]



def test_32_bit_dynamic_horizon_and_i64_max_boundary():
    src = """
export fn update(x: i64) -> i64:
    return i64_and(i64_xor(x, i64_shr(x, 7)), 4294967295)
"""
    module, cert = certified(src, 32)
    with compile_certified_gf2_dynamic(module, cert, enable_experimental=True) as kernel:
        assert kernel.manifest.width == 32
        assert kernel.manifest.horizon_compiled_in is False
        inputs = [0, 1, 7, 173, (1 << 32) - 1, 0xDEADBEEF]
        horizons = (0, 1, 2, 9, 255, 65535, 1_000_000, (1 << 63) - 1)
        for n in horizons:
            for state in inputs:
                assert kernel.run(state, n) == certified_gf2_fast_forward(module, cert, state, n)
        assert kernel.manifest.native_smoke_checks >= 9 * 32
