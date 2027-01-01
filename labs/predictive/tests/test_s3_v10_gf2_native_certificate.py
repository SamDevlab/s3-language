"""S3 V10 source-aware GF(2) certificate vs actual S3 x86-64 machine code."""
from __future__ import annotations

import ctypes
import random
import subprocess
from pathlib import Path
import pytest

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from labs.predictive.gf2_ir_certificate import certify_gf2_ir, certified_gf2_fast_forward
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


@pytest.mark.parametrize(("width","source"), [
    (8, """
export fn update(x: i64) -> i64:
    mut a: i64 = i64_or(i64_shl(x, 1), i64_shr(x, 7))
    mut b: i64 = i64_or(i64_shl(x, 7), i64_shr(x, 1))
    return i64_and(i64_xor(a, b), 255)
"""),
    (16, """
export fn update(x: i64) -> i64:
    mut a: i64 = i64_xor(x, i64_shl(x, 4))
    mut b: i64 = i64_xor(i64_shr(x, 6), i64_shl(x, 3))
    return i64_and(i64_xor(a, b), 65535)
"""),
])
def test_certified_fast_forward_parity_with_real_s3_native(tmp_path: Path, width, source):
    NativeToolchain.detect()
    text = source + "\nexport fn main() -> i64:\n    return 0\n"
    result = compile_source(text, optimization=OptimizationLevel.O1, predictive_exact=False)
    ir, asm_program = result.require_ordinary_artifacts()
    certificate = certify_gf2_ir(ir, "update", width)
    asm = X8664Backend.scientific(max_instructions=5_000_000)._generate_ffi(asm_program)
    obj = tmp_path / f"s3_v10_w{width}.s"
    so = tmp_path / f"s3_v10_w{width}.so"
    obj.write_text(asm, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(obj), "-o", str(so)],
                   check=True, capture_output=True, text=True)
    library = ctypes.CDLL(str(so))
    library.update.argtypes = [ctypes.c_int64]
    library.update.restype = ctypes.c_int64

    rng = random.Random(width * 1117)
    states = [0, 1, 2, 3, (1 << width) - 1] + [
        rng.randrange(1 << width) for _ in range(35)
    ]
    for state in states:
        native_once = library.update(state)
        fast_once = certified_gf2_fast_forward(ir, certificate, state, 1)
        assert native_once == fast_once
        for n in (0, 2, 3, 7, 64):
            result_naive = state
            for _ in range(n):
                result_naive = library.update(result_naive)
            assert certified_gf2_fast_forward(ir, certificate, state, n) == result_naive

    # The long-horizon equality follows structural proof of each S3 IR
    # bitvector step + exact algebraic matrix powering; sampled native
    # differential parity above corroborates codegen for tested states only.
    for state in states[:7]:
        first = certified_gf2_fast_forward(ir, certificate, state, 400000)
        second = certified_gf2_fast_forward(ir, certificate, first, 600000)
        assert second == certified_gf2_fast_forward(ir, certificate, state, 1000000)
