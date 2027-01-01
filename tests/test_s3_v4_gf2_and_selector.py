"""Tests for S3-compiled GF(2) native kernel, bitwise intrinsics, Hashlife V4 pre-filter, and selector gating."""

from __future__ import annotations

import ctypes
import random
import subprocess
import sys
from array import array
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.emulator import execute_assembly
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import OptimizationLevel, compile_source
from labs.predictive.predictive_compute_v2 import predictive_execute
from labs.predictive.predictive_gf2_s3 import get_s3_gf2_library
from labs.predictive.predictive_hashlife_v2 import run_hashlife_v3_finite_grid
from labs.predictive.predictive_native import get_native_predictive_library
from bootstrap.s3.predictive_selector import SelectorDecision, select_ca_strategy

BITWISE_TEST_S3 = """\
export fn probe_bitwise(a: i64, b: i64, s: i64, out: &mut [i64]) -> i64:
    out[0] = i64_and(a, b)
    out[1] = i64_or(a, b)
    out[2] = i64_xor(a, b)
    out[3] = i64_not(a)
    out[4] = i64_shl(a, s)
    out[5] = i64_shr(a, s)
    out[6] = i64_ctz(a)
    out[7] = i64_ctz(b)
    return out[2]

export fn main() -> i64:
    mut a0: i64 = 1193046
    mut b0: i64 = 7903932
    mut s0: i64 = 5
    mut x: i64 = i64_xor(i64_shl(1, 63), 15)
    mut y: i64 = i64_shr(x, 63)
    mut z: i64 = i64_ctz(0)
    return i64_and(a0, b0) + i64_or(a0, b0) + i64_xor(a0, b0) + i64_not(a0) + i64_shl(a0, s0) + i64_shr(b0, s0) + i64_ctz(b0) + y + z
"""


def test_bitwise_intrinsics_3way_parity(tmp_path: Path) -> None:
    NativeToolchain.detect()
    comp = compile_source(BITWISE_TEST_S3, optimization=OptimizationLevel.O1)
    ir_prog, asm_prog = comp.require_ordinary_artifacts()

    ir_main = execute_ir(ir_prog, entry="main")
    asm_main = execute_assembly(asm_prog, entry="main")
    assert ir_main == asm_main

    asm_text = X8664Backend.scientific()._generate_ffi(asm_prog)
    for op in ("and", "or", "xor", "not", "shl", "shr", "ctz"):
        assert f"__s3_builtin_i64_{op}" not in asm_text

    s_path = tmp_path / "bit_ops.s"
    so_path = tmp_path / "libbit_ops.so"
    s_path.write_text(asm_text, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.main.argtypes = []
    lib.main.restype = ctypes.c_int64
    assert lib.main() == ir_main

    I_PTR = ctypes.POINTER(ctypes.c_int64)
    lib.probe_bitwise.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, I_PTR, ctypes.c_int64]
    lib.probe_bitwise.restype = ctypes.c_int64

    i64_min = -(1 << 63)
    cases = [
        (0, 0, 0),
        (-1, 0x0F0F0F0F0F0F0F0F, 1),
        (i64_min, 1 << 62, 63),
        (i64_min, -1, 64),
        (0x123456789ABCDEF0, 0x0FEDBCA987654321, -5),
        (1, i64_min, 0),
    ]
    for a, b, s in cases:
        ir_out = [0] * 8
        nat_out = (ctypes.c_int64 * 8)()
        ir_rc = execute_ir(ir_prog, entry="probe_bitwise", arguments=[a, b, s, ir_out])
        nat_rc = lib.probe_bitwise(a, b, s, nat_out, 8)
        assert ir_rc == nat_rc
        assert ir_out == [nat_out[i] for i in range(8)]


def test_s3_compiled_gf2_circulant_and_conventional_parity() -> None:
    s3_gf2 = get_s3_gf2_library()
    native = get_native_predictive_library()
    rng = random.Random(20261114)

    for w in (1, 7, 17, 63, 64, 65, 128, 130, 256):
        init = [rng.randint(0, 1) for _ in range(w)]
        for rule in (60, 90, 102, 150):
            res_fast = s3_gf2.run_gf2_circulant_fast_forward(init, rule, 10**6)
            assert res_fast.accelerated is True
            assert res_fast.certificate.method_used == "s3_compiled_gf2_circulant"
            c11_bits, _ = native.run_gf2_circulant_fast_forward(init, rule, 10**6)
            assert list(res_fast.final_state) == list(c11_bits)

        # Differential check against S3 conventional bit-packed CA at moderate horizon
        res_120 = s3_gf2.run_gf2_circulant_fast_forward(init, 90, 120)
        res_conv = s3_gf2.run_gf2_conventional_ca(init, 90, 120)
        assert list(res_120.final_state) == list(res_conv.final_state)

    # Integration with predictive_execute(..., backend="gf2_s3")
    init256 = [1 if i % 7 == 0 else 0 for i in range(256)]
    pe = predictive_execute("rule150", ca_initial_state=init256, width=256, height=1, steps=10**8, boundary="periodic", backend="gf2_s3")
    c11_256, _ = native.run_gf2_circulant_fast_forward(init256, 150, 10**8)
    assert list(pe.final_state) == list(c11_256)
    assert pe.certificate.method_used == "s3_compiled_gf2_circulant"


def test_hashlife_v4_chaotic_prefilter_and_use_conventional_adversarial_gating(monkeypatch) -> None:
    native = get_native_predictive_library()
    rng = random.Random(4242)

    # 1. Dense high-entropy 64x64 random pattern triggers O(|live|) prefilter without building quadtrees
    dense_rand = array("q", [1 if rng.random() < 0.30 else 0 for _ in range(64 * 64)])
    v4_res = run_hashlife_v3_finite_grid(dense_rand, 64, 64, 500, rule="conway")
    c11_ref, _ = native.run_conventional_ca("conway", dense_rand, 64, 64, 500)
    assert list(v4_res.final_state) == list(c11_ref)
    assert v4_res.accelerated is False
    assert v4_res.fallback_reason == "CHAOTIC_PREFILTER_DENSE_ENTROPY"
    assert v4_res.certificate.details["aborted_chaotic"] is True
    assert v4_res.certificate.details["prefiltered"] is True
    assert v4_res.certificate.details["nodes_created"] == 0

    # 2. Dense cold grid in selector chooses USE_CONVENTIONAL and hard-gates Hashlife/GF(2)
    sel_dense = select_ca_strategy("conway", 64, 64, 400, initial_density=0.30)
    assert sel_dense.decision == SelectorDecision.USE_CONVENTIONAL

    from labs.predictive import predictive_gf2
    from labs.predictive import predictive_hashlife_v2

    def fail_if_predictive_ca_called(*args, **kwargs):
        raise AssertionError("USE_CONVENTIONAL must bypass predictive Hashlife/GF(2)")

    monkeypatch.setattr(predictive_gf2, "run_gf2_ca", fail_if_predictive_ca_called)
    monkeypatch.setattr(predictive_hashlife_v2, "run_hashlife_v2_finite_grid", fail_if_predictive_ca_called)
    monkeypatch.setattr(predictive_hashlife_v2, "run_hashlife_v3_finite_grid", fail_if_predictive_ca_called)

    pe_dense = predictive_execute("conway", ca_initial_state=dense_rand, width=64, height=64, steps=400)
    c11_400, _ = native.run_conventional_ca("conway", dense_rand, 64, 64, 400)
    assert pe_dense.accelerated is False
    assert pe_dense.fallback_reason == "SELECTOR_USE_CONVENTIONAL"
    assert list(pe_dense.final_state) == list(c11_400)
