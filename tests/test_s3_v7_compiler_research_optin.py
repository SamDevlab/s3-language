"""Tests for S3 V7 opt-in compiler research: experimental_hoist_constants_mode."""

from __future__ import annotations

import ctypes
from pathlib import Path
import pytest

from bootstrap.s3.assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyOpcode,
    AssemblyParameter,
    AssemblyType,
)
from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.licm import (
    hoist_loop_invariants_in_function,
    hoist_pressure_bounded_constants,
)
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def _make_loop_with_constants(extra_live_regs: int, large_imm: bool = False) -> AssemblyFunction:
    const_val = 0x123456789ABCDEF if large_imm else 7
    header_insns = [
        AssemblyInstruction(AssemblyOpcode.TCONST, (2,), immediate=const_val),
        AssemblyInstruction(AssemblyOpcode.TCONST, (3,), immediate=1),
        AssemblyInstruction(AssemblyOpcode.TREL, (4, 0, 1), immediate=3),
        AssemblyInstruction(AssemblyOpcode.TBR3, (4,), labels=("body", "exit", "exit")),
    ]
    body_insns: list[AssemblyInstruction] = []
    params = [AssemblyParameter(0, AssemblyType.I64), AssemblyParameter(1, AssemblyType.I64)]
    reg_types: list[tuple[int, AssemblyType]] = [
        (0, AssemblyType.I64),
        (1, AssemblyType.I64),
        (2, AssemblyType.I64),
        (3, AssemblyType.I64),
        (4, AssemblyType.TRIT),
    ]
    next_reg = 5
    for idx in range(extra_live_regs):
        r = next_reg + idx
        reg_types.append((r, AssemblyType.I64))
        body_insns.append(AssemblyInstruction(AssemblyOpcode.TADD, (r, 2, 3)))
    body_insns.append(AssemblyInstruction(AssemblyOpcode.TADD, (0, 0, 3)))
    body_insns.append(AssemblyInstruction(AssemblyOpcode.TJMP, labels=("header",)))
    return AssemblyFunction(
        name="loop_const_fn",
        return_type=AssemblyType.I64,
        parameters=tuple(params),
        register_types=tuple(reg_types),
        blocks=(
            AssemblyBlock("entry", (AssemblyInstruction(AssemblyOpcode.TJMP, labels=("header",)),)),
            AssemblyBlock("header", tuple(header_insns)),
            AssemblyBlock("body", tuple(body_insns)),
            AssemblyBlock("exit", (AssemblyInstruction(AssemblyOpcode.TRET, (0,)),)),
        ),
    )


def test_default_hoist_constants_mode_is_off_and_validates_values() -> None:
    default_backend = X8664Backend()
    assert default_backend.experimental_hoist_constants_mode == "off"
    with pytest.raises(ValueError, match="experimental_hoist_constants_mode"):
        X8664Backend(experimental_hoist_constants_mode="invalid-mode")


def test_pressure_bounded_licm_hoists_when_headroom_exists_and_skips_high_pressure() -> None:
    low_pressure = _make_loop_with_constants(extra_live_regs=1, large_imm=True)
    hoisted_all, count_all = hoist_loop_invariants_in_function(
        low_pressure, hoist_constants=True, hoist_body_constants=True
    )
    assert count_all == 2

    hoisted_pb, count_pb = hoist_pressure_bounded_constants(
        low_pressure, max_hoisted_per_loop=1, max_loop_live_regs=10
    )
    assert count_pb == 1
    preheader_imms = [
        ins.immediate
        for ins in hoisted_pb.blocks[0].instructions
        if ins.opcode is AssemblyOpcode.TCONST
    ]
    # Should prefer the large 64-bit immediate over small const 1
    assert preheader_imms == [0x123456789ABCDEF]

    high_pressure = _make_loop_with_constants(extra_live_regs=12, large_imm=True)
    skipped_pb, count_high = hoist_pressure_bounded_constants(
        high_pressure, max_hoisted_per_loop=2, max_loop_live_regs=10
    )
    assert count_high == 0
    assert skipped_pb is high_pressure


def test_experimental_hoist_modes_preserve_ffi_semantic_parity(tmp_path: Path) -> None:
    src = """
export fn weighted_poly_sum(x: &[f64], n: i64) -> f64:
    mut acc: f64 = 0.0
    mut i: i64 = 0
    while i < n:
        mut xi: f64 = x[i]
        acc = acc + (xi * 1.25 + 0.375)
        i = i + 1
    return acc

fn main() -> i64:
    return 0
"""
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    tc = NativeToolchain.detect()
    if tc is None:
        return

    xs = (ctypes.c_double * 16)(*[(k + 1) * 0.5 for k in range(16)])
    expected = sum((k + 1) * 0.5 * 1.25 + 0.375 for k in range(16))

    results: dict[str, float] = {}
    for mode in ("off", "all", "pressure-bounded"):
        backend = X8664Backend(
            register_allocation=True,
            instruction_budget_mode="loop-hybrid",
            selective_hp_cost_model=True,
            experimental_hoist_constants_mode=mode,
        )
        asm = backend._generate_ffi(ap)
        so = tc.build_shared(asm, tmp_path / f"research_{mode}.so")
        lib = ctypes.CDLL(str(so))
        fn = lib.weighted_poly_sum
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
        fn.restype = ctypes.c_double
        val = fn(xs, 16, 16)
        assert abs(val - expected) < 1e-12
        results[mode] = val

    assert abs(results["off"] - results["all"]) < 1e-12
    assert abs(results["off"] - results["pressure-bounded"]) < 1e-12
