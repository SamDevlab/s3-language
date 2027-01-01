"""Tests for Phase P4 relational diamond folding and TREL+TBR3 native fusion."""

from __future__ import annotations

import platform
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.allocation import analyze_allocation
from bootstrap.s3.backends.x86_64.layout import layout_frame
from bootstrap.s3.emulator import Emulator
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import compile_source
from tests.test_x86_64_tsstore_register_preservation import SPLIT_INLINE_STENCIL_SOURCE


def test_p4_stencil_static_instruction_and_frame_reduction() -> None:
    comp_o0 = compile_source(SPLIT_INLINE_STENCIL_SOURCE, optimization="O0")
    comp_o1 = compile_source(SPLIT_INLINE_STENCIL_SOURCE, optimization="O1")

    fn_o0 = comp_o0.assembly.functions[0]
    fn_o1 = comp_o1.assembly.functions[0]

    inst_o0 = sum(len(b.instructions) for b in fn_o0.blocks)
    inst_o1 = sum(len(b.instructions) for b in fn_o1.blocks)
    assert inst_o0 == 350
    # Direct RELATE loop proofs permit extra checked-bounds elimination.
    assert inst_o1 == 169

    assert len(fn_o0.blocks) == 77
    assert len(fn_o1.blocks) == 37

    assert len(fn_o0.memory_objects) == 18
    assert len(fn_o1.memory_objects) == 3

    plan_o0 = analyze_allocation(fn_o0, reserved_registers=frozenset({"r15"}))
    plan_o1 = analyze_allocation(fn_o1, reserved_registers=frozenset({"r15"}))
    layout_o0 = layout_frame(fn_o0, (*plan_o0.used_physical_registers, "r15"))
    layout_o1 = layout_frame(fn_o1, (*plan_o1.used_physical_registers, "r15"))
    assert layout_o1.frame_size < layout_o0.frame_size
    assert layout_o1.frame_size == 1264


def test_p4_trel_tbr3_fusion_and_direct_physical_register_cmp() -> None:
    source = (
        "fn count_matches(limit: i64) -> i64:\n"
        "    mut i: i64 = 0\n"
        "    mut acc: i64 = 0\n"
        "    while i < limit:\n"
        "        match i == 3:\n"
        "            -1:\n"
        "                acc = acc + 10\n"
        "            0:\n"
        "                acc = acc + 1\n"
        "            1:\n"
        "                acc = acc + 1\n"
        "        i = i + 1\n"
        "    return acc\n"
        "fn main() -> i64:\n"
        "    return count_matches(6)\n"
    )
    comp_o0 = compile_source(source, optimization="O0")
    comp_o1 = compile_source(source, optimization="O1")
    assert execute_ir(comp_o0.ir) == 15
    assert execute_ir(comp_o1.ir) == 15
    assert Emulator().execute(comp_o0.assembly) == 15
    assert Emulator().execute(comp_o1.assembly) == 15

    native_o1 = X8664Backend(register_allocation=True).generate(comp_o1.assembly)
    # TREL+TBR3 fusion emits je/jl directly without materializing -1/0 via setcc + movzx r11 + neg r11
    assert "setl al" not in native_o1
    assert "movzx r11, al\n    neg r11" not in native_o1


@pytest.mark.s3_native
def test_p4_native_relational_fusion_parity_across_i64_and_f64(
    tmp_path: Path,
) -> None:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        pytest.skip("Linux x86-64 required")
    source = (
        "fn check_all(n: i64, x: f64, y: f64) -> i64:\n"
        "    mut acc: i64 = 0\n"
        "    mut i: i64 = 0\n"
        "    while i <= n:\n"
        "        match i != 2:\n"
        "            -1:\n"
        "                acc = acc + i\n"
        "            0:\n"
        "                acc = acc + 100\n"
        "            1:\n"
        "                acc = acc + 100\n"
        "        i = i + 1\n"
        "    match x < y:\n"
        "        -1:\n"
        "            acc = acc + 1000\n"
        "        0:\n"
        "            acc = acc + 2000\n"
        "        1:\n"
        "            acc = acc + 2000\n"
        "    return acc\n"
        "fn main() -> i64:\n"
        "    return check_all(4, 1.5, 2.5)\n"
    )
    tc = NativeToolchain.detect()
    for opt in ("O0", "O1"):
        comp = compile_source(source, optimization=opt)
        assert execute_ir(comp.ir) == 1108
        assert Emulator().execute(comp.assembly) == 1108
        for mode in ("per-instruction", "exact-segment"):
            exe = tc.build(
                X8664Backend(
                    register_allocation=True,
                    instruction_budget_mode=mode,
                ).generate(comp.assembly),
                tmp_path / f"p4_{opt}_{mode}",
            )
            res = tc.run(exe)
            assert res.returncode == 0
            assert res.stdout.strip() == "program returned: 1108"
