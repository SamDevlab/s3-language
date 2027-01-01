"""Regression tests for S3 v1.0.4 ultra-compact codegen, IR collapse, and slim Playground wheel."""

from __future__ import annotations

import platform
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import (
    InstructionBudgetMode,
    NativeToolchain,
    X8664Backend,
    generate_ffi_assembly,
)
from bootstrap.s3.emulator import Emulator
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source, run_source
from tools.benchmark_native_kernel_scope import NATIVE_KERNELS
from tools.playground.build import build_slim_wheel

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.s3_fast
def test_compact_loop_hybrid_codegen_uses_failure_table_leaf_frames_and_fused_budget() -> None:
    spec = NATIVE_KERNELS["runtime.scalar.branch.i64.native-kernel.v1"]
    comp = compile_source(spec.s3_source, optimization=OptimizationLevel.O1)
    asm = generate_ffi_assembly(
        comp.assembly,
        max_instructions=100_000_000,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )
    # Compact indexed failure table + deduplicated string pool replaces verbose per-site stubs.
    assert "__s3_fail_indexed:" in asm
    assert ".L__s3_fstr:" in asm
    assert ".L__s3_ftab:" in asm
    # Constant frame-limit detail removes __s3_fail_value from kernels without dynamic value traps.
    assert "__s3_fail_value:" not in asm
    # Register-resident leaf kernel uses push/pop r15 with zero frame pointer or stack sub.
    kernel_body = asm[asm.index("kernel:"):asm.index(".size kernel, .-kernel")]
    assert "    push rbp" not in kernel_body
    assert "    sub rsp," not in kernel_body
    assert "    leave" not in kernel_body
    assert "    push r15" in kernel_body
    # Fused sub r15 + js (or pre-entry trip-budget hoisting) + telescoping-slack multi-block loop.
    assert (
        "    sub r15, 11\n    js .L__s3_budget_" in kernel_body
        or "    imul r11, r11, 11\n" in kernel_body
    )
    assert "    add r15, 2\n" in kernel_body
    assert kernel_body.count("_slow:") == 2
    assert "    xor ecx, ecx" in kernel_body
    assert "    mov rcx, 0" not in kernel_body


@pytest.mark.s3_fast
def test_similarity_distance_liveness_dce_eliminates_dead_xmm_moves() -> None:
    spec = NATIVE_KERNELS["science.similarity-distance.native-kernel.v1"]
    comp = compile_source(spec.s3_source, optimization=OptimizationLevel.O1)
    asm = generate_ffi_assembly(
        comp.assembly,
        max_instructions=100_000_000,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )
    loop_start = asm.index(".L_s3_f6_kernel_b12_while_body_1:")
    loop_end = asm.index(".L_s3_f6_kernel_b14_while_exit_0_2:", loop_start)
    loop_body = asm[loop_start:loop_end]
    assert "movapd" not in loop_body
    assert "movq" not in loop_body
    assert 14 <= loop_body.count("    addsd ") <= 16


@pytest.mark.s3_fast
def test_tutorial_07_for_and_logic_collapses_in_o1() -> None:
    src = (ROOT / "examples" / "tutorial" / "07-for-e-logica.s3").read_text(encoding="utf-8")
    assert run_source(src, optimization="O0") == 16
    assert run_source(src, optimization="O1") == 16
    comp = compile_source(src, optimization=OptimizationLevel.O1)
    lines = comp.assembly_text.splitlines()
    assert len(lines) <= 10
    assert len(comp.assembly.functions[0].memory_objects) == 0


@pytest.mark.s3_fast
def test_multiblock_unroll_zero_bloat_guard_preserves_dynamic_loop() -> None:
    src = """\
fn classify(x: tryte) -> tryte:
    mut total: tryte = 0
    for i in 0..6:
        if x > i and x <= 10:
            total = total + 1
        elif x == 0 or not (x > -5):
            total = total + 2
    return total

fn main() -> tryte:
    return classify(4)
"""
    assert run_source(src, optimization="O0") == 4
    assert run_source(src, optimization="O1") == 4
    comp_o0 = compile_source(src, optimization=OptimizationLevel.O0)
    comp_o1 = compile_source(src, optimization=OptimizationLevel.O1)
    ins_o0 = sum(len(b.instructions) for b in comp_o0.ir.functions[0].blocks)
    ins_o1 = sum(len(b.instructions) for b in comp_o1.ir.functions[0].blocks)
    assert ins_o1 <= ins_o0


@pytest.mark.s3_fast
def test_slim_playground_wheel_is_compact_and_self_contained(tmp_path: Path) -> None:
    whl = build_slim_wheel(tmp_path)
    # Slim pure-Python browser wheel must remain under 300 KB (down from 928 KB manifest).
    assert whl.stat().st_size < 300_000
    unpacked = tmp_path / "site"
    with zipfile.ZipFile(whl) as zf:
        zf.extractall(unpacked)
    probe = r"""
import importlib.util, pathlib, sys
sys.path = [sys.argv[1]] + [p for p in sys.path if "S3-wt-main" not in p]
spec = importlib.util.spec_from_file_location("pg", sys.argv[2])
pg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pg)
for path in sorted(pathlib.Path(sys.argv[3]).glob("*.s3")):
    src = path.read_text(encoding="utf-8")
    for opt in ("O0", "O1"):
        out = pg.run(src, opt)
        if path.name == "overflow.s3":
            assert not out["ok"] and "overflow" in out["error"], (path.name, opt, out)
        else:
            assert out["ok"] and out["assembly"].startswith(".s3asm "), (path.name, opt, out)
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            probe,
            str(unpacked),
            str(ROOT / "tools" / "playground" / "playground.py"),
            str(ROOT / "examples" / "tutorial"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.s3_native
@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="Linux x86-64 native execution test",
)
def test_compact_failure_dispatcher_and_telescoping_loop_budget_runtime_parity(tmp_path: Path) -> None:
    toolchain = NativeToolchain.detect()

    # 1. Exact instruction-limit boundary parity on multi-block hoisted loop (scalar.branch shape).
    branch_src = """\
fn main() -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    mut state: i64 = 0
    while i < 12:
        if state == 0:
            acc = acc + 3
            state = 1
        elif state == 1:
            acc = acc + 7
            state = 2
        else:
            acc = acc - 2
            state = 0
        i = i + 1
    return acc
"""
    comp = compile_source(branch_src, optimization=OptimizationLevel.O1)
    expected = Emulator().execute(comp.assembly)
    assert expected == 32

    # Run at sufficient budget: succeeds and matches emulator.
    ok_asm = X8664Backend(
        max_instructions=10_000,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    ).generate(comp.assembly)
    assert "__s3_fail_indexed:" in ok_asm
    ok_exe = toolchain.build(ok_asm, tmp_path / "branch_ok")
    ok_res = toolchain.run(ok_exe, check=True)
    assert ok_res.stdout == "program returned: 32\n"

    # Sweep tight budgets across fast/slow transition boundary to confirm exact parity with PER_INSTRUCTION.
    for budget in (15, 25, 35, 45, 60, 120):
        ref_asm = X8664Backend(
            max_instructions=budget,
            selective_hp_cost_model=True,
            instruction_budget_mode=InstructionBudgetMode.PER_INSTRUCTION,
        ).generate(comp.assembly)
        cmp_asm = X8664Backend(
            max_instructions=budget,
            selective_hp_cost_model=True,
            instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
        ).generate(comp.assembly)
        ref_res = toolchain.run(toolchain.build(ref_asm, tmp_path / f"ref_{budget}"))
        cmp_res = toolchain.run(toolchain.build(cmp_asm, tmp_path / f"cmp_{budget}"))
        assert cmp_res.returncode == ref_res.returncode
        assert cmp_res.stdout == ref_res.stdout
        assert cmp_res.stderr == ref_res.stderr

    # 2. Exact constant frame-limit stderr via __s3_fail_indexed.
    rec_src = """\
fn recurse(n: tryte) -> tryte:
    if n == 0:
        return 0
    return recurse(n - 1)
fn main() -> tryte:
    return recurse(10)
"""
    rec_comp = compile_source(rec_src, optimization=OptimizationLevel.O1)
    rec_asm = X8664Backend(
        max_frames=4,
        max_instructions=10_000,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    ).generate(rec_comp.assembly)
    rec_res = toolchain.run(toolchain.build(rec_asm, tmp_path / "rec_fail"))
    assert rec_res.returncode != 0
    assert "runtime error [frame limit] in function 'recurse'\n" in rec_res.stderr
    assert "depth 5 exceeds limit 4\n" in rec_res.stderr
