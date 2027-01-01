from __future__ import annotations

import platform
import re
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import (
    InstructionBudgetMode,
    NativeToolchain,
    X8664Backend,
    generate_ffi_assembly,
)
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source, run_source


pytestmark = pytest.mark.s3_fast


def _extract_loop_body(asm_text: str, marker: str = "while_body_10") -> str:
    blocks = asm_text.split("\n.L_s3_f")
    for block in blocks:
        header = block.splitlines()[0]
        if marker in header:
            return block
    raise AssertionError(f"loop block matching {marker!r} not found")


def test_fixed_array_copy_elides_bounds_init_and_tryte_range_in_inner_loop() -> None:
    # Length 12 exceeds small-loop unroll cap (8), exercising dynamic loop codegen directly.
    source = """export fn kernel(iterations: i64) -> i64:
    src: tryte[12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    mut dst: tryte[12] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    mut iteration: i64 = 0
    mut total: i64 = 0
    while iteration < iterations:
        mut idx: tryte = 0
        while idx < 12:
            dst[idx] = src[idx]
            idx = idx + 1
        mut partial: tryte = 0
        idx = 0
        while idx < 12:
            partial = partial + dst[idx]
            idx = idx + 1
        total = total + to_i64(partial)
        iteration = iteration + 1
    return total
fn main() -> i64:
    return kernel(4)
"""
    assert run_source(source, optimization="O1") == 312
    comp = compile_source(source, optimization=OptimizationLevel.O1)
    _, ordinary = comp.require_ordinary_artifacts()
    asm = generate_ffi_assembly(
        ordinary,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )
    body = _extract_loop_body(asm, "while_body_10")
    assert "jae .L__s3_failure_site_" not in body
    assert "cmp byte ptr" not in body
    assert "mov byte ptr" not in body
    assert "movsx " in body
    assert "word ptr" in body
    assert "jo .L__s3_failure_site_" not in body


def test_small_constant_loop_unroll_and_sroa_collapses_fixed_array_copy() -> None:
    source = """export fn kernel(iterations: i64) -> i64:
    src: tryte[5] = [1, 2, 3, 4, 5]
    mut dst: tryte[5] = [0, 0, 0, 0, 0]
    mut iteration: i64 = 0
    mut total: i64 = 0
    while iteration < iterations:
        mut idx: tryte = 0
        while idx < 5:
            dst[idx] = src[idx]
            idx = idx + 1
        mut partial: tryte = 0
        idx = 0
        while idx < 5:
            partial = partial + dst[idx]
            idx = idx + 1
        total = total + to_i64(partial)
        iteration = iteration + 1
    return total
fn main() -> i64:
    return kernel(4)
"""
    assert run_source(source, optimization="O1") == 60
    comp = compile_source(source, optimization=OptimizationLevel.O1)
    _, ordinary = comp.require_ordinary_artifacts()
    asm = generate_ffi_assembly(
        ordinary,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )
    assert "while_body_10" not in asm
    assert ", 15" in asm


def test_fixed_array_bounds_check_preserved_for_negative_start_and_oob_bound() -> None:
    oob_bound_source = """fn main() -> tryte:
    values: tryte[5] = [1, 2, 3, 4, 5]
    mut idx: tryte = 0
    mut total: tryte = 0
    while idx < 6:
        total = total + values[idx]
        idx = idx + 1
    return total
"""
    neg_start_source = """fn main() -> tryte:
    values: tryte[5] = [1, 2, 3, 4, 5]
    mut idx: tryte = -1
    mut total: tryte = 0
    while idx < 5:
        total = total + values[idx]
        idx = idx + 1
    return total
"""
    pre_inc_source = """fn main() -> tryte:
    values: tryte[5] = [1, 2, 3, 4, 5]
    mut idx: tryte = 0
    mut total: tryte = 0
    while idx < 5:
        idx = idx + 1
        total = total + values[idx]
    return total
"""
    for src in (oob_bound_source, neg_start_source, pre_inc_source):
        comp = compile_source(src, optimization=OptimizationLevel.O1)
        _, ordinary = comp.require_ordinary_artifacts()
        asm = X8664Backend(
            register_allocation=True,
            selective_hp_cost_model=True,
            instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
        ).generate(ordinary)
        assert "outside [0, 5)" in asm
        assert "jae .L__s3_failure_site_" in asm


def _parse_native_result(stdout: str) -> int:
    match = re.fullmatch(r"program returned: (-?\d+)", stdout.strip())
    if match is None:
        raise ValueError(f"unexpected native result output: {stdout!r}")
    return int(match.group(1))


@pytest.mark.s3_native
def test_fixed_array_native_execution_and_oob_traps_in_linux(tmp_path: Path) -> None:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        pytest.skip("native Linux x86-64 execution required")

    toolchain = NativeToolchain.detect()
    valid_source = """fn main() -> i64:
    src: tryte[5] = [1, 2, 3, 4, 5]
    mut dst: tryte[5] = [0, 0, 0, 0, 0]
    mut iter: i64 = 0
    mut total: i64 = 0
    while iter < 10:
        mut idx: tryte = 0
        while idx < 5:
            dst[idx] = src[idx]
            idx = idx + 1
        mut partial: tryte = 0
        idx = 0
        while idx < 5:
            partial = partial + dst[idx]
            idx = idx + 1
        total = total + to_i64(partial)
        iter = iter + 1
    return total
"""
    comp = compile_source(valid_source, optimization=OptimizationLevel.O1)
    _, ordinary = comp.require_ordinary_artifacts()
    asm = X8664Backend(
        register_allocation=True,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    ).generate(ordinary)
    exe = toolchain.build(asm, tmp_path / "valid_fixed_array")
    res = toolchain.run(exe)
    assert res.returncode == 0, res.stderr
    assert _parse_native_result(res.stdout) == 150

    oob_source = """fn main() -> tryte:
    values: tryte[5] = [1, 2, 3, 4, 5]
    mut idx: tryte = 0
    mut total: tryte = 0
    while idx < 6:
        total = total + values[idx]
        idx = idx + 1
    return total
"""
    comp_oob = compile_source(oob_source, optimization=OptimizationLevel.O1)
    _, ord_oob = comp_oob.require_ordinary_artifacts()
    asm_oob = X8664Backend(
        register_allocation=True,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    ).generate(ord_oob)
    exe_oob = toolchain.build(asm_oob, tmp_path / "oob_fixed_array")
    res_oob = toolchain.run(exe_oob)
    assert res_oob.returncode != 0
    assert "bounds" in res_oob.stderr


def test_entry_block_fixed_array_loads_after_init_do_not_emit_false_uninitialized_checks() -> None:
    source = """fn read_elem(idx: tryte) -> tryte:
    values: tryte[3] = [5, 6, 7]
    return values[idx]
fn main() -> tryte:
    return read_elem(2)
"""
    assert run_source(source, optimization="O1") == 7
    comp = compile_source(source, optimization=OptimizationLevel.O1)
    _, ordinary = comp.require_ordinary_artifacts()
    asm = X8664Backend(
        register_allocation=True,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    ).generate(ordinary)
    assert "is uninitialized in m0" not in asm
