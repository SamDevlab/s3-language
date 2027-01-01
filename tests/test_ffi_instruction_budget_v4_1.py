from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import (
    InstructionBudgetMode,
    NativeToolchain,
    generate_ffi_assembly,
)
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


_SOURCE = """
export fn inner_step(x: i64) -> i64:
    mut acc: i64 = x
    mut i: i64 = 0
    while i < 5:
        acc = acc + 1
        i = i + 1
    return acc

export fn outer_loop(iters: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    while i < iters:
        acc = inner_step(acc)
        i = i + 1
    return acc

fn main() -> i64:
    return 0
"""


def _build_budget_so(
    tmp_path: Path,
    *,
    optimization: OptimizationLevel,
    budget_mode: InstructionBudgetMode,
    max_instructions: int,
) -> Path:
    compilation = compile_source(_SOURCE, optimization)
    _, ordinary_assembly = compilation.require_ordinary_artifacts()
    assembly = generate_ffi_assembly(
        ordinary_assembly,
        max_instructions=max_instructions,
        instruction_budget_mode=budget_mode,
    )
    so_path = tmp_path / f"budget_{optimization.value}_{budget_mode.value}_{max_instructions}.so"
    return NativeToolchain.detect().build_shared(assembly, so_path)


@pytest.mark.parametrize("optimization", [OptimizationLevel.O0, OptimizationLevel.O1])
@pytest.mark.parametrize(
    "budget_mode",
    [
        InstructionBudgetMode.PER_INSTRUCTION,
        InstructionBudgetMode.EXACT_SEGMENT,
        InstructionBudgetMode.LOOP_HYBRID,
    ],
)
def test_ffi_sequential_calls_share_the_loaded_image_budget_across_modes(
    tmp_path: Path,
    optimization: OptimizationLevel,
    budget_mode: InstructionBudgetMode,
) -> None:
    """Plain FFI exports share one instruction budget per loaded image.

    0e14856 (v4.1) reset the budget at every top-level FFI entry. 3a040d5
    (2026-11-15, "preserve default HP contracts and cumulative FFI budget")
    removed that reset on purpose and kept the per-image budget cumulative,
    matching the shared runtime state declared by the FFI ABI. Call-scoped
    resets are provided by the S3 Compute FFI wrapper, not by plain exports.

    The calls run in a subprocess because exhausting the budget traps via
    sys_exit, which would otherwise terminate the test runner itself.
    """
    so_path = _build_budget_so(
        tmp_path,
        optimization=optimization,
        budget_mode=budget_mode,
        max_instructions=500,
    )
    code = (
        "import ctypes\n"
        f"lib = ctypes.CDLL({str(so_path)!r})\n"
        "lib.inner_step.argtypes = [ctypes.c_int64]\n"
        "lib.inner_step.restype = ctypes.c_int64\n"
        "assert lib.inner_step(10) == 15\n"
        "print('first-call-ok', flush=True)\n"
        "for k in range(1200):\n"
        "    assert lib.inner_step(k) == k + 5\n"
        "print('budget-was-reset', flush=True)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert "first-call-ok" in proc.stdout
    assert "budget-was-reset" not in proc.stdout
    assert proc.returncode != 0
    assert "instruction limit 500 exceeded" in proc.stderr


@pytest.mark.parametrize("optimization", [OptimizationLevel.O0, OptimizationLevel.O1])
@pytest.mark.parametrize(
    "budget_mode",
    [
        InstructionBudgetMode.PER_INSTRUCTION,
        InstructionBudgetMode.EXACT_SEGMENT,
        InstructionBudgetMode.LOOP_HYBRID,
    ],
)
def test_ffi_nested_call_shares_budget_and_traps_when_exceeded(
    tmp_path: Path,
    optimization: OptimizationLevel,
    budget_mode: InstructionBudgetMode,
) -> None:
    so_path = _build_budget_so(
        tmp_path,
        optimization=optimization,
        budget_mode=budget_mode,
        max_instructions=500,
    )
    # Run in a subprocess because exceeding max_instructions traps via sys_exit
    code = (
        "import ctypes\n"
        f"lib = ctypes.CDLL({str(so_path)!r})\n"
        "lib.outer_loop.argtypes = [ctypes.c_int64]\n"
        "lib.outer_loop.restype = ctypes.c_int64\n"
        "lib.outer_loop(100)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode != 0
    assert "instruction limit" in proc.stderr.lower()
