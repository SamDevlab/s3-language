"""Regression tests for TSSTORE scratch-register discipline under x86-64 RA."""

from __future__ import annotations

import re
import ctypes
import platform
import subprocess
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.allocation import analyze_allocation
from bootstrap.s3.pipeline import compile_source


INLINE_MICROKERNEL_SOURCE = """\
export fn micro_step(
    current: &[i64],
    width: i64,
    height: i64,
    next: &mut [i64]
) -> i64:
    mut current_count: i64 = len(current)
    mut output_count: i64 = len(next)
    mut one: i64 = 1
    mut two: i64 = 2
    match width < 3:
        -1:
            return 1
        0:
            match height < 3:
                -1:
                    return 1
                0:
                    match width > current_count / height:
                        -1:
                            return 2
                        0:
                            mut cell_count: i64 = width * height
                            match current_count == cell_count:
                                -1:
                                    match output_count < cell_count:
                                        -1:
                                            return 3
                                        0:
                                            mut operation_count: i64 = height - two
                                            mut operation: i64 = 0
                                            mut index: i64 = width + one
                                            while operation < operation_count:
                                                next[operation] = (current[index] + current[index - width] + current[index + width] + current[index - one] + current[index + one] + two) / 5
                                                index = index + width
                                                operation = operation + one
                                            return 0
                                        1:
                                            return 3
                                0:
                                    return 2
                                1:
                                    return 2
                        1:
                            return 2
                1:
                    return 1
        1:
            return 1

fn main() -> i64:
    return 0
"""

SPLIT_INLINE_STENCIL_SOURCE = """\
export fn stencil5point_step(
    current: &[i64],
    width: i64,
    height: i64,
    next: &mut [i64]
) -> i64:
    mut current_count: i64 = len(current)
    mut output_count: i64 = len(next)
    mut one: i64 = 1
    mut two: i64 = 2

    match width < 3:
        -1:
            return 1
        0:
            match height < 3:
                -1:
                    return 1
                0:
                    match width > current_count:
                        -1:
                            return 2
                        0:
                            match height > current_count:
                                -1:
                                    return 2
                                0:
                                    match width > current_count / height:
                                        -1:
                                            return 2
                                        0:
                                            mut cell_count: i64 = width * height
                                            match current_count == cell_count:
                                                -1:
                                                    match output_count < cell_count:
                                                        -1:
                                                            return 3
                                                        0:
                                                            mut index: i64 = 0
                                                            while index < cell_count:
                                                                next[index] = 0
                                                                index = index + one
                                                            mut row: i64 = 1
                                                            mut column: i64 = 1
                                                            index = width + one
                                                            while row + one < height:
                                                                while column + one < width:
                                                                    next[index] = (current[index] + current[index - width] + current[index + width] + current[index - one] + current[index + one] + two) / 5
                                                                    index = index + one
                                                                    column = column + one
                                                                row = row + one
                                                                column = 1
                                                                index = row * width + one
                                                            return 0
                                                        1:
                                                            return 3
                                                0:
                                                    return 2
                                                1:
                                                    return 2
                                        1:
                                            return 2
                                1:
                                    return 2
                        1:
                            return 2
                1:
                    return 1
        1:
            return 1

fn main() -> i64:
    return 0
"""


def test_tsstore_does_not_clobber_rcx_when_allocated_to_slice_or_loop_bound() -> None:
    for source, expected_rcx_reg in (
        (INLINE_MICROKERNEL_SOURCE, 4),
        (SPLIT_INLINE_STENCIL_SOURCE, 3),
    ):
        program = compile_source(source, optimization="O1").assembly
        fn = program.functions[0]
        plan = analyze_allocation(fn, reserved_registers=frozenset({"r15"}))
        assert plan.physical_register(expected_rcx_reg) == "rcx"

        asm = X8664Backend(
            register_allocation=True,
            instruction_budget_mode="per-instruction",
        )._generate_ffi(program)
        # The slice base register is an allocation detail (r8, r10, r12 or
        # rcx have all appeared, depending on which HP passes are enabled);
        # what matters is that the stored value is r11, never rcx.
        assert re.search(r"mov qword ptr \[\w+ \+ rax \* 8\], r11", asm)
        assert "mov qword ptr [r10 + rax * 8], rcx" not in asm
        assert ", rcx" not in "\n".join(
            line for line in asm.splitlines() if " * 8]," in line
        )


@pytest.mark.s3_native
def test_inline_microkernel_and_split_inline_stencil_native_parity(
    tmp_path: Path,
) -> None:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        pytest.skip("Linux x86-64 required")
    NativeToolchain.detect()

    for label, source, sym, w, h in (
        ("inline_micro", INLINE_MICROKERNEL_SOURCE, "micro_step", 3, 66),
        ("split_inline", SPLIT_INLINE_STENCIL_SOURCE, "stencil5point_step", 64, 40),
    ):
        program = compile_source(source, optimization="O1").assembly
        outputs: dict[tuple[bool, str], list[int]] = {}
        for reg_alloc, budget_mode in (
            (False, "per-instruction"),
            (True, "per-instruction"),
            (True, "exact-segment"),
        ):
            asm = X8664Backend(
                max_instructions=50_000_000,
                register_allocation=reg_alloc,
                instruction_budget_mode=budget_mode,
            )._generate_ffi(program)
            s_path = tmp_path / f"{label}_{reg_alloc}_{budget_mode}.s"
            so_path = tmp_path / f"{label}_{reg_alloc}_{budget_mode}.so"
            s_path.write_text(asm, encoding="utf-8")
            subprocess.run(
                ["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))
            fn = getattr(lib, sym)
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
            ]
            fn.restype = ctypes.c_int64
            n = w * h
            cur = (ctypes.c_int64 * n)(*[(i * 17 + 31) % 257 for i in range(n)])
            nxt = (ctypes.c_int64 * n)(*([0] * n))
            rc = fn(cur, n, w, h, nxt, n)
            assert rc == 0
            outputs[(reg_alloc, budget_mode)] = list(nxt)

        ref = outputs[(False, "per-instruction")]
        assert any(x != 0 for x in ref)
        assert outputs[(True, "per-instruction")] == ref
        assert outputs[(True, "exact-segment")] == ref


@pytest.mark.s3_native
def test_tsstore_tryte_and_trit_slice_preserve_allocated_rcx(
    tmp_path: Path,
) -> None:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        pytest.skip("Linux x86-64 required")
    source = (
        "fn fill_slices(a: i64, b: i64, c: i64, count: i64, xs: &mut [tryte], ys: &mut [trit]) -> i64:\n"
        "    mut i: i64 = 0\n"
        "    while i < count:\n"
        "        xs[i] = 120\n"
        "        ys[i] = -1\n"
        "        i = i + 1\n"
        "    return a + b + c + count + i\n"
        "fn main() -> trit:\n"
        "    mut xs: tryte[4] = [0, 0, 0, 0]\n"
        "    mut ys: trit[4] = [0, 0, 0, 0]\n"
        "    total: i64 = fill_slices(10, 20, 30, 4, &mut xs, &mut ys)\n"
        "    return (total == 68) & (xs[3] == 120) & (ys[3] == -1)\n"
    )
    compilation = compile_source(source, optimization="O1")
    toolchain = NativeToolchain.detect()
    executable = toolchain.build(
        X8664Backend(register_allocation=True).generate(compilation.assembly),
        tmp_path / "slice-tryte-trit-ra",
    )
    completed = toolchain.run(executable)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "program returned: -1"
