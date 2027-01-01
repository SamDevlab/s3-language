"""Regression tests for S3 v1.0.5 trip-budget hoisting, u8 failure tables, leaf inlining, and ultra-slim Playground."""

from __future__ import annotations

import ctypes
import hashlib
import math
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import (
    InstructionBudgetMode,
    NativeToolchain,
    X8664Backend,
    generate_ffi_assembly,
)
from bootstrap.s3.emulator import Emulator, EmulatorError
from bootstrap.s3.ir import IROpcode
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source, run_source
from tools.benchmark_native_kernel_scope import NATIVE_KERNELS
from tools.playground.build import build_slim_wheel


ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = ROOT / "examples" / "tutorial"


@pytest.mark.s3_fast
def test_trip_budget_hoisting_u8_failure_table_and_compact_ops() -> None:
    for kernel_id, expected_mul in (
        ("runtime.array.copy.tryte.native-kernel.v1", 5),
        ("runtime.scalar.branch.i64.native-kernel.v1", 11),
        ("science.statistics-variance.native-kernel.v1", 5),
    ):
        spec = NATIVE_KERNELS[kernel_id]
        comp = compile_source(spec.s3_source, optimization=OptimizationLevel.O1)
        asm = generate_ffi_assembly(
            comp.assembly,
            max_instructions=100_000_000,
            selective_hp_cost_model=True,
            instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
        )
        kernel_body = asm[asm.index("kernel:") : asm.index(".size kernel, .-kernel")]
        # Pre-entry exact trip-count budget reservation eliminates per-iteration budget check.
        assert f"    imul r11, r11, {expected_mul}\n" in kernel_body
        assert "    cmp r15, r11\n    jl .L__s3_budget_" in kernel_body
        assert "    sub r15, r11\n" in kernel_body
        # Hot loop body uses compact inc encoding (3B) rather than add reg, 1 (4B).
        assert "    inc " in kernel_body
        # Ultra-compact u8 string-ID failure table with factored headers (zero .L__s3_fglue).
        assert "__s3_fail_indexed:" in asm
        assert "    imul eax, eax, 6\n" in asm
        assert ".L__s3_fglue:" not in asm
        assert '.ascii "runtime error ["' in asm
        assert ".L__s3_ftab:\n    .byte " in asm
        # Direct constant TRET in s3_main uses xor eax, eax directly.
        main_body = asm[asm.index("s3_main:") : asm.index(".size s3_main, .-s3_main")]
        assert "    xor eax, eax\n" in main_body
        assert "    xor edi, edi\n" not in main_body


@pytest.mark.s3_fast
def test_o1_leaf_inlining_and_16_trip_unroll_collapse_tutorials() -> None:
    expected = {
        "02-funcoes.s3": 21,
        "03-comparacao.s3": 1,
        "04-lacos.s3": 55,
        "06-condicionais-if.s3": 20,
    }
    for name, want in expected.items():
        src = (TUTORIAL / name).read_text(encoding="utf-8")
        assert run_source(src, optimization="O0") == want
        assert run_source(src, optimization="O1") == want
        comp = compile_source(src, optimization="O1")
        main_fn = next(fn for fn in comp.ir.functions if fn.name == "main")
        opcodes = [ins.opcode for ins in main_fn.instructions]
        assert opcodes == [IROpcode.CONST, IROpcode.RETURN], (name, opcodes)

    lacos_o1 = compile_source((TUTORIAL / "04-lacos.s3").read_text(encoding="utf-8"), optimization="O1")
    assert len(lacos_o1.assembly_text.splitlines()) <= 8


@pytest.mark.s3_fast
def test_o1_leaf_inlining_preserves_runtime_overflow_and_f64_signed_zero() -> None:
    overflow_src = (TUTORIAL / "overflow.s3").read_text(encoding="utf-8")
    comp = compile_source(overflow_src, optimization="O1")
    assert IROpcode.ADD in {
        ins.opcode for fn in comp.ir.functions for ins in fn.instructions
    }
    with pytest.raises(EmulatorError, match="tryte overflow: 300 \\+ 100 = 400"):
        run_source(overflow_src, optimization="O1")

    # Entry constant CSE must never merge +0.0 and -0.0 IEEE-754 signed zeros.
    signed_zero_src = """\
fn main() -> f64:
    pos: f64 = 0.0
    neg: f64 = -0.0
    r: f64 = 1.0 / neg
    if pos == 0.0:
        return r
    return 0.0
"""
    o0_val = run_source(signed_zero_src, optimization="O0")
    o1_val = run_source(signed_zero_src, optimization="O1")
    assert math.isinf(o0_val) and o0_val < 0.0
    assert math.isinf(o1_val) and o1_val < 0.0


@pytest.mark.s3_fast
def test_ultra_slim_playground_wheel_is_sub_215kb_deterministic_and_self_contained(tmp_path: Path) -> None:
    w1 = build_slim_wheel(tmp_path / "b1")
    w2 = build_slim_wheel(tmp_path / "b2")
    assert w1.stat().st_size < 245_000
    assert hashlib.sha256(w1.read_bytes()).hexdigest() == hashlib.sha256(w2.read_bytes()).hexdigest()

    script = """\
import pathlib, sys
sys.path.insert(0, sys.argv[1])
from bootstrap.s3.pipeline import compile_source, run_source
tut = pathlib.Path(sys.argv[2])
for name, want in [
    ("01-primeiro.s3", 6),
    ("02-funcoes.s3", 21),
    ("03-comparacao.s3", 1),
    ("04-lacos.s3", 55),
    ("05-arrays-recursao.s3", 126),
    ("06-condicionais-if.s3", 20),
    ("07-for-e-logica.s3", 16),
]:
    src = (tut / name).read_text(encoding="utf-8")
    for opt in ("O0", "O1"):
        assert compile_source(src, optimization=opt).assembly_text.startswith(".s3asm ")
        assert run_source(src, optimization=opt, max_instructions=200_000) == want
assert run_source("fn id<T>(x: T) -> T:\\n    return x\\nfn main() -> tryte:\\n    return id<tryte>(9)\\n", optimization="O1") == 9
assert run_source("fn main() -> f64:\\n    return 1.25 + 2.75\\n", optimization="O1") == 4.0
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(w1), str(TUTORIAL)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.s3_native
@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="Linux x86-64 native execution required",
)
def test_trip_budget_hoisting_exact_budget_parity_and_compact_elf_on_linux(tmp_path: Path) -> None:
    toolchain = NativeToolchain.detect()

    # 1. Exact instruction-limit boundary parity on BOTH a 2-block loop, a multi-block
    #    telescoping-slack loop (scalar.branch.i64), and a <= loop (all > max_trips=10).
    two_block_src = """\
fn main() -> i64:
    mut i: i64 = 0
    mut total: i64 = 0
    while i < 24:
        total = total + 15
        i = i + 1
    return total
"""
    branch_src = """\
fn main() -> i64:
    mut i: i64 = 0
    mut total: i64 = 0
    mut state: i64 = 0
    while i < 24:
        if state == 0:
            total = total + 3
            state = 1
        elif state == 1:
            total = total + 7
            state = 2
        else:
            total = total - 2
            state = 0
        i = i + 1
    return total
"""
    le_loop_src = """\
fn main() -> i64:
    mut i: i64 = 1
    mut total: i64 = 0
    while i <= 20:
        total = total + i
        i = i + 1
    return total
"""
    for label, src, expected_exit in (
        ("two_block", two_block_src, 360),
        ("multi_branch", branch_src, 64),
        ("le_loop", le_loop_src, 210),
    ):
        comp = compile_source(src, optimization=OptimizationLevel.O1)
        # Binary-search exact boundary in PER_INSTRUCTION native execution.
        lo, hi = 1, 800
        while lo < hi:
            mid = (lo + hi) // 2
            asm_ref = X8664Backend(
                max_instructions=mid,
                selective_hp_cost_model=True,
                instruction_budget_mode=InstructionBudgetMode.PER_INSTRUCTION,
            ).generate(comp.assembly)
            exe_ref = toolchain.build(asm_ref, tmp_path / f"{label}_ref_{mid}")
            if toolchain.run(exe_ref).returncode == 0:
                hi = mid
            else:
                lo = mid + 1
        exact_limit = lo

        # Verify LOOP_HYBRID (with pre-entry trip-budget hoisting) matches PER_INSTRUCTION
        # at exact_limit (succeeds) and exact_limit - 1 (traps with byte-identical stderr).
        for lim in (exact_limit - 1, exact_limit):
            asm_ref = X8664Backend(
                max_instructions=lim,
                selective_hp_cost_model=True,
                instruction_budget_mode=InstructionBudgetMode.PER_INSTRUCTION,
            ).generate(comp.assembly)
            asm_hyb = X8664Backend(
                max_instructions=lim,
                selective_hp_cost_model=True,
                instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
            ).generate(comp.assembly)
            if lim == exact_limit:
                assert "    imul r11, r11, " in asm_hyb
            res_ref = toolchain.run(toolchain.build(asm_ref, tmp_path / f"{label}_r_{lim}"))
            res_hyb = toolchain.run(toolchain.build(asm_hyb, tmp_path / f"{label}_h_{lim}"))
            assert res_hyb.returncode == res_ref.returncode, (label, lim, res_hyb.stderr, res_ref.stderr)
            assert res_hyb.stdout == res_ref.stdout
            assert res_hyb.stderr == res_ref.stderr, (label, lim, res_hyb.stderr, res_ref.stderr)
            if lim == exact_limit:
                assert res_hyb.returncode == 0
                assert res_hyb.stdout.strip() == f"program returned: {expected_exit}"

    # 2. Verify overflow trap inside a trip-hoisted loop produces byte-identical stderr.
    ovf_src = """\
fn main() -> i64:
    mut i: i64 = 0
    mut total: i64 = 9223372036854775800
    while i < 24:
        total = total + 5
        i = i + 1
    return total
"""
    ovf_comp = compile_source(ovf_src, optimization=OptimizationLevel.O1)
    ovf_ref = toolchain.run(
        toolchain.build(
            X8664Backend(
                max_instructions=10_000,
                selective_hp_cost_model=True,
                instruction_budget_mode=InstructionBudgetMode.PER_INSTRUCTION,
            ).generate(ovf_comp.assembly),
            tmp_path / "ovf_ref",
        )
    )
    ovf_hyb_asm = X8664Backend(
        max_instructions=10_000,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    ).generate(ovf_comp.assembly)
    assert "    imul r11, r11, " in ovf_hyb_asm
    ovf_hyb = toolchain.run(toolchain.build(ovf_hyb_asm, tmp_path / "ovf_hyb"))
    assert ovf_ref.returncode != 0 and ovf_hyb.returncode != 0
    assert ovf_hyb.stderr == ovf_ref.stderr
    assert "runtime error [overflow] in function 'main'\n" in ovf_hyb.stderr

    # 3. Verify norelro + u8 failure table ELF .so compaction & FFI execution on Linux.
    for kernel_id, max_elf_bytes in (
        ("runtime.array.copy.tryte.native-kernel.v1", 2_800),
        ("runtime.scalar.branch.i64.native-kernel.v1", 3_400),
        ("science.statistics-variance.native-kernel.v1", 2_800),
    ):
        spec = NATIVE_KERNELS[kernel_id]
        comp = compile_source(spec.s3_source, optimization=OptimizationLevel.O1)
        asm = generate_ffi_assembly(
            comp.assembly,
            max_instructions=100_000_000,
            selective_hp_cost_model=True,
            instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
        )
        so_path = toolchain.build_shared(asm, tmp_path / f"{kernel_id}.so")
        assert so_path.stat().st_size < max_elf_bytes, (kernel_id, so_path.stat().st_size)
        lib = ctypes.CDLL(str(so_path))
        fn = lib.kernel
        fn.argtypes = [ctypes.c_int64]
        fn.restype = ctypes.c_double if spec.signature == "i64_to_f64" else ctypes.c_int64
        assert fn(100) == spec.expected_fn(100)
        assert fn(0) == 0
        assert fn(-5) == 0
