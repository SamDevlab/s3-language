"""V2 FFI concurrency contract and isolated-process serialization tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from bootstrap.s3.backends.x86_64 import InstructionBudgetMode, generate_ffi_assembly
from bootstrap.s3.ffi import FFIContract, FFIError, FFISignature, FFIType, build_shared_library, validate_contract
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def test_ffi_contract_forbids_unsafe_thread_safety_claims() -> None:
    sig = FFISignature("add_one", (FFIType.I64,), FFIType.I64)
    contract = validate_contract(sig)
    assert contract.thread_safety == "single-thread-per-loaded-image"
    assert contract.concurrency_model == "process-isolated-or-externally-serialized"
    assert contract.payload["thread_safety"] == "single-thread-per-loaded-image"

    with pytest.raises(FFIError):
        FFIContract(thread_safety="thread-safe")
    with pytest.raises(FFIError):
        FFIContract(concurrency_model="lock-free-concurrent")


def test_ffi_assembly_exposes_shared_per_image_runtime_state() -> None:
    src = """
export fn spin_sum(n: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    while i < n:
        acc = acc + i
        i = i + 1
    return acc

fn main() -> i64:
    return 0
"""
    comp = compile_source(src, OptimizationLevel.O1)
    _, ap = comp.require_ordinary_artifacts()
    for mode in (
        InstructionBudgetMode.PER_INSTRUCTION,
        InstructionBudgetMode.EXACT_SEGMENT,
        InstructionBudgetMode.LOOP_HYBRID,
    ):
        asm = generate_ffi_assembly(ap, instruction_budget_mode=mode)
        assert "__s3_frame_count" in asm
        assert (
            "__s3_instruction_count" in asm or "__s3_instruction_remaining" in asm
        )


def test_ffi_externally_serialized_threads_in_isolated_subprocess(tmp_path: Path) -> None:
    src = """
export fn sum_to(n: i64) -> i64:
    mut acc: i64 = 0
    mut i: i64 = 0
    while i < n:
        acc = acc + i
        i = i + 1
    return acc

fn main() -> i64:
    return 0
"""
    so_path = tmp_path / "libsum.so"
    build_shared_library(src, so_path, optimization=OptimizationLevel.O1, max_instructions=1_000_000)

    child = (
        "import ctypes, threading\n"
        f"lib = ctypes.CDLL({str(so_path)!r})\n"
        "fn = lib.sum_to\n"
        "fn.argtypes = [ctypes.c_int64]\n"
        "fn.restype = ctypes.c_int64\n"
        "lock = threading.Lock()\n"
        "errors = []\n"
        "def worker(tid):\n"
        "    for k in range(25):\n"
        "        n = 200 + tid * 10 + k\n"
        "        expected = n * (n - 1) // 2\n"
        "        with lock:\n"
        "            got = fn(n)\n"
        "        if got != expected:\n"
        "            errors.append((tid, n, got, expected))\n"
        "threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]\n"
        "for t in threads: t.start()\n"
        "for t in threads: t.join()\n"
        "assert not errors, errors\n"
    )
    proc = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
