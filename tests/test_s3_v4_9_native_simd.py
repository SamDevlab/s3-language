"""End-to-end tests for S3 V4.9 native SSE2 SIMD integration (S3 source -> IR -> x86_64 -> native)."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.pipeline import OptimizationLevel, compile_source

SIMD_TEST_S3 = """\
export fn run_dot_and_axpy(n: i64, alpha: f64) -> f64:
    mut a: f64_vector = f64_vector_new(n)
    mut b: f64_vector = f64_vector_new(n)
    mut i: i64 = 0
    mut sign: f64 = 1.0
    while i < n:
        fi: f64 = to_f64(i + 1)
        discard f64_vector_push(&mut a, fi * 0.5 * sign)
        discard f64_vector_push(&mut b, fi * 0.25)
        sign = -sign
        i = i + 1
    d: f64 = f64_vector_dot(&a, &b)
    discard f64_vector_axpy(alpha, &a, &mut b)
    mut sum_b: f64 = 0.0
    mut j: i64 = 0
    while j < n:
        sum_b = sum_b + f64_vector_get(&b, j)
        j = j + 1
    return d + sum_b

fn main() -> i64:
    return 0
"""


def _expected_dot_and_axpy(n: int, alpha: float) -> float:
    a = [(i + 1) * 0.5 * (1.0 if i % 2 == 0 else -1.0) for i in range(n)]
    b = [(i + 1) * 0.25 for i in range(n)]
    d = sum(x * y for x, y in zip(a, b))
    b_new = [y + alpha * x for x, y in zip(a, b)]
    return d + sum(b_new)


def test_s3_source_compiles_to_native_sse2_and_executes(tmp_path: Path) -> None:
    NativeToolchain.detect()
    comp = compile_source(
        SIMD_TEST_S3,
        optimization=OptimizationLevel.O1,
    )
    _, asm_ir = comp.require_ordinary_artifacts()
    asm_text = X8664Backend.scientific()._generate_ffi(asm_ir)

    # Verify real SSE2 instructions are generated inside S3's compiled assembly
    assert "__s3_builtin_f64_vector_dot" in asm_text
    assert "__s3_builtin_f64_vector_axpy" in asm_text
    assert "mulpd" in asm_text
    assert "addpd" in asm_text
    assert "movupd" in asm_text

    s_path = tmp_path / "simd_kernel.s"
    so_path = tmp_path / "simd_kernel.so"
    s_path.write_text(asm_text, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)

    lib = ctypes.CDLL(str(so_path))
    fn = getattr(lib, "run_dot_and_axpy")
    fn.argtypes = [ctypes.c_int64, ctypes.c_double]
    fn.restype = ctypes.c_double

    for n in (0, 1, 2, 7, 16, 127, 500):
        got = fn(n, 2.5)
        exp = _expected_dot_and_axpy(n, 2.5)
        assert abs(got - exp) < 1e-10, f"Mismatch for n={n}: got={got}, exp={exp}"


def test_s3_simd_ir_emulator_parity() -> None:
    comp = compile_source(
        SIMD_TEST_S3,
        optimization=OptimizationLevel.O1,
    )
    ir_program, _ = comp.require_ordinary_artifacts()
    for n in (0, 1, 2, 7, 16):
        got = execute_ir(ir_program, entry="run_dot_and_axpy", arguments=[n, 2.5])
        exp = _expected_dot_and_axpy(n, 2.5)
        assert abs(got - exp) < 1e-10, f"IR emulator mismatch for n={n}: got={got}, exp={exp}"
