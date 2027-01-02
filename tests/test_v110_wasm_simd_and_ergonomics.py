"""Regression tests for S3 v1.1.0: compound assignments (-=, *=, /=), Playground WASM execution, step-2/4 trip hoisting, and AVX2 CPUID caching."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import platform
import shutil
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
from bootstrap.s3.diagnostics import SemanticError
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source, run_source
from tools.playground.build import build_slim_wheel


ROOT = Path(__file__).resolve().parents[1]
PLAYGROUND_DIR = ROOT / "tools" / "playground"
TUTORIAL_DIR = ROOT / "examples" / "tutorial"

_pg_spec = importlib.util.spec_from_file_location("s3_playground_v110", PLAYGROUND_DIR / "playground.py")
playground = importlib.util.module_from_spec(_pg_spec)
_pg_spec.loader.exec_module(playground)


@pytest.mark.s3_fast
def test_compound_assignments_and_for_break_continue_o0_and_o1() -> None:
    src = """\
fn main() -> i64:
    mut acc: i64 = 100
    acc -= 25
    acc *= 2
    acc /= 3
    mut arr: i64[3] = [10, 20, 30]
    arr[0] -= 4
    arr[1] *= 3
    arr[2] /= 5
    mut bonus: i64 = 0
    for i: i64 in 0..10:
        if i == 2:
            continue
        if i == 6:
            break
        bonus += i
    return acc + arr[0] + arr[1] + arr[2] + bonus
"""
    for opt in ("O0", "O1"):
        assert run_source(src, optimization=opt) == 50 + 6 + 60 + 6 + 13

    # Also verify the exact public docs.html quickstart snippet compiles & runs cleanly!
    docs_snippet = """\
fn soma_pares(limite: i64) -> i64:
    mut total: i64 = 0
    for i: i64 in 0..limite:
        if i == 2:
            continue
        if i >= 8 and total > 10:
            break
        total += i * 2
    return total

fn main() -> i64:
    mut res: i64 = soma_pares(12)
    res -= 4
    res *= 2
    return res
"""
    for opt in ("O0", "O1"):
        assert run_source(docs_snippet, optimization=opt) == ((0 + 2 + 6 + 8 + 10 + 12 + 14) - 4) * 2

    tryte_src = """\
fn main() -> tryte:
    mut x: tryte = 50
    x -= 12
    mut a: tryte[2] = [10, 20]
    a[1] -= 7
    return x + a[1]
"""
    for opt in ("O0", "O1"):
        assert run_source(tryte_src, optimization=opt) == 51

    f64_src = """\
fn main() -> f64:
    mut v: f64 = 10.0
    v -= 2.0
    v *= 3.0
    v /= 4.0
    return v
"""
    for opt in ("O0", "O1"):
        assert run_source(f64_src, optimization=opt) == 6.0

    # Tryte rejects *= and /= just like binary * and /.
    bad_tryte = "fn main() -> tryte:\n    mut x: tryte = 5\n    x *= 2\n    return x\n"
    with pytest.raises(SemanticError, match="requires i64 or f64 operands"):
        compile_source(bad_tryte, optimization="O0")


@pytest.mark.s3_fast
def test_playground_wasm_compilation_o0_o1_compare_and_ui_surfaces() -> None:
    expected = {
        "01-primeiro.s3": 6,
        "02-funcoes.s3": 21,
        "03-comparacao.s3": 1,
        "04-lacos.s3": 55,
        "05-arrays-recursao.s3": 126,
        "06-condicionais-if.s3": 20,
        "07-for-e-logica.s3": 16,
        "overflow.s3": "TRAP",
    }
    node = shutil.which("node")
    node_js = (
        "const b = Buffer.from(process.argv[1], 'base64');"
        "(async () => {"
        "  if (!WebAssembly.validate(b)) throw new Error('invalid wasm');"
        "  const { instance } = await WebAssembly.instantiate(b);"
        "  instance.exports.s3_set_fuel(200000n);"
        "  try { const v = instance.exports.main(); console.log(JSON.stringify({ ok: true, value: v.toString() })); }"
        "  catch (e) { console.log(JSON.stringify({ ok: false, trap: e.message })); }"
        "})();"
    )
    for name, want in expected.items():
        src = (TUTORIAL_DIR / name).read_text(encoding="utf-8")
        cmp = playground.compare_o0_o1(src)
        assert cmp["ok"] is True
        assert cmp["o1_lines"] <= cmp["o0_lines"]
        for opt in ("O0", "O1"):
            w = playground.compile_wasm(src, optimization=opt)
            assert w["ok"] is True, (name, opt, w["error"])
            assert w["wasm_bytes"] > 100
            if node is not None:
                out = json.loads(subprocess.check_output([node, "-e", node_js, w["wasm_b64"]], text=True))
                if want == "TRAP":
                    assert out["ok"] is False
                else:
                    assert out["ok"] is True and int(out["value"]) == want

    index_html = (PLAYGROUND_DIR / "index.html").read_text(encoding="utf-8")
    docs_html = (PLAYGROUND_DIR / "docs.html").read_text(encoding="utf-8")
    assert "WebAssembly.instantiate" in index_html
    assert "playground.compile_wasm" in index_html
    assert "playground.compare_o0_o1" in index_html
    assert "Copiar link" in index_html
    assert "docs.html" in index_html
    assert "S3 v1.8.0" in docs_html


@pytest.mark.s3_fast
def test_slim_playground_wheel_includes_working_wasm_compiler(tmp_path: Path) -> None:
    whl = build_slim_wheel(tmp_path)
    assert whl.stat().st_size < 235_000
    script = (
        "import pathlib, sys; sys.path.insert(0, sys.argv[1]);"
        "from labs.wasm.backends.wasm_core import compile_source_to_wasm;"
        "src = (pathlib.Path(sys.argv[2]) / '05-arrays-recursao.s3').read_text(encoding='utf-8');"
        "art = compile_source_to_wasm(src, optimization='O1', allow_i64_arrays=True);"
        "assert art.module_bytes.startswith(b'\\x00asm\\x01\\x00\\x00\\x00');"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(whl), str(TUTORIAL_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.s3_fast
def test_step_2_4_trip_hoisting_and_cached_avx2_cpuid_codegen() -> None:
    simd_src = """\
export fn vec_add(left: &[f64], right: &[f64], output: &mut [f64], n: i64) -> i64:
    mut i: i64 = 0
    while i < n:
        output[i] = left[i] + right[i]
        i = i + 1
    return 0
fn main() -> i64:
    return 0
"""
    comp = compile_source(simd_src, optimization=OptimizationLevel.O1)
    asm = generate_ffi_assembly(
        comp.assembly,
        max_instructions=100_000_000,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )
    # Cached CPUID in .bss avoids repeating serializing cpuid on every call.
    assert "__s3_cpu_cap_avx2:" in asm
    assert "    movzx eax, byte ptr [rip + __s3_cpu_cap_avx2]" in asm
    # Step-4 AVX2 and Step-2 SSE2 loops use pre-entry exact trip-count budget hoisting.
    assert "    add r11, 3\n" in asm and "    shr r11, 2\n" in asm
    assert "    add r11, 1\n" in asm and "    shr r11, 1\n" in asm


@pytest.mark.s3_native
@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="Linux x86-64 native execution required",
)
def test_step_2_4_trip_budget_parity_and_cached_avx2_execution_on_linux(tmp_path: Path) -> None:
    toolchain = NativeToolchain.detect()

    # 1. Exact instruction-limit boundary parity for step=2 and step=4 counted loops.
    for step, bound, expected_sum in ((2, 41, 420), (4, 83, 840)):
        src = f"""\
fn main() -> i64:
    mut i: i64 = 0
    mut acc: i64 = 0
    while i < {bound}:
        acc = acc + i
        i = i + {step}
    return acc
"""
        comp = compile_source(src, optimization=OptimizationLevel.O1)
        lo, hi = 1, 600
        while lo < hi:
            mid = (lo + hi) // 2
            asm_ref = X8664Backend(
                max_instructions=mid,
                selective_hp_cost_model=True,
                instruction_budget_mode=InstructionBudgetMode.PER_INSTRUCTION,
            ).generate(comp.assembly)
            if toolchain.run(toolchain.build(asm_ref, tmp_path / f"s{step}_r_{mid}")).returncode == 0:
                hi = mid
            else:
                lo = mid + 1
        exact = lo
        for lim in (exact - 1, exact):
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
            if lim == exact:
                assert f"    shr r11, {1 if step == 2 else 2}\n" in asm_hyb
            r_ref = toolchain.run(toolchain.build(asm_ref, tmp_path / f"s{step}_ref_{lim}"))
            r_hyb = toolchain.run(toolchain.build(asm_hyb, tmp_path / f"s{step}_hyb_{lim}"))
            assert r_hyb.returncode == r_ref.returncode
            assert r_hyb.stdout == r_ref.stdout
            assert r_hyb.stderr == r_ref.stderr
            if lim == exact:
                assert r_hyb.stdout.strip() == f"program returned: {expected_sum}"

    # 2. Bit-exact AVX2 execution across repeated calls (exercising cached CPUID path + scalar remainder).
    from tools.benchmark_simd_o2_scope import SIMD_S3_SOURCE

    comp = compile_source(SIMD_S3_SOURCE, optimization=OptimizationLevel.O1)
    asm = generate_ffi_assembly(
        comp.assembly,
        max_instructions=100_000_000,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )
    so_path = toolchain.build_shared(asm, tmp_path / "simd_v110.so")
    lib = ctypes.CDLL(str(so_path))
    n = 259  # exercises AVX2 (4x), SSE2 (2x), and scalar remainder (1x)
    D_ARR = ctypes.c_double * n
    D_PTR = ctypes.POINTER(ctypes.c_double)
    a = D_ARR(*[float(i) * 0.5 - 10.0 for i in range(n)])
    b = D_ARR(*[float(i % 13) * 0.25 + 1.0 for i in range(n)])
    out = D_ARR()

    lib.vec_add.argtypes = [D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, ctypes.c_int64]
    lib.vec_add.restype = ctypes.c_int64
    for _ in range(3):
        assert lib.vec_add(a, n, b, n, out, n, n) == 0
        assert [out[i] for i in range(n)] == [a[i] + b[i] for i in range(n)]

    lib.vec_axpy.argtypes = [ctypes.c_double, D_PTR, ctypes.c_int64, D_PTR, ctypes.c_int64, ctypes.c_int64]
    lib.vec_axpy.restype = ctypes.c_int64
    y = D_ARR(*[b[i] for i in range(n)])
    assert lib.vec_axpy(2.5, a, n, y, n, n) == 0
    assert [y[i] for i in range(n)] == [2.5 * a[i] + b[i] for i in range(n)]
