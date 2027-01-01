"""Phase P9, P10, P12, and P13: Scientific Prototypes & Differential Fuzzer Suite."""

from __future__ import annotations

from pathlib import Path
import platform
import random
import shutil
import subprocess
import tempfile

import pytest

from bootstrap.s3.backends.x86_64 import InstructionBudgetMode, NativeToolchain, X8664Backend
from bootstrap.s3.emulator import Emulator
from bootstrap.s3.ir_emulator import execute_ir
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source, compile_sources

pytestmark = [
    pytest.mark.s3_native,
    pytest.mark.s3_slow,
    pytest.mark.skipif(
        platform.system() != "Linux"
        or platform.machine().lower() not in {"x86_64", "amd64"}
        or (shutil.which("gcc") is None and shutil.which("cc") is None),
        reason="prototype native parity requires Linux x86-64 and GCC-compatible tooling",
    ),
]

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPANSION_DIR = REPO_ROOT / "examples" / "expansion_v2"
TOOLKIT_SOURCE = (EXPANSION_DIR / "s3_num_toolkit.s3").read_text(encoding="utf-8")


def _trunc_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _py_vec_checksum_fnv_i64(arr: list[int]) -> int:
    h = 2166136261
    for i, v in enumerate(arr):
        mixed = h + v + (i * 131)
        q = _trunc_div(mixed, 65536)
        lo = mixed - (q * 65536)
        combined = (lo * 16777619) + q
        cq = _trunc_div(combined, 2147483647)
        h = combined - (cq * 2147483647)
        if h < 0:
            h += 2147483647
    return h


def _expected_num_toolkit_main() -> int:
    v1 = [3, -4, 5, 12]
    v2 = [2, 1, -1, 3]
    dot = sum(a * b for a, b in zip(v1, v2))
    norm = sum(a * a for a in v1)
    clamped = min(max(abs(-42), 0), 30)
    return dot + norm + clamped


def _expected_matrix_lab_main() -> int:
    a = [10, 1, 2, 0, 1, 12, -1, 2, 0, 2, 15, -3, 1, 0, -2, 9]
    b = [2, 0, 1, -1, 1, 3, 0, 2, -1, 1, 4, 0, 0, -2, 1, 3]
    c = [0] * 16
    for i in range(4):
        for j in range(4):
            c[i * 4 + j] = sum(a[i * 4 + k] * b[k * 4 + j] for k in range(4))
    ct = [c[j * 4 + i] for i in range(4) for j in range(4)]
    sum_c = sum(c)
    moved = 16
    tr = sum(c[i * 4 + i] for i in range(4))
    frob = sum(x * x for x in c)
    dom_score = 100
    digest = _py_vec_checksum_fnv_i64(ct)
    rem = digest - (_trunc_div(digest, 1000) * 1000)
    return sum_c + moved + tr + frob + dom_score + rem


def _expected_conv_filter_main() -> int:
    img = [
        10, 10, 10, 10, 10,
        10, 50, 80, 50, 10,
        10, 80, 200, 80, 10,
        10, 50, 80, 50, 10,
        10, 10, 10, 10, 10,
    ]
    line1d = [20, 40, 120, 40, 20]
    smooth1d = [0] * 5
    smooth1d[0] = _trunc_div(line1d[0] * 3 + line1d[1], 4)
    smooth1d[4] = _trunc_div(line1d[3] + line1d[4] * 3, 4)
    for i in range(1, 4):
        smooth1d[i] = _trunc_div(line1d[i - 1] + line1d[i] * 2 + line1d[i + 1], 4)
    s1 = sum(smooth1d)

    blurred = list(img)
    g2 = 0
    for y in range(1, 4):
        for x in range(1, 4):
            corners = (
                img[(y - 1) * 5 + x - 1]
                + img[(y - 1) * 5 + x + 1]
                + img[(y + 1) * 5 + x - 1]
                + img[(y + 1) * 5 + x + 1]
            )
            edges = (
                img[(y - 1) * 5 + x]
                + img[y * 5 + x - 1]
                + img[y * 5 + x + 1]
                + img[(y + 1) * 5 + x]
            ) * 2
            center = img[y * 5 + x] * 4
            val = min(max(_trunc_div(corners + edges + center, 16), 0), 255)
            blurred[y * 5 + x] = val
            g2 += val

    edges_img = [0] * 25
    e2 = 0
    for y in range(1, 4):
        for x in range(1, 4):
            gx = (
                -blurred[(y - 1) * 5 + x - 1]
                + blurred[(y - 1) * 5 + x + 1]
                - blurred[y * 5 + x - 1] * 2
                + blurred[y * 5 + x + 1] * 2
                - blurred[(y + 1) * 5 + x - 1]
                + blurred[(y + 1) * 5 + x + 1]
            )
            gy = (
                -blurred[(y - 1) * 5 + x - 1]
                - blurred[(y - 1) * 5 + x] * 2
                - blurred[(y - 1) * 5 + x + 1]
                + blurred[(y + 1) * 5 + x - 1]
                + blurred[(y + 1) * 5 + x] * 2
                + blurred[(y + 1) * 5 + x + 1]
            )
            mag = min(max(abs(gx) + abs(gy), 0), 255)
            edges_img[y * 5 + x] = mag
            e2 += mag

    chk = _py_vec_checksum_fnv_i64(edges_img)
    rem = chk - (_trunc_div(chk, 1000) * 1000)
    return s1 + g2 + e2 + rem


def _expected_telemetry_frame_main() -> int:
    magic = 1395864371
    payload = [100, 105, 105, 105, 110, 112]
    sum_p = sum(payload)
    trailer = (magic + sum_p) - (_trunc_div(magic + sum_p, 65521) * 65521)
    frame = [magic, 6, *payload, trailer]
    digest = _py_vec_checksum_fnv_i64(frame)
    rem = digest - (_trunc_div(digest, 1000) * 1000)
    return 1000 + (4 * 10) + 3 + rem


def _expected_balanced_ternary_main() -> int:
    samples_a = [90, 95, 100, 104, 110, 120, 80, 100]
    samples_b = [88, 97, 101, 106, 112, 115, 85, 99]

    def classify(s_list: list[int]) -> tuple[int, list[int]]:
        out = []
        pos = 0
        for s in s_list:
            if s > 105:
                out.append(1)
                pos += 1
            elif s < 95:
                out.append(-1)
            else:
                out.append(0)
        return pos, out

    pa, trits_a = classify(samples_a)
    pb, trits_b = classify(samples_b)
    consensus = [min(a, b) for a, b in zip(trits_a, trits_b)]
    union_vote = [max(a, b) for a, b in zip(trits_a, trits_b)]
    combined = [max(c, min(u, -c)) for c, u in zip(consensus, union_vote)]
    score = sum(combined) + sum(consensus)
    return pa * 100 + pb * 10 + score


@pytest.mark.parametrize(
    ("module_name", "expected_fn"),
    [
        ("s3_num_toolkit", _expected_num_toolkit_main),
        ("s3_matrix_lab", _expected_matrix_lab_main),
        ("s3_conv_filter", _expected_conv_filter_main),
        ("s3_telemetry_frame", _expected_telemetry_frame_main),
        ("s3_balanced_ternary_kernel", _expected_balanced_ternary_main),
    ],
)
def test_scientific_prototypes_multi_backend_and_native_parity(
    module_name: str,
    expected_fn,
) -> None:
    expected = expected_fn()
    entry_src = (EXPANSION_DIR / f"{module_name}.s3").read_text(encoding="utf-8")

    if module_name == "s3_num_toolkit":
        comp_o0 = compile_source(entry_src, optimization=OptimizationLevel.O0)
        comp_o1 = compile_source(entry_src, optimization=OptimizationLevel.O1)
    else:
        sources = {
            "s3_num_toolkit.s3": TOOLKIT_SOURCE,
            f"{module_name}.s3": entry_src,
        }
        comp_o0 = compile_sources(sources, optimization=OptimizationLevel.O0, entry_module=module_name)
        comp_o1 = compile_sources(sources, optimization=OptimizationLevel.O1, entry_module=module_name)

    ir_o0, asm_o0 = comp_o0.require_ordinary_artifacts()
    ir_o1, asm_o1 = comp_o1.require_ordinary_artifacts()

    assert execute_ir(ir_o0, "main", OptimizationLevel.O0) == expected
    assert execute_ir(ir_o1, "main", OptimizationLevel.O1) == expected
    Emulator().validate(asm_o0, entry="main")
    Emulator().validate(asm_o1, entry="main")

    toolchain = NativeToolchain.detect()
    with tempfile.TemporaryDirectory(prefix="s3_proto_test_", dir="/tmp") as tmp:
        for mode in (InstructionBudgetMode.PER_INSTRUCTION, InstructionBudgetMode.EXACT_SEGMENT):
            elf_path = Path(tmp) / f"{module_name}_{mode.value}"
            asm_text = X8664Backend(
                max_instructions=10_000_000,
                register_allocation=True,
                instruction_budget_mode=mode,
            ).generate(asm_o1)
            toolchain.build(asm_text, elf_path)
            proc = subprocess.run([str(elf_path)], capture_output=True, text=True, check=True)
            assert proc.stdout.strip() == f"program returned: {expected}"


def _generate_fuzz_case(rng: random.Random, case_id: int) -> tuple[str, int]:
    """Generate a valid S3 v0.6 program and compute its exact Python oracle value."""
    a0 = rng.randint(-40, 40)
    b0 = rng.randint(-40, 40)
    c0 = rng.randint(1, 15)
    n_iter = rng.randint(3, 9)
    arr_vals = [rng.randint(-25, 25) for _ in range(6)]
    t1 = rng.choice([-1, 0, 1])
    t2 = rng.choice([-1, 0, 1])
    rel_op = rng.choice(["==", "!=", "<", "<=", ">", ">="])

    # Compute Python oracle
    acc = a0 + b0
    i = 0
    while i < n_iter:
        v = arr_vals[i % 6]
        if i < v:
            acc = acc + (v * 2) - _trunc_div(i + a0, c0)
        elif i == v:
            acc = acc + c0
        else:
            acc = acc + v - i
        i += 1

    cond = {
        "==": acc == b0,
        "!=": acc != b0,
        "<": acc < b0,
        "<=": acc <= b0,
        ">": acc > b0,
        ">=": acc >= b0,
    }[rel_op]
    if cond:
        acc = acc + 17
    else:
        acc = acc - 9

    t_comb = max(min(t1, t2), -t1)
    if t_comb == -1:
        acc -= 5
    elif t_comb == 1:
        acc += 5

    arr_literal = ", ".join(str(x) for x in arr_vals)
    source = f"""fn step_fold(n_iter: i64, a0: i64, b0: i64, c0: i64) -> i64:
    mut arr: i64[6] = [{arr_literal}]
    mut acc: i64 = a0 + b0
    mut i: i64 = 0
    while i < n_iter:
        mut idx: i64 = i - ((i / 6) * 6)
        mut v: i64 = arr[idx]
        match i <=> v:
            -1:
                acc = acc + (v * 2) - ((i + a0) / c0)
            0:
                acc = acc + c0
            1:
                acc = acc + v - i
        i = i + 1
    match acc {rel_op} b0:
        -1:
            acc = acc + 17
        0:
            acc = acc - 9
        1:
            mut noop: i64 = 0
    return acc

fn main() -> i64:
    mut acc: i64 = step_fold({n_iter}, {a0}, {b0}, {c0})
    mut t1: trit = {t1}
    mut t2: trit = {t2}
    mut tc: trit = (t1 & t2) | (~t1)
    match tc:
        -1:
            acc = acc - 5
        0:
            mut noop: i64 = 0
        1:
            acc = acc + 5
    return acc
"""
    return source, acc


def test_differential_fuzzer_120_programs_multi_backend_and_native() -> None:
    rng = random.Random(20261112)
    cases_generated = 120
    failures: list[str] = []
    toolchain = NativeToolchain.detect()

    with tempfile.TemporaryDirectory(prefix="s3_fuzz_v2_", dir="/tmp") as tmp:
        tmp_path = Path(tmp)
        for case_id in range(cases_generated):
            src, expected = _generate_fuzz_case(rng, case_id)
            comp_o0 = compile_source(src, optimization=OptimizationLevel.O0)
            comp_o1 = compile_source(src, optimization=OptimizationLevel.O1)
            ir_o0, asm_o0 = comp_o0.require_ordinary_artifacts()
            ir_o1, asm_o1 = comp_o1.require_ordinary_artifacts()

            res_ir_o0 = execute_ir(ir_o0, "main", OptimizationLevel.O0)
            res_ir_o1 = execute_ir(ir_o1, "main", OptimizationLevel.O1)
            res_emu_o0 = Emulator().execute(asm_o0)
            res_emu_o1 = Emulator().execute(asm_o1)

            if not (expected == res_ir_o0 == res_ir_o1 == res_emu_o0 == res_emu_o1):
                failures.append(
                    f"Case {case_id}: oracle={expected}, ir_o0={res_ir_o0}, ir_o1={res_ir_o1}, emu_o0={res_emu_o0}, emu_o1={res_emu_o1}"
                )
                continue

            # Compile and run every 6th fuzz case as a native Linux x86-64 ELF binary (20 native binaries)
            if case_id % 6 == 0:
                elf_path = tmp_path / f"fuzz_{case_id}"
                asm_text = X8664Backend(
                    max_instructions=1_000_000,
                    register_allocation=True,
                    instruction_budget_mode=InstructionBudgetMode.EXACT_SEGMENT,
                ).generate(asm_o1)
                toolchain.build(asm_text, elf_path)
                proc = subprocess.run([str(elf_path)], capture_output=True, text=True, check=True)
                if proc.stdout.strip() != f"program returned: {expected}":
                    failures.append(
                        f"Case {case_id} native mismatch: got {proc.stdout.strip()!r}, expected {expected}"
                    )

    assert not failures, "\n".join(failures)
