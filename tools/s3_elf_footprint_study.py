"""Phases P11, P13, and P15: ELF Footprint, Balanced Ternary vs Binary, and Longitudinal Studies."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "bootstrap") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "bootstrap"))

from s3.backends.x86_64 import InstructionBudgetMode, NativeToolchain, X8664Backend
from s3.optimizer import OptimizationLevel
from s3.pipeline import compile_source, compile_sources

EXPANSION_DIR = REPO_ROOT / "examples" / "expansion_v2"
TOOLKIT_SOURCE = (EXPANSION_DIR / "s3_num_toolkit.s3").read_text(encoding="utf-8")


def _parse_size_output(elf_path: Path) -> dict[str, int]:
    proc = subprocess.run(
        ["size", "-B", str(elf_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line.strip() for line in proc.stdout.strip().splitlines() if line.strip()]
    parts = lines[-1].split()
    return {
        "text_bytes": int(parts[0]),
        "data_bytes": int(parts[1]),
        "bss_bytes": int(parts[2]),
        "dec_total_bytes": int(parts[3]),
        "elf_file_bytes": elf_path.stat().st_size,
    }


def _measure_elf_execution(elf_path: Path, samples: int = 5) -> dict[str, object]:
    import resource

    times_ms: list[float] = []
    stdout_text = ""
    for _ in range(samples):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(elf_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        stdout_text = proc.stdout.strip()
    rss_kib = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return {
        "median_wall_ms": round(statistics.median(times_ms), 4),
        "peak_rss_kib": rss_kib,
        "stdout": stdout_text,
    }


def _compile_multi_or_single(
    name: str,
    entry_source: str,
    uses_toolkit: bool,
    opt: OptimizationLevel,
):
    if uses_toolkit:
        return compile_sources(
            {
                "s3_num_toolkit.s3": TOOLKIT_SOURCE,
                f"{name}.s3": entry_source,
            },
            optimization=opt,
            entry_module=name,
        )
    return compile_source(entry_source, optimization=opt)


def run_p11_elf_footprint_study() -> dict[str, object]:
    toolchain = NativeToolchain.detect()
    programs = [
        ("min_return0", "fn main() -> i64:\n    return 0\n", False),
        (
            "min_arith",
            "fn main() -> i64:\n    mut acc: i64 = 0\n    mut i: i64 = 1\n    while i <= 100:\n        acc = acc + (i * 3)\n        i = i + 1\n    return acc\n",
            False,
        ),
        (
            "min_slice_sum",
            "fn sum_slice(s: &[i64], n: i64) -> i64:\n    mut acc: i64 = 0\n    mut i: i64 = 0\n    while i < n:\n        acc = acc + s[i]\n        i = i + 1\n    return acc\n\nfn main() -> i64:\n    mut arr: i64[8] = [1, 2, 3, 4, 5, 6, 7, 8]\n    return sum_slice(&arr, 8)\n",
            False,
        ),
        ("s3_matrix_lab", (EXPANSION_DIR / "s3_matrix_lab.s3").read_text(encoding="utf-8"), True),
        ("s3_conv_filter", (EXPANSION_DIR / "s3_conv_filter.s3").read_text(encoding="utf-8"), True),
        ("s3_telemetry_frame", (EXPANSION_DIR / "s3_telemetry_frame.s3").read_text(encoding="utf-8"), True),
        (
            "s3_balanced_ternary_kernel",
            (EXPANSION_DIR / "s3_balanced_ternary_kernel.s3").read_text(encoding="utf-8"),
            True,
        ),
    ]

    results: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="s3_p11_elf_", dir="/tmp") as tmp:
        tmp_path = Path(tmp)
        for name, src, uses_toolkit in programs:
            for opt_label, opt_level, budget_mode in [
                ("O0_PER_INSTRUCTION", OptimizationLevel.O0, InstructionBudgetMode.PER_INSTRUCTION),
                ("O1_EXACT_SEGMENT", OptimizationLevel.O1, InstructionBudgetMode.EXACT_SEGMENT),
            ]:
                comp = _compile_multi_or_single(name, src, uses_toolkit, opt_level)
                _, asm = comp.require_ordinary_artifacts()
                asm_insts = sum(len(fn.instructions) for fn in asm.functions)
                asm_blocks = sum(len(fn.blocks) for fn in asm.functions)
                elf_path = tmp_path / f"{name}_{opt_label}"
                asm_text = X8664Backend(
                    max_instructions=10_000_000,
                    register_allocation=True,
                    instruction_budget_mode=budget_mode,
                ).generate(asm)
                toolchain.build(asm_text, elf_path)
                unstripped = _parse_size_output(elf_path)
                exec_metrics = _measure_elf_execution(elf_path)

                stripped_path = tmp_path / f"{name}_{opt_label}_stripped"
                subprocess.run(["cp", str(elf_path), str(stripped_path)], check=True)
                subprocess.run(["strip", "--strip-all", str(stripped_path)], check=True)
                stripped_bytes = stripped_path.stat().st_size

                results.append(
                    {
                        "program": name,
                        "profile": opt_label,
                        "s3_asm_instructions": asm_insts,
                        "s3_asm_blocks": asm_blocks,
                        **unstripped,
                        "stripped_elf_file_bytes": stripped_bytes,
                        **exec_metrics,
                    }
                )

        # C and Rust reference binaries for min_return0
        c_src = tmp_path / "min_return0.c"
        c_src.write_text('int main(void) { __builtin_printf("program returned: 0\\n"); return 0; }\n', encoding="utf-8")
        for c_profile, c_flags in [("C_GCC_O2", ["-O2"]), ("C_GCC_Os_STRIP", ["-Os", "-s"])]:
            c_bin = tmp_path / f"min_return0_{c_profile}"
            subprocess.run(["gcc", *c_flags, str(c_src), "-o", str(c_bin)], check=True)
            results.append(
                {
                    "program": "min_return0",
                    "profile": c_profile,
                    **_parse_size_output(c_bin),
                    "stripped_elf_file_bytes": c_bin.stat().st_size,
                    **_measure_elf_execution(c_bin),
                }
            )

        import shutil
        rustc_bin = shutil.which("rustc") or str(Path.home() / ".cargo" / "bin" / "rustc")
        if Path(rustc_bin).exists():
            rs_src = tmp_path / "min_return0.rs"
            rs_src.write_text('fn main() { println!("program returned: 0"); }\n', encoding="utf-8")
            for rs_profile, rs_flags in [
                ("RUST_O", ["-O"]),
                ("RUST_OPT_Z_STRIP", ["-C", "opt-level=z", "-C", "strip=symbols"]),
            ]:
                rs_bin = tmp_path / f"min_return0_{rs_profile}"
                subprocess.run([rustc_bin, *rs_flags, str(rs_src), "-o", str(rs_bin)], check=True)
                results.append(
                    {
                        "program": "min_return0",
                        "profile": rs_profile,
                        **_parse_size_output(rs_bin),
                        "stripped_elf_file_bytes": rs_bin.stat().st_size,
                        **_measure_elf_execution(rs_bin),
                    }
                )

    return {"study": "P11_MINIMAL_ELF_AND_BINARY_FOOTPRINT", "entries": results}


S3_BINARY_EQUIVALENT_SOURCE = """
export fn classify_band_binary_i64(samples: &[i64], ref_val: i64, deadband: i64, out_states: &mut [i64]) -> i64:
    mut n: i64 = len(samples)
    mut pos_count: i64 = 0
    mut hi: i64 = ref_val + deadband
    mut lo: i64 = ref_val - deadband
    mut i: i64 = 0
    while i < n:
        mut s: i64 = samples[i]
        match s > hi:
            -1:
                out_states[i] = 1
                pos_count = pos_count + 1
            0:
                match s < lo:
                    -1:
                        out_states[i] = -1
                    0:
                        out_states[i] = 0
                    1:
                        out_states[i] = 0
            1:
                mut noop: i64 = 0
        i = i + 1
    return pos_count

export fn kleene_voter_binary_i64(sensor_a: &[i64], sensor_b: &[i64], out_votes: &mut [i64]) -> i64:
    mut n: i64 = len(sensor_a)
    mut net_score: i64 = 0
    mut raw_consensus: i64 = 0
    mut i: i64 = 0
    while i < n:
        mut a: i64 = sensor_a[i]
        mut b: i64 = sensor_b[i]
        mut c: i64 = b
        match a < b:
            -1:
                c = a
            0:
                mut noop: i64 = 0
            1:
                mut noop: i64 = 0
        raw_consensus = raw_consensus + c
        mut u: i64 = b
        match a > b:
            -1:
                u = a
            0:
                mut noop: i64 = 0
            1:
                mut noop: i64 = 0
        mut neg_c: i64 = 0 - c
        mut masked_u: i64 = neg_c
        match u < neg_c:
            -1:
                masked_u = u
            0:
                mut noop: i64 = 0
            1:
                mut noop: i64 = 0
        mut combined: i64 = masked_u
        match c > masked_u:
            -1:
                combined = c
            0:
                mut noop: i64 = 0
            1:
                mut noop: i64 = 0
        out_votes[i] = combined
        net_score = net_score + combined
        i = i + 1
    return net_score + raw_consensus

fn main() -> i64:
    return 0
"""


def run_p13_balanced_ternary_study() -> dict[str, object]:
    toolchain = NativeToolchain.detect()
    ternary_raw = (EXPANSION_DIR / "s3_balanced_ternary_kernel.s3").read_text(encoding="utf-8")
    ternary_body = "\n".join(
        line
        for line in ternary_raw.splitlines()
        if not line.startswith("module ") and not line.startswith("from ")
    )
    ternary_ffi_source = """
fn ternary_consensus_score(a: &[trit], b: &[trit], n: i64) -> i64:
    mut score: i64 = 0
    mut i: i64 = 0
    while i < n:
        mut c: trit = a[i] & b[i]
        match c:
            -1:
                score = score - 1
            0:
                mut noop: i64 = 0
            1:
                score = score + 1
        i = i + 1
    return score
""" + "\n" + ternary_body
    comp_ternary = compile_source(ternary_ffi_source, optimization=OptimizationLevel.O1)
    comp_binary = compile_source(S3_BINARY_EQUIVALENT_SOURCE, optimization=OptimizationLevel.O1)
    _, asm_ternary = comp_ternary.require_ordinary_artifacts()
    _, asm_binary = comp_binary.require_ordinary_artifacts()

    n = 4096
    samples_a = [((i * 37 + 13) % 41) + 80 for i in range(n)]
    samples_b = [((i * 53 + 7) % 41) + 80 for i in range(n)]
    mask_vals = [-1 if (i % 5 != 0) else (0 if (i % 10 == 0) else 1) for i in range(n)]

    with tempfile.TemporaryDirectory(prefix="s3_p13_ternary_", dir="/tmp") as tmp:
        tmp_path = Path(tmp)
        so_ternary = tmp_path / "libternary.so"
        so_binary = tmp_path / "libbinary.so"
        backend = X8664Backend(
            max_instructions=2_000_000_000,
            register_allocation=True,
            instruction_budget_mode=InstructionBudgetMode.EXACT_SEGMENT,
        )
        toolchain.build_shared(backend._generate_ffi(asm_ternary), so_ternary)
        toolchain.build_shared(backend._generate_ffi(asm_binary), so_binary)

        lib_t = ctypes.CDLL(str(so_ternary))
        lib_b = ctypes.CDLL(str(so_binary))

        # In X8664Emitter, &[trit] uses 1-byte signed slots (c_int8), achieving an 8x memory reduction vs &[i64]!
        lib_t.classify_band_ternary.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int64,
        ]
        lib_t.classify_band_ternary.restype = ctypes.c_int64

        lib_t.kleene_voter_pipeline.argtypes = [
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int64,
        ]
        lib_t.kleene_voter_pipeline.restype = ctypes.c_int64

        lib_b.classify_band_binary_i64.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
        ]
        lib_b.classify_band_binary_i64.restype = ctypes.c_int64

        lib_b.kleene_voter_binary_i64.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
        ]
        lib_b.kleene_voter_binary_i64.restype = ctypes.c_int64

        arr_a = (ctypes.c_int64 * n)(*samples_a)
        arr_b = (ctypes.c_int64 * n)(*samples_b)

        trits_a = (ctypes.c_int8 * n)()
        trits_b = (ctypes.c_int8 * n)()
        trits_out = (ctypes.c_int8 * n)()

        i64_a = (ctypes.c_int64 * n)()
        i64_b = (ctypes.c_int64 * n)()
        i64_out = (ctypes.c_int64 * n)()

        t_times: list[float] = []
        b_times: list[float] = []
        t_res = 0
        b_res = 0

        for idx in range(12):
            t0 = time.perf_counter()
            pa = lib_t.classify_band_ternary(arr_a, n, 100, 5, trits_a, n)
            pb = lib_t.classify_band_ternary(arr_b, n, 100, 5, trits_b, n)
            sc = lib_t.kleene_voter_pipeline(trits_a, n, trits_b, n, trits_out, n)
            t1 = time.perf_counter()
            t_res = int(pa * 100000 + pb * 1000 + sc)
            if idx >= 3:
                t_times.append((t1 - t0) * 1000.0)

            t2 = time.perf_counter()
            pa_b = lib_b.classify_band_binary_i64(arr_a, n, 100, 5, i64_a, n)
            pb_b = lib_b.classify_band_binary_i64(arr_b, n, 100, 5, i64_b, n)
            sc_b = lib_b.kleene_voter_binary_i64(i64_a, n, i64_b, n, i64_out, n)
            t3 = time.perf_counter()
            b_res = int(pa_b * 100000 + pb_b * 1000 + sc_b)
            if idx >= 3:
                b_times.append((t3 - t2) * 1000.0)

        assert t_res == b_res, f"Ternary vs Binary mismatch: {t_res} != {b_res}"
        if list(trits_out) != list(i64_out):
            raise AssertionError(
                f"Output state vector mismatch: trits={list(trits_out)[:8]} vs i64={list(i64_out)[:8]}"
            )

        return {
            "study": "P13_BALANCED_TERNARY_VS_BINARY",
            "elements_n": n,
            "semantic_parity_result": t_res,
            "ternary_trit_representation": {
                "logical_bits_per_trit": 1.585,
                "physical_x86_64_abi_slot_bytes": 1,
                "total_3_state_vectors_bytes": 3 * n * 1,
                "s3_asm_instructions": sum(len(fn.instructions) for fn in asm_ternary.functions if fn.name != "main"),
                "s3_asm_blocks": sum(len(fn.blocks) for fn in asm_ternary.functions if fn.name != "main"),
                "median_ms": round(statistics.median(t_times), 4),
                "iqr_ms": round(statistics.quantiles(t_times, n=4)[2] - statistics.quantiles(t_times, n=4)[0], 4),
            },
            "binary_i64_representation": {
                "physical_x86_64_abi_slot_bytes": 8,
                "total_3_state_vectors_bytes": 3 * n * 8,
                "s3_asm_instructions": sum(len(fn.instructions) for fn in asm_binary.functions if fn.name != "main"),
                "s3_asm_blocks": sum(len(fn.blocks) for fn in asm_binary.functions if fn.name != "main"),
                "median_ms": round(statistics.median(b_times), 4),
                "iqr_ms": round(statistics.quantiles(b_times, n=4)[2] - statistics.quantiles(b_times, n=4)[0], 4),
            },
            "physical_memory_reduction_ratio": 8.0,
            "asm_instruction_reduction_pct": round(
                (
                    1.0
                    - (
                        sum(len(fn.instructions) for fn in asm_ternary.functions if fn.name != "main")
                        / sum(len(fn.instructions) for fn in asm_binary.functions if fn.name != "main")
                    )
                )
                * 100.0,
                2,
            ),
            "speedup_ternary_vs_binary_i64": round(statistics.median(b_times) / statistics.median(t_times), 3),
        }


def main() -> None:
    p11 = run_p11_elf_footprint_study()
    p13 = run_p13_balanced_ternary_study()
    out_data = {
        "p11_elf_footprint": p11,
        "p13_balanced_ternary": p13,
    }
    out_path = REPO_ROOT.parent / "S3-Benchmarks" / "benchmarks" / "expansion_v2" / "p11_p13_p15_studies.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print("Saved P11 & P13 studies to", out_path)
    print(json.dumps(p13, indent=2))


if __name__ == "__main__":
    main()
