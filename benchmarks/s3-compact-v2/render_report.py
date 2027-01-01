"""Render the checked-in Markdown report from bounded benchmark JSON outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def read_json(name: str) -> dict[str, object]:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def precise_seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def reduction(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}%"


def main() -> int:
    baseline = read_json("runtime-profile-baseline.json")
    optimized = read_json("runtime-profile-loop-optimized.json")
    profile_16k = read_json("runtime-profile-16k.json")
    compile_phases = read_json("runtime-profile-compiler-phases.json")
    corpus = read_json("corpus-results.json")
    v1 = read_json("v1-rle-results.json")
    samples: dict[int, dict[str, dict[str, object]]] = {}
    for name, report in (("V1 baseline", baseline), ("V2 RLE optimized", optimized)):
        for item in report["results"]:
            if item.get("status") == "complete":
                samples.setdefault(item["size_bytes"], {})[name] = item
    for item in profile_16k["results"]:
        if item.get("status") == "complete":
            samples.setdefault(item["size_bytes"], {})["V2 single run"] = item

    lines = [
        "# S3 Compact V2 campaign report",
        "",
        "## Campaign summary",
        "",
        "```text",
        "CAMPAIGN=S3_COMPACT_V2",
        "STATUS=IMPLEMENTED_AND_TARGETED_VALIDATION_PASSED",
        "BRANCH=feat/s3-compact-v2",
        "INITIAL_HEAD=9cf6a433b29b552c631949d7cade46fbd2fa5dac (V1 feature commit; branch later rebased onto V1 newline-fix commit 590427723ac18e63bca34f9149926e1f42d4c168)",
        f"PR={os.environ.get('S3C_V2_PR_URL', 'incremental, base feat/s3-compact-v1')}",
        "RUNTIME_PROFILING=Windows Python 3.11.9: 3-run RLE V1 baseline and optimized RLE at 76 B/1 KiB; one bounded 16 KiB run; 64 KiB inconclusive",
        "BOTTLENECK_IDENTIFIED=Python reference IR interpreter dispatch per S3 loop operation; codec algorithm itself is not dominant",
        "RUNTIME_OPTIMIZATION=Removed the RLE per-byte can_extend_run helper and added early RAW termination; measured 1.86x (76 B) and 1.65x (1 KiB) faster encode than V1 baseline",
        "S3_NATIVE_EXECUTION=Linux x86-64 WSL: native cc build and S3-level RLE/LZ77 round-trip smoke both passed; not a performance comparison",
        "PYTHON_BRIDGE_OVERHEAD=At 1 KiB: DynamicBytes input conversion 3.9 us, output copy 1.2 us, cached codec init 8.1 us; IR/codec dominated",
        "RLE_STATUS=Lossless S3 RLE retained; V2 RLE loop optimized and V1 RLE-only corpus baseline measured",
        "LZ77_ENCODER=Implemented in s3_compact/lz77.s3; deterministic one-candidate hash table, configurable 1..255 byte window, RAW fallback",
        "LZ77_DECODER=Implemented in S3; validates literal/match bounds, overlap, distance, and exact output size",
        "CODEC_SELECTION=V2 compares RLE and LZ77 payload sizes within a configurable 4 KiB analysis cap; outside the cap it stores RAW",
        "FORMAT_VERSION=V2 writer; V1/V2 readers; codec 2 is LZ77 and is forbidden by V1 headers",
        "V1_BACKWARD_COMPATIBILITY=V1 RLE fixture reads and verifies; V1 rejects codec 2",
        "CORPUS_STATUS=Deterministic synthetic license-free corpus, 1/16/64 KiB categories plus multifile projects; 1 KiB suite complete 12/12",
        "BENCHMARK_RLE=V1 actual RLE and V2 RLE-only tables below; 3-run medians",
        "BENCHMARK_LZ77=V2 S3 LZ77-only and adaptive tables below; 3-run medians",
        "BENCHMARK_ZSTD=Unavailable (executable not installed)",
        "BENCHMARK_BROTLI=Unavailable (executable not installed)",
        "BENCHMARK_7ZIP=Unavailable (executable not installed)",
        "BEST_COMPRESSION_RESULT=88.18% reduction, 121 B archive from 1 KiB repeated-byte input (V1 RLE and V2 adaptive/RLE tie)",
        "FASTEST_COMPRESSION_RESULT=ZIP/DEFLATE-6 on repetitive CSV: 0.001421 s median (1 KiB corpus)",
        "FASTEST_DECOMPRESSION_RESULT=ZIP/DEFLATE-6 on structured JSON: 0.001228 s median (1 KiB corpus)",
        "MEMORY_RESULTS=Per-codec memory not measured; profile worker peak RSS was about 31 MiB including Python and loaded modules",
        "ROUNDTRIP_TESTS=24 targeted tests passed, including S3 and archive round trips",
        "REGRESSION_TESTS=24 passed: tests/test_s3_compact.py plus tests/test_s3_compact_v2.py",
        "FUZZING=64 deterministic bounded malformed-token decoder cases; no open-ended fuzz claim",
        "SECURITY_TESTS=Truncation, malformed tokens, output limits, path traversal/collisions, V1/V2 codec gating, CRC/SHA and staged extraction tests",
        "COMPILER_CHANGES=NONE; S3 Compact still invokes the compiler's private _execute_function bridge",
        "PROTECTED_PROJECTS_UNCHANGED=YES; V2 work isolated to feat/s3-compact-v2 worktree",
        "PRODUCTION_CHANGES=NONE",
        "NEXT_RESEARCH_PRIORITY=Reduce Python IR-emulator dispatch cost or add a stable public S3 function invocation boundary; then profile/accelerate LZ77 match search",
        "FINAL_RESULT=V2 format, S3 LZ77, adaptive selection and reproducible measurements implemented; correctness validated, while hosted interpreter remains the dominant performance limit",
        "```",
        "",
        "The requested V1 reference commit was `9cf6a433`. The V2 branch was first cut there, then rebased onto `59042772`, which repairs the six V1 Python module endings already present in the upstream feature branch. The V1 worktree remained separate and clean during V2 implementation.",
        "",
        "## Runtime profiling",
        "",
        "Windows-host profiling ran untraced phase timings in fresh child processes; each size had its own timeout. RLE timings use 3-run medians except the explicit 16 KiB one-run diagnostic. The Python RLE implementation is diagnostic only; product encoding and decoding loops remain S3.",
        "",
        "| Input | V1 RLE encode | V2 RLE encode | Encode speedup | V1 RLE decode | V2 RLE decode | Python diagnostic RLE encode |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for size in (76, 1024, 16384, 65536):
        pair = samples.get(size, {})
        old = pair.get("V1 baseline")
        new = pair.get("V2 RLE optimized") or pair.get("V2 single run")
        if size == 16384:
            old_cell = "inconclusive (>12 s for 3-run profile)"
            new_cell = seconds(new["s3_encode_end_to_end_seconds_median"])
            gain = "n/a"
            old_dec = "inconclusive"
        elif size == 65536:
            lines.append("| 64 KiB | timeout (>12 s) | timeout (>12 s) | n/a | timeout | timeout | not run |")
            continue
        else:
            old_cell = seconds(old["s3_encode_end_to_end_seconds_median"])
            new_cell = seconds(new["s3_encode_end_to_end_seconds_median"])
            gain = f"{old['s3_encode_end_to_end_seconds_median'] / new['s3_encode_end_to_end_seconds_median']:.2f}x"
            old_dec = seconds(old["s3_decode_end_to_end_seconds_median"])
            new_cell_decode = seconds(new["s3_decode_end_to_end_seconds_median"])
        if size == 16384:
            new_cell_decode = seconds(new["s3_decode_end_to_end_seconds_median"])
        python_time = precise_seconds(new["python_reference_rle_encode_seconds_median"])
        lines.append(f"| {size} B | {old_cell} | {new_cell} | {gain} | {old_dec} | {new_cell_decode} | {python_time} |")

    lines.extend([
        "",
        "At 76 bytes, `_execute_function` accounted for 79 calls in the V1 profile versus 4 calls for the optimized 76-byte profile. At 1 KiB, the V1 profile recorded 1,027 calls. The optimized profiler deliberately caps cProfile's sample at 76 bytes to prevent the profiler itself from distorting or timing out the 1 KiB case.",
        "",
        "At 1 KiB, cold compilation took 0.1218 s in the V1 baseline and 0.1057 s in the optimized run; cached initialization was 11.3 us and 8.1 us, respectively. For the optimized profile, conversion to `DynamicBytes` was 3.9 us, the prepared 76-byte IR+S3 loop was 21.5 ms, result copying 1.2 us, CRC-32 1.1 us, SHA-256 2.4 us, and host-only raw archive compression/decompression 5.4/9.0 ms. These separate phases show that emulator dispatch dominates; hashing, bridge copies and framing are not the bottleneck. The same 1 KiB RLE encode took 0.000595 s in the Python diagnostic reference, about 485 times faster than the S3 IR execution.",
        "",
        "A separate single-cold-sample decomposition was captured under WSL2 Linux/Python 3.12.3 (not mixed with the Windows timings above):",
        "",
        "| Compile phase | 76 B source | 1 KiB source |",
        "| --- | ---: | ---: |",
    ])
    phase_rows = []
    for result in compile_phases["results"]:
        if result.get("status") != "complete":
            continue
        phase_rows.append((result["size_bytes"], result["cold_s3_compile_seconds"], result["cold_compile_phase_seconds"]))
    for size, total, phases in phase_rows:
        if size == 76:
            small_phases = phases
            small_total = total
        elif size == 1024:
            large_phases = phases
            large_total = total
    for key, label in (
        ("syntax_and_specialization", "Parsing and syntax specialization"),
        ("semantic_analysis", "Semantic analysis"),
        ("ir_lowering_and_optimization", "IR lowering and optimization"),
        ("assembly_generation", "Assembly generation"),
        ("compile_orchestration_and_validation", "Other compile orchestration and validation"),
    ):
        lines.append(f"| {label} | {seconds(small_phases[key])} | {seconds(large_phases[key])} |")
    lines.append(f"| Total cold compile pipeline | {seconds(small_total)} | {seconds(large_total)} |")
    lines.extend([
        "",
        "This compile-phase split is one cold sample per worker and exhibits host scheduling/cache variance; the 76 B and 1 KiB values are not treated as speed comparisons. `compile_source` is decomposed at its current pipeline boundaries: parsing/specialization, semantic analysis, lowering plus optimization, assembly generation, and orchestration/validation remainder.",
        "",
        "The existing O1 IR optimizer was measured before the loop change and regressed RLE encode by 15.5% at 76 B and 31.6% at 1 KiB, so it was not enabled. At 16 KiB, one optimized S3 run encoded in 5.4707 s and decoded in 1.5633 s; the Python RLE diagnostic encoded in 0.010877 s. Repeated 16 KiB and 64 KiB profile runs exceeded the configured 12 s timeouts and are recorded as inconclusive.",
        "",
        "## Corpus benchmark results",
        "",
        "Measurements below are 3-run medians on WSL2 Linux x86-64, Python 3.12.3, zlib 1.3, 8 logical CPUs. Compression/decompression timings include archive I/O and codec execution but exclude CLI startup for single-file measurements. Archive bytes include each format's framing. The V1 row uses the actual V1 code and V1 frame at commit `59042772`; V2 RLE-only, LZ77-only and adaptive use V2 framing. Negative reduction means the archive is larger than the input. SHA-256 round-trip verification passed for every completed row.",
        "",
        "| Corpus case (1 KiB target) | Codec | Archive B | Reduction | Encode s | Decode s | Encode MiB/s | Decode MiB/s | SHA-256 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])

    v1_by_category = {item["category"]: item for item in v1["measurements"] if item.get("status") == "complete"}
    selected_names = ("S3C-RLE-only", "S3C-LZ77-only", "S3C-V2-adaptive", "ZIP/DEFLATE-6")
    for case in corpus["measurements"]:
        if case["category"] == "project-multifile" or case.get("status") != "complete":
            continue
        category = case["category"]
        old = v1_by_category.get(category)
        if old:
            size = old["input_bytes"]
            lines.append(
                f"| {category} | S3C V1 RLE | {old['archive_bytes']} | {reduction((1 - old['archive_bytes'] / size) * 100)} | "
                f"{seconds(old['compress_seconds_median'])} | {seconds(old['decompress_seconds_median'])} | "
                f"{old['compress_mib_per_second']:.6f} | {old['decompress_mib_per_second']:.6f} | {'yes' if old['verified'] else 'no'} |"
            )
        for measurement in case["benchmark"]["measurements"]:
            if measurement["name"] not in selected_names or not measurement["available"]:
                continue
            lines.append(
                f"| {category} | {measurement['name']} | {measurement['compressed_bytes']} | "
                f"{reduction(measurement['reduction_percent'])} | {seconds(measurement['compress_seconds_median'])} | "
                f"{seconds(measurement['decompress_seconds_median'])} | {measurement['compress_mib_per_second']:.6f} | "
                f"{measurement['decompress_mib_per_second']:.6f} | {'yes' if measurement['verified'] else 'no'} |"
            )

    project = next((item for item in corpus["measurements"] if item["category"] == "project-multifile"), None)
    if project:
        lines.extend([
            "",
            f"Multifile project smoke: {project['input_bytes']} source bytes across four files, {project['archive_bytes']} byte S3C V2 archive, tree SHA-256 verified. Median compress/decompress including CLI startup: {project['compress_seconds_median_including_cli_startup']:.4f}/{project['decompress_seconds_median_including_cli_startup']:.4f} s. This includes process startup and is not directly comparable to the in-process single-file table.",
        ])

    lines.extend([
        "",
        "Zstandard, Brotli, LZ4 and 7-Zip/LZMA2 executables were not installed, so no results are claimed for them. Comparative benchmark RSS was not measured. Separate Windows profile workers reported a process peak working set of about 31 MiB, including Python and loaded compiler modules; it is not a per-codec allocation measurement.",
        "",
        "The highest compression was on the repeated-byte case: 121 B from 1,024 B (88.18% reduction), tied by V1 RLE and V2 RLE/adaptive. ZIP was fastest on the measured corpus: 0.0014 s encode on repetitive CSV and 0.0012 s decode on structured JSON. The S3 implementation remains much slower in hosted IR; the purpose of these results is to quantify that gap, not to claim competitive throughput.",
        "",
        "## Format, correctness and security",
        "",
        "The versioned header, block IDs, and exact LZ77 token encoding are documented in [s3-compact-v2-format.md](../../docs/s3-compact-v2-format.md). The V1 compatibility fixture is a constructed valid V1 RLE archive and its source file. Tests also reject codec ID 2 under a V1 header. Existing safe extraction staging, path containment, case-folded collision checks, total expansion limits and checksum validation remain active.",
        "",
        "The focused suite covers deterministic RAW/RLE/LZ77 round trips, an independent Python LZ decoder, match overlap and maximum match length, malformed tokens, deterministic decoder fuzz cases, archive checksums, V1/V2 compatibility, truncation, hostile headers, traversal, duplicate names and expansion limits. No compiler backend or shared runtime source was modified.",
        "",
        "## Reproduction commands and artifacts",
        "",
        "Run from the repository root under the WSL Python environment:",
        "",
        "```sh",
        "python3 -m pytest tests/test_s3_compact.py tests/test_s3_compact_v2.py -q",
        "python3 benchmarks/s3-compact-v2/generate_corpus.py",
        "python3 benchmarks/s3-compact-v2/profile_runtime.py --sizes 76 1024 16384 65536 --runs 3 --timeout-seconds 12 --output benchmarks/s3-compact-v2/runtime-profile-reproduction.json",
        "python3 benchmarks/s3-compact-v2/run_corpus_benchmarks.py --sizes 1024 --runs 3 --timeout-seconds 60 --include-project --output benchmarks/s3-compact-v2/corpus-results.json",
        "python3 benchmarks/s3-compact-v2/benchmark_v1_rle.py --v1-root /path/to/V1/S3-language --sizes 1024 --runs 3 --timeout-seconds 60",
        "python3 benchmarks/s3-compact-v2/native_probe.py",
        "```",
        "",
        "The committed benchmark inputs and results are `corpus/manifest.json`, `corpus-results.json`, `v1-rle-results.json`, `runtime-profile-baseline.json`, `runtime-profile-loop-optimized.json`, `runtime-profile-16k.json`, `runtime-profile-o1-before-loop-opt.json`, `runtime-profile-compiler-phases.json`, and `native-probe.json`. `render_report.py` regenerates this Markdown from those JSON outputs.",
    ])
    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {HERE / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
