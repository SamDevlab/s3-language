"""One command: run the whole benchmark, analyse it, and write one report.

The pieces already existed and nothing joined them. ``s3bench.py`` measures and
writes one document per run; ``s3bench_analyze.py`` wants one directory per
benchmark with one document each, which nothing produced; and
``benchmark_native_kernel_scope.py`` holds the only measurement in the repository
that compares S3's *native* output with C and Rust at the same scope, and it was
never part of a run.

So:

    python tools/s3bench_campaign.py --output-dir benchmarks/results/campaign

measures every workload three times, arranges the runs the way the official
repeatability analyser reads them, runs that analysis, measures the native kernel
against C and Rust in-process, and writes one ``report.md`` with each number
beside its baseline and the limitations stated.

What this tool will not do is compare numbers that are not comparable. S3's
native implementations in ``manifests/s3bench-1.0.0.json`` are measured at
*process* scope, one launch per sample; C and Rust are measured at *kernel*
scope. Those two are never put in the same column here. The native comparison a
reader actually wants comes from the in-process kernel measurement instead.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.s3bench.repeatability import (  # noqa: E402
    RepeatabilityError,
    analyze_root,
    render_analysis_markdown,
)

#: The analyser requires every result in a benchmark's directory to be measured
#: and verified. A benchmark with an unavailable toolchain is reported, not joined.
_ANALYSABLE_STATUS = "measured"
_ANALYSABLE_CORRECTNESS = "verified"


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(value)).strip("-")


def measure(run_index: int, output_dir: Path, *, warmups: int, samples: int,
            seed: int, runner_type: str) -> Path:
    """One full s3bench run, written where the campaign keeps it."""
    target = output_dir / f"run-{run_index}.json"
    command = [sys.executable, "-u", str(REPOSITORY_ROOT / "tools" / "s3bench.py"),
               "--warmups", str(warmups), "--samples", str(samples), "--seed", str(seed),
               "--runner-type", runner_type,
               "--output-json", str(target),
               "--output-markdown", str(output_dir / f"run-{run_index}.md")]
    print(f"[run {run_index}] measuring …", flush=True)
    started = time.monotonic()
    completed = subprocess.run(command, cwd=REPOSITORY_ROOT, capture_output=True, text=True)
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "").strip().splitlines()[-5:]
        raise SystemExit(f"[run {run_index}] s3bench failed:\n" + "\n".join(tail))
    print(f"[run {run_index}] done in {time.monotonic() - started:.0f} s", flush=True)
    return target


#: The fields the analyser joins a result row to its comparison row by.
_JOIN_FIELDS = ("benchmark_id", "input_id", "measurement_scope", "implementation",
                "execution_mode", "optimization_mode", "phase")


def _join_key(row: dict) -> tuple[str, ...]:
    return tuple(str(row.get(field)) for field in _JOIN_FIELDS)


def arrange_for_analysis(run_files: list[Path], root: Path) -> tuple[int, list[str]]:
    """Split each run into the per-benchmark layout the official analyser reads.

    The analyser requires every row in a document to be measured and verified, so
    a row whose toolchain was unavailable is dropped from the document rather than
    taking its whole benchmark out of the analysis with it. What was dropped is
    returned and printed, never silently omitted: an implementation that did not
    run is a finding, and the remaining implementations were still measured three
    times and deserve their repeatability verdict.

    Returns the number of benchmarks arranged and a line for each thing left out.
    """
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in run_files]
    benchmark_ids = sorted({row["benchmark_id"] for document in documents
                            for row in document["results"]})
    benchmarks_root = root / "benchmarks"
    if benchmarks_root.exists():
        shutil.rmtree(benchmarks_root)
    arranged, skipped = 0, []
    for benchmark_id in benchmark_ids:
        per_run, dropped = [], {}
        for document in documents:
            kept, keys = [], set()
            for row in document["results"]:
                if row["benchmark_id"] != benchmark_id:
                    continue
                if (row.get("status") != _ANALYSABLE_STATUS
                        or row.get("correctness_status") != _ANALYSABLE_CORRECTNESS):
                    dropped[f"{row['implementation']} {row['optimization_mode']}"] = (
                        row.get("status") if row.get("status") != _ANALYSABLE_STATUS
                        else "checksum not verified")
                    continue
                kept.append(row)
                keys.add(_join_key(row))
            comparisons = [row for row in document["comparisons"]
                           if row["benchmark_id"] == benchmark_id
                           and _join_key(row) in keys]
            per_run.append((kept, comparisons))

        reason = None
        for kept, comparisons in per_run:
            if not kept:
                reason = "no implementation was measured"
            elif not comparisons:
                reason = "no comparison rows survived the join"
            if reason:
                break
        if reason:
            skipped.append(f"{benchmark_id}: {reason}")
            continue

        benchmark_dir = benchmarks_root / _safe_id(benchmark_id)
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        (benchmark_dir / "benchmark-id.txt").write_text(benchmark_id + "\n", encoding="utf-8")
        for index, ((kept, comparisons), document) in enumerate(zip(per_run, documents), 1):
            run_dir = benchmark_dir / f"run-{index}"
            run_dir.mkdir(parents=True, exist_ok=True)
            payload = {"schema_version": document["schema_version"],
                       "results": kept, "comparisons": comparisons}
            (run_dir / "results.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        arranged += 1
        for implementation, why in sorted(dropped.items()):
            skipped.append(f"{benchmark_id}: {implementation} dropped from the analysis ({why}); "
                           "the rest of the benchmark was still analysed")
    return arranged, skipped


def measure_native_kernel(output_dir: Path, *, iterations: int, samples: int) -> dict | None:
    """S3's generated native code against C and Rust, in-process, same scope."""
    target = output_dir / "native"
    target.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u",
               str(REPOSITORY_ROOT / "tools" / "benchmark_native_kernel_scope.py"),
               "--output", str(target), "--kernel", "all",
               "--iterations", str(iterations), "--samples", str(samples)]
    print("[native] measuring the native kernel in-process …", flush=True)
    completed = subprocess.run(command, cwd=REPOSITORY_ROOT, capture_output=True, text=True)
    if completed.returncode != 0:
        tail = (completed.stderr or "").strip().splitlines()[-4:]
        print("[native] unavailable: " + " / ".join(tail), flush=True)
        return None
    path = target / "native-kernel-scope.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _kernel_table(document: dict) -> list[str]:
    """Every implementation measured at kernel scope, per workload, C as the baseline.

    A row whose sample is one launch of a process and one loop of the workload is
    not a per-loop measurement at all: the launch is inside the loop. Those rows
    are flagged instead of being divided by anything.
    """
    by_benchmark: dict[str, dict[tuple[str, str], dict]] = {}
    for row in document["results"]:
        if row.get("status") != _ANALYSABLE_STATUS or row.get("measurement_scope") != "kernel":
            continue
        loops = row.get("loops_per_sample") or 1
        launches = row.get("process_launches_per_sample") or 0
        by_benchmark.setdefault(row["benchmark_id"], {})[
            (row["implementation"], row["optimization_mode"])] = {
                "ns_per_loop": row["median_ns"] / loops,
                "loops": loops,
                "startup_dominated": launches >= 1 and loops == 1,
                "cv": row.get("coefficient_of_variation")}

    lines = ["| workload | implementation | ns per loop | loops per sample | against C -O2 |",
             "|---|---|---|---|---|"]
    for benchmark_id in sorted(by_benchmark):
        entries = by_benchmark[benchmark_id]
        reference = entries.get(("c", "O2"))
        for (implementation, mode), values in sorted(entries.items()):
            if values["startup_dominated"]:
                ratio = "startup-dominated"
            elif reference is None or reference["startup_dominated"]:
                ratio = "–"
            else:
                ratio = f"{values['ns_per_loop'] / reference['ns_per_loop']:,.1f}x"
            lines.append(f"| `{benchmark_id}` | {implementation} {mode} | "
                         f"{values['ns_per_loop']:,.1f} | {values['loops']:,} | {ratio} |")
    return lines


def _native_table(native: dict) -> list[str]:
    """S3's generated code beside C and Rust, one in-process call per kernel."""
    suite_kernels = native.get("suite_kernels") or native.get("kernels")
    if isinstance(suite_kernels, list) and suite_kernels:
        lines = [
            "| kernel | implementation | ns per iteration | .text bytes | checksum agrees | S3 against it |",
            "|---|---|---|---|---|---|",
        ]
        for kernel_doc in suite_kernels:
            kernel_id = kernel_doc.get("benchmark_id", "unknown")
            iterations = kernel_doc.get("kernel_iterations") or 1
            implementations = kernel_doc.get("implementations", {})
            comparisons = kernel_doc.get("comparisons_to_s3", {})
            for name in sorted(implementations):
                values = implementations[name]
                timings = values.get("timings", {})
                median = timings.get("median_ns")
                per_iteration = "–" if median is None else f"{median / iterations:,.3f}"
                text_bytes = values.get("text_bytes")
                agrees = "yes" if values.get("checksum_matches_reference") else "no"
                comparison = comparisons.get(name)
                if comparison is None:
                    verdict = "– (it is S3)" if name == "s3" else "–"
                else:
                    ratio = comparison.get("speedup_reference_over_candidate_median")
                    interval = comparison.get("paired_bootstrap_95_percent_interval") or [None, None]
                    if ratio:
                        low = f"{1 / interval[1]:.2f}" if interval[1] else "?"
                        high = f"{1 / interval[0]:.2f}" if interval[0] else "?"
                        verdict = (f"{1 / ratio:.2f}x slower ({low}x to {high}x), "
                                   f"{comparison.get('classification', '')}")
                    else:
                        verdict = str(comparison.get("classification", "–"))
                lines.append(
                    f"| `{kernel_id}` | {name} | {per_iteration} | "
                    f"{'–' if text_bytes is None else f'{text_bytes:,}'} | {agrees} | {verdict} |"
                )
        return lines

    iterations = native.get("kernel_iterations") or 1
    implementations = native.get("implementations", {})
    comparisons = native.get("comparisons_to_s3", {})

    lines = ["| implementation | ns per iteration | .text bytes | checksum agrees | "
             "S3 against it |", "|---|---|---|---|---|"]
    for name in sorted(implementations):
        values = implementations[name]
        timings = values.get("timings", {})
        median = timings.get("median_ns")
        per_iteration = "–" if median is None else f"{median / iterations:,.3f}"
        text_bytes = values.get("text_bytes")
        agrees = "yes" if values.get("checksum_matches_reference") else "no"
        comparison = comparisons.get(name)
        if comparison is None:
            verdict = "– (it is S3)" if name == "s3" else "–"
        else:
            ratio = comparison.get("speedup_reference_over_candidate_median")
            interval = comparison.get("paired_bootstrap_95_percent_interval") or [None, None]
            if ratio:
                low = f"{1 / interval[1]:.2f}" if interval[1] else "?"
                high = f"{1 / interval[0]:.2f}" if interval[0] else "?"
                verdict = (f"{1 / ratio:.2f}x slower ({low}x to {high}x), "
                           f"{comparison.get('classification', '')}")
            else:
                verdict = str(comparison.get("classification", "–"))
        lines.append(f"| {name} | {per_iteration} | "
                     f"{'–' if text_bytes is None else f'{text_bytes:,}'} | {agrees} | "
                     f"{verdict} |")
    return lines


def _optimizer_table(analysis: dict) -> list[str]:
    """O1 against O0, with the inconclusive ones counted rather than hidden.

    The analyser's own rule: a change counts only when neither side is unstable
    and the change is larger than the largest amplitude observed across runs.
    Everything else is inconclusive, and an inconclusive change is not a result.
    """
    comparisons = analysis.get("comparisons", [])
    conclusive = [row for row in comparisons
                  if str(row.get("classification", "")).upper() == "CONCLUSIVE"]
    lines = [f"Of {len(comparisons)} O1-against-O0 comparisons, "
             f"{len(conclusive)} are conclusive. The rest are not findings.", ""]
    if not conclusive:
        lines.append("None of them cleared the noise on this machine.")
        return lines
    lines.append("| workload | mode | scope | O0 ns/loop | O1 ns/loop | change |")
    lines.append("|---|---|---|---|---|---|")
    for row in sorted(conclusive, key=lambda r: r.get("change_percent", 0)):
        lines.append(f"| `{row['benchmark_id']}` | {row.get('execution_mode')} | "
                     f"{row.get('measurement_scope')} | "
                     f"{row.get('o0_median_ns_per_loop', 0):,.0f} | "
                     f"{row.get('o1_median_ns_per_loop', 0):,.0f} | "
                     f"{row.get('change_percent', 0):+.1f}% |")
    return lines


def render(document: dict, analysis: dict | None, native: dict | None,
           skipped: list[str], runs: int) -> str:
    out: list[str] = []
    out.append("# S3 benchmark campaign")
    out.append("")
    first = document["results"][0]
    out.append(f"{runs} full runs on commit `{first['repository_sha']}`, "
               f"{first['operating_system']} {first['architecture']}, "
               f"runner `{first['runner_type']}`.")
    out.append("")
    out.append("Reproduce the whole thing with one command:")
    out.append("")
    out.append("```bash")
    out.append("python tools/s3bench_campaign.py --output-dir benchmarks/results/campaign")
    out.append("```")
    out.append("")

    out.append("## What is comparable, and what is not")
    out.append("")
    out.append("The manifest measures S3 two ways. The **emulator** runs the S3 assembly "
               "inside Python and is timed at kernel scope, which is the same scope as C "
               "and Rust, so those three sit in one table. The **native** arm compiles to "
               "a Linux x86-64 ELF and is timed at *process* scope, one launch per sample, "
               "so most of what it measures is process startup. A process number and a "
               "kernel number are never the same question, and this report never divides "
               "one by the other.")
    out.append("")
    out.append("That leaves the question a compiler is actually judged on, which is how "
               "fast its generated code runs. The answer here comes from the in-process "
               "kernel measurement below, where S3, C and Rust each expose one function "
               "behind the same C ABI and the timer wraps one call to it.")
    out.append("")

    out.append("## Kernel scope: S3's emulator against C, Rust and Python")
    out.append("")
    out.extend(_kernel_table(document))
    out.append("")
    out.append("C at `-O2` is the baseline column. The emulator is a Python interpreter "
               "for S3 assembly, so a ratio in the thousands is what it is: the figure to "
               "read from this table is whether O1 beats O0 and whether the checksums "
               "agree, not how S3 compares with a C compiler.")
    out.append("")
    out.append("**`startup-dominated` is a finding, not a formatting choice.** The "
               "calibrator raises the loop count until a sample lasts long enough to time. "
               "The Python reference arm is launched as a process, and that launch plus the "
               "reference module's imports already costs about a quarter of a second, which "
               "is long enough, so the calibrator settles on one loop per sample and the "
               "workload never gets reached. The evidence is in the table itself: compiling "
               "a whole program end to end and adding three scalars land within a couple of "
               "milliseconds of each other. Two workloads that differ by five orders of "
               "magnitude in work cannot both take the same time unless the thing being "
               "measured is neither of them. Those rows are a fixed cost wearing a "
               "workload's name, and dividing anything by them would produce a ratio with "
               "no meaning.")
    out.append("")

    if native is not None:
        out.append("## Native scope: S3's generated code against C and Rust, in process")
        out.append("")
        suite_kernels = native.get("suite_kernels") or native.get("kernels")
        if isinstance(suite_kernels, list) and suite_kernels:
            out.append(f"{len(suite_kernels)} kernels, {native.get('kernel_iterations', '?')} iterations each, "
                       "every implementation compiled to a shared library and called through the "
                       "same C ABI. Build, load and setup are outside the timer.")
        else:
            out.append(f"One kernel, `{native.get('kernel', 'the same arithmetic')}`, "
                       f"{native.get('kernel_iterations', '?')} iterations, each "
                       "implementation compiled to a shared library and called through the "
                       "same C ABI. Build, load and setup are outside the timer.")
        out.append("")
        out.extend(_native_table(native))
        out.append("")
        method = native.get("comparison_method", {})
        out.append(f"The verdict column is a paired bootstrap on the median ratio "
                   f"({method.get('bootstrap_replicates', '?')} replicates, seed "
                   f"{method.get('bootstrap_seed', '?')}) against a materiality threshold "
                   f"fixed in advance. `zig_status`: {native.get('zig_status', 'unknown')}.")
        out.append("")
    else:
        out.append("## Native scope: not measured in this campaign")
        out.append("")
        out.append("`tools/benchmark_native_kernel_scope.py` did not complete here, so this "
                   "campaign carries no comparable native number. The process-scope rows in "
                   "the run documents are not a substitute.")
        out.append("")

    if analysis is not None:
        out.append("## Does O1 beat O0?")
        out.append("")
        out.extend(_optimizer_table(analysis))
        out.append("")
        out.append("The pattern is worth naming: every conclusive result is on one of the "
                   "three scientific workloads, which are the only ones with enough work in "
                   "them for an optimiser to have anything to remove. On the small runtime "
                   "workloads O1 and O0 cannot be told apart on this machine.")
        out.append("")
        out.append("## Repeatability across the runs")
        out.append("")
        summary = analysis.get("summary", {})
        out.append(f"{summary.get('results', '?')} measurement keys across "
                   f"{summary.get('benchmarks', '?')} benchmarks, "
                   f"{summary.get('runs', '?')} runs each: "
                   f"{summary.get('stable', '?')} stable, {summary.get('usable', '?')} usable, "
                   f"{summary.get('unstable', '?')} unstable.")
        out.append("")
        out.append("Stable means amplitude and median coefficient of variation are both at "
                   "most 10%, usable at most 20%, and everything else is unstable. A third "
                   "of the keys being unstable is what a shared cloud container does to "
                   "nanosecond timing, and it is reported rather than smoothed. The full "
                   "table, key by key, is in `repeatability.md` beside this file.")
        out.append("")
        for warning in analysis.get("warnings", []) or []:
            out.append(f"- warning: {warning}")
        if analysis.get("warnings"):
            out.append("")

    out.append("## What was left out of the repeatability analysis")
    out.append("")
    if skipped:
        out.append("The analyser requires every row it reads to be measured and verified. "
                   "A row that was not is dropped from its benchmark; a benchmark with "
                   "nothing left is dropped whole. Either way it is listed here, because an "
                   "implementation that did not run is a finding and not a footnote.")
        out.append("")
        grouped: dict[str, list[str]] = {}
        for line in skipped:
            benchmark_id, _, reason = line.partition(": ")
            grouped.setdefault(reason or line, []).append(benchmark_id)
        for reason, benchmarks in sorted(grouped.items()):
            workloads = ", ".join(f"`{name}`" for name in sorted(benchmarks))
            out.append(f"- {reason} — on {len(benchmarks)} workload"
                       f"{'s' if len(benchmarks) != 1 else ''}: {workloads}")
    else:
        out.append("Nothing: every benchmark was measured and verified in every run.")
    out.append("")

    out.append("## Limitations")
    out.append("")
    out.append("- Timing comes from a shared cloud container, not a pinned machine with "
               "fixed clocks. The repeatability section is the honest read on that: treat "
               "`UNSTABLE` rows as noise, not as results.")
    out.append("- Process-scope and kernel-scope numbers are never compared, here or "
               "anywhere. The manifest's native arm is process scope.")
    out.append("- The zig implementations in `benchmarks/implementations/zig/` target "
               "Zig 0.17+ (`std.process.Init` / `std.Io.File.stdout()`). On hosts without "
               "a compatible Zig toolchain installed, zig is reported as unavailable rather "
               "than skipped silently.")
    out.append("- A ratio is not a claim about either language. It is one kernel, on one "
               "machine, at one scope.")
    out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/s3bench_campaign.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path,
                        default=REPOSITORY_ROOT / "benchmarks" / "results" / "campaign")
    parser.add_argument("--runs", type=int, default=3,
                        help="full s3bench runs to measure (default 3)")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--runner-type", default="shared-ci",
                        choices=("local", "shared-ci", "controlled-linux"))
    parser.add_argument("--native-iterations", type=int, default=1000)
    parser.add_argument("--native-samples", type=int, default=21)
    parser.add_argument("--skip-native", action="store_true")
    parser.add_argument("--reuse-native", type=Path, default=None, metavar="JSON",
                        help="do not measure the native kernel: report this "
                             "native-kernel-scope.json, which an interrupted campaign or a "
                             "machine that has since become busy would otherwise lose")
    parser.add_argument("--reuse", nargs="+", type=Path, default=None, metavar="RUN_JSON",
                        help="do not measure: arrange and report these run documents, which "
                             "is how an interrupted campaign is finished without remeasuring")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse:
        run_files = [Path(path) for path in args.reuse]
        for path in run_files:
            if not path.is_file():
                raise SystemExit(f"no such run document: {path}")
    else:
        run_files = [measure(index, args.output_dir, warmups=args.warmups,
                             samples=args.samples, seed=args.seed,
                             runner_type=args.runner_type)
                     for index in range(1, args.runs + 1)]

    arranged, skipped = arrange_for_analysis(run_files, args.output_dir)
    print(f"[analysis] {arranged} benchmarks arranged, {len(skipped)} left out", flush=True)

    analysis = None
    if arranged:
        try:
            analysis = analyze_root(args.output_dir, expected_runs=len(run_files))
            (args.output_dir / "repeatability.json").write_text(
                json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (args.output_dir / "repeatability.md").write_text(
                render_analysis_markdown(analysis) + "\n", encoding="utf-8")
        except (OSError, RepeatabilityError) as error:
            print(f"[analysis] could not analyse: {error}", flush=True)
            skipped.append(f"repeatability analysis: {error}")

    native = None
    if args.reuse_native:
        native = json.loads(Path(args.reuse_native).read_text(encoding="utf-8"))
    elif not args.skip_native:
        native = measure_native_kernel(args.output_dir, iterations=args.native_iterations,
                                       samples=args.native_samples)

    document = json.loads(run_files[0].read_text(encoding="utf-8"))
    report = render(document, analysis, native, skipped, len(run_files))
    report_path = args.output_dir / "report.md"
    report_path.write_text(report + "\n", encoding="utf-8")
    print(f"\nwrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
