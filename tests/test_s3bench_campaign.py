"""The campaign must join the runs the analyser's way and refuse bad comparisons.

Two defects these tests stand against. The first is silent: nothing in the
repository produced the per-benchmark layout ``s3bench_analyze.py`` reads, so the
official repeatability analysis could not be run on a real campaign at all. The
second is louder: a sample that is one process launch and one loop of the
workload measures the launch, and dividing a real per-loop number by it yields a
ratio that means nothing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.s3_benchmark

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from s3bench_campaign import _kernel_table, arrange_for_analysis, render  # noqa: E402


def result(benchmark_id, implementation, mode, median_ns, *, loops=1, launches=1,
           status="measured", scope="kernel", correctness="verified"):
    return {"benchmark_id": benchmark_id, "implementation": implementation,
            "optimization_mode": mode, "median_ns": median_ns,
            "loops_per_sample": loops, "process_launches_per_sample": launches,
            "status": status, "measurement_scope": scope,
            "correctness_status": correctness, "coefficient_of_variation": 0.01,
            "repository_sha": "abc123", "operating_system": "Linux",
            "architecture": "x86_64", "runner_type": "shared-ci",
            "phase": "end_to_end", "execution_mode": "native", "input_id": "fixed"}


def comparison(benchmark_id, implementation, mode):
    return {"benchmark_id": benchmark_id, "implementation": implementation,
            "optimization_mode": mode, "phase": "end_to_end",
            "execution_mode": "native", "input_id": "fixed",
            "measurement_scope": "kernel", "median_ns": 1.0,
            "median_ns_per_loop": 1.0, "normalized_ratio": 1.0,
            "comparability_classification": "COMPARABLE"}


def document(rows, comparisons):
    return {"schema_version": "1.0.0", "results": rows, "comparisons": comparisons}


def write_runs(tmp_path, documents):
    paths = []
    for index, content in enumerate(documents, 1):
        path = tmp_path / f"run-{index}.json"
        path.write_text(json.dumps(content), encoding="utf-8")
        paths.append(path)
    return paths


def test_a_benchmark_is_split_into_one_directory_per_benchmark(tmp_path):
    rows = [result("a.v1", "c", "O2", 10.0, loops=1000),
            result("b.v1", "c", "O2", 20.0, loops=1000)]
    comparisons = [comparison("a.v1", "c", "O2"), comparison("b.v1", "c", "O2")]
    runs = write_runs(tmp_path, [document(rows, comparisons)] * 3)

    arranged, skipped = arrange_for_analysis(runs, tmp_path)

    assert arranged == 2 and skipped == []
    for benchmark_id in ("a-v1", "b-v1"):
        directory = tmp_path / "benchmarks" / benchmark_id
        assert (directory / "benchmark-id.txt").read_text().strip() == benchmark_id.replace("-v1", ".v1")
        for index in (1, 2, 3):
            payload = json.loads((directory / f"run-{index}" / "results.json").read_text())
            assert {row["benchmark_id"] for row in payload["results"]} == {benchmark_id.replace("-v1", ".v1")}
            assert payload["comparisons"], "the analyser rejects a document with no comparisons"


def test_an_unavailable_implementation_is_dropped_not_the_whole_benchmark(tmp_path):
    """One missing toolchain must not take three measured runs of C down with it."""
    rows = [result("a.v1", "c", "O2", 10.0, loops=1000),
            result("a.v1", "zig", "ReleaseFast", 0.0, status="unavailable")]
    runs = write_runs(tmp_path, [document(rows, [comparison("a.v1", "c", "O2")])] * 3)

    arranged, skipped = arrange_for_analysis(runs, tmp_path)

    assert arranged == 1, "the benchmark was dropped instead of the one row"
    payload = json.loads((tmp_path / "benchmarks" / "a-v1" / "run-1" / "results.json").read_text())
    assert {row["implementation"] for row in payload["results"]} == {"c"}
    assert any("zig" in line and "dropped" in line for line in skipped), \
        "dropping a row silently is worse than not dropping it"


def test_a_benchmark_with_nothing_measured_is_left_out_and_said_so(tmp_path):
    rows = [result("a.v1", "zig", "ReleaseFast", 0.0, status="unavailable")]
    runs = write_runs(tmp_path, [document(rows, [comparison("a.v1", "zig", "ReleaseFast")])] * 3)
    arranged, skipped = arrange_for_analysis(runs, tmp_path)
    assert arranged == 0
    assert any("no implementation was measured" in line for line in skipped)


def test_a_comparison_row_without_its_result_row_is_dropped_too(tmp_path):
    """The analyser joins result to comparison, so a widowed comparison breaks it."""
    rows = [result("a.v1", "c", "O2", 10.0, loops=1000),
            result("a.v1", "zig", "ReleaseFast", 0.0, status="unavailable")]
    comparisons = [comparison("a.v1", "c", "O2"), comparison("a.v1", "zig", "ReleaseFast")]
    runs = write_runs(tmp_path, [document(rows, comparisons)] * 3)

    arrange_for_analysis(runs, tmp_path)

    payload = json.loads((tmp_path / "benchmarks" / "a-v1" / "run-1" / "results.json").read_text())
    assert {row["implementation"] for row in payload["comparisons"]} == {"c"}


def test_a_benchmark_with_no_comparison_rows_is_left_out(tmp_path):
    runs = write_runs(tmp_path, [document([result("a.v1", "c", "O2", 10.0)], [])] * 3)
    arranged, skipped = arrange_for_analysis(runs, tmp_path)
    assert arranged == 0 and "no comparison rows" in skipped[0]


def test_arranging_again_does_not_leave_a_stale_benchmark_behind(tmp_path):
    first = write_runs(tmp_path, [document([result("gone.v1", "c", "O2", 1.0)],
                                           [comparison("gone.v1", "c", "O2")])] * 3)
    arrange_for_analysis(first, tmp_path)
    assert (tmp_path / "benchmarks" / "gone-v1").is_dir()

    second = write_runs(tmp_path, [document([result("kept.v1", "c", "O2", 1.0)],
                                            [comparison("kept.v1", "c", "O2")])] * 3)
    arrange_for_analysis(second, tmp_path)
    assert not (tmp_path / "benchmarks" / "gone-v1").exists()
    assert (tmp_path / "benchmarks" / "kept-v1").is_dir()


def test_a_one_launch_one_loop_row_is_flagged_rather_than_ratioed():
    rows = [result("a.v1", "c", "O2", 10_000_000.0, loops=1_000_000),
            result("a.v1", "python-reference", "reference", 250_000_000.0, loops=1)]
    table = "\n".join(_kernel_table(document(rows, [])))
    assert "startup-dominated" in table
    assert "25,000,000" not in table, "a fixed cost was divided by a per-loop number"


def test_a_row_whose_launch_is_amortised_keeps_its_ratio():
    rows = [result("a.v1", "c", "O2", 10_000_000.0, loops=1_000_000),
            result("a.v1", "rust", "opt-level=2", 2_000_000.0, loops=1_000_000)]
    table = "\n".join(_kernel_table(document(rows, [])))
    assert "0.2x" in table


def test_an_in_process_row_keeps_its_ratio():
    """The S3 emulator runs in process: no launch to amortise, so the ratio stands."""
    rows = [result("a.v1", "c", "O2", 10_000_000.0, loops=1_000_000),
            result("a.v1", "s3", "O1", 1_000_000.0, loops=1, launches=0)]
    table = "\n".join(_kernel_table(document(rows, [])))
    assert "startup-dominated" not in table
    assert "100,000.0x" in table


def test_a_process_scope_row_never_enters_the_kernel_table():
    """Kernel and process scope are never compared, so they never share a table."""
    rows = [result("a.v1", "c", "O2", 10_000_000.0, loops=1_000_000),
            result("a.v1", "s3", "O1", 200_000.0, scope="process")]
    table = "\n".join(_kernel_table(document(rows, [])))
    assert "s3 O1" not in table


def test_the_report_states_the_scope_problem_and_how_to_reproduce_itself():
    rows = [result("a.v1", "c", "O2", 10_000_000.0, loops=1_000_000)]
    page = render(document(rows, []), None, None, ["a.v1: left out"], 3)
    assert "s3bench_campaign.py" in page
    assert "process" in page and "kernel" in page
    assert "left out" in page and "`a.v1`" in page
    assert "Limitations" in page


def test_the_report_says_plainly_when_the_native_comparison_is_missing():
    rows = [result("a.v1", "c", "O2", 10_000_000.0, loops=1_000_000)]
    page = render(document(rows, []), None, None, [], 3)
    assert "not measured in this campaign" in page
    assert "not a substitute" in page


def test_the_report_renders_multi_kernel_native_suite_table():
    rows = [result("a.v1", "c", "O2", 10_000_000.0, loops=1_000_000)]
    kernel_entry = lambda bid, text_b: {
        "benchmark_id": bid,
        "kernel_iterations": 1000,
        "implementations": {
            "s3": {
                "timings": {"median_ns": 2000},
                "text_bytes": text_b,
                "checksum_matches_reference": True,
            },
            "c": {
                "timings": {"median_ns": 1000},
                "text_bytes": 128,
                "checksum_matches_reference": True,
            },
        },
        "comparisons_to_s3": {
            "c": {
                "speedup_reference_over_candidate_median": 0.5,
                "paired_bootstrap_95_percent_interval": [0.45, 0.55],
                "classification": "REGRESSION",
            }
        },
    }
    native = {
        "kernel_iterations": 1000,
        "zig_status": "TOOLCHAIN_UNAVAILABLE",
        "comparison_method": {"bootstrap_replicates": 5000, "bootstrap_seed": 1401},
        "suite_kernels": [
            kernel_entry("geometry.point-radius-reduction.native-kernel.v1", 1729),
            kernel_entry("runtime.array.sum.tryte.native-kernel.v1", 2100),
        ],
    }
    page = render(document(rows, []), None, native, [], 3)
    assert "2 kernels" in page
    assert "`geometry.point-radius-reduction.native-kernel.v1`" in page
    assert "`runtime.array.sum.tryte.native-kernel.v1`" in page
    assert "1,729" in page
