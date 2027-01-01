from __future__ import annotations

import platform
from inspect import signature
from pathlib import Path

import pytest

from bootstrap.s3.optimizer import OptimizationLevel
from tools.s3_15_native_workload_benchmark import (
    MAX_INSTRUCTIONS,
    _argument_parser,
    _compile_s3,
    _paired_ratio_summary,
    _source_provenance,
    run,
)


def test_paired_ratio_summary_classifies_material_improvement_deterministically() -> None:
    baseline = [200.0 + index for index in range(21)]
    candidate = [100.0 + index / 2 for index in range(21)]

    first = _paired_ratio_summary(baseline, candidate, seed=1504)
    second = _paired_ratio_summary(baseline, candidate, seed=1504)

    assert first == second
    assert first["classification"] == "MATERIAL_IMPROVEMENT"
    assert first["paired_bootstrap_95_percentile_interval"][0] > 1.05


def test_paired_ratio_summary_rejects_unpaired_or_too_small_samples() -> None:
    with pytest.raises(ValueError, match="equal sample counts >= 3"):
        _paired_ratio_summary([1.0, 2.0], [1.0], seed=1)
    with pytest.raises(ValueError, match="equal sample counts >= 3"):
        _paired_ratio_summary([1.0, 2.0], [1.0, 2.0], seed=1)


def test_source_provenance_accepts_complete_explicit_archive_identity() -> None:
    result = _source_provenance("abc123", "tree456", "clean")

    assert result == {
        "git_commit": "abc123",
        "git_tree": "tree456",
        "worktree_clean": True,
        "identity_source": "explicit_source_checkout_provenance",
    }


def test_source_provenance_rejects_incomplete_explicit_identity() -> None:
    with pytest.raises(ValueError, match="requires commit, tree, and worktree state"):
        _source_provenance("abc123", None, "clean")


def test_cli_and_python_api_keep_previous_defaults_and_accept_budget_override() -> None:
    parser = _argument_parser()
    previous_arguments = parser.parse_args(["--output-dir", "/tmp/out"])
    assert previous_arguments.iterations > 0
    assert previous_arguments.max_instructions == MAX_INSTRUCTIONS

    extended_arguments = parser.parse_args(
        [
            "--output-dir", "/tmp/out", "--iterations", "250",
            "--max-instructions", "1000000000000",
        ]
    )
    assert extended_arguments.iterations == 250
    assert extended_arguments.max_instructions == 1_000_000_000_000
    assert signature(run).parameters["max_instructions"].default == MAX_INSTRUCTIONS


@pytest.mark.skipif(
    platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="native compile timing validation requires Linux x86-64",
)
def test_s3_compile_metadata_records_elapsed_build_time_and_budget(tmp_path: Path) -> None:
    source = (
        "export fn work(value: i64) -> i64:\n"
        "    return value + 1\n"
        "fn main() -> i64:\n"
        "    return 0\n"
    )
    result = _compile_s3(
        source,
        tmp_path / "work.so",
        OptimizationLevel.O1,
        "baseline",
        max_instructions=12_345,
    )
    assert result["compile_wall_time_ns"] > 0
    assert result["max_instructions"] == 12_345
    assert Path(result["assembly_path"]).is_file()
    assembly = Path(result["assembly_path"]).read_text(encoding="utf-8")
    assert "__s3_instruction_remaining:\n    .quad 12345" in assembly
