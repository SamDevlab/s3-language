from __future__ import annotations

from pathlib import Path

import pytest

from tools.benchmark_native_kernel_scope import (
    DEFAULT_KERNEL_ID,
    MAX_INSTRUCTIONS,
    NATIVE_KERNELS,
    S3_SOURCE,
    _kernel_symbol,
    classify_paired_speedup,
    expected_result,
    get_kernel_spec,
    summarize,
)


def test_native_artifact_symbols_match_each_toolchain_abi() -> None:
    assert _kernel_symbol("c") == "kernel"
    assert _kernel_symbol("rust") == "kernel"
    assert _kernel_symbol("zig") == "kernel"


def test_the_s3_symbol_is_the_one_the_generated_assembly_exports() -> None:
    """Ask the artifact, do not assert a constant."""
    from bootstrap.s3.backends.x86_64 import generate_ffi_assembly
    from bootstrap.s3.optimizer import OptimizationLevel
    from bootstrap.s3.pipeline import compile_source

    compilation = compile_source(S3_SOURCE, optimization=OptimizationLevel.O1)
    _, ordinary = compilation.require_ordinary_artifacts()
    assembly = generate_ffi_assembly(ordinary, max_instructions=MAX_INSTRUCTIONS)

    exported = {line.split(None, 1)[1].strip()
                for line in assembly.splitlines()
                if line.strip().startswith(".globl ")}
    assert _kernel_symbol("s3") in exported, (
        f"the benchmark looks up {_kernel_symbol('s3')!r}, which the generated "
        f"assembly does not export; it exports {sorted(exported)}")


def test_native_kernel_suite_has_six_distinct_kernels_exporting_kernel_symbol() -> None:
    from bootstrap.s3.backends.x86_64 import generate_ffi_assembly
    from bootstrap.s3.optimizer import OptimizationLevel
    from bootstrap.s3.pipeline import compile_source

    assert len(NATIVE_KERNELS) == 6
    assert DEFAULT_KERNEL_ID in NATIVE_KERNELS
    for kernel_id, spec in NATIVE_KERNELS.items():
        assert spec.benchmark_id == kernel_id
        assert get_kernel_spec(kernel_id) is spec
        compilation = compile_source(spec.s3_source, optimization=OptimizationLevel.O1)
        _, ordinary = compilation.require_ordinary_artifacts()
        assembly = generate_ffi_assembly(ordinary, max_instructions=MAX_INSTRUCTIONS)
        exported = {
            line.split(None, 1)[1].strip()
            for line in assembly.splitlines()
            if line.strip().startswith(".globl ")
        }
        assert "kernel" in exported, f"{kernel_id} missing .globl kernel"
        assert "export fn kernel(" in spec.zig_source
        assert 'pub extern "C" fn kernel(' in spec.rust_source
        assert "kernel(" in spec.c_source


def test_all_six_kernel_expected_checksums_are_deterministic() -> None:
    assert expected_result(1) == 18.078125
    assert expected_result(1_000) == 18_078.125
    assert NATIVE_KERNELS["runtime.array.sum.tryte.native-kernel.v1"].expected_fn(10) == 820
    assert NATIVE_KERNELS["runtime.array.copy.tryte.native-kernel.v1"].expected_fn(10) == 150
    assert NATIVE_KERNELS["runtime.scalar.branch.i64.native-kernel.v1"].expected_fn(10) == 27
    assert NATIVE_KERNELS["science.similarity-distance.native-kernel.v1"].expected_fn(10) == 70.0
    assert NATIVE_KERNELS["science.statistics-variance.native-kernel.v1"].expected_fn(10) == 4.6875


def test_zig_benchmark_sources_use_zig_0_17_init_and_stdout_api() -> None:
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "implementations" / "zig"
    for filename in ("portable.zig", "scientific.zig"):
        source = (root / filename).read_text(encoding="utf-8")
        assert "std.process.args()" not in source
        assert "std.io.getStdOut()" not in source
        assert "pub fn main(init: std.process.Init) !void" in source
        assert "init.minimal.args.toSlice" in source
        assert "std.Io.File.stdout().writer(init.io" in source
        assert "stdout.flush()" in source


def test_timing_summary_records_median_cv_and_p95() -> None:
    summary = summarize([10, 20, 30, 40, 50])
    assert summary["sample_count"] == 5
    assert summary["median_ns"] == 30
    assert summary["p95_ns"] == 50
    assert summary["coefficient_of_variation"] > 0


def test_paired_comparison_does_not_promote_indistinguishable_samples() -> None:
    result = classify_paired_speedup([100] * 21, [100] * 21)
    assert result["classification"] == "NEUTRAL"
    assert result["paired_bootstrap_95_percent_interval"] == [1.0, 1.0]


def test_paired_comparison_marks_clear_regression() -> None:
    result = classify_paired_speedup([80] * 21, [100] * 21)
    assert result["classification"] == "REGRESSION"


def test_paired_comparison_requires_complete_pairs() -> None:
    with pytest.raises(ValueError, match="same length"):
        classify_paired_speedup([100, 110, 120], [100, 110])
