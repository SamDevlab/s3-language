#!/usr/bin/env python3
"""Bounded same-host timing harness for S3 Compute V1."""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "examples/compute/conway.s3"


def _startup_probe() -> int:
    started = time.perf_counter_ns()
    import bootstrap.s3  # noqa: F401

    return time.perf_counter_ns() - started


if __name__ == "__main__" and sys.argv[1:] == ["--startup-probe"]:
    print(json.dumps({"package_import_ns": _startup_probe()}))
    raise SystemExit(0)


def _profile_pipeline_and_toolchain():
    """Temporarily time direct compiler phases and native toolchain steps."""

    from bootstrap.s3 import pipeline
    from bootstrap.s3.backends.x86_64.toolchain import NativeToolchain

    phase_names = {
        "parse_async_language_source": "parse",
        "validate_async_language_semantics": "async_semantics",
        "lower_async_language_program": "async_lowering",
        "specialize_async_executable": "async_specialization",
        "specialize_generic_functions": "generic_specialization",
        "analyze": "semantic_analysis",
        "lower": "ir_lowering",
        "optimize_ir": "optimizer",
        "optimize_dynamic_ir": "optimizer",
        "generate_assembly": "assembly_generation",
    }
    compiler_timings: dict[str, int] = {}
    original_pipeline = {name: getattr(pipeline, name) for name in phase_names}
    original_assemble = NativeToolchain._compile_assembly
    original_command = NativeToolchain._run_command
    toolchain_timings = {"assemble_ns": 0, "link_ns": 0}

    def make_phase_wrapper(name, original):
        def wrapped(*args, **kwargs):
            started = time.perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                key = phase_names[name]
                compiler_timings[key] = compiler_timings.get(key, 0) + time.perf_counter_ns() - started

        return wrapped

    def timed_assemble(self, source, object_path):
        started = time.perf_counter_ns()
        try:
            return original_assemble(self, source, object_path)
        finally:
            toolchain_timings["assemble_ns"] += time.perf_counter_ns() - started

    def timed_command(self, command, *, cwd):
        if "-shared" not in command:
            return original_command(self, command, cwd=cwd)
        started = time.perf_counter_ns()
        try:
            return original_command(self, command, cwd=cwd)
        finally:
            toolchain_timings["link_ns"] += time.perf_counter_ns() - started

    class Profile:
        def __enter__(self):
            for name, original in original_pipeline.items():
                setattr(pipeline, name, make_phase_wrapper(name, original))
            NativeToolchain._compile_assembly = timed_assemble
            NativeToolchain._run_command = timed_command
            return self

        def __exit__(self, _type, _value, _traceback):
            for name, original in original_pipeline.items():
                setattr(pipeline, name, original)
            NativeToolchain._compile_assembly = original_assemble
            NativeToolchain._run_command = original_command

    return Profile(), compiler_timings, toolchain_timings


def _host_metadata() -> dict[str, object]:
    cpu_model = None
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith(("model name", "hardware")):
                cpu_model = line.partition(":")[2].strip()
                break
    gcc_version = subprocess.run(
        ["gcc", "-dumpfullversion"], capture_output=True, text=True, check=True
    ).stdout.strip()
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "system": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor() or cpu_model,
        "cpu_model": cpu_model,
        "python": sys.version.split()[0],
        "gcc": gcc_version,
        "git_branch": branch,
        "git_revision": revision,
        "perf_available": subprocess.run(
            ["sh", "-c", "command -v perf >/dev/null 2>&1"], check=False
        ).returncode == 0,
    }


def _startup_measurement() -> dict[str, int]:
    started = time.perf_counter_ns()
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--startup-probe"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    process_wall_ns = time.perf_counter_ns() - started
    child = json.loads(result.stdout)
    return {
        "python_process_startup_wall_ns": process_wall_ns,
        "s3_package_import_ns": int(child["package_import_ns"]),
    }


def _seed(width: int, height: int) -> array:
    return array(
        "q",
        [int((index * 37 + 13) % 17 < 6) for index in range(width * height)],
    )


def _measure_batch(kernel, seed: array, width: int, height: int, generations: int) -> dict[str, int]:
    setup_started = time.perf_counter_ns()
    current = array("q", seed)
    next_state = array("q", [0]) * len(seed)
    buffer_setup_ns = time.perf_counter_ns() - setup_started
    logical_io_bytes = 0
    copied_bytes = 0
    kernel_ns = 0
    started = time.perf_counter_ns()
    for _ in range(generations):
        result = kernel.execute(current, width, height, next_state)
        logical_io_bytes += result.input_bytes + result.output_bytes
        copied_bytes += result.copied_bytes
        kernel_ns += result.kernel_ns
        current, next_state = next_state, current
    elapsed_ns = time.perf_counter_ns() - started
    return {
        "elapsed_ns": elapsed_ns,
        "buffer_setup_ns": buffer_setup_ns,
        "kernel_ns": kernel_ns,
        "generations": generations,
        "host_calls": generations,
        "logical_io_bytes": logical_io_bytes,
        "copied_bytes": copied_bytes,
    }


def _summary(samples: list[float]) -> dict[str, float | int]:
    return {
        "count": len(samples),
        "median_ns_per_generation": statistics.median(samples),
        "minimum_ns_per_generation": min(samples),
        "maximum_ns_per_generation": max(samples),
        "stdev_ns_per_generation": statistics.stdev(samples) if len(samples) > 1 else 0.0,
    }


def _render_markdown(report: dict[str, object]) -> str:
    native = report["native_results"]
    hosted = report["hosted_results"]
    assert isinstance(native, list) and isinstance(hosted, list)
    rows = [*native, *hosted]
    lines = [
        "# S3 Compute V1 Cloud Benchmark",
        "",
        f"Measured: `{report['generated_at']}`",
        "",
        "Same-host results for the S3 Conway kernel. Each native generation used",
        "one loaded library, one host call, and borrowed caller-owned buffers.",
        "The original Cellular Lab UI source was not available.",
        "",
        "## Results",
        "",
        "| Backend | Grid | Median ms/generation | Std dev ms | Generations/s | Samples |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in rows:
        latency = item["sample_generation_latency"]
        lines.append(
            f"| {item['backend']} | {item['width']}×{item['height']} | "
            f"{latency['median_ns_per_generation'] / 1_000_000:.3f} | "
            f"{latency['stdev_ns_per_generation'] / 1_000_000:.3f} | "
            f"{item['median_generations_per_second']:.1f} | {latency['count']} |"
        )
    native_16 = next(
        item for item in native if item["width"] == 16 and item["height"] == 16
    )
    hosted_16 = next(item for item in hosted if item["width"] == 16)
    ratio = (
        hosted_16["sample_generation_latency"]["median_ns_per_generation"]
        / native_16["sample_generation_latency"]["median_ns_per_generation"]
    )
    preparation = report["cold_native_preparation"]
    startup = report["startup"]
    host = report["host"]
    memory = report["memory"]
    lines.extend(
        [
            "",
            f"At 16×16, native execution was {ratio:,.0f}× faster than hosted IR",
            "execution on this host for the same S3 source and O1 optimization.",
            "This is a same-host mode comparison, not a comparison with the old",
            "Windows Cellular Lab measurements.",
            "",
            "## Preparation and host",
            "",
            f"- Host: {host['system']}, {host['architecture']}, {host['cpu_model']}",
            f"- Python {host['python']}; GCC {host['gcc']}; revision `{host['git_revision']}`",
            f"- Python process startup: {startup['python_process_startup_wall_ns'] / 1_000_000:.1f} ms",
            f"- S3 package import: {startup['s3_package_import_ns'] / 1_000_000:.1f} ms",
            f"- Compiler pipeline: {preparation['compilation_ns'] / 1_000_000:.1f} ms",
            f"- FFI native code generation: {preparation['ffi_native_codegen_ns'] / 1_000_000:.1f} ms",
            f"- Assembler: {preparation['assembler_ns'] / 1_000_000:.1f} ms; linker: {preparation['link_ns'] / 1_000_000:.1f} ms",
            f"- Shared library load and symbol resolution: {preparation['shared_library_load_and_symbol_resolution_ns'] / 1_000_000:.3f} ms",
            f"- Native instruction limit: {preparation['max_instructions_per_call']:,} per call",
            f"- Process peak RSS: {memory['process_peak_rss_after_kib'] / 1024:.1f} MiB",
            "",
            "Compiler phase details are in the JSON artifact. Those hooks are",
            "inclusive and may overlap. Native results reported zero copied bytes;",
            "hosted mode copied slice values into interpreter cells.",
            "",
            "The default native instruction ceiling is 100,000,000. That ceiling",
            "stopped 256×160 in `count_neighbors`; the harness used an explicit",
            "500,000,000 ceiling to finish the bounded larger-grid measurements.",
            "The runtime default was not changed.",
            "",
            "`CELLULAR_LAB_UI_INTEGRATION=BLOCKED_SOURCE_UNAVAILABLE`",
            "",
            "Machine-readable samples: [`cloud-benchmark.json`](cloud-benchmark.json).",
            "",
        ]
    )
    return "\n".join(lines)


def _benchmark_backend(kernel, backend: str, width: int, height: int, *, sample_count: int, generations_per_sample: int, warmup_calls: int) -> dict[str, object]:
    seed = _seed(width, height)
    for _ in range(warmup_calls):
        _measure_batch(kernel, seed, width, height, 1)
    durations: list[float] = []
    total_calls = 0
    total_io_bytes = 0
    total_copied_bytes = 0
    setup_ns = 0
    for _ in range(sample_count):
        measured = _measure_batch(
            kernel, seed, width, height, generations_per_sample
        )
        durations.append(measured["elapsed_ns"] / generations_per_sample)
        total_calls += measured["host_calls"]
        total_io_bytes += measured["logical_io_bytes"]
        total_copied_bytes += measured["copied_bytes"]
        setup_ns += measured["buffer_setup_ns"]
    summary = _summary(durations)
    median_seconds = float(summary["median_ns_per_generation"]) / 1_000_000_000
    cell_count = width * height
    return {
        "backend": backend,
        "width": width,
        "height": height,
        "cells": cell_count,
        "warmup_calls": warmup_calls,
        "samples": sample_count,
        "generations_per_sample": generations_per_sample,
        "sample_generation_latency": summary,
        "median_generations_per_second": 1 / median_seconds if median_seconds else None,
        "median_cells_per_second": cell_count / median_seconds if median_seconds else None,
        "buffer_setup_ns_total": setup_ns,
        "host_calls_per_generation": 1,
        "measured_host_calls": total_calls,
        "logical_io_bytes_per_generation": cell_count * 16,
        "measured_logical_io_bytes": total_io_bytes,
        "measured_copied_bytes": total_copied_bytes,
        "rendering_ns": None,
    }


def main() -> int:
    import argparse
    import resource

    from bootstrap.s3 import S3ComputeRuntime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/s3-compute-v1/cloud-benchmark.json",
    )
    arguments = parser.parse_args()

    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise SystemExit("native S3 Compute benchmark requires Linux x86-64")

    startup = _startup_measurement()
    source = SOURCE_PATH.read_text(encoding="utf-8")
    rss_before_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    benchmark_instruction_limit = 500_000_000
    native_runtime = S3ComputeRuntime(
        backend="native",
        optimization="O1",
        max_instructions=benchmark_instruction_limit,
    )
    pipeline_profile, compiler_phases, toolchain_phases = _profile_pipeline_and_toolchain()
    with pipeline_profile:
        native = native_runtime.prepare_kernel(source, "conway_step")

    native_benchmarks = []
    for width, height, samples, generations in (
        (16, 16, 7, 20),
        (64, 40, 7, 5),
        (128, 80, 5, 2),
        (256, 160, 5, 1),
    ):
        native_benchmarks.append(
            _benchmark_backend(
                native,
                "native",
                width,
                height,
                sample_count=samples,
                generations_per_sample=generations,
                warmup_calls=2 if width == 16 else 1,
            )
        )

    hosted_runtime = S3ComputeRuntime(backend="hosted", optimization="O1")
    hosted = hosted_runtime.prepare_kernel(source, "conway_step")
    hosted_benchmark = _benchmark_backend(
        hosted,
        "hosted",
        16,
        16,
        sample_count=7,
        generations_per_sample=1,
        warmup_calls=1,
    )
    rss_after_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    report = {
        "schema": "s3-compute-cloud-benchmark.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "campaign": "S3_COMPUTE_CLOUD_V1_AUTONOMOUS_IMPLEMENTATION",
        "host": _host_metadata(),
        "startup": startup,
        "cellular_lab_ui_integration": "BLOCKED_SOURCE_UNAVAILABLE",
        "cold_native_preparation": {
            "backend": native.preparation.backend,
            "max_instructions_per_call": benchmark_instruction_limit,
            "compilation_ns": native.preparation.compilation_ns,
            "compilation_cache_hit": native.preparation.compilation_cache_hit,
            "compiler_phase_ns_inclusive": compiler_phases,
            "ffi_native_codegen_ns": native.preparation.native_codegen_ns,
            "assembler_ns": toolchain_phases["assemble_ns"],
            "link_ns": toolchain_phases["link_ns"],
            "native_toolchain_build_ns": native.preparation.native_build_ns,
            "shared_library_load_and_symbol_resolution_ns": native.preparation.library_load_ns,
        },
        "hosted_preparation": {
            "backend": hosted.preparation.backend,
            "compilation_ns": hosted.preparation.compilation_ns,
            "compilation_cache_hit": hosted.preparation.compilation_cache_hit,
        },
        "compilation_cache": {
            "native_runtime": native_runtime.compilation_cache_info.__dict__
            if hasattr(native_runtime.compilation_cache_info, "__dict__")
            else {
                "hits": native_runtime.compilation_cache_info.hits,
                "misses": native_runtime.compilation_cache_info.misses,
                "current_entries": native_runtime.compilation_cache_info.current_entries,
                "max_entries": native_runtime.compilation_cache_info.max_entries,
            },
            "hosted_runtime": {
                "hits": hosted_runtime.compilation_cache_info.hits,
                "misses": hosted_runtime.compilation_cache_info.misses,
                "current_entries": hosted_runtime.compilation_cache_info.current_entries,
                "max_entries": hosted_runtime.compilation_cache_info.max_entries,
            },
        },
        "memory": {
            "process_peak_rss_before_kib": rss_before_kib,
            "process_peak_rss_after_kib": rss_after_kib,
            "process_peak_rss_delta_kib": max(0, rss_after_kib - rss_before_kib),
            "s3_per_cell_allocations": 0,
        },
        "native_results": native_benchmarks,
        "hosted_results": [hosted_benchmark],
        "notes": [
            "Native results use one loaded S3 shared object and one host call per generation.",
            "array('q') input/output storage is borrowed directly; copied bytes are measured as zero for native calls.",
            "Compiler phase timings are inclusive hooks inside the existing pipeline and may overlap.",
            "The hosted interpreter copies numeric slices into hosted IR cells and reports those bytes separately.",
            "No GUI or rendering source was available; rendering time is not measured.",
            "Historical Windows timings are not an A/B baseline for this Linux x86-64 host.",
        ],
    }

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path = arguments.output.with_suffix(".md")
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    native_runtime.close()
    hosted_runtime.close()
    print(f"Wrote {arguments.output} and {markdown_path}")
    for item in [*native_benchmarks, hosted_benchmark]:
        print(
            f"{item['backend']} {item['width']}x{item['height']}: "
            f"{item['sample_generation_latency']['median_ns_per_generation'] / 1_000_000:.3f} ms/generation"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
