#!/usr/bin/env python3
"""Build and compare the S3 5-point stencil with an independent C baseline."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "examples" / "compute" / "stencil5point.s3"
HOST_BENCHMARK = ROOT / "examples" / "compute" / "scientific_benchmark.c"
C_REFERENCE = ROOT / "examples" / "compute" / "scientific_stencil_reference.c"

sys.path.insert(0, os.fspath(ROOT))
from bootstrap.s3 import S3ComputeRuntime  # noqa: E402
from labs.tooling.standalone import build_native_package  # noqa: E402


GRIDS = ((64, 40), (128, 80), (256, 160))


def _run(command: list[str], *, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stderr or result.stdout}"
        )
    return result


def _fields(line: str) -> dict[str, str]:
    return dict(item.split("=", 1) for item in line.split()[1:])


def _summary(values: list[int]) -> dict[str, int]:
    median = int(statistics.median(values))
    return {
        "median": median,
        "minimum": min(values),
        "maximum": max(values),
        "median_absolute_deviation": int(
            statistics.median(abs(value - median) for value in values)
        ),
    }


def _sample_rows(stdout: str) -> tuple[dict[str, str], list[dict[str, str]], list[dict[str, str]], dict[str, str]]:
    lines = stdout.splitlines()
    session = _fields(next(line for line in lines if line.startswith("S3_SESSION ")))
    s3_rows = [_fields(line) for line in lines if line.startswith("S3_SAMPLE ")]
    c_rows = [_fields(line) for line in lines if line.startswith("C_SAMPLE ")]
    process = _fields(next(line for line in lines if line.startswith("S3_PROCESS ")))
    return session, s3_rows, c_rows, process


def _benchmark_grid(
    executable: Path,
    package: Path,
    width: int,
    height: int,
    generations: int,
    samples: int,
    warmups: int,
) -> dict[str, Any]:
    command = [
        os.fspath(executable),
        os.fspath(package),
        str(width),
        str(height),
        str(generations),
        str(samples),
        str(warmups),
    ]
    result = _run(command)
    session, s3_rows, c_rows, process = _sample_rows(result.stdout)
    if len(s3_rows) != samples or len(c_rows) != samples:
        raise RuntimeError(f"benchmark emitted an unexpected sample count for {width}x{height}")
    bytes_each = width * height * 8
    s3_wall = [int(row["wall_ns"]) for row in s3_rows]
    s3_kernel = [int(row["kernel_ns"]) for row in s3_rows]
    c_wall = [int(row["wall_ns"]) for row in c_rows]
    return {
        "width": width,
        "height": height,
        "cells": width * height,
        "generations_per_sample": generations,
        "samples": samples,
        "warmups": warmups,
        "input_bytes_per_reset": bytes_each,
        "output_bytes_per_copy": bytes_each,
        "session": {key: int(value) for key, value in session.items()},
        "process": {key: int(value) if value.isdigit() else value for key, value in process.items()},
        "s3_api": {
            "wall_ns": _summary(s3_wall),
            "wall_ns_per_generation": _summary([value // generations for value in s3_wall]),
            "kernel_ns": _summary(s3_kernel),
            "kernel_ns_per_generation": _summary([value // generations for value in s3_kernel]),
            "input_copy_ns": _summary([int(row["input_copy_ns"]) for row in s3_rows]),
            "output_copy_ns": _summary([int(row["output_copy_ns"]) for row in s3_rows]),
            "samples_detail": s3_rows,
        },
        "c_reference": {
            "wall_ns": _summary(c_wall),
            "wall_ns_per_generation": _summary([value // generations for value in c_wall]),
            "samples_detail": c_rows,
        },
        "sample_order": [row["order"] for row in s3_rows],
        "command": command,
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# S3 Compute V5 scientific stencil benchmark",
        "",
        f"- Base commit: `{report['base_main_sha']}`",
        f"- Host: {report['environment']['system']} {report['environment']['machine']}",
        f"- Python: `{report['environment']['python']}`",
        f"- C compiler: `{report['environment']['gcc_version']}`",
        f"- S3 optimization: O1; C reference flags: `{report['c_reference']['flags']}`",
        f"- Iterations: {report['generations_per_sample']}; samples: {report['samples']}; warmups: {report['warmups']}",
        "- Input domain: integers 0 through 255. Missing neighbors contribute zero. The mean `(sum + 2) / 5` rounds to nearest, ties up.",
        "- The C host API resets from an external i64 matrix for each sample, runs the prepared session, and copies the result out. The C baseline includes input and output copies.",
        "- Results report medians, min/max, and median absolute deviation. Small same-host measurements are workload-specific; no general speedup claim is made.",
        "",
        "## Build and package",
        "",
        f"- S3 prepare: {report['s3_build']['prepare']['compilation_ns']} ns compile, {report['s3_build']['prepare']['native_codegen_ns']} ns native code generation, {report['s3_build']['prepare']['native_build_ns']} ns native build, {report['s3_build']['prepare']['library_load_ns']} ns library load.",
        f"- Package build: {report['s3_build']['package']['build_ns']} ns; cache hit: {report['s3_build']['package']['compilation_cache_hit']}.",
        f"- S3 kernel library: {report['package_size']['library_bytes']} bytes; standalone loader: {report['package_size']['loader_bytes']} bytes; package directory total: {report['package_size']['package_bytes']} bytes; compressed archive: {report['package_size']['archive_bytes']} bytes.",
        f"- Host API shared library: {report['package_size']['host_api_bytes']} bytes; C benchmark executable: {report['package_size']['benchmark_executable_bytes']} bytes.",
        "",
        "## Results",
        "",
        "| Matrix | S3 API wall ns/generation | S3 kernel ns/generation | C reference wall ns/generation | S3/C wall ratio | Peak RSS |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["grids"]:
        s3 = row["s3_api"]["wall_ns_per_generation"]["median"]
        kernel = row["s3_api"]["kernel_ns_per_generation"]["median"]
        c = row["c_reference"]["wall_ns_per_generation"]["median"]
        rss = row["process"].get("peak_rss_bytes", 0)
        lines.append(
            f"| {row['width']}×{row['height']} | {s3} | {kernel} | {c} | {s3 / c:.3f} | {rss} B |"
        )
    lines.extend(
        [
            "",
            "## Limits and interpretation",
            "",
            "- Kernel compilation and native package creation run in the build environment. The C benchmark opens one verified package session per process and reuses it across the samples.",
            "- Session opening, package verification, library loading, API buffer copies, kernel execution, process peak RSS, and artifact sizes are recorded separately in the JSON report.",
            "- The S3 API run uses the existing 100,000,000 instruction limit per kernel invocation. No global limit was raised.",
            "- The C baseline is a straightforward scalar implementation compiled by GCC with `-O2`; it is a reference for these matrices, not a platform-wide performance claim.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/s3-compute-v5")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args()
    if args.generations <= 0 or args.samples <= 0 or args.warmups < 0:
        parser.error("generations and samples must be positive; warmups cannot be negative")

    gcc = shutil.which("gcc")
    if gcc is None:
        parser.error("GCC is required for the native host and C reference benchmark")
    gcc_version = _run([gcc, "--version"]).stdout.splitlines()[0]
    source = SOURCE_PATH.read_text(encoding="utf-8")
    runtime = S3ComputeRuntime(backend="native", optimization="O1")
    preparation = runtime.prepare_kernel(source, "stencil5point_step")
    preparation_metrics = preparation.preparation
    preparation.close()
    report: dict[str, Any] = {
        "schema": "s3-compute-v5-scientific-benchmark.v1",
        "base_main_sha": _run(["git", "rev-parse", "origin/main"]).stdout.strip(),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "system": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "gcc_version": gcc_version,
        },
        "kernel": "stencil5point",
        "domain": {"minimum": 0, "maximum": 255},
        "boundary": "one-cell zero halo; missing neighbors contribute zero",
        "integer_mean": {"formula": "(sum + 2) / 5", "rounding": "nearest, ties up"},
        "instruction_limit_per_invocation": runtime.max_instructions,
        "generations_per_sample": args.generations,
        "samples": args.samples,
        "warmups": args.warmups,
        "c_reference": {
            "implementation": "independent scalar C five-point stencil with reusable double buffers",
            "flags": "-std=c11 -O2 -DNDEBUG -Wall -Wextra -Werror",
        },
        "s3_build": {"prepare": {
            "compilation_ns": preparation_metrics.compilation_ns,
            "compilation_cache_hit": preparation_metrics.compilation_cache_hit,
            "native_codegen_ns": preparation_metrics.native_codegen_ns,
            "native_build_ns": preparation_metrics.native_build_ns,
            "library_load_ns": preparation_metrics.library_load_ns,
        }},
        "commands": [],
        "grids": [],
        "performance_claim": "No general speedup claim; sample is workload-specific.",
    }

    with tempfile.TemporaryDirectory(prefix="s3-v5-stencil-") as temporary:
        temporary_path = Path(temporary)
        build = build_native_package(
            kernel="stencil5point",
            source=source,
            symbol="stencil5point_step",
            destination=temporary_path / "package" / "stencil5point",
            runtime=runtime,
        )
        api_library = temporary_path / "libs3compute_host.so"
        api_build = _run([
            sys.executable,
            os.fspath(ROOT / "tools/build_compute_host_api.py"),
            "--output",
            os.fspath(api_library),
        ])
        executable = temporary_path / "scientific-benchmark"
        c_flags = ["-std=c11", "-O2", "-DNDEBUG", "-Wall", "-Wextra", "-Werror"]
        compile_command = [
            gcc,
            *c_flags,
            "-I", os.fspath(ROOT / "bootstrap/s3"),
            "-I", os.fspath(ROOT / "examples/compute"),
            os.fspath(HOST_BENCHMARK),
            os.fspath(C_REFERENCE),
            "-L", os.fspath(temporary_path),
            "-ls3compute_host",
            "-Wl,-z,relro,-z,now",
            "-Wl,-rpath,$ORIGIN",
            "-o", os.fspath(executable),
        ]
        c_build_started = time.perf_counter_ns()
        _run(compile_command)
        c_build_ns = time.perf_counter_ns() - c_build_started
        report["s3_build"]["package"] = {
            "build_ns": build.build_ns,
            "compilation_cache_hit": build.compilation_cache_hit,
            "kernel_sha256": build.source_sha256,
            "library_sha256": build.library_sha256,
            "loader_sha256": build.loader_sha256,
        }
        report["package_size"] = {
            "library_bytes": build.library_bytes,
            "loader_bytes": build.loader_bytes,
            "package_bytes": build.package_bytes,
            "archive_bytes": build.archive_bytes,
            "host_api_bytes": api_library.stat().st_size,
            "benchmark_executable_bytes": executable.stat().st_size,
        }
        report["native_host_api_build"] = {"command": api_build.args, "stdout": api_build.stdout.strip()}
        report["c_reference"]["build_ns"] = c_build_ns
        report["commands"].append({"c_benchmark_compile": compile_command})
        report["commands"].append({"c_reference_compile_flags": c_flags})
        for width, height in GRIDS:
            row = _benchmark_grid(
                executable,
                build.package_dir,
                width,
                height,
                args.generations,
                args.samples,
                args.warmups,
            )
            report["commands"].append({"grid": f"{width}x{height}", "command": row.pop("command")})
            report["grids"].append(row)
    runtime.close()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "scientific-stencil-benchmark.json"
    markdown_path = output_dir / "scientific-stencil-benchmark.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    print(markdown_path)
    print(json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
