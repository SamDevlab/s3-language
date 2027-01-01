#!/usr/bin/env python3
"""Measure V2 kernels and A/B compare Conway/HighLife V1 and Toolkit paths."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from array import array
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bootstrap.s3 import S3ComputeRuntime
from examples.compute.cellular_automata_toolkit import create_cellular_toolkit


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "stdev": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def _measure_v1(handle, width: int, height: int, initial: list[int], iterations: int) -> dict[str, object]:
    current = array("q", initial)
    next_state = array("q", [0]) * len(initial)
    elapsed_ns = 0
    kernel_ns = 0
    started = time.perf_counter_ns()
    for _ in range(iterations):
        result = handle.execute(current, width, height, next_state)
        elapsed_ns += result.elapsed_ns
        kernel_ns += result.kernel_ns
        current, next_state = next_state, current
    wall_ns = time.perf_counter_ns() - started
    return {
        "wall_ns": wall_ns,
        "elapsed_ns": elapsed_ns,
        "kernel_ns": kernel_ns,
        "state": list(current),
    }


def _measure_toolkit(kernel, initial: list[int], iterations: int) -> dict[str, object]:
    kernel.reset(initial)
    elapsed_ns = 0
    kernel_ns = 0
    started = time.perf_counter_ns()
    for _ in range(iterations):
        result = kernel.step()
        elapsed_ns += result.elapsed_ns
        kernel_ns += result.kernel_ns
    wall_ns = time.perf_counter_ns() - started
    return {
        "wall_ns": wall_ns,
        "elapsed_ns": elapsed_ns,
        "kernel_ns": kernel_ns,
        "state": list(kernel.snapshot()),
    }


def _execution_report(runs: list[dict[str, object]], iterations: int) -> dict[str, object]:
    return {
        "sample_count": len(runs),
        "iterations_per_sample": iterations,
        "wall_ns_per_generation": _summary(
            [float(run["wall_ns"]) / iterations for run in runs]
        ),
        "handle_elapsed_ns_per_generation": _summary(
            [float(run["elapsed_ns"]) / iterations for run in runs]
        ),
        "kernel_ns_per_generation": _summary(
            [float(run["kernel_ns"]) / iterations for run in runs]
        ),
    }


def _prepare(toolkit, name: str, width: int, height: int, state: list[int]):
    started = time.perf_counter_ns()
    kernel = toolkit.prepare(name, width, height, state)
    wall_ns = time.perf_counter_ns() - started
    phases = kernel.preparation
    return kernel, {
        "wall_ns": wall_ns,
        "compilation_ns": phases.compilation_ns,
        "compilation_cache_hit": phases.compilation_cache_hit,
        "native_codegen_ns": phases.native_codegen_ns,
        "native_build_ns": phases.native_build_ns,
        "library_load_ns": phases.library_load_ns,
    }


def _measure_pair(
    toolkit,
    runtime: S3ComputeRuntime,
    *,
    name: str,
    symbol: str,
    width: int,
    height: int,
    initial: list[int],
    warmups: int,
    samples: int,
    iterations: int,
) -> dict[str, object]:
    source = toolkit.definition(name).source
    started = time.perf_counter_ns()
    v1_handle = runtime.prepare_kernel(source, symbol)
    v1_wall_prepare = time.perf_counter_ns() - started
    v1_preparation = v1_handle.preparation
    v2_kernel, v2_preparation = _prepare(toolkit, name, width, height, initial)

    def run_v1() -> dict[str, object]:
        return _measure_v1(v1_handle, width, height, initial, iterations)

    def run_v2() -> dict[str, object]:
        return _measure_toolkit(v2_kernel, initial, iterations)

    for _ in range(warmups):
        v1_result = run_v1()
        v2_result = run_v2()
        assert v1_result["state"] == v2_result["state"]

    v1_runs: list[dict[str, object]] = []
    v2_runs: list[dict[str, object]] = []
    for index in range(samples):
        paths = ((run_v1, v1_runs), (run_v2, v2_runs))
        if index % 2:
            paths = tuple(reversed(paths))
        for runner, collected in paths:
            result = runner()
            collected.append(result)
        assert v1_runs[-1]["state"] == v2_runs[-1]["state"]

    v1_wall_median = statistics.median(
        [float(run["wall_ns"]) / iterations for run in v1_runs]
    )
    v2_wall_median = statistics.median(
        [float(run["wall_ns"]) / iterations for run in v2_runs]
    )
    return {
        "kernel": name,
        "width": width,
        "height": height,
        "state_parity": True,
        "v1_direct_preparation": {
            "wall_ns": v1_wall_prepare,
            "compilation_ns": v1_preparation.compilation_ns,
            "compilation_cache_hit": v1_preparation.compilation_cache_hit,
            "native_codegen_ns": v1_preparation.native_codegen_ns,
            "native_build_ns": v1_preparation.native_build_ns,
            "library_load_ns": v1_preparation.library_load_ns,
        },
        "v2_toolkit_preparation": v2_preparation,
        "paths": {
            "v1_direct": _execution_report(v1_runs, iterations),
            "v2_toolkit": _execution_report(v2_runs, iterations),
        },
        "toolkit_to_direct_wall_median_ratio": v2_wall_median / v1_wall_median,
        "managed_buffer_bytes": v2_kernel.buffer_bytes,
    }


def _measure_new_kernel(
    toolkit,
    *,
    name: str,
    width: int,
    height: int,
    initial: list[int],
    warmups: int,
    samples: int,
    iterations: int,
) -> dict[str, object]:
    kernel, preparation = _prepare(toolkit, name, width, height, initial)
    for _ in range(warmups):
        _measure_toolkit(kernel, initial, iterations)
    runs = [
        _measure_toolkit(kernel, initial, iterations)
        for _ in range(samples)
    ]
    return {
        "kernel": name,
        "backend": kernel.backend,
        "width": width,
        "height": height,
        "preparation": preparation,
        "execution": _execution_report(runs, iterations),
        "managed_buffer_bytes": kernel.buffer_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--line-width", type=int, default=4096)
    parser.add_argument("--grid-width", type=int, default=64)
    parser.add_argument("--grid-height", type=int, default=40)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "s3-compute-v2" / "cloud-benchmark.json",
    )
    args = parser.parse_args()
    if args.samples <= 0 or args.warmups < 0 or args.iterations <= 0:
        parser.error("samples and iterations must be positive; warmups must be non-negative")
    if args.line_width <= 0 or args.grid_width <= 0 or args.grid_height <= 0:
        parser.error("all dimensions must be positive")
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        parser.error("the reproducible native benchmark requires Linux x86-64")

    runtime = S3ComputeRuntime(backend="native", optimization="O1")
    toolkit = create_cellular_toolkit(runtime=runtime)
    grid_width, grid_height = args.grid_width, args.grid_height
    grid_size = grid_width * grid_height
    grid_seed = [int((index * 37 + 13) % 17 < 6) for index in range(grid_size)]
    line_seed = [int(index == args.line_width // 2) for index in range(args.line_width)]
    ternary_seed = [(index * 5 + 1) % 3 for index in range(grid_size)]
    try:
        ab_results = [
            _measure_pair(
                toolkit,
                runtime,
                name=name,
                symbol=symbol,
                width=grid_width,
                height=grid_height,
                initial=grid_seed,
                warmups=args.warmups,
                samples=args.samples,
                iterations=args.iterations,
            )
            for name, symbol in (("conway", "conway_step"), ("highlife", "highlife_step"))
        ]
        new_results = [
            _measure_new_kernel(
                toolkit,
                name=name,
                width=width,
                height=height,
                initial=initial,
                warmups=args.warmups,
                samples=args.samples,
                iterations=args.iterations,
            )
            for name, width, height, initial in (
                ("rule30", args.line_width, 1, line_seed),
                ("rule110", args.line_width, 1, line_seed),
                ("cyclic_ternary", grid_width, grid_height, ternary_seed),
            )
        ]
        gcc = subprocess.run(
            ["gcc", "--version"], capture_output=True, text=True, check=True
        ).stdout.splitlines()[0]
        report = {
            "schema": "s3-compute-v2-benchmark.v1",
            "generated_at": datetime.now(UTC).isoformat(),
            "host": {
                "os": platform.platform(),
                "architecture": platform.machine(),
                "python": platform.python_version(),
                "gcc": gcc,
            },
            "configuration": {
                "backend": "native",
                "optimization": "O1",
                "samples": args.samples,
                "warmups": args.warmups,
                "iterations_per_sample": args.iterations,
                "historical_v1_benchmarks_repeated": False,
            },
            "conway_highlife_ab": ab_results,
            "new_kernels": new_results,
            "memory": {
                "peak_rss_kib_process_high_water": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "scope": "process high-water mark; managed buffer bytes are reported per kernel",
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        toolkit.close()
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
