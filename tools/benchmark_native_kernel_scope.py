"""Measure equivalent native kernels in-process behind one C ABI."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from bootstrap.s3.backends.x86_64 import (
    InstructionBudgetMode,
    NativeToolchain,
    generate_ffi_assembly,
)
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source


X, Y, Z = 1.125, -2.5, 3.25
DEFAULT_KERNEL_ID = "geometry.point-radius-reduction.native-kernel.v1"
DEFAULT_ITERATIONS = 1_000
DEFAULT_WARMUPS = 3
DEFAULT_SAMPLES = 21
MAX_INSTRUCTIONS = 100_000_000
BOOTSTRAP_SEED = 1401
BOOTSTRAP_REPLICATES = 5_000
MATERIALITY = 0.05

S3_SOURCE = """\
export fn kernel(x: f64, y: f64, z: f64, iterations: i64) -> f64:
    mut iteration: i64 = 0
    mut total: f64 = 0.0
    while iteration < iterations:
        total = total + x * x + y * y + z * z
        iteration = iteration + 1
    return total
fn main() -> i64:
    return 0
"""

C_SOURCE = """\
#include <stdint.h>
double kernel(double x, double y, double z, int64_t iterations) {
    int64_t iteration = 0;
    double total = 0.0;
    while (iteration < iterations) {
        total = total + x * x + y * y + z * z;
        iteration = iteration + 1;
    }
    return total;
}
"""

RUST_SOURCE = """\
#[no_mangle]
pub extern "C" fn kernel(x: f64, y: f64, z: f64, iterations: i64) -> f64 {
    let mut iteration: i64 = 0;
    let mut total: f64 = 0.0;
    while iteration < iterations {
        total = total + x * x + y * y + z * z;
        iteration = iteration + 1;
    }
    total
}
"""

ZIG_SOURCE = """\
export fn kernel(x: f64, y: f64, z: f64, iterations: i64) f64 {
    var iteration: i64 = 0;
    var total: f64 = 0.0;
    while (iteration < iterations) : (iteration += 1) {
        total = total + x * x + y * y + z * z;
    }
    return total;
}
"""


@dataclass(frozen=True, slots=True)
class NativeKernelSpec:
    benchmark_id: str
    category: str
    signature: str  # "f64_xyz_i64_to_f64" | "i64_to_i64" | "i64_to_f64"
    dataset: dict[str, object]
    kernel_description: str
    s3_source: str
    c_source: str
    rust_source: str
    zig_source: str
    expected_fn: Callable[[int], int | float]


def expected_result(iterations: int) -> float:
    total = 0.0
    contribution = X * X + Y * Y + Z * Z
    for _ in range(iterations):
        total = total + contribution
    return total


def _expected_array_sum_tryte(iterations: int) -> int:
    return (10 + 20 + 30 - 15 + 25 + 12) * iterations


def _expected_array_copy_tryte(iterations: int) -> int:
    return (1 + 2 + 3 + 4 + 5) * iterations


def _expected_scalar_branch_i64(iterations: int) -> int:
    acc = 0
    state = 0
    for _ in range(iterations):
        if state == 0:
            acc += 3
            state = 1
        elif state == 1:
            acc += 7
            state = 2
        else:
            acc -= 2
            state = 0
    return acc


def _expected_similarity_distance_f64(iterations: int) -> float:
    left = (-1.0, -0.5, 0.5, 1.0, -1.0, -0.5, 0.5, 1.0)
    right = (-0.5, 0.0, 1.0, 1.5, -0.5, 0.0, 1.0, 1.5)
    total = 0.0
    for _ in range(iterations):
        for a, b in zip(left, right, strict=True):
            delta = a - b
            total = total + delta * delta + a * b
    return total


def _expected_statistics_variance_f64(iterations: int) -> float:
    values = (-1.0, -0.5, 0.5, 1.0, -0.75, -0.25, 0.25, 0.75)
    total = 0.0
    for _ in range(iterations):
        s = 0.0
        for value in values:
            s = s + value
        mean = s / 8.0
        sq = 0.0
        for value in values:
            d = value - mean
            sq = sq + d * d
        total = total + sq / 8.0
    return total


NATIVE_KERNELS: dict[str, NativeKernelSpec] = {
    DEFAULT_KERNEL_ID: NativeKernelSpec(
        benchmark_id=DEFAULT_KERNEL_ID,
        category="geometry",
        signature="f64_xyz_i64_to_f64",
        dataset={"identity": "one immutable point (1.125,-2.5,3.25)", "point_count": 1},
        kernel_description="repeat squared-radius accumulation in the same left-to-right order",
        s3_source=S3_SOURCE,
        c_source=C_SOURCE,
        rust_source=RUST_SOURCE,
        zig_source=ZIG_SOURCE,
        expected_fn=expected_result,
    ),
    "runtime.array.sum.tryte.native-kernel.v1": NativeKernelSpec(
        benchmark_id="runtime.array.sum.tryte.native-kernel.v1",
        category="runtime-tryte",
        signature="i64_to_i64",
        dataset={"identity": "fixed 6-element tryte array [10,20,30,-15,25,12]", "element_count": 6},
        kernel_description="checked tryte array sum widened to i64 across iterations",
        s3_source="""\
export fn kernel(iterations: i64) -> i64:
    values: tryte[6] = [10, 20, 30, -15, 25, 12]
    mut iteration: i64 = 0
    mut total: i64 = 0
    while iteration < iterations:
        mut idx: tryte = 0
        mut partial: tryte = 0
        while idx < 6:
            partial = partial + values[idx]
            idx = idx + 1
        total = total + to_i64(partial)
        iteration = iteration + 1
    return total
fn main() -> i64:
    return 0
""",
        c_source="""\
#include <stdint.h>
int64_t kernel(int64_t iterations) {
    const int16_t values[6] = {10, 20, 30, -15, 25, 12};
    int64_t iteration = 0;
    int64_t total = 0;
    while (iteration < iterations) {
        int16_t partial = 0;
        for (int idx = 0; idx < 6; ++idx) {
            partial = (int16_t)(partial + values[idx]);
        }
        total += (int64_t)partial;
        iteration += 1;
    }
    return total;
}
""",
        rust_source="""\
#[no_mangle]
pub extern "C" fn kernel(iterations: i64) -> i64 {
    let values: [i16; 6] = [10, 20, 30, -15, 25, 12];
    let mut iteration: i64 = 0;
    let mut total: i64 = 0;
    while iteration < iterations {
        let mut idx: usize = 0;
        let mut partial: i16 = 0;
        while idx < 6 {
            partial = partial + values[idx];
            idx += 1;
        }
        total += partial as i64;
        iteration += 1;
    }
    total
}
""",
        zig_source="""\
export fn kernel(iterations: i64) i64 {
    const values = [_]i16{ 10, 20, 30, -15, 25, 12 };
    var iteration: i64 = 0;
    var total: i64 = 0;
    while (iteration < iterations) : (iteration += 1) {
        var partial: i16 = 0;
        for (values) |value| {
            partial += value;
        }
        total += @as(i64, partial);
    }
    return total;
}
""",
        expected_fn=_expected_array_sum_tryte,
    ),
    "runtime.array.copy.tryte.native-kernel.v1": NativeKernelSpec(
        benchmark_id="runtime.array.copy.tryte.native-kernel.v1",
        category="runtime-tryte",
        signature="i64_to_i64",
        dataset={"identity": "fixed 5-element tryte array [1,2,3,4,5]", "element_count": 5},
        kernel_description="element-wise tryte array copy and reduction across iterations",
        s3_source="""\
export fn kernel(iterations: i64) -> i64:
    src: tryte[5] = [1, 2, 3, 4, 5]
    mut dst: tryte[5] = [0, 0, 0, 0, 0]
    mut iteration: i64 = 0
    mut total: i64 = 0
    while iteration < iterations:
        mut idx: tryte = 0
        while idx < 5:
            dst[idx] = src[idx]
            idx = idx + 1
        mut partial: tryte = 0
        idx = 0
        while idx < 5:
            partial = partial + dst[idx]
            idx = idx + 1
        total = total + to_i64(partial)
        iteration = iteration + 1
    return total
fn main() -> i64:
    return 0
""",
        c_source="""\
#include <stdint.h>
int64_t kernel(int64_t iterations) {
    const int16_t src[5] = {1, 2, 3, 4, 5};
    int16_t dst[5] = {0, 0, 0, 0, 0};
    int64_t iteration = 0;
    int64_t total = 0;
    while (iteration < iterations) {
        for (int idx = 0; idx < 5; ++idx) {
            dst[idx] = src[idx];
        }
        int16_t partial = 0;
        for (int idx = 0; idx < 5; ++idx) {
            partial = (int16_t)(partial + dst[idx]);
        }
        total += (int64_t)partial;
        iteration += 1;
    }
    return total;
}
""",
        rust_source="""\
#[no_mangle]
pub extern "C" fn kernel(iterations: i64) -> i64 {
    let src: [i16; 5] = [1, 2, 3, 4, 5];
    let mut dst: [i16; 5] = [0; 5];
    let mut iteration: i64 = 0;
    let mut total: i64 = 0;
    while iteration < iterations {
        let mut idx: usize = 0;
        while idx < 5 {
            dst[idx] = src[idx];
            idx += 1;
        }
        let mut partial: i16 = 0;
        idx = 0;
        while idx < 5 {
            partial = partial + dst[idx];
            idx += 1;
        }
        total += partial as i64;
        iteration += 1;
    }
    total
}
""",
        zig_source="""\
export fn kernel(iterations: i64) i64 {
    const src = [_]i16{ 1, 2, 3, 4, 5 };
    var dst = [_]i16{ 0, 0, 0, 0, 0 };
    var iteration: i64 = 0;
    var total: i64 = 0;
    while (iteration < iterations) : (iteration += 1) {
        var idx: usize = 0;
        while (idx < 5) : (idx += 1) {
            dst[idx] = src[idx];
        }
        var partial: i16 = 0;
        idx = 0;
        while (idx < 5) : (idx += 1) {
            partial += dst[idx];
        }
        total += @as(i64, partial);
    }
    return total;
}
""",
        expected_fn=_expected_array_copy_tryte,
    ),
    "runtime.scalar.branch.i64.native-kernel.v1": NativeKernelSpec(
        benchmark_id="runtime.scalar.branch.i64.native-kernel.v1",
        category="runtime-i64",
        signature="i64_to_i64",
        dataset={"identity": "3-state integer accumulator (+3, +7, -2)", "state_count": 3},
        kernel_description="checked i64 accumulation across a 3-state if/elif/else branch machine",
        s3_source="""\
export fn kernel(iterations: i64) -> i64:
    mut iteration: i64 = 0
    mut acc: i64 = 0
    mut state: i64 = 0
    while iteration < iterations:
        if state == 0:
            acc = acc + 3
            state = 1
        elif state == 1:
            acc = acc + 7
            state = 2
        else:
            acc = acc - 2
            state = 0
        iteration = iteration + 1
    return acc
fn main() -> i64:
    return 0
""",
        c_source="""\
#include <stdint.h>
int64_t kernel(int64_t iterations) {
    int64_t iteration = 0;
    int64_t acc = 0;
    int64_t state = 0;
    while (iteration < iterations) {
        if (state == 0) {
            acc = acc + 3;
            state = 1;
        } else if (state == 1) {
            acc = acc + 7;
            state = 2;
        } else {
            acc = acc - 2;
            state = 0;
        }
        iteration = iteration + 1;
    }
    return acc;
}
""",
        rust_source="""\
#[no_mangle]
pub extern "C" fn kernel(iterations: i64) -> i64 {
    let mut iteration: i64 = 0;
    let mut acc: i64 = 0;
    let mut state: i64 = 0;
    while iteration < iterations {
        if state == 0 {
            acc = acc + 3;
            state = 1;
        } else if state == 1 {
            acc = acc + 7;
            state = 2;
        } else {
            acc = acc - 2;
            state = 0;
        }
        iteration = iteration + 1;
    }
    acc
}
""",
        zig_source="""\
export fn kernel(iterations: i64) i64 {
    var iteration: i64 = 0;
    var acc: i64 = 0;
    var state: i64 = 0;
    while (iteration < iterations) : (iteration += 1) {
        if (state == 0) {
            acc += 3;
            state = 1;
        } else if (state == 1) {
            acc += 7;
            state = 2;
        } else {
            acc -= 2;
            state = 0;
        }
    }
    return acc;
}
""",
        expected_fn=_expected_scalar_branch_i64,
    ),
    "science.similarity-distance.native-kernel.v1": NativeKernelSpec(
        benchmark_id="science.similarity-distance.native-kernel.v1",
        category="scientific-f64",
        signature="i64_to_f64",
        dataset={"identity": "8-element dyadic f64 vector pair", "vector_length": 8},
        kernel_description="left-to-right squared distance and dot product over an 8-element f64 pair",
        s3_source="""\
export fn kernel(iterations: i64) -> f64:
    left: f64[8] = [-1.0, -0.5, 0.5, 1.0, -1.0, -0.5, 0.5, 1.0]
    right: f64[8] = [-0.5, 0.0, 1.0, 1.5, -0.5, 0.0, 1.0, 1.5]
    mut iteration: i64 = 0
    mut total: f64 = 0.0
    while iteration < iterations:
        mut idx: tryte = 0
        while idx < 8:
            delta: f64 = left[idx] - right[idx]
            total = total + delta * delta + left[idx] * right[idx]
            idx = idx + 1
        iteration = iteration + 1
    return total
fn main() -> i64:
    return 0
""",
        c_source="""\
#include <stdint.h>
double kernel(int64_t iterations) {
    const double left[8] = {-1.0, -0.5, 0.5, 1.0, -1.0, -0.5, 0.5, 1.0};
    const double right[8] = {-0.5, 0.0, 1.0, 1.5, -0.5, 0.0, 1.0, 1.5};
    int64_t iteration = 0;
    double total = 0.0;
    while (iteration < iterations) {
        for (int idx = 0; idx < 8; ++idx) {
            double delta = left[idx] - right[idx];
            total = total + delta * delta + left[idx] * right[idx];
        }
        iteration += 1;
    }
    return total;
}
""",
        rust_source="""\
#[no_mangle]
pub extern "C" fn kernel(iterations: i64) -> f64 {
    let left: [f64; 8] = [-1.0, -0.5, 0.5, 1.0, -1.0, -0.5, 0.5, 1.0];
    let right: [f64; 8] = [-0.5, 0.0, 1.0, 1.5, -0.5, 0.0, 1.0, 1.5];
    let mut iteration: i64 = 0;
    let mut total: f64 = 0.0;
    while iteration < iterations {
        let mut idx: usize = 0;
        while idx < 8 {
            let delta = left[idx] - right[idx];
            total = total + delta * delta + left[idx] * right[idx];
            idx += 1;
        }
        iteration += 1;
    }
    total
}
""",
        zig_source="""\
export fn kernel(iterations: i64) f64 {
    const left = [_]f64{ -1.0, -0.5, 0.5, 1.0, -1.0, -0.5, 0.5, 1.0 };
    const right = [_]f64{ -0.5, 0.0, 1.0, 1.5, -0.5, 0.0, 1.0, 1.5 };
    var iteration: i64 = 0;
    var total: f64 = 0.0;
    while (iteration < iterations) : (iteration += 1) {
        var idx: usize = 0;
        while (idx < 8) : (idx += 1) {
            const delta = left[idx] - right[idx];
            total = total + delta * delta + left[idx] * right[idx];
        }
    }
    return total;
}
""",
        expected_fn=_expected_similarity_distance_f64,
    ),
    "science.statistics-variance.native-kernel.v1": NativeKernelSpec(
        benchmark_id="science.statistics-variance.native-kernel.v1",
        category="scientific-f64",
        signature="i64_to_f64",
        dataset={"identity": "8-element centered dyadic f64 vector", "vector_length": 8},
        kernel_description="two-pass mean and population variance accumulation over 8 f64 elements",
        s3_source="""\
export fn kernel(iterations: i64) -> f64:
    values: f64[8] = [-1.0, -0.5, 0.5, 1.0, -0.75, -0.25, 0.25, 0.75]
    mut iteration: i64 = 0
    mut total: f64 = 0.0
    while iteration < iterations:
        mut sum: f64 = 0.0
        mut idx: tryte = 0
        while idx < 8:
            sum = sum + values[idx]
            idx = idx + 1
        mean: f64 = sum / 8.0
        mut sq: f64 = 0.0
        idx = 0
        while idx < 8:
            delta: f64 = values[idx] - mean
            sq = sq + delta * delta
            idx = idx + 1
        total = total + sq / 8.0
        iteration = iteration + 1
    return total
fn main() -> i64:
    return 0
""",
        c_source="""\
#include <stdint.h>
double kernel(int64_t iterations) {
    const double values[8] = {-1.0, -0.5, 0.5, 1.0, -0.75, -0.25, 0.25, 0.75};
    int64_t iteration = 0;
    double total = 0.0;
    while (iteration < iterations) {
        double sum = 0.0;
        for (int idx = 0; idx < 8; ++idx) {
            sum = sum + values[idx];
        }
        double mean = sum / 8.0;
        double sq = 0.0;
        for (int idx = 0; idx < 8; ++idx) {
            double delta = values[idx] - mean;
            sq = sq + delta * delta;
        }
        total = total + sq / 8.0;
        iteration += 1;
    }
    return total;
}
""",
        rust_source="""\
#[no_mangle]
pub extern "C" fn kernel(iterations: i64) -> f64 {
    let values: [f64; 8] = [-1.0, -0.5, 0.5, 1.0, -0.75, -0.25, 0.25, 0.75];
    let mut iteration: i64 = 0;
    let mut total: f64 = 0.0;
    while iteration < iterations {
        let mut sum: f64 = 0.0;
        let mut idx: usize = 0;
        while idx < 8 {
            sum = sum + values[idx];
            idx += 1;
        }
        let mean = sum / 8.0;
        let mut sq: f64 = 0.0;
        idx = 0;
        while idx < 8 {
            let delta = values[idx] - mean;
            sq = sq + delta * delta;
            idx += 1;
        }
        total = total + sq / 8.0;
        iteration += 1;
    }
    total
}
""",
        zig_source="""\
export fn kernel(iterations: i64) f64 {
    const values = [_]f64{ -1.0, -0.5, 0.5, 1.0, -0.75, -0.25, 0.25, 0.75 };
    var iteration: i64 = 0;
    var total: f64 = 0.0;
    while (iteration < iterations) : (iteration += 1) {
        var sum: f64 = 0.0;
        for (values) |value| {
            sum = sum + value;
        }
        const mean = sum / 8.0;
        var sq: f64 = 0.0;
        for (values) |value| {
            const delta = value - mean;
            sq = sq + delta * delta;
        }
        total = total + sq / 8.0;
    }
    return total;
}
""",
        expected_fn=_expected_statistics_variance_f64,
    ),
}


def get_kernel_spec(kernel_id: str) -> NativeKernelSpec:
    if kernel_id not in NATIVE_KERNELS:
        available = ", ".join(sorted(NATIVE_KERNELS))
        raise KeyError(f"unknown native kernel {kernel_id!r}; expected one of: {available}")
    return NATIVE_KERNELS[kernel_id]


def _safe_dir_name(benchmark_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", benchmark_id).strip("-")


def _kernel_symbol(implementation: str) -> str:
    """The exported name the built artifact actually carries."""
    return "kernel"


def summarize(samples: list[int]) -> dict[str, float | int]:
    if len(samples) < 3 or any(value <= 0 for value in samples):
        raise ValueError("at least three positive timing samples are required")
    ordered = sorted(samples)
    mean = statistics.fmean(ordered)
    return {
        "sample_count": len(ordered),
        "median_ns": statistics.median(ordered),
        "p95_ns": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "coefficient_of_variation": statistics.stdev(ordered) / mean if mean else 0.0,
        "minimum_ns": ordered[0],
        "maximum_ns": ordered[-1],
    }


def classify_paired_speedup(
    reference_samples: list[int],
    candidate_samples: list[int],
    *,
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, object]:
    if len(reference_samples) != len(candidate_samples) or len(reference_samples) < 3:
        raise ValueError("paired samples must have the same length and contain at least three pairs")
    ratios = [reference / candidate for reference, candidate in zip(reference_samples, candidate_samples, strict=True)]
    point = statistics.median(ratios)
    randomizer = random.Random(seed)
    medians = sorted(
        statistics.median(randomizer.choices(ratios, k=len(ratios)))
        for _ in range(replicates)
    )
    low = medians[math.floor(0.025 * replicates)]
    high = medians[min(replicates - 1, math.ceil(0.975 * replicates) - 1)]
    if low > 1.0 + MATERIALITY:
        classification = "IMPROVEMENT"
    elif high < 1.0 - MATERIALITY:
        classification = "REGRESSION"
    elif low >= 1.0 - MATERIALITY and high <= 1.0 + MATERIALITY:
        classification = "NEUTRAL"
    else:
        classification = "INDETERMINATE"
    return {
        "speedup_reference_over_candidate_median": point,
        "paired_bootstrap_95_percent_interval": [low, high],
        "materiality_threshold_percent": MATERIALITY * 100,
        "classification": classification,
        "bootstrap_seed": seed,
        "bootstrap_replicates": replicates,
    }


def _run(arguments: list[str], *, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        arguments,
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    )


def _git_revision_and_clean_tree() -> str:
    revision = _run(["git", "rev-parse", "HEAD"]).stdout.strip()
    status = _run(["git", "status", "--porcelain"]).stdout
    if status:
        raise RuntimeError("benchmark requires a clean, frozen source worktree")
    return revision


def _compiler_version(command: str, args: tuple[str, ...]) -> str:
    result = _run([command, *args])
    return (result.stdout.strip() or result.stderr.strip()).splitlines()[0]


def _section_sizes(path: Path) -> dict[str, int]:
    result = _run(["size", "-A", str(path)])
    sections: dict[str, int] = {}
    for line in result.stdout.splitlines():
        columns = line.split()
        if len(columns) >= 2 and columns[0].startswith("."):
            try:
                sections[columns[0]] = int(columns[1])
            except ValueError:
                continue
    return sections


def _bind_signature(function, signature: str) -> None:
    if signature == "f64_xyz_i64_to_f64":
        function.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int64]
        function.restype = ctypes.c_double
    elif signature == "i64_to_i64":
        function.argtypes = [ctypes.c_int64]
        function.restype = ctypes.c_int64
    elif signature == "i64_to_f64":
        function.argtypes = [ctypes.c_int64]
        function.restype = ctypes.c_double
    else:
        raise ValueError(f"unsupported kernel signature: {signature!r}")


def _measure(function, signature: str, iterations: int) -> tuple[int, int | float]:
    started = time.perf_counter_ns()
    if signature == "f64_xyz_i64_to_f64":
        result = float(function(X, Y, Z, iterations))
    elif signature == "i64_to_i64":
        result = int(function(iterations))
    elif signature == "i64_to_f64":
        result = float(function(iterations))
    else:
        raise ValueError(f"unsupported kernel signature: {signature!r}")
    return time.perf_counter_ns() - started, result


def _measure_single_kernel(
    spec: NativeKernelSpec,
    output: Path,
    *,
    revision: str,
    cc: str,
    rustc: str,
    zig: str | None,
    iterations: int,
    warmups: int,
    samples: int,
) -> dict[str, object]:
    started_at_utc = datetime.now(timezone.utc).isoformat()
    output.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}
    build_metadata: dict[str, object] = {}
    expected = spec.expected_fn(iterations)

    s3_path = output / "libs3_kernel.so"
    s3_assembly = output / "s3_kernel.s"
    started = time.perf_counter_ns()
    s3_compilation = compile_source(spec.s3_source, optimization=OptimizationLevel.O1)
    _, s3_ordinary_assembly = s3_compilation.require_ordinary_artifacts()
    s3_native_assembly = generate_ffi_assembly(
        s3_ordinary_assembly,
        max_instructions=MAX_INSTRUCTIONS,
        selective_hp_cost_model=True,
        instruction_budget_mode=InstructionBudgetMode.LOOP_HYBRID,
    )
    s3_toolchain = NativeToolchain.detect()
    s3_toolchain.build_shared(s3_native_assembly, s3_path, keep_assembly=s3_assembly)
    build_metadata["s3"] = {
        "build_duration_ns": time.perf_counter_ns() - started,
        "compiler": s3_toolchain.compiler,
        "compiler_version": _compiler_version(s3_toolchain.compiler, ("--version",)),
        "s3_compiler": "Python reference compiler",
        "optimization": OptimizationLevel.O1.value,
        "source_sha256": hashlib.sha256(spec.s3_source.encode()).hexdigest(),
        "source_bytes": len(spec.s3_source.encode()),
        "assembly_bytes": s3_assembly.stat().st_size,
        "max_instructions": MAX_INSTRUCTIONS,
        "flags": [
            OptimizationLevel.O1.value,
            "selective_hp_cost_model=True",
            "instruction_budget_mode=LOOP_HYBRID",
            "x86-64 FFI shared-library mode",
        ],
    }
    artifacts["s3"] = s3_path

    c_source = output / "kernel.c"
    c_source.write_text(spec.c_source, encoding="utf-8", newline="\n")
    c_path = output / "libc_kernel.so"
    c_flags = ["-O1", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-shared"]
    started = time.perf_counter_ns()
    _run([cc, *c_flags, str(c_source), "-o", str(c_path)])
    build_metadata["c"] = {
        "build_duration_ns": time.perf_counter_ns() - started,
        "compiler": cc,
        "compiler_version": _compiler_version(cc, ("--version",)),
        "optimization": "-O1",
        "source_sha256": hashlib.sha256(spec.c_source.encode()).hexdigest(),
        "source_bytes": len(spec.c_source.encode()),
        "flags": c_flags,
    }
    artifacts["c"] = c_path

    rust_source = output / "kernel.rs"
    rust_source.write_text(spec.rust_source, encoding="utf-8", newline="\n")
    rust_path = output / "librust_kernel.so"
    rust_flags = ["--crate-type", "cdylib", "--edition=2021", "-C", "opt-level=1", "-C", "overflow-checks=yes"]
    started = time.perf_counter_ns()
    _run([rustc, *rust_flags, str(rust_source), "-o", str(rust_path)])
    build_metadata["rust"] = {
        "build_duration_ns": time.perf_counter_ns() - started,
        "compiler": rustc,
        "compiler_version": _compiler_version(rustc, ("--version",)),
        "optimization": "opt-level=1",
        "source_sha256": hashlib.sha256(spec.rust_source.encode()).hexdigest(),
        "source_bytes": len(spec.rust_source.encode()),
        "flags": rust_flags,
    }
    artifacts["rust"] = rust_path

    if zig is not None:
        zig_source = output / "kernel.zig"
        zig_source.write_text(spec.zig_source, encoding="utf-8", newline="\n")
        zig_path = output / "libzig_kernel.so"
        zig_flags = ["build-lib", str(zig_source), "-dynamic", "-O", "ReleaseSafe", "-femit-bin=" + str(zig_path)]
        started = time.perf_counter_ns()
        _run([zig, *zig_flags])
        build_metadata["zig"] = {
            "build_duration_ns": time.perf_counter_ns() - started,
            "compiler": zig,
            "compiler_version": _compiler_version(zig, ("version",)),
            "optimization": "ReleaseSafe",
            "source_sha256": hashlib.sha256(spec.zig_source.encode()).hexdigest(),
            "source_bytes": len(spec.zig_source.encode()),
            "flags": zig_flags,
        }
        artifacts["zig"] = zig_path

    libraries = {name: ctypes.CDLL(str(path)) for name, path in artifacts.items()}
    functions = {}
    for name, library in libraries.items():
        function = getattr(library, _kernel_symbol(name))
        _bind_signature(function, spec.signature)
        functions[name] = function
    for name, function in functions.items():
        _, checksum = _measure(function, spec.signature, iterations)
        if checksum != expected:
            raise RuntimeError(
                f"{spec.benchmark_id} / {name} checksum mismatch: got {checksum!r}, expected {expected!r}"
            )

    for _ in range(warmups):
        for name in functions:
            _, checksum = _measure(functions[name], spec.signature, iterations)
            if checksum != expected:
                raise RuntimeError(f"{spec.benchmark_id} / {name} warmup checksum mismatch")

    timings: dict[str, list[int]] = {name: [] for name in functions}
    names = tuple(functions)
    for sample_index in range(samples):
        start_index = sample_index % len(names)
        order = names[start_index:] + names[:start_index]
        for name in order:
            elapsed, checksum = _measure(functions[name], spec.signature, iterations)
            if checksum != expected:
                raise RuntimeError(f"{spec.benchmark_id} / {name} timed checksum mismatch")
            timings[name].append(elapsed)

    per_implementation: dict[str, object] = {}
    for name, path in artifacts.items():
        sections = _section_sizes(path)
        per_implementation[name] = {
            "measurement_scope": "kernel",
            "process_launches_in_timed_region": 0,
            "warmups": warmups,
            "timings": summarize(timings[name]),
            "checksum": expected,
            "checksum_matches_reference": True,
            "artifact_bytes": path.stat().st_size,
            "assembly_source_bytes": build_metadata[name].get("assembly_bytes"),
            "section_bytes": sections,
            "text_bytes": sections.get(".text"),
            "rodata_bytes": sections.get(".rodata"),
        }

    comparisons = {
        name: classify_paired_speedup(timings[name], timings["s3"])
        for name in names
        if name != "s3"
    }
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {
        "schema_version": "1.0.0",
        "benchmark_id": spec.benchmark_id,
        "category": spec.category,
        "abi_signature": spec.signature,
        "source_head": revision,
        "campaign_tree_clean": True,
        "started_at_utc": started_at_utc,
        "architecture": platform.machine(),
        "os": platform.platform(),
        "cpu_model": _cpu_model(),
        "cpu_affinity": affinity,
        "dataset": spec.dataset,
        "kernel": spec.kernel_description,
        "kernel_iterations": iterations,
        "elements_processed_per_sample": iterations,
        "s3_max_instructions": MAX_INSTRUCTIONS,
        "timing_scope": "one in-process C ABI kernel call; build/load/setup outside timer",
        "ffi_call_included": True,
        "startup_in_timed_region": False,
        "warmups": warmups,
        "paired_samples": samples,
        "sample_order": "rotating implementation order by sample index",
        "optimization_policy": "S3 O1 (selective HP-02 + LOOP_HYBRID + fixed-array codegen); C -O1 strict FP; Rust opt-level=1 strict FP; Zig ReleaseSafe if installed",
        "python_version": platform.python_version(),
        "native_speedup_claim": False,
        "comparison_method": {
            "paired_ratio": "reference_duration / S3_duration",
            "classification": "paired bootstrap median interval with predeclared 5% materiality threshold",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        },
        "expected_checksum": expected,
        "builds": build_metadata,
        "implementations": per_implementation,
        "comparisons_to_s3": comparisons,
        "zig_status": "MEASURED" if zig is not None else "TOOLCHAIN_UNAVAILABLE",
    }


def _detect_host_toolchains() -> tuple[str, str, str | None]:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("kernel-scope native benchmark requires Linux x86-64")
    cc = shutil.which("cc")
    rustc = shutil.which("rustc")
    size = shutil.which("size")
    if cc is None or rustc is None or size is None:
        raise RuntimeError("kernel-scope benchmark requires cc, rustc, and binutils size")
    zig = shutil.which("zig")
    return cc, rustc, zig


def run_benchmark(
    output: Path,
    *,
    iterations: int = DEFAULT_ITERATIONS,
    warmups: int = DEFAULT_WARMUPS,
    samples: int = DEFAULT_SAMPLES,
    kernel_id: str = DEFAULT_KERNEL_ID,
) -> dict[str, object]:
    if iterations < 1 or warmups < 1 or samples < 3:
        raise ValueError("iterations and warmups must be positive and samples must be >= 3")
    spec = get_kernel_spec(kernel_id)
    cc, rustc, zig = _detect_host_toolchains()
    revision = _git_revision_and_clean_tree()
    result = _measure_single_kernel(
        spec,
        output,
        revision=revision,
        cc=cc,
        rustc=rustc,
        zig=zig,
        iterations=iterations,
        warmups=warmups,
        samples=samples,
    )
    output_file = output / "native-kernel-scope.json"
    output_file.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result


def run_benchmark_suite(
    output: Path,
    *,
    kernel_ids: tuple[str, ...] | None = None,
    iterations: int = DEFAULT_ITERATIONS,
    warmups: int = DEFAULT_WARMUPS,
    samples: int = DEFAULT_SAMPLES,
) -> dict[str, object]:
    if iterations < 1 or warmups < 1 or samples < 3:
        raise ValueError("iterations and warmups must be positive and samples must be >= 3")
    selected = tuple(NATIVE_KERNELS) if kernel_ids is None else kernel_ids
    specs = [get_kernel_spec(item) for item in selected]
    cc, rustc, zig = _detect_host_toolchains()
    revision = _git_revision_and_clean_tree()
    output.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []
    for spec in specs:
        kernel_dir = output / _safe_dir_name(spec.benchmark_id)
        measured = _measure_single_kernel(
            spec,
            kernel_dir,
            revision=revision,
            cc=cc,
            rustc=rustc,
            zig=zig,
            iterations=iterations,
            warmups=warmups,
            samples=samples,
        )
        (kernel_dir / "native-kernel-scope.json").write_text(
            json.dumps(measured, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        results.append(measured)

    primary = next(
        (item for item in results if item["benchmark_id"] == DEFAULT_KERNEL_ID),
        results[0],
    )
    suite_document: dict[str, object] = {
        **primary,
        "suite_schema_version": "2.0.0",
        "kernel_count": len(results),
        "suite_kernels": results,
    }
    (output / "native-kernel-scope.json").write_text(
        json.dumps(suite_document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output / "native-kernel-scope-suite.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "source_head": revision,
                "kernel_count": len(results),
                "zig_status": primary["zig_status"],
                "kernels": results,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return suite_document


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unavailable"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--kernel",
        default=DEFAULT_KERNEL_ID,
        help="kernel ID to measure, or 'all' for the full 6-kernel native suite",
    )
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    args = parser.parse_args()
    if args.kernel == "all":
        result = run_benchmark_suite(
            args.output,
            iterations=args.iterations,
            warmups=args.warmups,
            samples=args.samples,
        )
    else:
        result = run_benchmark(
            args.output,
            iterations=args.iterations,
            warmups=args.warmups,
            samples=args.samples,
            kernel_id=args.kernel,
        )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
