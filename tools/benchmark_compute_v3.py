#!/usr/bin/env python3
"""Compare standalone process execution with the native Toolkit V2 on one host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.compute.cellular_automata_toolkit import create_cellular_toolkit

DEFAULTS = {
    "conway": (64, 40, 20),
    "highlife": (64, 40, 20),
    "rule30": (512, 1, 20),
    "rule110": (512, 1, 20),
    "cyclic_ternary": (64, 40, 20),
}


def _seed(kernel: str, width: int, height: int) -> list[int]:
    count = width * height
    if kernel in {"conway", "highlife"}:
        return [int((index * 7 + 3) % 11 < 4) for index in range(count)]
    if kernel in {"rule30", "rule110"}:
        return [int(index == width // 2) for index in range(width)]
    return [(index * 5 + 1) % 3 for index in range(count)]


def _parse_result(stdout: str) -> dict[str, str]:
    line = next(line for line in stdout.splitlines() if line.startswith("S3_RESULT "))
    return dict(field.split("=", 1) for field in line.split()[1:])


def _median(values: list[int]) -> int:
    return int(statistics.median(values))


def benchmark(kernel: str, package_dir: Path, width: int, height: int, generations: int,
              samples: int, warmups: int) -> dict[str, object]:
    empty_path = package_dir.parent / ".s3-empty-path"
    empty_path.mkdir(exist_ok=True)
    target_env = {"PATH": str(empty_path), "LANG": "C", "LC_ALL": "C"}

    def native_run() -> tuple[dict[str, str], int]:
        started = time.perf_counter_ns()
        completed = subprocess.run(
            [str(package_dir / "s3-loader"), str(package_dir), str(width),
             str(height), str(generations)],
            cwd=package_dir,
            env=target_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        wall_ns = time.perf_counter_ns() - started
        if completed.returncode != 0:
            raise RuntimeError(
                f"standalone {kernel} exited {completed.returncode}: {completed.stderr.strip()}"
            )
        return _parse_result(completed.stdout), wall_ns

    for _ in range(warmups):
        native_run()
    standalone_samples = [native_run() for _ in range(samples)]
    standalone_fields = [fields for fields, _wall in standalone_samples]
    standalone_walls = [wall for _fields, wall in standalone_samples]

    initial = _seed(kernel, width, height)
    toolkit = create_cellular_toolkit(backend="native")
    try:
        prepared = toolkit.prepare(kernel, width, height, initial)
        toolkit_preparation = prepared.preparation
        for _ in range(warmups):
            prepared.reset(initial)
            prepared.run(generations)
        toolkit_samples: list[dict[str, int | str]] = []
        toolkit_walls: list[int] = []
        for _ in range(samples):
            prepared.reset(initial)
            before = prepared.metrics
            started = time.perf_counter_ns()
            final_state = prepared.run(generations)
            toolkit_walls.append(time.perf_counter_ns() - started)
            after = prepared.metrics
            toolkit_samples.append(
                {
                    "kernel_ns": after.kernel_ns - before.kernel_ns,
                    "elapsed_ns": after.elapsed_ns - before.elapsed_ns,
                    "state_sha256": hashlib.sha256(final_state.tobytes()).hexdigest(),
                }
            )
    finally:
        toolkit.close()

    state_hashes = {fields["state_sha256"] for fields in standalone_fields}
    toolkit_hashes = {str(sample["state_sha256"]) for sample in toolkit_samples}
    if len(state_hashes) != 1 or state_hashes != toolkit_hashes:
        raise RuntimeError(
            f"standalone/Toolkit state mismatch for {kernel}: {state_hashes} != {toolkit_hashes}"
        )

    def numeric_median(field: str) -> int:
        return _median([int(fields[field]) for fields in standalone_fields])

    toolkit_kernel_ns = [int(sample["kernel_ns"]) for sample in toolkit_samples]
    toolkit_elapsed_ns = [int(sample["elapsed_ns"]) for sample in toolkit_samples]
    return {
        "kernel": kernel,
        "width": width,
        "height": height,
        "generations_per_process": generations,
        "samples": samples,
        "warmups": warmups,
        "state_sha256": next(iter(state_hashes)),
        "standalone": {
            "process_wall_ns_median": _median(standalone_walls),
            "process_wall_ns_samples": standalone_walls,
            "main_setup_ns_median": numeric_median("main_setup_ns"),
            "package_verify_ns_median": numeric_median("package_verify_ns"),
            "package_verify_ns_samples": [
                int(fields["package_verify_ns"]) for fields in standalone_fields
            ],
            "library_load_ns_median": numeric_median("library_load_ns"),
            "library_load_ns_samples": [
                int(fields["library_load_ns"]) for fields in standalone_fields
            ],
            "kernel_ns_per_generation_median": numeric_median("ns_per_generation"),
            "kernel_ns_per_generation_samples": [
                int(fields["ns_per_generation"]) for fields in standalone_fields
            ],
            "resident_bytes_median": _median(
                [int(fields["resident_bytes"]) for fields in standalone_fields]
            ),
            "resident_bytes_max": max(
                int(fields["resident_bytes"]) for fields in standalone_fields
            ),
            "resident_bytes_samples": [
                int(fields["resident_bytes"]) for fields in standalone_fields
            ],
        },
        "toolkit_v2": {
            "preparation_compile_ns": toolkit_preparation.compilation_ns,
            "preparation_native_build_ns": toolkit_preparation.native_build_ns,
            "preparation_library_load_ns": toolkit_preparation.library_load_ns,
            "elapsed_ns_per_generation_median": _median(
                [value // generations for value in toolkit_elapsed_ns]
            ),
            "elapsed_ns_per_generation_samples": [
                value // generations for value in toolkit_elapsed_ns
            ],
            "kernel_ns_per_generation_median": _median(
                [value // generations for value in toolkit_kernel_ns]
            ),
            "kernel_ns_per_generation_samples": [
                value // generations for value in toolkit_kernel_ns
            ],
            "state_sha256": next(iter(toolkit_hashes)),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--kernel", choices=tuple(DEFAULTS), required=True)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--generations", type=int)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples <= 0 or args.warmups < 0:
        parser.error("samples must be positive and warmups must be non-negative")
    default_width, default_height, default_generations = DEFAULTS[args.kernel]
    width = args.width if args.width is not None else default_width
    height = args.height if args.height is not None else default_height
    generations = (
        args.generations if args.generations is not None else default_generations
    )
    result = {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "gcc": subprocess.run(
                [shutil.which("gcc") or "gcc", "--version"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.splitlines()[0],
            "target_path": str(args.packages.resolve() / ".s3-empty-path"),
            "target_python_available_on_path": False,
            "target_gcc_available_on_path": False,
        },
        "result": benchmark(
            args.kernel,
            args.packages.resolve() / args.kernel,
            width,
            height,
            generations,
            args.samples,
            args.warmups,
        ),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
