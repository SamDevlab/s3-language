#!/usr/bin/env python3
"""Compare the V3 one-shot loader with a persistent V4 host session."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import struct
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / "examples" / "compute" / "packages" / "linux-x86_64"


def _run(command: list[str], cwd: Path, environment: dict[str, str]) -> tuple[str, int]:
    started = time.perf_counter_ns()
    result = subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    elapsed = time.perf_counter_ns() - started
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stderr or result.stdout}"
        )
    return result.stdout, elapsed


def _fields(output: str, prefix: str) -> dict[str, str]:
    line = next(line for line in output.splitlines() if line.startswith(prefix + " "))
    return dict(item.split("=", 1) for item in line.split()[1:])


def _extract(archive: Path, destination: Path) -> Path:
    package_name = archive.name.removesuffix(".tar.gz")
    destination.mkdir(parents=True, exist_ok=True)
    package = destination / package_name
    package.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as source:
        for member in source.getmembers():
            parts = PurePosixPath(member.name).parts
            if len(parts) != 2 or parts[0] != package_name or not member.isfile():
                raise ValueError(f"unexpected package member: {member.name}")
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError(f"cannot read package member: {member.name}")
            output = package / parts[1]
            output.write_bytes(stream.read())
            output.chmod(member.mode)
    return package


def _state_hash(line: str) -> str:
    values = [int(value) for value in line.split("=", 1)[1].split(",")]
    packed = struct.pack("<" + "q" * len(values), *values)
    return hashlib.sha256(packed).hexdigest()


def _median(values: list[int]) -> int:
    return int(statistics.median(values))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, default=ARCHIVES)
    parser.add_argument("--host-demo", type=Path, required=True)
    parser.add_argument("--api-library", type=Path, required=True)
    parser.add_argument("--kernel", choices=("conway", "rule110"), required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, default=1)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.width, args.height, args.generations, args.samples) <= 0:
        parser.error("dimensions, generations and samples must be positive")
    if args.warmups < 0:
        parser.error("warmups cannot be negative")
    if args.api_library.resolve().parent != args.host_demo.resolve().parent:
        parser.error("the API library must sit beside the host executable ($ORIGIN)")

    with tempfile.TemporaryDirectory(prefix="s3-compute-v4-bench-") as temporary:
        temp = Path(temporary)
        package = _extract(
            args.packages / f"{args.kernel}.tar.gz",
            temp / "packages",
        )
        v3_loader_bytes = (package / "s3-loader").stat().st_size
        empty_path = temp / "no-tools"
        empty_path.mkdir()
        environment = {"PATH": os.fspath(empty_path), "LANG": "C", "LC_ALL": "C"}
        v3_command = [
            os.fspath(package / "s3-loader"),
            os.fspath(package),
            str(args.width),
            str(args.height),
            str(args.generations),
        ]
        v4_command = [
            os.fspath(args.host_demo.resolve()),
            os.fspath(package),
            args.kernel,
            str(args.width),
            str(args.height),
            "--single",
            str(args.generations),
        ]

        for _ in range(args.warmups):
            v3_output, _ = _run(v3_command, temp, environment)
            v4_output, _ = _run(v4_command, temp, environment)
            v3_hash = _fields(v3_output, "S3_RESULT")["state_sha256"]
            state_line = next(line for line in v4_output.splitlines()
                              if line.startswith("STATE1="))
            if _state_hash(state_line) != v3_hash:
                raise RuntimeError("V3/V4 warm-up final states differ")

        measurements: dict[str, list[dict[str, int]]] = {"v3": [], "v4": []}
        for index in range(args.samples):
            order = ("v3", "v4") if index % 2 == 0 else ("v4", "v3")
            outputs: dict[str, tuple[str, int]] = {}
            for selected in order:
                outputs[selected] = _run(
                    v3_command if selected == "v3" else v4_command,
                    temp,
                    environment,
                )
            v3_output, v3_wall = outputs["v3"]
            v4_output, v4_wall = outputs["v4"]
            v3_fields = _fields(v3_output, "S3_RESULT")
            v4_fields = _fields(v4_output, "HOST_METRICS")
            state_line = next(line for line in v4_output.splitlines()
                              if line.startswith("STATE1="))
            v4_hash = _state_hash(state_line)
            if v4_hash != v3_fields["state_sha256"]:
                raise RuntimeError("V3/V4 final states differ")
            measurements["v3"].append({
                "process_wall_ns": v3_wall,
                "package_verify_ns": int(v3_fields["package_verify_ns"]),
                "library_load_ns": int(v3_fields["library_load_ns"]),
                "kernel_total_ns": int(v3_fields["kernel_total_ns"]),
                "ns_per_generation": int(v3_fields["ns_per_generation"]),
                "resident_bytes": int(v3_fields["resident_bytes"]),
            })
            measurements["v4"].append({
                "process_wall_ns": v4_wall,
                "session_open_ns": int(v4_fields["open_ns"]),
                "package_verify_ns": int(v4_fields["package_verify_ns"]),
                "library_load_ns": int(v4_fields["library_load_ns"]),
                "input_copy_ns": int(v4_fields["input_copy_ns"]),
                "last_input_copy_ns": int(v4_fields["last_input_copy_ns"]),
                "kernel_total_ns": int(v4_fields["kernel_ns"]),
                "last_kernel_ns": int(v4_fields["last_kernel_ns"]),
                "output_copy_ns": int(v4_fields["output_copy_ns"]),
                "last_output_copy_ns": int(v4_fields["last_output_copy_ns"]),
                "ns_per_generation": int(v4_fields["kernel_ns"]) // args.generations,
                "input_bytes": int(v4_fields["input_bytes"]),
                "output_bytes": int(v4_fields["output_bytes"]),
                "resident_bytes": int(v4_fields["resident_bytes"]),
            })
    summary: dict[str, dict[str, int]] = {}
    for path, rows in measurements.items():
        keys = rows[0].keys()
        summary[path] = {
            key: _median([row[key] for row in rows])
            for key in keys
        }
    report = {
        "schema": "s3-compute-v4-same-host-benchmark.v1",
        "kernel": args.kernel,
        "width": args.width,
        "height": args.height,
        "generations": args.generations,
        "warmups": args.warmups,
        "samples": args.samples,
        "host": {"system": os.uname().sysname, "machine": os.uname().machine},
        "v3_loader_bytes": v3_loader_bytes,
        "v4_api_library_bytes": args.api_library.stat().st_size,
        "v4_host_executable_bytes": args.host_demo.stat().st_size,
        "comparison": summary,
        "samples_detail": measurements,
        "scope_note": (
            "Same-host small-sample comparison; process wall includes startup and output. "
            "V3 seeds internally; V4 submits the equivalent phase-zero i64 state and copies "
            "the result. V4 measurements do not establish a general speedup."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
