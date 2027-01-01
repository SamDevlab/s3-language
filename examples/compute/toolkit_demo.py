#!/usr/bin/env python3
"""Run one reproducible generation for each registered cellular kernel."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.compute.cellular_automata_toolkit import create_cellular_toolkit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("native", "hosted"), default="native")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=40)
    args = parser.parse_args()
    if args.generations < 0:
        parser.error("--generations must be non-negative")

    width = args.width
    height = args.height
    if width <= 0 or height <= 0:
        parser.error("--width and --height must be positive")

    line_width = width
    line_seed = [int(index == line_width // 2) for index in range(line_width)]
    grid_count = width * height
    grid_seed = [int((index * 7 + 3) % 11 < 4) for index in range(grid_count)]
    ternary_seed = [(index * 5 + 1) % 3 for index in range(grid_count)]

    cases = (
        ("conway", width, height, grid_seed),
        ("highlife", width, height, grid_seed),
        ("rule30", line_width, 1, line_seed),
        ("rule110", line_width, 1, line_seed),
        ("cyclic_ternary", width, height, ternary_seed),
    )
    report: list[dict[str, object]] = []
    with create_cellular_toolkit(backend=args.backend) as toolkit:
        for name, case_width, case_height, state in cases:
            kernel = toolkit.prepare(name, case_width, case_height, state)
            for _ in range(args.generations):
                kernel.step()
            result = kernel.last_execution
            report.append(
                {
                    "kernel": name,
                    "backend": kernel.backend,
                    "width": case_width,
                    "height": case_height,
                    "generations": kernel.generation,
                    "preparation_ns": kernel.preparation.compilation_ns
                    + kernel.preparation.native_codegen_ns
                    + kernel.preparation.native_build_ns
                    + kernel.preparation.library_load_ns,
                    "last_generation_ns": None if result is None else result.elapsed_ns,
                    "buffer_bytes": kernel.buffer_bytes,
                    "state_prefix": list(kernel.snapshot()[:16]),
                }
            )
    print(json.dumps({"backend": args.backend, "kernels": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
