#!/usr/bin/env python3
"""Build trusted standalone native packages for the S3 Compute automata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bootstrap.s3 import S3ComputeRuntime
from labs.tooling.standalone import build_native_package

KERNELS = {
    "conway": ("conway.s3", "conway_step"),
    "highlife": ("conway.s3", "highlife_step"),
    "rule30": ("rule30_110.s3", "rule30_step"),
    "rule110": ("rule30_110.s3", "rule110_step"),
    "cyclic_ternary": ("cyclic_ternary.s3", "cyclic_ternary_step"),
    "stencil5point": ("stencil5point.s3", "stencil5point_step"),
}

# Physical cells for the largest qualified 1216x1216 stencil plus its halo.
# The inline kernel traps at 1248x1248 under the standard instruction budget.
INLINE_STENCIL_MAX_CELLS = 1_483_524


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new or existing directory for package directories and .tar.gz archives",
    )
    parser.add_argument(
        "--kernels",
        nargs="+",
        choices=tuple(KERNELS),
        default=tuple(KERNELS),
        help="kernels to package (default: all registered Compute kernels)",
    )
    parser.add_argument(
        "--instruction-budget-mode",
        choices=("per-instruction", "exact-segment", "loop-hybrid"),
        default="per-instruction",
        help="native accounting mode (loop-hybrid and exact-segment are experimental)",
    )
    parser.add_argument(
        "--selective-hp-cost-model",
        action="store_true",
        help="enable the experimental selective HP cost model",
    )
    parser.add_argument(
        "--inline-stencil-helper",
        action="store_true",
        help=(
            "use the experimental inline stencil5point variant; supports "
            "per-instruction and loop-hybrid accounting modes"
        ),
    )
    args = parser.parse_args()
    if args.inline_stencil_helper:
        if args.kernels != ["stencil5point"]:
            parser.error("--inline-stencil-helper requires --kernels stencil5point")
        if args.instruction_budget_mode not in ("per-instruction", "loop-hybrid"):
            parser.error(
                "--inline-stencil-helper requires --instruction-budget-mode "
                "per-instruction or loop-hybrid"
            )
        if args.selective_hp_cost_model:
            parser.error(
                "--inline-stencil-helper requires the default HP cost model"
            )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime_options = (
        {"max_cells": INLINE_STENCIL_MAX_CELLS}
        if args.inline_stencil_helper
        else {}
    )
    runtime = S3ComputeRuntime(
        backend="native",
        instruction_budget_mode=(
            None if args.instruction_budget_mode == "per-instruction"
            else args.instruction_budget_mode
        ),
        selective_hp_cost_model=args.selective_hp_cost_model,
        **runtime_options,
    )
    try:
        results = []
        for kernel in args.kernels:
            filename, symbol = KERNELS[kernel]
            if args.inline_stencil_helper:
                filename = "stencil5point_inline.s3"
            source = (ROOT / "examples" / "compute" / filename).read_text(
                encoding="utf-8"
            )
            result = build_native_package(
                kernel=kernel,
                source=source,
                symbol=symbol,
                destination=output / kernel,
                runtime=runtime,
            )
            results.append(
                {
                    "kernel": result.kernel,
                    "source_file": filename,
                    "inline_stencil_helper": args.inline_stencil_helper,
                    "package_dir": str(result.package_dir),
                    "archive": str(result.archive_path),
                    "entry_symbol": result.entry_symbol,
                    "library_bytes": result.library_bytes,
                    "loader_bytes": result.loader_bytes,
                    "package_bytes": result.package_bytes,
                    "archive_bytes": result.archive_bytes,
                    "build_ns": result.build_ns,
                    "compilation_cache_hit": result.compilation_cache_hit,
                    "instruction_budget_mode": result.instruction_budget_mode,
                    "selective_hp_cost_model": result.selective_hp_cost_model,
                    "optimization": result.optimization,
                    "library_sha256": result.library_sha256,
                    "loader_sha256": result.loader_sha256,
                }
            )
        print(json.dumps({"packages": results}, indent=2, sort_keys=True))
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
