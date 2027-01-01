#!/usr/bin/env python3
"""Run controlled S3 stencil and C-layout performance experiments."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = ROOT / "reports/s3-compute-v6"
VARIANT_ROOT = REPORT_ROOT / "variants"
ASSEMBLY_ROOT = REPORT_ROOT / "assembly"
HARNESS = ROOT / "examples/compute/scientific_performance_v6.c"
REFERENCE_C = ROOT / "examples/compute/scientific_stencil_reference.c"
CONTROLS_C = ROOT / "examples/compute/scientific_stencil_controls.c"
S3_VARIANTS = (
    ("s3_o1", "stencil5point_original.s3", "O1"),
    ("s3_inline_o1", "stencil5point_inline.s3", "O1"),
    ("s3_o0", "stencil5point_original.s3", "O0"),
    ("s3_split_boundary_o1", "stencil5point_split_boundary.s3", "O1"),
)
GCC_LEVELS = ("O1", "O2", "O3")
GRIDS = ((64, 40), (128, 80), (256, 160))

sys.path.insert(0, os.fspath(ROOT))
from bootstrap.s3 import S3ComputeRuntime  # noqa: E402
from bootstrap.s3.compute import DEFAULT_COMPUTE_MAX_INSTRUCTIONS  # noqa: E402
from bootstrap.s3.backends.x86_64.toolchain import NativeToolchain  # noqa: E402
from labs.tooling.standalone import build_native_package  # noqa: E402


def _run(command: list[str], *, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=240,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stderr or result.stdout}"
        )
    return result


def _fields(line: str) -> dict[str, str]:
    return dict(item.split("=", 1) for item in line.split()[1:])


def _repo_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _stencil_assembly_excerpt(assembly: str) -> str:
    lines = assembly.splitlines()
    start = next(
        (index for index, line in enumerate(lines) if line.startswith(".globl s3_stencil_value")),
        None,
    )
    if start is None:
        start = next(
            (index for index, line in enumerate(lines) if line.startswith(".globl stencil5point_step")),
            None,
        )
    if start is None:
        raise RuntimeError("stencil function labels were not present in generated assembly")
    end = next(
        (index for index in range(start, len(lines)) if lines[index].startswith(".size stencil5point_step")),
        None,
    )
    if end is None:
        raise RuntimeError("stencil5point_step end label was not present in generated assembly")
    return ".text\n" + "\n".join(lines[start : end + 1]) + "\n"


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


def _analyze_objdump(
    objdump_text: str,
    symbols: tuple[str, ...],
    sizes: dict[str, int] | None = None,
) -> dict[str, Any]:
    lines = objdump_text.splitlines()
    headers = re.compile(r"^\s*[0-9a-f]+ <([^>]+)>:")
    instruction = re.compile(
        r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\s*([a-z][a-z0-9.]*)\b(.*)$"
    )
    by_name: dict[str, list[tuple[str, str]]] = {}
    current: str | None = None
    for line in lines:
        header = headers.match(line)
        if header:
            raw_name = header.group(1)
            if "@plt" in raw_name:
                current = None
                continue
            current = raw_name.split("@", 1)[0]
            by_name.setdefault(current, [])
            continue
        match = instruction.match(line)
        if match and current is not None:
            by_name[current].append((match.group(1), match.group(2).strip()))
    result: dict[str, Any] = {}
    for symbol in symbols:
        instructions = by_name.get(symbol, [])
        mnemonics = [mnemonic for mnemonic, _ in instructions]
        calls = [operands for mnemonic, operands in instructions if mnemonic.startswith("call")]
        result[symbol] = {
            "size_bytes": (sizes or {}).get(symbol),
            "static_instructions": len(instructions),
            "calls": len(calls),
            "call_targets": calls,
            "idiv_or_div": sum(mnemonic in {"idiv", "div"} for mnemonic in mnemonics),
            "imul": mnemonics.count("imul"),
            "budget_counter_decrements": sum(
                mnemonic == "dec" and re.match(r"\s*r15\b", operands) is not None
                for mnemonic, operands in instructions
            ),
            "budget_guard_branches": sum(
                mnemonic == "js" for mnemonic in mnemonics
            ),
            "conditional_branches": sum(
                mnemonic.startswith("j") and mnemonic != "jmp" for mnemonic in mnemonics
            ),
            "unsigned_bounds_style_branches": sum(
                mnemonic in {"ja", "jae", "jb", "jbe"} for mnemonic in mnemonics
            ),
            "compare_or_test": sum(mnemonic in {"cmp", "test"} for mnemonic in mnemonics),
        }
    return result


def _symbol_sizes(nm: str, library: Path) -> dict[str, int]:
    result = _run([nm, "-S", "--size-sort", os.fspath(library)])
    sizes: dict[str, int] = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            try:
                sizes[parts[-1]] = int(parts[1], 16)
            except ValueError:
                continue
    return sizes


def _capture_package(
    name: str,
    source_path: Path,
    optimization: str,
    package_parent: Path,
) -> tuple[Any, Path]:
    source = source_path.read_text(encoding="utf-8")
    capture_path = ASSEMBLY_ROOT / f"{name}.s"
    original_build = NativeToolchain.build_shared
    original_prepare = S3ComputeRuntime.prepare_kernel
    captured = False
    preparation: dict[str, Any] = {}

    def capture(self, assembly: str, output: Path, **kwargs: Any) -> Path:
        nonlocal captured
        if not captured:
            capture_path.write_text(_stencil_assembly_excerpt(assembly), encoding="utf-8", newline="\n")
            captured = True
        return original_build(self, assembly, output, **kwargs)

    def capture_preparation(self, *args: Any, **kwargs: Any) -> Any:
        handle = original_prepare(self, *args, **kwargs)
        metrics = handle.preparation
        preparation.update({
            "backend": metrics.backend,
            "compilation_ns": metrics.compilation_ns,
            "compilation_cache_hit": metrics.compilation_cache_hit,
            "native_codegen_ns": metrics.native_codegen_ns,
            "native_build_ns": metrics.native_build_ns,
            "library_load_ns": metrics.library_load_ns,
        })
        return handle

    runtime = S3ComputeRuntime(
        backend="native",
        optimization=optimization,
        max_instructions=DEFAULT_COMPUTE_MAX_INSTRUCTIONS,
    )
    destination = package_parent / name
    try:
        with patch.object(NativeToolchain, "build_shared", capture), patch.object(
            S3ComputeRuntime, "prepare_kernel", capture_preparation
        ):
            package = build_native_package(
                kernel="stencil5point",
                source=source,
                symbol="stencil5point_step",
                destination=destination,
                runtime=runtime,
            )
    finally:
        runtime.close()
    if not captured:
        raise RuntimeError(f"native assembly was not captured for {name}")
    library = package.package_dir / "kernel.so"
    return package, library, preparation


def _native_analysis(
    name: str,
    library: Path,
    objdump: str,
    nm: str,
) -> dict[str, Any]:
    full_disassembly = _run([objdump, "-d", "-Mintel", os.fspath(library)]).stdout
    selected_symbols = {"s3_stencil_value", "stencil5point_step"}
    selected_lines: list[str] = []
    current_symbol: str | None = None
    for line in full_disassembly.splitlines():
        header = re.match(r"^\s*[0-9a-f]+ <([^>]+)>:", line)
        if header:
            raw_symbol = header.group(1)
            current_symbol = None if "@plt" in raw_symbol else raw_symbol.split("@", 1)[0]
            if current_symbol in selected_symbols:
                selected_lines.append(line)
            continue
        if current_symbol in selected_symbols:
            selected_lines.append(line)
    disassembly = "\n".join(selected_lines) + "\n"
    disasm_path = ASSEMBLY_ROOT / f"{name}.disasm.txt"
    disasm_path.write_text(disassembly, encoding="utf-8")
    symbols = ("s3_stencil_value", "stencil5point_step")
    return {
        "assembly_file": _repo_path(ASSEMBLY_ROOT / f"{name}.s"),
        "assembly_scope": "generated function bodies for s3_stencil_value and stencil5point_step only",
        "assembly_bytes": (ASSEMBLY_ROOT / f"{name}.s").stat().st_size,
        "assembly_sha256": __import__("hashlib").sha256(
            (ASSEMBLY_ROOT / f"{name}.s").read_bytes()
        ).hexdigest(),
        "disassembly_file": _repo_path(disasm_path),
        "library_bytes": library.stat().st_size,
        "symbols": _analyze_objdump(disassembly, symbols, _symbol_sizes(nm, library)),
    }


def _compile_c_analysis(gcc: str, level: str, objdump: str) -> dict[str, Any]:
    result: dict[str, Any] = {"optimization": level, "functions": {}}
    for label, source, symbol in (
        ("c_original", REFERENCE_C, "stencil5point_reference_step"),
        ("c_physical", CONTROLS_C, "stencil5point_physical_step"),
    ):
        assembly_path = ASSEMBLY_ROOT / f"{label}-{level.lower()}.s"
        command = [gcc, "-std=c11", f"-{level}", "-DNDEBUG", "-Wall", "-Wextra", "-Werror"]
        command.extend(["-I", os.fspath(ROOT / "examples/compute")])
        command.extend(["-S", os.fspath(source), "-o", os.fspath(assembly_path)])
        _run(command)
        with tempfile.TemporaryDirectory(prefix="s3-v6-c-analysis-") as temporary:
            object_path = Path(temporary) / f"{label}-{level.lower()}.o"
            compile_object = [
                gcc, "-std=c11", f"-{level}", "-DNDEBUG", "-Wall", "-Wextra", "-Werror",
                "-I", os.fspath(ROOT / "examples/compute"), "-c", os.fspath(source),
                "-o", os.fspath(object_path),
            ]
            _run(compile_object)
            dump = _run([objdump, "-d", "-Mintel", os.fspath(object_path)]).stdout
            analysis = _analyze_objdump(dump, (symbol,))
            object_bytes = object_path.stat().st_size
        result["functions"][label] = {
            **analysis[symbol],
            "assembly_file": _repo_path(assembly_path),
            "object_bytes": object_bytes,
            "assembly_bytes": assembly_path.stat().st_size,
        }
    return result


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# S3 Compute V6 stencil performance investigation",
        "",
        f"- Base main: `{report['base_main_sha']}`",
        f"- Host: {report['environment']['system']} ({report['environment']['cpu_model']})",
        f"- Python: `{report['environment']['python']}`; GCC: `{report['environment']['gcc']}`",
        f"- Samples: {report['method']['samples']}; warmups: {report['method']['warmups']}; generations/sample: {report['method']['generations']}",
        f"- S3 instruction limit: {report['limits']['s3_default_instruction_limit_per_invocation']:,} per invocation (unchanged)",
        "- `s3 direct` times the generated budgeted FFI wrapper call; packing, range/halo validation and snapshot are timed separately.",
        "- `s3 api` is the persistent C API run metric, including output-domain validation and buffer swaps.",
        "- C physical uses the same one-cell zero halo as S3; C original retains edge conditions on the logical matrix.",
        "",
        "## Native-code evidence",
        "",
        "| Variant | S3 function bytes | S3 function static instructions | helper static instructions | helper calls in kernel | divisions (kernel + helper) | budget dec/js pairs (kernel + helper) | bounds-style branches (kernel + helper) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _, _ in S3_VARIANTS:
        variant = report["s3_variants"][name]
        symbols = variant["assembly"]["symbols"]
        helper = symbols.get("s3_stencil_value", {})
        kernel = symbols["stencil5point_step"]
        lines.append(
            f"| {name} | {kernel['size_bytes']} | {kernel['static_instructions']} | "
            f"{helper.get('static_instructions', 0)} | {kernel['calls']} | "
            f"{kernel['idiv_or_div'] + helper.get('idiv_or_div', 0)} | "
            f"{kernel['budget_counter_decrements'] + helper.get('budget_counter_decrements', 0)}/"
            f"{kernel['budget_guard_branches'] + helper.get('budget_guard_branches', 0)} | "
            f"{kernel['unsigned_bounds_style_branches'] + helper.get('unsigned_bounds_style_branches', 0)} |"
        )
    assembly_dirs = sorted({
        Path(variant["assembly"]["assembly_file"]).parent.as_posix()
        for variant in report["s3_variants"].values()
    } | {
        Path(function["assembly_file"]).parent.as_posix()
        for level in report["gcc_optimization_levels"].values()
        for function in level["functions"].values()
    })
    lines.extend(["", "Assembly excerpts are saved under " + ", ".join(f"`{path}/`" for path in assembly_dirs) + ".", ""])
    lines.extend([
        "## O2 measurements",
        "",
        "Medians are followed by median absolute deviation (MAD); each sample contains the configured generations and scenario order alternates. Raw samples and parameters are in the JSON report.",
        "",
        "| Grid | S3 direct ns/gen | S3 API kernel ns/gen | S3 API wall ns/gen | S3 API input copy ns | S3 API output copy ns | C original kernel ns/gen | C physical halo kernel ns/gen | S3/C ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    o2 = report["runs"].get("O2", {}).get("grids", {})

    def formatted(scenarios: dict[str, Any], key: str, field: str) -> str:
        summary = scenarios.get(key, {}).get("metrics", {}).get(field)
        if summary is None:
            return "n/a"
        return f"{summary['median']:,} ({summary['median_absolute_deviation']:,})"

    for grid_name, row in o2.items():
        scenarios = row["scenarios"]
        original = scenarios.get("direct:s3_o1", {}).get("metrics", {}).get("wrapper_or_kernel_ns_per_generation", {}).get("median")
        c_original = scenarios.get("c_original:gcc", {}).get("metrics", {}).get("wrapper_or_kernel_ns_per_generation", {}).get("median")
        ratio = f"{original / c_original:.1f}x" if original and c_original else "n/a"
        lines.append(
            f"| {grid_name} | {formatted(scenarios, 'direct:s3_o1', 'wrapper_or_kernel_ns_per_generation')} | "
            f"{formatted(scenarios, 'api:s3_o1', 'wrapper_or_kernel_ns_per_generation')} | "
            f"{formatted(scenarios, 'api:s3_o1', 'wall_ns_per_generation')} | "
            f"{formatted(scenarios, 'api:s3_o1', 'input_copy_ns')} | "
            f"{formatted(scenarios, 'api:s3_o1', 'output_copy_ns')} | "
            f"{formatted(scenarios, 'c_original:gcc', 'wrapper_or_kernel_ns_per_generation')} | "
            f"{formatted(scenarios, 'c_physical:gcc', 'wrapper_or_kernel_ns_per_generation')} | {ratio} |"
        )
    lines.extend([
        "",
        "## Source-level experiments",
        "",
        "| Grid | Original direct ns/gen | Inline candidate | Split-boundary direct ns/gen | Split-boundary change vs original |",
        "|---|---:|---|---:|---:|",
    ])
    for grid_name, row in o2.items():
        scenarios = row["scenarios"]
        original = scenarios.get("direct:s3_o1", {}).get("metrics", {}).get("wrapper_or_kernel_ns_per_generation")
        split = scenarios.get("direct:s3_split_boundary_o1", {}).get("metrics", {}).get("wrapper_or_kernel_ns_per_generation")
        inline = scenarios.get("direct:s3_inline_o1", {})
        original_text = f"{original['median']:,} ({original['median_absolute_deviation']:,})" if original else "n/a"
        if original and split:
            split_text = f"{split['median']:,} ({split['median_absolute_deviation']:,})"
            change_text = f"{(split['median'] / original['median'] - 1):+.1%}"
        else:
            split_text = change_text = "n/a"
        inline_text = "trap observed; no valid timing" if inline.get("status") == "TRAP" or inline.get("failed_samples") else "measured"
        lines.append(f"| {grid_name} | {original_text} | {inline_text} | {split_text} | {change_text} |")
    lines.extend([
        "",
        "## GCC optimization-level controls",
        "",
        "The GCC levels are compared only with each other. S3 `O0` and `O1` are not assumed to correspond to GCC levels.",
        "",
        "| GCC | C function | Grid | Kernel ns/gen median (MAD) | Static instructions | `idiv` | conditional branches |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for level, level_data in report["runs"].items():
        for grid_name, row in level_data["grids"].items():
            scenarios = row["scenarios"]
            for key, label, function_key in (
                ("c_original:gcc", "logical reference", "c_original"),
                ("c_physical:gcc", "physical halo", "c_physical"),
            ):
                summary = scenarios.get(key, {}).get("metrics", {}).get("wrapper_or_kernel_ns_per_generation")
                function = report["gcc_optimization_levels"][level]["functions"][function_key]
                value = f"{summary['median']:,} ({summary['median_absolute_deviation']:,})" if summary else "n/a"
                lines.append(
                    f"| {level} | {label} | {grid_name} | {value} | "
                    f"{function['static_instructions']} | {function['idiv_or_div']} | "
                    f"{function['conditional_branches']} |"
                )
    lines.extend(["", "## Findings", ""])
    for key, value in report["conclusions"].items():
        lines.append(f"- **{key}:** {value}")
    lines.extend([
        "",
        "## Interpretation and limitations",
        "",
        "Static instruction counts are not dynamic instruction counts. `perf` was "
        + ("available but no hardware-counter run was included." if report["environment"]["perf_available"] else "not installed, so retired-instruction counts were unavailable."),
        "No compiler source was changed. S3 supports O0 and O1 only; GCC flags are reported separately and are not equivalent optimization levels.",
        "",
    ])
    return "\n".join(lines)


def _read_manifest(package_dir: Path) -> dict[str, str]:
    return dict(
        line.split("=", 1)
        for line in (package_dir / "manifest.s3").read_text(encoding="ascii").splitlines()
    )


def _summarize_samples(rows: list[dict[str, str]], generations: int, cells: int) -> dict[str, Any]:
    passed = [row for row in rows if row.get("status") == "PASS"]
    failed = [row for row in rows if row.get("status") != "PASS"]
    metrics: dict[str, Any] = {}
    for field in (
        "wall_ns", "wrapper_or_kernel_ns", "validation_ns",
        "input_copy_ns", "output_copy_ns",
    ):
        values = [int(row[field]) for row in passed if field in row]
        if values:
            metrics[field] = _summary(values)
            if field in {"wall_ns", "wrapper_or_kernel_ns"}:
                per_generation = [value // generations for value in values]
                metrics[f"{field}_per_generation"] = _summary(per_generation)
                metrics[f"{field}_per_cell_generation"] = _summary(
                    [value // (generations * cells) for value in values]
                )
    trap_failures = [row for row in failed if row.get("trap") == "1"]
    return {
        "status": "PASS" if passed and not failed else "TRAP" if trap_failures else "ERROR" if failed else "NOT_MEASURED",
        "passed_samples": len(passed),
        "failed_samples": len(failed),
        "metrics": metrics,
        "samples": rows,
    }


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def main() -> int:
    global REPORT_ROOT, VARIANT_ROOT, ASSEMBLY_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT_ROOT)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--gcc-levels", nargs="+", choices=GCC_LEVELS, default=GCC_LEVELS)
    args = parser.parse_args()
    if args.generations <= 0 or args.samples <= 0 or args.warmups < 0:
        parser.error("generations/samples must be positive; warmups cannot be negative")
    gcc = shutil.which("gcc")
    objdump = shutil.which("objdump")
    nm = shutil.which("nm")
    if gcc is None or objdump is None or nm is None:
        parser.error("GCC, objdump and nm are required for this experiment")

    args.output_dir = args.output_dir.resolve()
    REPORT_ROOT = args.output_dir
    VARIANT_ROOT = REPORT_ROOT / "variants"
    ASSEMBLY_ROOT = REPORT_ROOT / "assembly"
    ASSEMBLY_ROOT.mkdir(parents=True, exist_ok=True)
    VARIANT_ROOT.mkdir(parents=True, exist_ok=True)

    levels = {
        level: _compile_c_analysis(gcc, level, objdump)
        for level in GCC_LEVELS
    }
    gcc_version = _run([gcc, "--version"]).stdout.splitlines()[0]
    base_sha = _run(["git", "rev-parse", "origin/main"]).stdout.strip()
    report: dict[str, Any] = {
        "schema": "s3-compute-v6-stencil-performance.v1",
        "campaign": "S3_COMPUTE_V6_STENCIL_PERFORMANCE_RESEARCH",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_main_sha": base_sha,
        "environment": {
            "system": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": _cpu_model(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "gcc": gcc_version,
            "perf_available": shutil.which("perf") is not None,
        },
        "limits": {
            "s3_default_instruction_limit_per_invocation": DEFAULT_COMPUTE_MAX_INSTRUCTIONS,
            "changed_for_experiment": False,
        },
        "method": {
            "generations": args.generations,
            "samples": args.samples,
            "warmups": args.warmups,
            "sample_order": "C harness alternates forward/reverse scenario order per sample",
            "c_controls": "original logical-border reference and physical zero-halo control",
            "s3_direct_metric": "native FFI wrapper invocation only; packing, validation and snapshot are separately timed",
            "s3_api_metric": "persistent host API run includes wrapper calls, traps/status handling, output-domain validation and buffer swaps",
            "not_a_measure": "Static instruction counts describe compiled functions; no dynamic instruction counter is available if perf is unavailable.",
        },
        "s3_variants": {},
        "gcc_optimization_levels": levels,
        "runs": {},
        "conclusions": {},
    }

    with tempfile.TemporaryDirectory(prefix="s3-v6-stencil-") as temporary:
        temporary_root = Path(temporary)
        package_parent = temporary_root / "packages"
        package_parent.mkdir()
        packages: dict[str, tuple[Path, str]] = {}
        for name, file_name, optimization in S3_VARIANTS:
            package, library, preparation = _capture_package(
                name,
                VARIANT_ROOT / file_name,
                optimization,
                package_parent,
            )
            manifest = _read_manifest(package.package_dir)
            packages[name] = (package.package_dir, manifest["entry_symbol"])
            report["s3_variants"][name] = {
                "optimization": optimization,
                "source_file": _repo_path(VARIANT_ROOT / file_name),
                "source_sha256": package.source_sha256,
                "library_sha256": package.library_sha256,
                "loader_sha256": package.loader_sha256,
                "instruction_limit": DEFAULT_COMPUTE_MAX_INSTRUCTIONS,
                "compilation_ns": preparation["compilation_ns"],
                "native_codegen_ns": preparation["native_codegen_ns"],
                "native_build_ns": preparation["native_build_ns"],
                "library_load_ns": preparation["library_load_ns"],
                "package_build_ns": package.build_ns,
                "package_bytes": package.package_bytes,
                "loader_bytes": package.loader_bytes,
                "library_bytes": package.library_bytes,
                "entry_symbol": manifest["entry_symbol"],
                "preparation": preparation,
            }
            report["s3_variants"][name]["assembly"] = _native_analysis(
                name, library, objdump, nm
            )

        api_library = temporary_root / "libs3compute_host.so"
        _run([
            sys.executable,
            os.fspath(ROOT / "tools/build_compute_host_api.py"),
            "--output", os.fspath(api_library),
        ])
        report["host_api_library_bytes"] = api_library.stat().st_size
        report["runs"] = {level: {} for level in args.gcc_levels}

        for level in args.gcc_levels:
            benchmark = temporary_root / f"scientific-performance-{level.lower()}"
            command = [
                gcc, "-std=c11", f"-{level}", "-DNDEBUG", "-Wall", "-Wextra", "-Werror",
                "-I", os.fspath(ROOT / "bootstrap/s3"),
                "-I", os.fspath(ROOT / "examples/compute"),
                os.fspath(HARNESS), os.fspath(CONTROLS_C), os.fspath(REFERENCE_C),
                "-L", os.fspath(temporary_root), "-ls3compute_host", "-ldl",
                "-Wl,-z,relro,-z,now", "-Wl,-rpath,$ORIGIN",
                "-o", os.fspath(benchmark),
            ]
            _run(command)
            level_report: dict[str, Any] = {
                "benchmark_flags": ["-std=c11", f"-{level}", "-DNDEBUG", "-Wall", "-Wextra", "-Werror"],
                "command": command,
                "benchmark_binary_bytes": benchmark.stat().st_size,
                "grids": {},
            }
            for width, height in GRIDS:
                grid_name = f"{width}x{height}"
                run_command = [os.fspath(benchmark)]
                for variant_name, _, _ in S3_VARIANTS:
                    package_dir, entry_symbol = packages[variant_name]
                    run_command.extend([os.fspath(package_dir), entry_symbol])
                run_command.extend([
                    str(width), str(height), str(args.generations),
                    str(args.samples), str(args.warmups),
                ])
                result = _run(run_command)
                lines = result.stdout.splitlines()
                sample_rows = [_fields(line) for line in lines if line.startswith("SAMPLE ")]
                open_rows = [_fields(line) for line in lines if line.startswith("S3_OPEN ")]
                grid_line = next(line for line in lines if line.startswith("GRID "))
                process_line = next(line for line in lines if line.startswith("PROCESS "))
                grouped: dict[str, list[dict[str, str]]] = {}
                for row in sample_rows:
                    key = f"{row['kind']}:{row['variant']}"
                    grouped.setdefault(key, []).append(row)
                level_report["grids"][grid_name] = {
                    "grid": _fields(grid_line),
                    "data_volume": {
                        "logical_cells": width * height,
                        "physical_cells_with_halo": (width + 2) * (height + 2),
                        "i64_bytes_per_logical_buffer": width * height * 8,
                        "i64_bytes_per_physical_buffer": (width + 2) * (height + 2) * 8,
                        "s3_and_physical_c_read_bytes_per_generation_minimum": width * height * 5 * 8,
                        "s3_and_physical_c_write_bytes_per_generation": (width + 2) * (height + 2) * 8,
                        "logical_c_read_bytes_per_generation": (5 * width * height - 2 * width - 2 * height) * 8,
                        "logical_c_write_bytes_per_generation": width * height * 8,
                        "basis": "array elements are i64; traffic counts are algorithmic minimums from stencil reads/writes, not hardware memory-controller counters",
                    },
                    "open_sessions": open_rows,
                    "process": _fields(process_line),
                    "command": run_command,
                    "scenarios": {
                        key: _summarize_samples(rows, args.generations, width * height)
                        for key, rows in grouped.items()
                    },
                }
            report["runs"][level] = level_report

    conclusions: dict[str, str] = {}
    for grid_name, grid in report["runs"].get("O2", {}).get("grids", {}).items():
        scenarios = grid["scenarios"]
        original = scenarios.get("direct:s3_o1", {}).get("metrics", {}).get("wrapper_or_kernel_ns_per_generation", {}).get("median")
        inline = scenarios.get("direct:s3_inline_o1", {}).get("metrics", {}).get("wrapper_or_kernel_ns_per_generation", {}).get("median")
        c_original = scenarios.get("c_original:gcc", {}).get("metrics", {}).get("wrapper_or_kernel_ns_per_generation", {}).get("median")
        c_physical = scenarios.get("c_physical:gcc", {}).get("metrics", {}).get("wrapper_or_kernel_ns_per_generation", {}).get("median")
        split = scenarios.get("direct:s3_split_boundary_o1", {}).get("metrics", {}).get("wrapper_or_kernel_ns_per_generation", {}).get("median")
        if original and inline:
            reduction = 1 - inline / original
            conclusions[f"inline_{grid_name}"] = (
                f"inlining changed the direct S3 wrapper median by {reduction:.1%} "
                f"({original} to {inline} ns/generation)."
            )
        elif scenarios.get("direct:s3_inline_o1", {}).get("status") == "TRAP":
            conclusions[f"inline_{grid_name}"] = (
                "the inline candidate raised a native trap in every measured sample; "
                "no latency comparison is valid at the unchanged 100M instruction limit."
            )
        if c_original and c_physical:
            ratio = c_physical / c_original
            conclusions[f"physical_c_{grid_name}"] = (
                f"same-layout C physical/control median was {ratio:.3f}x the original C "
                f"reference ({c_original} vs {c_physical} ns/generation)."
            )
        if original and c_original:
            conclusions[f"s3_vs_c_original_{grid_name}"] = (
                f"S3 original direct wrapper was {original / c_original:.2f}x the C O2 "
                f"logical reference ({original} vs {c_original} ns/generation)."
            )
        if original and c_physical:
            conclusions[f"s3_vs_physical_c_{grid_name}"] = (
                f"S3 original direct wrapper was {original / c_physical:.2f}x the C physical "
                "kernel control in this grid."
            )
        if original and split:
            reduction = 1 - split / original
            conclusions[f"split_boundary_{grid_name}"] = (
                f"the split boundary/interior traversal reduced direct S3 kernel median by "
                f"{reduction:.1%} ({original} to {split} ns/generation)."
            )
        api_wall = scenarios.get("api:s3_o1", {}).get("metrics", {}).get("wall_ns_per_generation", {}).get("median")
        if original and api_wall:
            conclusions[f"host_overhead_{grid_name}"] = (
                f"persistent API wall time was {api_wall - original} ns/generation above the "
                f"direct S3 call median in this run."
            )
    original_asm = report["s3_variants"].get("s3_o1", {}).get("assembly", {})
    o0_asm = report["s3_variants"].get("s3_o0", {}).get("assembly", {})
    if original_asm.get("assembly_sha256") == o0_asm.get("assembly_sha256"):
        conclusions["s3_o0_o1"] = (
            "the emitted S3 O0 and O1 assembly excerpts were byte-identical for this kernel; "
            "their names did not produce a code difference in this workload."
        )
    report["conclusions"] = conclusions
    json_path = REPORT_ROOT / "stencil-performance.json"
    markdown_path = REPORT_ROOT / "stencil-performance.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    print(markdown_path)
    print(json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
