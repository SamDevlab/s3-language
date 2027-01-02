"""Controlled before/after benchmark and Stage-2 profile for S3 IR emulator (Phase 3B).

Compares identical Stage-2 self-compilation work (compiled B executing
`ng_emit_source_set` on a real multi-module S3 compiler graph via
`ir_emulator._execute_function` with `BootstrapObserver`) on the same machine
across Python 3.11, 3.12, and 3.13 for:
  - main (9cdf8b7)
  - PR #9 before optimization (d4ec341)
  - PR #9 after optimization (current working tree)

Usage:
    python labs/selfhost/bench_ir_emulator_phase3b.py \
        --out labs/selfhost/evidence/ir_emulator_phase3b.json
"""

from __future__ import annotations

import argparse
import cProfile
import ctypes
import hashlib
import io
import json
import os
import platform
import pstats
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAIN_COMMIT = "9cdf8b7"
PR9_BEFORE_COMMIT = "d4ec341"


def collect_cpu_info() -> dict[str, object]:
    """Collect CPU model and ISA flags on Linux or Windows."""
    info: dict[str, object] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "model": platform.processor(),
        "flags_present": {},
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text(encoding="utf-8", errors="replace")
        flags_line = ""
        for line in text.splitlines():
            if line.startswith("model name") and info["model"] == platform.processor():
                info["model"] = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not flags_line:
                flags_line = line.split(":", 1)[1].strip()
        flag_set = set(flags_line.split())
        wanted = ["sse2", "sse4_2", "avx", "avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni"]
        info["flags_present"] = {name: (name in flag_set) for name in wanted}
        info["flags_raw"] = flags_line
        return info

    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                info["model"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        try:
            is_present = ctypes.windll.kernel32.IsProcessorFeaturePresent
            # Windows PF_* constants
            pf_map = {
                "sse2": 10,
                "sse4_2": 38,
                "avx": 39,
                "avx2": 40,
                "avx512f": 41,
            }
            info["flags_present"] = {name: bool(is_present(code)) for name, code in pf_map.items()}
        except (AttributeError, OSError):
            pass
    return info


def _run_stage2_worker(
    repo_root: Path,
    samples: int,
    warmups: int,
    do_profile: bool,
) -> dict[str, object]:
    """Execute Stage-2 compiled-B self-compilation inside the target repo_root."""
    sys.path.insert(0, str(repo_root))
    from bootstrap.s3 import ir_emulator
    from bootstrap.s3.dynamic import (
        DynamicBytes,
        DynamicCompositeVector,
        DynamicText,
        DynamicVector,
        bytes_from_text,
        i64_vector_new,
    )
    from bootstrap.s3.host_services import HostExecutionContext
    from bootstrap.s3.pipeline import compile_sources

    compiler_dir = repo_root / "selfhost" / "compiler_ng"
    full_compiler_sources = {
        "app.s3": "module app\nfn main() -> i64:\n    return 0\n",
        **{
            f"{name}.s3": (compiler_dir / f"{name}.s3").read_text(encoding="utf-8")
            for name in (
                "character_classes",
                "lexer",
                "types",
                "parser",
                "semantic",
                "ir",
                "modules",
            )
        },
    }
    # Target workload compiled by compiled B in Stage 2:
    # real 4-module slice (app + character_classes + lexer + types), ~19.7M IR steps.
    stage2_target_sources = {
        "app.s3": "module app\nfn main() -> i64:\n    return 0\n",
        "character_classes.s3": full_compiler_sources["character_classes.s3"],
        "lexer.s3": full_compiler_sources["lexer.s3"],
        "types.s3": full_compiler_sources["types.s3"],
    }

    t_compile0 = time.perf_counter()
    compiled_b = compile_sources(full_compiler_sources, entry_module="app").ir
    compile_b_s = time.perf_counter() - t_compile0
    assert compiled_b is not None

    compiled_functions = {fn.name: fn for fn in compiled_b.functions}
    compiler_entry = next(
        fn for fn in compiled_b.functions if fn.name.endswith("ng_emit_source_set")
    )
    static_strings = {item.id: item.value for item in compiled_b.static_strings}

    source_capacity = max(
        32768,
        sum(
            len(path.encode("utf-8")) + len(contents.encode("utf-8"))
            for path, contents in stage2_target_sources.items()
        )
        + 8192,
    )

    class BootstrapObserver:
        def __init__(self) -> None:
            self.steps = 0
            self.instruction_counts: dict[str, int] = {}

        def function_call(self, caller, function) -> None:
            return None

        def instruction_batch(self, function, count: int) -> None:
            self.steps += count
            name = function.name
            self.instruction_counts[name] = self.instruction_counts.get(name, 0) + count

        def instruction(self, function, block: str, index: int) -> None:
            self.steps += 1
            name = function.name
            self.instruction_counts[name] = self.instruction_counts.get(name, 0) + 1

        def function_return(self, caller, function, result) -> None:
            return None

    def run_once() -> tuple[int, int, str]:
        units = DynamicCompositeVector("NgSourceUnit", ("text", "bytes"), len(stage2_target_sources))
        for path, contents in stage2_target_sources.items():
            units.push(
                (
                    DynamicText.from_static(path),
                    bytes_from_text(DynamicText.from_static(contents)),
                )
            )
        source_buffer = DynamicBytes(source_capacity)
        event_buffer = i64_vector_new(source_capacity * 8)
        units_cell = ir_emulator._Cell(value=units, initialized=True, mutable=False)
        source_cell = ir_emulator._Cell(value=source_buffer, initialized=True)
        events_cell = ir_emulator._Cell(value=event_buffer, initialized=True)
        obs = BootstrapObserver()
        status = ir_emulator._execute_function(
            compiled_functions,
            compiler_entry,
            (
                ir_emulator.ReferenceValue(units_cell, 0, False),
                DynamicText.from_static("app"),
                ir_emulator.ReferenceValue(source_cell, 0, True),
                ir_emulator.ReferenceValue(events_cell, 0, True),
            ),
            None,
            static_strings,
            HostExecutionContext(),
            obs,
        )
        assert status == 0, f"Stage 2 returned non-zero status {status}"
        c_source = source_cell.value.to_bytes()
        c_cells = [int(v) for v in events_cell.value]
        digest = hashlib.sha256(c_source + b"|" + ",".join(map(str, c_cells)).encode("ascii")).hexdigest()
        return status, obs.steps, digest

    steps_ref = None
    digest_ref = None
    for _ in range(warmups):
        _, st, dg = run_once()
        steps_ref = st
        digest_ref = dg

    timings: list[float] = []
    for _ in range(samples):
        t0 = time.perf_counter()
        _, st, dg = run_once()
        dt = time.perf_counter() - t0
        if steps_ref is not None:
            assert st == steps_ref, f"step drift: {st} != {steps_ref}"
            assert dg == digest_ref, f"digest drift: {dg} != {digest_ref}"
        else:
            steps_ref = st
            digest_ref = dg
        timings.append(dt)

    profile_top: list[dict[str, object]] = []
    if do_profile:
        pr = cProfile.Profile()
        pr.enable()
        _, st_p, dg_p = run_once()
        pr.disable()
        assert st_p == steps_ref and dg_p == digest_ref
        stats = pstats.Stats(pr, stream=io.StringIO())
        sorted_items = sorted(stats.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:15]
        for (filename, lineno, funcname), (cc, nc, tt, ct, _callers) in sorted_items:
            rel_file = filename
            try:
                rel_file = str(Path(filename).resolve().relative_to(repo_root.resolve())).replace("\\", "/")
            except ValueError:
                rel_file = Path(filename).name
            profile_top.append(
                {
                    "function": f"{rel_file}:{lineno}({funcname})",
                    "ncalls": nc,
                    "tottime_s": round(tt, 4),
                    "cumtime_s": round(ct, 4),
                }
            )

    med = statistics.median(timings)
    return {
        "python_version": platform.python_version(),
        "compile_b_s": round(compile_b_s, 4),
        "stage2_steps": steps_ref,
        "output_sha256": digest_ref,
        "samples_s": [round(x, 4) for x in timings],
        "median_s": round(med, 4),
        "min_s": round(min(timings), 4),
        "max_s": round(max(timings), 4),
        "steps_per_sec": round((steps_ref or 0) / med, 1) if med > 0 else 0.0,
        "profile_stage2_top15": profile_top,
    }


def _discover_pythons(explicit: list[str] | None) -> list[tuple[str, str]]:
    if explicit:
        out: list[tuple[str, str]] = []
        for item in explicit:
            label, exe = item.split("=", 1) if "=" in item else (item, item)
            out.append((label, exe))
        return out
    candidates: list[tuple[str, str]] = []
    for minor in ("3.11", "3.12", "3.13"):
        if platform.system() == "Windows":
            proc = subprocess.run(
                ["py", f"-{minor}", "-c", "import sys; print(sys.executable)"],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                candidates.append((minor, proc.stdout.strip()))
        else:
            exe = shutil.which(f"python{minor}")
            if exe:
                candidates.append((minor, exe))
    if not candidates:
        candidates.append((f"{sys.version_info.major}.{sys.version_info.minor}", sys.executable))
    return candidates


def _ensure_worktree(tmp: Path, name: str, commit: str) -> Path:
    wt = tmp / name
    subprocess.run(
        ["git", "-C", str(ROOT), "worktree", "add", "--detach", str(wt), commit],
        check=True,
        capture_output=True,
        text=True,
    )
    return wt


def _remove_worktree(wt: Path) -> None:
    subprocess.run(
        ["git", "-C", str(ROOT), "worktree", "remove", "--force", str(wt)],
        capture_output=True,
        text=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--pythons", nargs="*", default=None)
    parser.add_argument("--main-commit", default=MAIN_COMMIT)
    parser.add_argument("--pr9-before-commit", default=PR9_BEFORE_COMMIT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.worker:
        result = _run_stage2_worker(
            args.repo_root.resolve(),
            samples=args.samples,
            warmups=args.warmups,
            do_profile=args.profile,
        )
        print(json.dumps(result))
        return

    pythons = _discover_pythons(args.pythons)
    head_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    main_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", args.main_commit], text=True
    ).strip()
    pr9_before_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", args.pr9_before_commit], text=True
    ).strip()

    tmp = Path(tempfile.mkdtemp(prefix="s3_bench_ir_emu_"))
    wt_main = _ensure_worktree(tmp, "main", main_sha)
    wt_pr9_before = _ensure_worktree(tmp, "pr9_before", pr9_before_sha)

    targets = [
        ("main_9cdf8b7", main_sha, wt_main),
        ("pr9_before_d4ec341", pr9_before_sha, wt_pr9_before),
        ("pr9_after_opt", head_sha, ROOT),
    ]

    results: dict[str, dict[str, object]] = {}
    digests: set[str] = set()
    steps_set: set[int] = set()

    try:
        for py_label, py_exe in pythons:
            py_entry: dict[str, object] = {}
            for tag, sha, repo_path in targets:
                do_prof = py_label == "3.12"
                cmd = [
                    py_exe,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--repo-root",
                    str(repo_path),
                    "--samples",
                    str(args.samples),
                    "--warmups",
                    str(args.warmups),
                ]
                if do_prof:
                    cmd.append("--profile")
                print(f"[bench] python={py_label} target={tag} ({sha[:7]}) profile={do_prof} ...", flush=True)
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"worker failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                    )
                data = json.loads(proc.stdout.strip().splitlines()[-1])
                data["commit"] = sha
                py_entry[tag] = data
                digests.add(str(data["output_sha256"]))
                steps_set.add(int(data["stage2_steps"]))
                print(
                    f"  -> median={data['median_s']:.3f}s ({data['steps_per_sec']:,.0f} steps/s) steps={data['stage2_steps']:,}",
                    flush=True,
                )

            m_main = float(py_entry["main_9cdf8b7"]["median_s"])  # type: ignore[index]
            m_before = float(py_entry["pr9_before_d4ec341"]["median_s"])  # type: ignore[index]
            m_after = float(py_entry["pr9_after_opt"]["median_s"])  # type: ignore[index]
            py_entry["speedup_after_vs_main"] = round(m_main / m_after, 3) if m_after > 0 else 0.0
            py_entry["speedup_after_vs_pr9_before"] = round(m_before / m_after, 3) if m_after > 0 else 0.0
            py_entry["pr9_before_vs_main_ratio"] = round(m_before / m_main, 3) if m_main > 0 else 0.0
            results[py_label] = py_entry
    finally:
        _remove_worktree(wt_main)
        _remove_worktree(wt_pr9_before)
        shutil.rmtree(tmp, ignore_errors=True)

    assert len(digests) == 1, f"Stage 2 output SHA-256 mismatch across commits/Pythons: {digests}"
    assert len(steps_set) == 1, f"Stage 2 IR step count mismatch across commits/Pythons: {steps_set}"

    payload = {
        "schema": "s3-ir-emulator-phase3b-evidence-v1",
        "workload": (
            "Stage-2 compiled-B self-compilation: compiled 7-module compiler_ng "
            "executing ng_emit_source_set on app+character_classes+lexer+types "
            "via ir_emulator._execute_function with BootstrapObserver"
        ),
        "methodology": {
            "samples": args.samples,
            "warmups": args.warmups,
            "same_machine": True,
            "commits_compared": {
                "main": main_sha,
                "pr9_before": pr9_before_sha,
                "pr9_after": head_sha,
            },
            "exact_step_count": next(iter(steps_set)),
            "exact_output_sha256": next(iter(digests)),
        },
        "cpu": collect_cpu_info(),
        "local_stage2_by_python": results,
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote evidence JSON to {args.out}", flush=True)
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
