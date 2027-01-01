#!/usr/bin/env python3
"""Run bounded V8 local validation gates in isolated sequential processes.

The full repository pass intentionally stops on the first reproducible failure.
S3 Compact modules and selected renderer/API modules then run independently so
one failure or hang cannot suppress unrelated results. Run this under Linux or
WSL from the repository root; it does not modify source files or fixtures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
from typing import Any


DEFAULT_REVISION = "16798db296a1bd009d0a1797de6dd907dd32a81a"
DEFAULT_MODULE_TIMEOUT_SECONDS = 180
DEFAULT_FIRST_FAILURE_TIMEOUT_SECONDS = 180
DEFAULT_MEMORY_LIMIT_MIB = 4096
FAULTHANDLER_TIMEOUT_SECONDS = 45


def _tail(text: str, limit: int = 10000) -> str:
    return text[-limit:]


def _resource_preexec(memory_limit_mib: int):
    address_space = memory_limit_mib * 1024 * 1024

    def apply_limits() -> None:
        os.setsid()
        resource.setrlimit(resource.RLIMIT_AS, (address_space, address_space))

    return apply_limits


def _parse_pytest_counts(output: str) -> dict[str, int] | None:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    summary = next((line for line in reversed(lines) if re.search(r"\bin\s+[0-9.]+s\s*$", line)), None)
    if summary is None:
        return None
    prefix = summary.rsplit(" in ", 1)[0]
    result = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    for number, key in re.findall(r"(\d+)\s+(passed|failed|skipped|error|errors)", prefix):
        result["errors" if key.startswith("error") else key] += int(number)
    return result


def _classify(returncode: int | None, timed_out: bool, output: str) -> str:
    if timed_out:
        return "TIMEOUT"
    if returncode == 0:
        return "PASS"
    if "FAILED " in output or re.search(r"\b\d+ failed\b", output):
        return "TEST_FAILURE"
    if "ERROR " in output or re.search(r"\b\d+ errors?\b", output):
        return "TEST_ERROR"
    return "COMMAND_FAILURE"


def _run_command(
    name: str,
    command: list[str],
    *,
    cwd: Path,
    log_path: Path,
    timeout_seconds: int,
    memory_limit_mib: int,
) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    started_at = time.time()
    started = time.perf_counter()
    timed_out = False
    returncode: int | None = None
    with log_path.open("wb") as log_stream:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=environment,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            start_new_session=False,
            preexec_fn=_resource_preexec(memory_limit_mib),
        )
        try:
            returncode = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            returncode = process.returncode
    duration = time.perf_counter() - started
    output = log_path.read_text(encoding="utf-8", errors="replace")
    relative_log = log_path.relative_to(cwd).as_posix()
    return {
        "name": name,
        "command": command,
        "status": _classify(returncode, timed_out, output),
        "exit_code": returncode,
        "started_unix_seconds": started_at,
        "duration_seconds": duration,
        "timeout_seconds": timeout_seconds,
        "memory_limit_mib": memory_limit_mib,
        "pytest_counts": _parse_pytest_counts(output),
        "log_file": relative_log,
        "output_tail": _tail(output),
    }


def _compile_python_tree(repo: Path) -> dict[str, Any]:
    started = time.perf_counter()
    checked = 0
    failures: list[dict[str, str]] = []
    for source in sorted((repo / "s3_compact").rglob("*.py")):
        if "__pycache__" in source.parts:
            continue
        checked += 1
        try:
            text = source.read_text(encoding="utf-8")
            compile(text, str(source), "exec")
        except (OSError, SyntaxError, UnicodeError) as error:
            failures.append({"path": source.relative_to(repo).as_posix(), "error": str(error)})
    return {
        "name": "python-syntax-compile-s3-compact",
        "command": "python compile() over each s3_compact/**/*.py; no bytecode written",
        "status": "PASS" if not failures else "COMMAND_FAILURE",
        "duration_seconds": time.perf_counter() - started,
        "files_checked": checked,
        "failures": failures,
    }


def _input_fingerprint(repo: Path, test_paths: list[Path]) -> dict[str, str]:
    """Track source/test inputs so concurrent edits invalidate the matrix."""

    relevant_roots = ("s3_compact", "bootstrap/s3", "tools", ".github/workflows")
    excluded_parts = {"__pycache__", ".pytest_cache"}
    files: list[Path] = [repo / "pyproject.toml"]
    for root_name in relevant_roots:
        root = repo / root_name
        if root.exists():
            files.extend(
                path for path in root.rglob("*")
                if path.is_file() and not any(part in excluded_parts for part in path.parts)
            )
    files.extend(path for path in test_paths if path.exists())
    unique = sorted(set(files), key=lambda path: path.relative_to(repo).as_posix().encode("utf-8"))
    result: dict[str, str] = {}
    for path in unique:
        relative = path.relative_to(repo).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        result[relative] = digest
    return result


def _environment(repo: Path, memory_limit_mib: int) -> dict[str, Any]:
    pytest_version = subprocess.run(
        [sys.executable, "-m", "pytest", "--version"],
        cwd=repo,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    fixture = repo / "tests/golden/assembly_renderer_candidate_actual/first.assembly.txt"
    fixture_bytes = fixture.read_bytes() if fixture.exists() else b""
    crlf_pairs = fixture_bytes.count(b"\r\n")
    cgroup_max: str | None = None
    memory_max_path = Path("/sys/fs/cgroup/memory.max")
    if memory_max_path.exists():
        cgroup_max = memory_max_path.read_text(encoding="ascii", errors="replace").strip()
    return {
        "system": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "python_executable": sys.executable,
        "pytest": pytest_version.stdout.strip(),
        "working_directory": str(repo),
        "memory_limit_per_child_mib": memory_limit_mib,
        "cgroup_memory_max": cgroup_max,
        "first_assembly_actual_fixture_bytes": len(fixture_bytes),
        "first_assembly_actual_fixture_crlf_pairs": crlf_pairs,
        "first_assembly_actual_fixture_standalone_lf_bytes": fixture_bytes.count(b"\n") - crlf_pairs,
        "first_assembly_actual_fixture_contains_crlf": crlf_pairs > 0,
        "ruff_available": shutil.which("ruff") is not None,
        "pytest_timeout_plugin_available": _pytest_timeout_plugin_available(repo),
        "wsl_git_note": (
            "Git commands may not resolve this checkout's Windows .git pointer from WSL; "
            "run git status/config from Windows PowerShell."
        ),
    }


def _pytest_timeout_plugin_available(repo: Path) -> bool:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--help"],
        cwd=repo,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return "pytest-timeout" in result.stdout.lower()


def run_matrix(
    repo: Path,
    *,
    revision: str,
    output_path: Path,
    module_timeout: int,
    suite_timeout: int,
    memory_limit_mib: int,
    scope: str,
) -> dict[str, Any]:
    if os.name != "posix" or not hasattr(os, "setsid"):
        raise RuntimeError("run this bounded process-group harness under Linux or WSL")
    repo = repo.resolve(strict=True)
    output_path = output_path.resolve(strict=False)
    if repo == output_path or repo in output_path.parents:
        # The JSON result is deliberately allowed under this repository, but it
        # must stay under benchmarks/s3-compact-v8 and never overlap test data.
        expected_dir = (repo / "benchmarks/s3-compact-v8").resolve(strict=False)
        if expected_dir not in output_path.parents:
            raise ValueError("--output inside the repository must be under benchmarks/s3-compact-v8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_root = output_path.parent / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    env = _environment(repo, memory_limit_mib)
    python = sys.executable
    pytest = [python, "-m", "pytest"]
    records: list[dict[str, Any]] = []

    all_compact_modules = sorted(path.name for path in (repo / "tests").glob("test_s3_compact*.py"))
    versioned_modules = ["test_s3_compact.py"] + sorted(
        name for name in all_compact_modules
        if re.fullmatch(r"test_s3_compact_v[2-7](?:_[a-z0-9_]+)?\.py", name)
    )
    renderer_modules = [
        "tests/test_assembly_program_text_adapter.py",
        "tests/test_assembly_program_render.py",
        "tests/test_assembly_renderer_candidate_readiness.py",
        "tests/test_compare_assembly_renderer.py",
    ]
    cli_module = ["tests/test_cli.py"]
    if scope == "all":
        selected_modules = all_compact_modules
        selected_extra_paths = [repo / path for path in (*renderer_modules, *cli_module)]
    elif scope == "versioned":
        selected_modules = versioned_modules
        selected_extra_paths = []
    elif scope == "renderer":
        selected_modules = []
        selected_extra_paths = [repo / path for path in renderer_modules]
    else:
        raise ValueError("scope must be all, versioned, or renderer")
    selected_test_paths = [repo / "tests" / name for name in selected_modules] + selected_extra_paths
    fingerprint_before = _input_fingerprint(repo, selected_test_paths)

    records.append(_compile_python_tree(repo))

    if scope == "all":
        first_suite_command = pytest + [
            "-x", "-vv", "-o", "addopts=", "-o", f"faulthandler_timeout={FAULTHANDLER_TIMEOUT_SECONDS}",
            "--tb=long",
        ]
        records.append(_run_command(
            "full-repository-first-failure",
            first_suite_command,
            cwd=repo,
            log_path=log_root / "full_repository_first_failure.log",
            timeout_seconds=suite_timeout,
            memory_limit_mib=memory_limit_mib,
        ))

    for module in selected_modules:
        module_command = pytest + [
            "-q", "-o", "addopts=", "-o", f"faulthandler_timeout={FAULTHANDLER_TIMEOUT_SECONDS}",
            "--tb=long", f"tests/{module}",
        ]
        records.append(_run_command(
            f"s3-compact:{module}",
            module_command,
            cwd=repo,
            log_path=log_root / f"{module}.log",
            timeout_seconds=module_timeout,
            memory_limit_mib=memory_limit_mib,
        ))

    for module_path in selected_extra_paths:
        module = module_path.relative_to(repo).as_posix()
        if not (repo / module).exists():
            continue
        module_command = pytest + [
            "-q", "-o", "addopts=", "-o", f"faulthandler_timeout={FAULTHANDLER_TIMEOUT_SECONDS}",
            "--tb=long", module,
        ]
        records.append(_run_command(
            f"isolated:{Path(module).stem}",
            module_command,
            cwd=repo,
            log_path=log_root / f"{Path(module).stem}.log",
            timeout_seconds=module_timeout,
            memory_limit_mib=memory_limit_mib,
        ))

    compact_records = [record for record in records if str(record["name"]).startswith("s3-compact:")]
    first_suite = next(
        (record for record in records if record["name"] == "full-repository-first-failure"),
        None,
    )
    fingerprint_after = _input_fingerprint(repo, selected_test_paths)
    changed_inputs = sorted(
        path for path in set(fingerprint_before) | set(fingerprint_after)
        if fingerprint_before.get(path) != fingerprint_after.get(path)
    )
    stability_record = {
        "name": "validation-input-stability",
        "status": "PASS" if not changed_inputs else "INVALIDATED_SOURCE_MUTATION",
        "files_at_start": len(fingerprint_before),
        "files_at_end": len(fingerprint_after),
        "start_manifest_sha256": hashlib.sha256(
            json.dumps(fingerprint_before, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "end_manifest_sha256": hashlib.sha256(
            json.dumps(fingerprint_after, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "changed_paths": changed_inputs,
    }
    records.append(stability_record)
    result = {
        "campaign": "S3_COMPACT_V8",
        "artifact": "bounded_local_validation_matrix",
        "schema_version": "1.0.0",
        "head_revision": revision,
        "scope": scope,
        "environment": env,
        "limits": {
            "first_failure_suite_timeout_seconds": suite_timeout,
            "module_timeout_seconds": module_timeout,
            "faulthandler_timeout_seconds": FAULTHANDLER_TIMEOUT_SECONDS,
            "memory_limit_mib_per_child": memory_limit_mib,
            "execution": "sequential; each pytest module is a separate process group",
        },
        "status": {
            "full_repository_tests": (
                "NOT_RUN_BY_SCOPE" if first_suite is None else (
                    "STOPPED_ON_FIRST_REPRODUCIBLE_FAILURE" if first_suite["status"] == "TEST_FAILURE"
                    else first_suite["status"]
                )
            ),
            "s3_compact_modules": (
                "PASS" if compact_records and all(record["status"] == "PASS" for record in compact_records)
                else ("NOT_RUN_BY_SCOPE" if not compact_records else "PARTIAL_OR_FAILED")
            ),
            "test_module_count": len(selected_modules),
            "unrun_full_suite_after_first_failure": scope == "all",
            "validation_input_stability": stability_record["status"],
        },
        "module_matrix": records,
        "notes": [
            "No compiler/native source or fixture is modified by this harness.",
            "The full-suite command is diagnostic and intentionally uses -x; it is not a full-suite pass.",
            "Ruff is reported as available/unavailable; this harness does not install tools or run lint implicitly.",
            "Pytest faulthandler_timeout emits diagnostics, while the outer timeout kills the whole module process group.",
        ],
    }
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="repository root")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="revision label for the report")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/s3-compact-v8/results_local_matrix.json"))
    parser.add_argument("--module-timeout", type=int, default=DEFAULT_MODULE_TIMEOUT_SECONDS)
    parser.add_argument("--suite-timeout", type=int, default=DEFAULT_FIRST_FAILURE_TIMEOUT_SECONDS)
    parser.add_argument("--memory-limit-mib", type=int, default=DEFAULT_MEMORY_LIMIT_MIB)
    parser.add_argument("--scope", choices=("all", "versioned", "renderer"), default="all")
    args = parser.parse_args()
    for name, value in (
        ("--module-timeout", args.module_timeout),
        ("--suite-timeout", args.suite_timeout),
        ("--memory-limit-mib", args.memory_limit_mib),
    ):
        if value < 1:
            parser.error(f"{name} must be positive")
    result = run_matrix(
        args.repo,
        revision=args.revision,
        output_path=args.output,
        module_timeout=args.module_timeout,
        suite_timeout=args.suite_timeout,
        memory_limit_mib=args.memory_limit_mib,
        scope=args.scope,
    )
    print(f"campaign={result['campaign']} head={result['head_revision']}")
    print(f"scope={result['scope']}")
    print(f"full_repository_tests={result['status']['full_repository_tests']}")
    print(f"s3_compact_modules={result['status']['s3_compact_modules']} ({result['status']['test_module_count']} modules)")
    for record in result["module_matrix"]:
        if record["name"] != "python-syntax-compile-s3-compact":
            elapsed = record.get("duration_seconds")
            suffix = f" ({elapsed:.2f}s)" if isinstance(elapsed, (int, float)) else ""
            print(f"{record['name']}: {record['status']}{suffix}")
    print(f"report={args.output.resolve(strict=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
