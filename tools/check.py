"""Local verification runner for S3 (replaces remote CI while Actions is unavailable).

Usage:
    python tools/check.py [core|labs|all] [--timeout SECONDS] [--lab NAME]

Targets:
    core  fast compiler checks: pytest -m "s3_fast or s3_contract" over tests/ (default limit 900 s)
    labs  one target per labs/<name>/tests directory (default limit 600 s each); a lab must have >= 1 passing test

Prints one line per target:
    CHECK <target>: passed=<n> failed=<n> skipped=<n> status=<PASS|FAIL|TIMEOUT>
Exit code is 0 only when every target has status PASS. Skips are reported, never counted as passes.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_TIMEOUT_S = 900
LAB_TIMEOUT_S = 600
CORE_ARGS = [
    "-m", "s3_fast or s3_contract",
    "-n", "auto",
    "-q",
    "-p", "no:cacheprovider",
    "-o", "addopts=",
    "--continue-on-collection-errors",
    "-rfE",
    "tests",
]
LAB_ARGS = ["-q", "-p", "no:cacheprovider", "-o", "addopts=", "--continue-on-collection-errors", "-rfE", "tests"]

_COUNT = re.compile(r"(\d+) (passed|failed|skipped|errors?)\b")
_FAILURE = re.compile(r"^(?:FAILED|ERROR) (\S+)")


@dataclass(frozen=True)
class TargetResult:
    name: str
    passed: int
    failed: int
    skipped: int
    status: str
    failures: tuple[str, ...] = ()


def parse_summary(output: str) -> tuple[int, int, int]:
    """Return (passed, failed, skipped) from pytest's final summary; errors count as failures."""
    passed = failed = skipped = 0
    lines = [line for line in output.splitlines() if line.strip()]
    summary = next((line for line in reversed(lines) if _COUNT.search(line) or "no tests ran" in line), "")
    for number, kind in _COUNT.findall(summary):
        value = int(number)
        if kind == "passed":
            passed += value
        elif kind == "skipped":
            skipped += value
        else:
            failed += value
    return passed, failed, skipped


def result_from_output(name: str, output: str, *, returncode: int, require_passed: bool) -> TargetResult:
    passed, failed, skipped = parse_summary(output)
    ok = failed == 0 and returncode in (0, 5) and (passed > 0 or not require_passed)
    if require_passed and passed == 0:
        ok = False
    failures = tuple(dict.fromkeys(m.group(1) for line in output.splitlines() if (m := _FAILURE.match(line))))
    return TargetResult(name, passed, failed, skipped, "PASS" if ok else "FAIL", failures)


def _kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def run_target(
    name: str,
    pytest_args: list[str],
    timeout_s: int,
    *,
    cwd: Path = ROOT,
    require_passed: bool = False,
    env: dict[str, str] | None = None,
) -> TargetResult:
    """Run pytest in a subprocess with a hard wall-clock limit (the whole process tree is killed on timeout)."""
    popen_kwargs: dict = {"cwd": str(cwd), "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True,
                          "encoding": "utf-8", "errors": "replace", "env": env}
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen([sys.executable, "-m", "pytest", *pytest_args], **popen_kwargs)
    try:
        output, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        return TargetResult(name, 0, 0, 0, "TIMEOUT")
    return result_from_output(name, output, returncode=proc.returncode, require_passed=require_passed)


def format_result(result: TargetResult) -> str:
    return (f"CHECK {result.name}: passed={result.passed} failed={result.failed} "
            f"skipped={result.skipped} status={result.status}")


def format_failures(result: TargetResult) -> list[str]:
    return [f"  FAILED {node}" for node in result.failures]


def _report(result: TargetResult) -> None:
    print(format_result(result), flush=True)
    for line in format_failures(result):
        print(line, flush=True)


def exit_code(results: list[TargetResult]) -> int:
    return 0 if all(r.status == "PASS" for r in results) else 1


def lab_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for lab targets: the repository root comes first on PYTHONPATH (labs import bootstrap.s3)."""
    env = dict(os.environ if base is None else base)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing if existing else "")
    return env


def lab_dirs(only: str | None = None) -> list[Path]:
    labs = ROOT / "labs"
    if not labs.is_dir():
        return []
    found = sorted(p for p in labs.iterdir() if (p / "tests").is_dir() and not p.name.startswith("_"))
    return [p for p in found if only is None or p.name == only]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", nargs="?", default="core", choices=("core", "labs", "all"))
    parser.add_argument("--timeout", type=int, default=None, help="seconds per target")
    parser.add_argument("--lab", default=None, help="run only labs/<NAME>")
    args = parser.parse_args(argv)

    results: list[TargetResult] = []
    if args.target in ("core", "all"):
        result = run_target("core", CORE_ARGS, args.timeout or CORE_TIMEOUT_S)
        _report(result)
        results.append(result)
    if args.target in ("labs", "all"):
        labs = lab_dirs(args.lab)
        if not labs:
            print("CHECK labs: none" if args.lab is None else f"CHECK labs/{args.lab}: not found", flush=True)
            if args.lab is not None:
                results.append(TargetResult(f"labs/{args.lab}", 0, 0, 0, "FAIL"))
        for lab in labs:
            result = run_target(f"labs/{lab.name}", LAB_ARGS, args.timeout or LAB_TIMEOUT_S, cwd=lab,
                                require_passed=True, env=lab_env())
            _report(result)
            results.append(result)
    return exit_code(results)


if __name__ == "__main__":
    raise SystemExit(main())
