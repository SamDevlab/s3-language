"""Compile and run the bounded C bridge stub harness with ASan and UBSan."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
BRIDGE = ROOT / "s3_compact" / "native_bridge.c"
HARNESS = ROOT / "benchmarks" / "s3-compact-v8" / "bridge_sanitizer_harness.c"


def run(args: argparse.Namespace) -> dict[str, Any]:
    compiler = shutil.which(args.compiler)
    if compiler is None:
        return {"status": "NOT_AVAILABLE", "compiler": args.compiler, "reason": "compiler not found"}
    version = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=False)
    result: dict[str, Any] = {
        "campaign": "S3_COMPACT_V8",
        "experiment": "native_bridge_asan_ubsan_stub_harness",
        "status": "NOT_RUN",
        "compiler": compiler,
        "compiler_version": (version.stdout + version.stderr).splitlines()[0] if version.returncode == 0 else "unknown",
        "sanitizers": ["address", "undefined"],
        "scope": "C ABI bridge allocation, argument checks, copies, and workspace lifecycle; native S3 export symbols are deterministic stubs",
        "native_s3_kernel_coverage": "NOT_COVERED; actual S3 kernels are validated by separate Linux x86-64 native codec tests",
        "inputs": {"bridge_sha256": __import__("hashlib").sha256(BRIDGE.read_bytes()).hexdigest(), "harness_sha256": __import__("hashlib").sha256(HARNESS.read_bytes()).hexdigest()},
    }
    flags = ["-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fno-omit-frame-pointer", "-fsanitize=address,undefined"]
    with tempfile.TemporaryDirectory(prefix="s3c-v8-asan-ubsan-") as temp_name:
        executable = Path(temp_name) / "bridge-sanitized"
        compile_command = [compiler, *flags, str(BRIDGE), str(HARNESS), "-o", str(executable)]
        compile_started = time.perf_counter()
        built = subprocess.run(compile_command, capture_output=True, text=True, timeout=args.timeout, check=False)
        result["compile"] = {
            "returncode": built.returncode,
            "elapsed_seconds": time.perf_counter() - compile_started,
            "command": compile_command,
            "stdout": built.stdout[-3000:],
            "stderr": built.stderr[-3000:],
        }
        if built.returncode != 0:
            result["status"] = "FAIL_COMPILE"
        else:
            environment = os.environ.copy()
            environment["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1"
            environment["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            run_started = time.perf_counter()
            try:
                executed = subprocess.run([str(executable)], capture_output=True, text=True, env=environment, timeout=args.timeout, check=False)
                result["run"] = {
                    "returncode": executed.returncode,
                    "elapsed_seconds": time.perf_counter() - run_started,
                    "stdout": executed.stdout[-3000:],
                    "stderr": executed.stderr[-3000:],
                }
                result["status"] = "PASS" if executed.returncode == 0 else "FAIL_SANITIZER"
            except subprocess.TimeoutExpired as error:
                result["run"] = {"returncode": None, "elapsed_seconds": time.perf_counter() - run_started, "stdout": str(error.stdout)[-1000:], "stderr": str(error.stderr)[-1000:]}
                result["status"] = "TIMEOUT"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="cc")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--output", default="benchmarks/s3-compact-v8/results_bridge_sanitizers.json")
    args = parser.parse_args()
    result = run(args)
    Path(args.output).resolve().write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(Path(args.output).resolve())}, sort_keys=True))
    return 0 if result["status"] in {"PASS", "NOT_AVAILABLE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
