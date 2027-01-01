"""Isolated child-process CPU/RSS measurement wrapper for benchmark tools."""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cwd", type=Path)
    args, command = parser.parse_known_args()
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a child command is required")
    started = time.perf_counter()
    child = subprocess.run(command, cwd=args.cwd, capture_output=True)
    elapsed = time.perf_counter() - started
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = {
        "returncode": child.returncode,
        "child_wall_seconds": elapsed,
        "cpu_user_seconds": usage.ru_utime,
        "cpu_system_seconds": usage.ru_stime,
        "peak_rss_bytes": int(usage.ru_maxrss * 1024),
        "stderr": child.stderr.decode("utf-8", errors="replace")[-4000:],
    }
    print(json.dumps(result, sort_keys=True))
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
