#!/usr/bin/env python3
"""Build the small native S3 Compute host API shared library."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOADER_SOURCE = ROOT / "bootstrap" / "s3" / "standalone_loader.c"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/s3/libs3compute_host.so"))
    parser.add_argument("--compiler", default=os.environ.get("CC", "gcc"))
    args = parser.parse_args(argv)

    compiler = shutil.which(args.compiler)
    if compiler is None:
        parser.error(f"C compiler not found: {args.compiler}")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    command = [
        compiler,
        "-std=c11",
        "-O2",
        "-D_FORTIFY_SOURCE=2",
        "-DS3_COMPUTE_HOST_API_LIBRARY",
        "-fstack-protector-strong",
        "-fPIC",
        "-fvisibility=hidden",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        os.fspath(LOADER_SOURCE),
        "-Wl,-z,relro,-z,now",
        "-Wl,--build-id=none",
        "-Wl,-z,defs",
        "-ldl",
        "-o",
        os.fspath(temporary),
    ]
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            sys.stderr.write(result.stderr or result.stdout)
            return result.returncode
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
