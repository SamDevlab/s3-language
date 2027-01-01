"""Helpers for labs that use the compiler in this checkout."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


def compiler_root() -> Path:
    """Return the root of the S3 checkout that contains this helper."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "bootstrap" / "s3" / "ternary.py").is_file():
        raise RuntimeError(f"S3 compiler sources were not found under {root}")
    return root


def current_compiler_sha() -> str:
    """Return this checkout's current Git HEAD without requiring a clean tree."""
    completed = subprocess.run(
        ["git", "-C", str(compiler_root()), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    value = completed.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise RuntimeError(f"unexpected S3 Git revision: {value!r}")
    return value
