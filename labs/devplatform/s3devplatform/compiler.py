"""Compiler access for the current S3 repository checkout."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from labs._shared.compiler import compiler_root, current_compiler_sha


class CompilerUnavailableError(RuntimeError):
    """The current S3 compiler sources cannot be loaded."""


def compiler_status() -> dict[str, object]:
    root = compiler_root()
    return {
        "available": (root / "bootstrap" / "s3" / "pipeline.py").is_file(),
        "path": str(root),
        "actual_sha": current_compiler_sha(),
    }


def require_compiler_checkout() -> Path:
    root = compiler_root()
    if not (root / "bootstrap" / "s3" / "pipeline.py").is_file():
        raise CompilerUnavailableError(f"S3 compiler sources are missing under {root}")
    return root


def load_compiler_module(module: str):
    """Import a compiler module from this S3 checkout, without a SHA pin."""

    root = require_compiler_checkout()
    existing = sys.modules.get("bootstrap")
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file is None or not Path(existing_file).resolve().is_relative_to(root):
            raise CompilerUnavailableError(
                "a different 'bootstrap' package is already loaded; refusing mixed compiler imports"
            )
    location = str(root)
    if location not in sys.path:
        sys.path.insert(0, location)
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise CompilerUnavailableError(f"could not import S3 compiler module {module}") from error