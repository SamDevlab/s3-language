#!/usr/bin/env python3
"""Create a deterministic 951-file fixture shaped for extraction profiling.

This is a synthetic filesystem/integrity workload, not CPython source. It uses
compressible byte patterns intentionally; benchmark with RAW groups to isolate
file/hash/filesystem work from native codec costs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FILE_COUNT = 951
RAW_BYTES = 21_557_119
SMALL_FILE_COUNT = 950
SMALL_FILE_BYTES = 1024
LARGE_FILE_BYTES = RAW_BYTES - SMALL_FILE_COUNT * SMALL_FILE_BYTES
LARGE_PATTERN = bytes(range(251)) * 4096


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        file_digest = hashlib.sha256()
        with path.open("rb") as content:
            for chunk in iter(lambda: content.read(1024 * 1024), b""):
                file_digest.update(chunk)
        digest.update(len(relative).to_bytes(4, "little"))
        digest.update(relative)
        digest.update(path.stat().st_size.to_bytes(8, "little"))
        digest.update(file_digest.digest())
    return digest.hexdigest()


def create_fixture(output: Path) -> dict[str, object]:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    small_dir = output / "small"
    large_dir = output / "big"
    small_dir.mkdir(exist_ok=True)
    large_dir.mkdir(exist_ok=True)
    for index in range(SMALL_FILE_COUNT):
        (small_dir / f"{index:04d}.bin").write_bytes(bytes([index % 251]) * SMALL_FILE_BYTES)
    large_path = large_dir / "large.bin"
    remaining = LARGE_FILE_BYTES
    with large_path.open("wb") as content:
        while remaining:
            chunk = LARGE_PATTERN[:min(len(LARGE_PATTERN), remaining)]
            content.write(chunk)
            remaining -= len(chunk)
    return {
        "path": str(output.resolve()),
        "file_count": FILE_COUNT,
        "raw_bytes": RAW_BYTES,
        "small_file_count": SMALL_FILE_COUNT,
        "small_file_bytes_each": SMALL_FILE_BYTES,
        "large_file_path": "big/large.bin",
        "large_file_bytes": LARGE_FILE_BYTES,
        "large_pattern_hex_prefix": LARGE_PATTERN[:16].hex(),
        "tree_sha256": _tree_sha256(output),
        "license": "synthetic; no external corpus or source license",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(create_fixture(args.output), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
