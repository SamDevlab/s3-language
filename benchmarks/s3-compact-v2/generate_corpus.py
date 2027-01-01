"""Generate the deterministic, license-free S3 Compact V2 research corpus."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import struct


DEFAULT_SIZES = (1024, 16 * 1024, 64 * 1024)
SEED = 0x53334320261107
TEXT = (
    "Compressão sem perdas preserva cada byte; dados repetidos podem reduzir o arquivo. "
    "Lossless compression restores every byte; repeated data can reduce file size.\n"
).encode("utf-8")
S3_SOURCE = (
    b"module corpus_codec\n\n"
    b"fn identity(value: i64) -> i64:\n"
    b"    return value\n"
)
PYTHON_SOURCE = (
    b"def identity(value: bytes) -> bytes:\n"
    b"    return value\n\n"
    b"def checksum(data: bytes) -> int:\n"
    b"    return sum(data) & 0xFFFFFFFF\n"
)


def _fit_with_comments(prefix: bytes, target: int, marker: bytes) -> bytes:
    if len(prefix) >= target:
        return prefix[:target]
    out = bytearray(prefix)
    line = marker + b" synthetic corpus line\n"
    while len(out) + len(line) < target:
        out.extend(line)
    remaining = target - len(out)
    if remaining:
        if remaining == 1:
            out.extend(b"\n")
        else:
            out.extend(marker + b"x" * (remaining - len(marker) - 1) + b"\n")
    return bytes(out[:target])


def _json_sample(target: int) -> bytes:
    head = b'{"schema":"s3c-v2","records":['
    tail = b"]}"
    row = b'{"id":17,"zone":"north","kind":"sensor","unit":"C","value":23.5}'
    rows = []
    used = len(head) + len(tail)
    while used + len(row) + (1 if rows else 0) <= target:
        used += len(row) + (1 if rows else 0)
        rows.append(row)
    body = head + b",".join(rows) + tail
    return body + b" " * max(0, target - len(body))


def _csv_sample(target: int) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("timestamp", "zone", "kind", "unit", "reading"))
    index = 0
    while output.tell() < target:
        writer.writerow((index % 60, "north", "temperature", "C", 23.5 + (index % 3)))
        index += 1
    return output.getvalue().encode("utf-8")[:target]


def _numeric_sample(target: int) -> bytes:
    count = target // 4
    values = (struct.pack("<I", (index // 4) * 17 + (index % 4)) for index in range(count))
    return b"".join(values) + bytes(target % 4)


def _binary_sample(target: int) -> bytes:
    output = bytearray()
    index = 0
    while len(output) < target:
        output.extend(b"S3B2")
        output.extend(struct.pack("<I", index))
        output.extend(bytes(((index * 29 + offset * 7) & 255) for offset in range(24)))
        index += 1
    return bytes(output[:target])


def _project_files(target: int) -> dict[str, bytes]:
    parts = {
        "README.md": b"# Synthetic S3 project\n\nLossless codec fixture.\n",
        "src/main.s3": S3_SOURCE,
        "src/codec.py": PYTHON_SOURCE,
        "tests/test_codec.py": b"def test_identity() -> None:\n    assert identity(b'abc') == b'abc'\n",
    }
    names = list(parts)
    base = sum(len(value) for value in parts.values())
    extra = max(0, target - base)
    quotient, remainder = divmod(extra, len(names))
    result = {}
    for index, name in enumerate(names):
        value = parts[name]
        amount = quotient + (1 if index < remainder else 0)
        marker = b"#" if name.endswith((".s3", ".py")) else b"#"
        result[name] = _fit_with_comments(value, len(value) + amount, marker)
    return result


def build_samples(size: int, seed: int) -> dict[str, bytes | dict[str, bytes]]:
    random_data = random.Random(seed + size).randbytes(size)
    pseudo_random_data = random.Random(seed + size + 2).randbytes(size)
    compressed_source = random.Random(seed + size + 1).randbytes(max(0, size - 64))
    return {
        "text-bilingual": (TEXT * ((size + len(TEXT) - 1) // len(TEXT)))[:size],
        "source-s3": _fit_with_comments(S3_SOURCE, size, b"#"),
        "source-python": _fit_with_comments(PYTHON_SOURCE, size, b"#"),
        "json-structured": _json_sample(size),
        "csv-repetitive": _csv_sample(size),
        "numeric-structured": _numeric_sample(size),
        "binary-varied": _binary_sample(size),
        "highly-repetitive": b"A" * size,
        "high-entropy-random": random_data,
        "pseudo-random-fixed-seed": pseudo_random_data,
        "already-compressed-gzip": gzip.compress(compressed_source, compresslevel=6, mtime=0),
        "project-multifile": _project_files(size),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/s3-compact-v2/corpus"))
    parser.add_argument("--sizes", nargs="+", type=int, default=list(DEFAULT_SIZES))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if not args.sizes or any(size < 1024 or size > 16 * 1024 * 1024 for size in args.sizes):
        parser.error("each target size must be between 1 KiB and 16 MiB")

    manifest: dict[str, object] = {
        "schema_version": "1.0.0",
        "origin": "synthetic fixtures generated by this script; no external corpus data",
        "seed": args.seed,
        "target_sizes_bytes": args.sizes,
        "files": [],
    }
    for size in args.sizes:
        for category, sample in build_samples(size, args.seed).items():
            stem = f"{category}-{size}B"
            if isinstance(sample, dict):
                for relative, content in sample.items():
                    path = args.output_dir / f"{stem}.project" / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                    manifest["files"].append({
                        "path": path.relative_to(args.output_dir).as_posix(),
                        "category": category,
                        "target_size_bytes": size,
                        "actual_size_bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    })
                continue
            path = args.output_dir / f"{stem}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(sample)
            manifest["files"].append({
                "path": path.relative_to(args.output_dir).as_posix(),
                "category": category,
                "target_size_bytes": size,
                "actual_size_bytes": len(sample),
                "sha256": hashlib.sha256(sample).hexdigest(),
            })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"generated {len(manifest['files'])} files in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
