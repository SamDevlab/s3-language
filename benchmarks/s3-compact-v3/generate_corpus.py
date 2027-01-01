"""Create deterministic V3 size-tier inputs and an immutable V2 baseline index."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[2]
V2_CORPUS = ROOT / "benchmarks" / "s3-compact-v2" / "corpus"
V3_CORPUS = Path(__file__).resolve().parent / "corpus"
V2_HEAD = "07d6f9e73493db05c4ab21e7deebd80ec758b812"
V3_SIZES = (256 * 1024, 1024 * 1024)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _baseline() -> dict[str, object]:
    manifest_bytes = (V2_CORPUS / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    files = []
    for item in manifest["files"]:
        path = V2_CORPUS / item["path"]
        data = path.read_bytes()
        digest = _sha256(data)
        if digest != item["sha256"]:
            raise ValueError(f"V2 baseline corpus changed: {path}")
        files.append({"path": str(path.relative_to(ROOT).as_posix()), "bytes": len(data), "sha256": digest})
    return {
        "schema_version": "1.0.0",
        "v2_head": V2_HEAD,
        "v2_manifest_path": "benchmarks/s3-compact-v2/corpus/manifest.json",
        "v2_manifest_sha256": _sha256(manifest_bytes),
        "baseline_files": files,
        "immutable": True,
    }


def _make(size: int, category: str, seed: int) -> bytes:
    rng = random.Random(seed)
    if category == "high-entropy-random":
        return bytes(rng.randrange(256) for _ in range(size))
    if category == "far-match":
        prefix_length = min(size // 2, 32 * 1024)
        prefix = bytes(rng.randrange(256) for _ in range(prefix_length))
        repeated = prefix + prefix
        tail_length = size - len(repeated)
        tail = bytes(rng.randrange(256) for _ in range(tail_length))
        return repeated + tail
    if category == "structured-text":
        pattern = (
            b'{"device":"sensor-17","region":"north","unit":"C",'
            b'"value":23.5,"status":"ok"}\n'
        )
        return (pattern * ((size + len(pattern) - 1) // len(pattern)))[:size]
    raise ValueError(f"unknown corpus category {category}")


def generate() -> dict[str, object]:
    V3_CORPUS.mkdir(parents=True, exist_ok=True)
    baseline = _baseline()
    records: list[dict[str, object]] = []
    categories = ("structured-text", "high-entropy-random", "far-match")
    for size in V3_SIZES:
        for category_index, category in enumerate(categories):
            data = _make(size, category, seed=0x533343 + size + category_index * 7919)
            name = f"{category}-{size}B.bin"
            path = V3_CORPUS / name
            path.write_bytes(data)
            records.append({
                "path": name,
                "category": category,
                "size_bytes": len(data),
                "sha256": _sha256(data),
                "origin": "deterministic local synthetic fixture; no external corpus material",
                "license": "not applicable; generated for this benchmark",
            })
    window_rng = random.Random(0x533343 + 16384 + 17 * 7919)
    window_prefix = bytes(window_rng.randrange(256) for _ in range(8192))
    window_data = window_prefix + window_prefix
    window_path = V3_CORPUS / "window-distance-16384B.bin"
    window_path.write_bytes(window_data)
    records.append({
        "path": window_path.name,
        "category": "window-distance",
        "size_bytes": len(window_data),
        "sha256": _sha256(window_data),
        "origin": "deterministic local synthetic far-match fixture; no external corpus material",
        "license": "not applicable; generated for this benchmark",
    })
    corpus_manifest = {
        "schema_version": "1.0.0",
        "seed_scheme": "0x533343 + size + category_index * 7919",
        "sizes_bytes": sorted((*V3_SIZES, 16 * 1024)),
        "files": records,
    }
    (V3_CORPUS / "manifest.json").write_text(json.dumps(corpus_manifest, indent=2) + "\n", encoding="utf-8")
    (Path(__file__).resolve().parent / "v2-baseline.json").write_text(
        json.dumps(baseline, indent=2) + "\n", encoding="utf-8"
    )
    return {"baseline": baseline, "corpus": corpus_manifest}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = generate()
    if args.json:
        output = args.json if args.json.is_absolute() else ROOT / args.json
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"generated {len(result['corpus']['files'])} V3 files and recorded {len(result['baseline']['baseline_files'])} V2 hashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
