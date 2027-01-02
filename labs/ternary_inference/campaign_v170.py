"""Backfill campaign: S3 v1.7.0 vs v1.6.0 on identical BitNet MatVec / FFN work.

Rebuilds both compilers from git commits in temporary worktrees. The naive C loop
is recorded only as a labeled weak baseline.

    python labs/ternary_inference/campaign_v170.py --out labs/ternary_inference/evidence/campaign_v170_vs_v160.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = ROOT / "labs" / "ternary_inference"
V160 = "5813fa2"
V170 = "cd1e900"


def add_worktree(tmp: Path, name: str, commit: str) -> Path:
    dest = tmp / name
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(dest), commit], check=True)
    emitter = dest / "bootstrap" / "s3" / "backends" / "x86_64" / "emitter.py"
    text = emitter.read_text(encoding="utf-8")
    if "movsx rax, eax" in text:
        emitter.write_text(text.replace("movsx rax, eax", "movsxd rax, eax"), encoding="utf-8")
    return dest


def ffi_build(root: Path, source: Path, out: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    env["S3_NATIVE_CACHE"] = "0"
    subprocess.run(
        [
            sys.executable, "-m", "bootstrap.s3.cli", "ffi-build", str(source),
            "-O1", "--max-instructions", "1000000000000",
            "--instruction-budget-mode", "loop-hybrid", "--selective-hp", "-o", str(out),
        ],
        cwd=root, check=True, env=env,
    )


def gen_packed(rows: int, cols: int, seed: int) -> np.ndarray:
    words = cols // 32
    packed = np.empty(rows * words, dtype=np.int64)
    st = seed & 0xFFFFFFFF
    for r in range(rows):
        for k in range(words):
            word = 0
            for _b in range(32):
                st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
                word |= (st % 3) << (2 * _b)
            packed[r * words + k] = np.array([word], dtype=np.uint64).view(np.int64)[0]
    return packed


def gen_x(cols: int, max_abs: int, seed: int) -> np.ndarray:
    st = seed & 0xFFFFFFFF
    x = np.empty(cols, dtype=np.int16)
    for c in range(cols):
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        x[c] = (st % (2 * max_abs + 1)) - max_abs
    return x


def bind(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.ternary_matvec_bitnet2b.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int16), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
    ]
    lib.ternary_matvec_bitnet2b.restype = ctypes.c_int64
    return lib


def time_samples(fn, warmups: int, samples: int, reps: int) -> list[float]:
    for _ in range(warmups):
        fn()
    out = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        out.append((time.perf_counter() - t0) * 1000.0 / reps)
    return out


def cpu_flags() -> dict[str, object]:
    flags = ""
    model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name") and not model:
                model = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not flags:
                flags = line.split(":", 1)[1].strip()
    except OSError:
        pass
    return {"model": model, "flags": flags}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="s3_campaign_v170_"))
    root160 = add_worktree(tmp, "v160", V160)
    root170 = add_worktree(tmp, "v170", V170)
    so160 = tmp / "v160.so"
    so170 = tmp / "v170.so"
    ffi_build(root160, root160 / "labs/ternary_inference/ternary_matvec_packed.s3", so160)
    ffi_build(root170, root170 / "labs/ternary_inference/ternary_matvec_packed.s3", so170)
    lib160, lib170 = bind(so160), bind(so170)
    p_i64 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    p_i16 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))

    results = {}
    for rows, cols, max_abs in ((1024, 1024, 127), (1024, 1024, 364), (2048, 2048, 127), (2048, 2048, 364)):
        packed = gen_packed(rows, cols, 1700 + rows)
        x = gen_x(cols, max_abs, 42)
        y160 = np.zeros(rows, dtype=np.int64)
        y170 = np.zeros(rows, dtype=np.int64)

        def run160() -> None:
            assert lib160.ternary_matvec_bitnet2b(p_i64(packed), packed.size, p_i16(x), x.size, p_i64(y160), y160.size, rows, cols) == 0

        def run170() -> None:
            assert lib170.ternary_matvec_bitnet2b(p_i64(packed), packed.size, p_i16(x), x.size, p_i64(y170), y170.size, rows, cols) == 0

        run160()
        run170()
        assert np.array_equal(y160, y170)
        reps = 20 if rows <= 1024 else 8
        s160 = time_samples(run160, args.warmups, args.samples, reps)
        s170 = time_samples(run170, args.warmups, args.samples, reps)
        key = f"{rows}x{cols}_abs{max_abs}"
        results[key] = {
            "parity_exact": True,
            "median_v160_ms": statistics.median(s160),
            "median_v170_ms": statistics.median(s170),
            "v160_over_v170": statistics.median(s160) / statistics.median(s170),
            "samples_ms": {"v160": s160, "v170": s170},
        }
        print(f"[{key}] v160={results[key]['median_v160_ms']:.4f} v170={results[key]['median_v170_ms']:.4f} {results[key]['v160_over_v170']:.2f}x")

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    report = {
        "version": "1.7.0-vs-1.6.0",
        "commits": {"v160": V160, "v170": V170},
        "samples": args.samples,
        "warmups": args.warmups,
        "note": "v1.6/v1.7 emitters patched only for GNU as movsxd so the baseline can assemble",
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "gcc": gcc_ver,
            "cpu": cpu_flags(),
        },
        "matvec_native": results,
    }
    raw = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(raw, encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"CAMPAIGN_V170_JSON={args.out}")
    print(f"CAMPAIGN_V170_SHA256={digest}")


if __name__ == "__main__":
    main()
