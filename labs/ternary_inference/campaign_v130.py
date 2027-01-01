"""Full S3 v1.3.0 ternary 1.58-bit & WebAssembly paired campaign.

Builds every S3 artifact through the official CLI (`s3 ffi-build` and
`s3 build-wasm`), pairs the v1.2.0 default baseline (`per-instruction`, no HP)
in the exact same process against:
  - S3 v1.3.0 same-layout i64 (`--instruction-budget-mode loop-hybrid --selective-hp`)
  - S3 v1.3.0 native &[trit] x &[tryte] AVX2 (`s3_trit_mul`, `s3_trit_match`)
  - S3 v1.3.0 real 2-bit packed BitNet (`32 trits/i64`, `s3_bitnet2b`)
  - GCC -O2/-O3 -mavx2 on i64, int8/int16 packed, and 2-bit packed BitNet
  - NumPy W @ x and pure Python
  - All 5 WebAssembly modules vs JS BigInt64Array and JS Number (double) in Node V8
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE_I64 = HERE / "ternary_matvec.s3"
SOURCE_PACKED = HERE / "ternary_matvec_packed.s3"
C_I64 = HERE / "ternary_matvec.c"
C_PACKED = HERE / "ternary_matvec_packed.c"
WASM_RUNNER = HERE / "bench_wasm_v130.mjs"

SEED = 1401
SIZES = ((256, 256), (1024, 1024), (2048, 2048))
PYTHON_TIMED_MAX_CELLS = 1024 * 1024
WARMUPS = 5
SAMPLES = 31
BOOTSTRAP_REPLICATES = 5000
MATERIALITY = 0.05
NATIVE_BUDGET = 10**12
WASM_FUEL = 10**15
EDGE = 64

I64P = ctypes.POINTER(ctypes.c_int64)
I8P = ctypes.POINTER(ctypes.c_int8)
I16P = ctypes.POINTER(ctypes.c_int16)


def make_inputs(rows: int, cols: int) -> tuple[list[int], list[int]]:
    rng = random.Random(SEED * 1_000_003 + rows * 10_007 + cols)
    w = [rng.choice((-1, 0, 1)) for _ in range(rows * cols)]
    x = [rng.randint(-127, 127) for _ in range(cols)]
    return w, x


def edge_cases() -> dict[str, tuple[list[int], list[int]]]:
    n = EDGE * EDGE
    return {
        "zeros": ([0] * n, [127] * EDGE),
        "plus_one_max": ([1] * n, [127] * EDGE),
        "minus_one_min": ([-1] * n, [-127] * EDGE),
    }


def python_matvec(w: list[int], x: list[int], rows: int, cols: int) -> list[int]:
    return [sum(a * b for a, b in zip(w[r * cols:(r + 1) * cols], x)) for r in range(rows)]


def pack_2bit(w_i8: np.ndarray, rows: int, cols: int) -> np.ndarray:
    assert cols % 32 == 0
    codes = w_i8.reshape(rows, cols // 32, 32).astype(np.uint64) + np.uint64(1)
    shifts = np.arange(32, dtype=np.uint64) * np.uint64(2)
    packed = np.bitwise_or.reduce(codes << shifts, axis=2)
    return packed.view(np.int64).reshape(-1).copy()


def run(command: list[str], **kwargs: object) -> str:
    done = subprocess.run(command, check=True, capture_output=True, text=True, **kwargs)
    return done.stdout


def build(out: Path) -> dict[str, object]:
    cli = [sys.executable, "-m", "bootstrap.s3.cli"]
    s3_base_so = out / "libternary_s3_base.so"
    s3_i64_so = out / "libternary_s3_i64.so"
    s3_packed_so = out / "libternary_s3_packed.so"
    s3_wasm_i64 = out / "ternary_s3_i64.wasm"
    s3_wasm_packed = out / "ternary_s3_packed.wasm"

    run([*cli, "ffi-build", "-O", "1", "--max-instructions", str(NATIVE_BUDGET), "-o", str(s3_base_so), str(SOURCE_I64)], cwd=REPO)
    run([*cli, "ffi-build", "-O", "1", "--max-instructions", str(NATIVE_BUDGET), "--instruction-budget-mode", "loop-hybrid", "--selective-hp", "-o", str(s3_i64_so), str(SOURCE_I64)], cwd=REPO)
    run([*cli, "ffi-build", "-O", "1", "--max-instructions", str(NATIVE_BUDGET), "--instruction-budget-mode", "loop-hybrid", "--selective-hp", "-o", str(s3_packed_so), str(SOURCE_PACKED)], cwd=REPO)
    run([*cli, "build-wasm", "-O", "1", "--fuel", str(WASM_FUEL), "-o", str(s3_wasm_i64), str(SOURCE_I64)], cwd=REPO)
    run([*cli, "build-wasm", "-O", "1", "--fuel", str(WASM_FUEL), "--allow-packed-slices", "-o", str(s3_wasm_packed), str(SOURCE_PACKED)], cwd=REPO)

    cc = shutil.which("gcc") or "cc"
    c_i64_o2 = out / "libc_i64_o2.so"
    c_i64_o3 = out / "libc_i64_o3.so"
    c_pk_o3 = out / "libc_packed_o3.so"
    run([cc, "-O2", "-mavx2", "-fno-fast-math", "-fPIC", "-shared", str(C_I64), "-o", str(c_i64_o2)])
    run([cc, "-O3", "-mavx2", "-fno-fast-math", "-fPIC", "-shared", str(C_I64), "-o", str(c_i64_o3)])
    run([cc, "-O3", "-mavx2", "-fno-fast-math", "-fPIC", "-shared", str(C_PACKED), "-o", str(c_pk_o3)])

    return {
        "s3_base_so": s3_base_so,
        "s3_i64_so": s3_i64_so,
        "s3_packed_so": s3_packed_so,
        "s3_wasm_i64": s3_wasm_i64,
        "s3_wasm_packed": s3_wasm_packed,
        "c_i64_o2": c_i64_o2,
        "c_i64_o3": c_i64_o3,
        "c_pk_o3": c_pk_o3,
        "artifact_bytes": {
            "s3_base_so": s3_base_so.stat().st_size,
            "s3_i64_so": s3_i64_so.stat().st_size,
            "s3_packed_so": s3_packed_so.stat().st_size,
            "s3_wasm_i64": s3_wasm_i64.stat().st_size,
            "s3_wasm_packed": s3_wasm_packed.stat().st_size,
            "c_i64_o2": c_i64_o2.stat().st_size,
            "c_i64_o3": c_i64_o3.stat().st_size,
            "c_pk_o3": c_pk_o3.stat().st_size,
        },
        "gcc": run([cc, "--version"]).splitlines()[0],
    }


def _bind(path: Path, symbol: str, wp: object, xp: object):
    fn = getattr(ctypes.CDLL(str(path)), symbol)
    fn.argtypes = [wp, ctypes.c_int64, xp, ctypes.c_int64, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    fn.restype = ctypes.c_int64
    return fn


def native_impls(art: dict[str, object]) -> dict[str, tuple[str, object]]:
    return {
        "s3_base_mul": ("i64", _bind(art["s3_base_so"], "ternary_matvec_mul", I64P, I64P)),
        "s3_base_match": ("i64", _bind(art["s3_base_so"], "ternary_matvec_match", I64P, I64P)),
        "s3_i64_mul": ("i64", _bind(art["s3_i64_so"], "ternary_matvec_mul", I64P, I64P)),
        "s3_i64_match": ("i64", _bind(art["s3_i64_so"], "ternary_matvec_match", I64P, I64P)),
        "s3_trit_mul": ("packed", _bind(art["s3_packed_so"], "ternary_matvec_packed_mul", I8P, I16P)),
        "s3_trit_match": ("packed", _bind(art["s3_packed_so"], "ternary_matvec_packed_match", I8P, I16P)),
        "s3_bitnet2b": ("bitnet2b", _bind(art["s3_packed_so"], "ternary_matvec_bitnet2b", I64P, I16P)),
        "c_o2": ("i64", _bind(art["c_i64_o2"], "ternary_matvec_mul", I64P, I64P)),
        "c_o3": ("i64", _bind(art["c_i64_o3"], "ternary_matvec_mul", I64P, I64P)),
        "c_packed_o3": ("packed", _bind(art["c_pk_o3"], "c_packed_mul", I8P, I16P)),
        "c_bitnet2b_o3": ("bitnet2b", _bind(art["c_pk_o3"], "c_bitnet2b", I64P, I16P)),
    }


class NativeCase:
    def __init__(self, w: list[int], x: list[int], rows: int, cols: int) -> None:
        self.rows, self.cols, self.w_list, self.x_list = rows, cols, w, x
        self.w64 = np.array(w, dtype=np.int64)
        self.x64 = np.array(x, dtype=np.int64)
        self.w2 = self.w64.reshape(rows, cols)
        self.w8 = self.w64.astype(np.int8)
        self.x16 = self.x64.astype(np.int16)
        self.w2b = pack_2bit(self.w8, rows, cols)
        self.y = np.zeros(rows, dtype=np.int64)

    def caller(self, impl_id: str, spec: tuple[str, object] | None):
        if impl_id == "numpy":
            return lambda: self.w2 @ self.x64
        if impl_id == "python":
            return lambda: python_matvec(self.w_list, self.x_list, self.rows, self.cols)
        assert spec is not None
        layout, fn = spec
        yp = self.y.ctypes.data_as(I64P)
        if layout == "i64":
            args = (self.w64.ctypes.data_as(I64P), self.rows * self.cols, self.x64.ctypes.data_as(I64P), self.cols, yp, self.rows, self.rows, self.cols)
        elif layout == "packed":
            args = (self.w8.ctypes.data_as(I8P), self.rows * self.cols, self.x16.ctypes.data_as(I16P), self.cols, yp, self.rows, self.rows, self.cols)
        else:
            args = (self.w2b.ctypes.data_as(I64P), int(self.w2b.size), self.x16.ctypes.data_as(I16P), self.cols, yp, self.rows, self.rows, self.cols)

        def call() -> object:
            rc = fn(*args)
            if rc != 0:
                raise RuntimeError(f"{impl_id} returned {rc}")
            return self.y
        return call


def summarize(ns: list[int]) -> dict[str, float]:
    q = statistics.quantiles(ns, n=4)
    return {"median_ms": statistics.median(ns) / 1e6, "q1_ms": q[0] / 1e6, "q3_ms": q[2] / 1e6}


def compare(ref: list[int], cand: list[int], seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    n = len(ref)
    ratios = []
    for _ in range(BOOTSTRAP_REPLICATES):
        idx = [rng.randrange(n) for _ in range(n)]
        ratios.append(statistics.median([ref[i] for i in idx]) / statistics.median([cand[i] for i in idx]))
    ratios.sort()
    low = ratios[int(0.025 * BOOTSTRAP_REPLICATES)]
    high = ratios[int(0.975 * BOOTSTRAP_REPLICATES) - 1]
    if low > 1 + MATERIALITY:
        verdict = "S3 faster"
    elif high < 1 - MATERIALITY:
        verdict = "S3 slower"
    elif low >= 1 - MATERIALITY and high <= 1 + MATERIALITY:
        verdict = "tie within 5%"
    else:
        verdict = "undecided"
    return {
        "ratio_ref_over_s3": statistics.median(ref) / statistics.median(cand),
        "ci95": [low, high],
        "verdict": verdict,
    }


def write_case(directory: Path, w: list[int], x: list[int], y: list[int]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, values in (("w", w), ("x", x), ("y", y)):
        np.array(values, dtype="<i8").tofile(directory / f"{name}.bin")


def run_wasm(art: dict[str, object], directory: Path, rows: int, cols: int, warmups: int, samples: int) -> dict[str, object]:
    node = shutil.which("node") or "/usr/local/bin/node"
    out = run([node, str(WASM_RUNNER), str(art["s3_wasm_i64"]), str(art["s3_wasm_packed"]), str(directory), str(rows), str(cols), str(warmups), str(samples)])
    return json.loads(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--commit", default="unknown")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    art = build(out)
    impls = native_impls(art)
    report: dict[str, object] = {
        "schema_version": "s3.ternary-campaign.v2",
        "commit": args.commit,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), "unknown"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "gcc": art["gcc"],
        "artifact_bytes": art["artifact_bytes"],
        "config": {"seed": SEED, "warmups": WARMUPS, "samples": SAMPLES, "bootstrap": BOOTSTRAP_REPLICATES, "native_budget": NATIVE_BUDGET, "wasm_fuel": WASM_FUEL},
        "edge_cases": {},
        "sizes": {},
    }

    for name, (w, x) in edge_cases().items():
        expected = python_matvec(w, x, EDGE, EDGE)
        case = NativeCase(w, x, EDGE, EDGE)
        parity = {}
        for iid, spec in {**impls, "numpy": None}.items():
            case.y[:] = 0
            got = case.caller(iid, spec)()
            parity[iid] = [int(v) for v in got] == expected
        directory = out / "data" / f"edge-{name}"
        write_case(directory, w, x, expected)
        wasm = run_wasm(art, directory, EDGE, EDGE, 0, 1)
        report["edge_cases"][name] = {**parity, **wasm["parity"]}
        assert all(report["edge_cases"][name].values()), f"edge parity fail {name}: {report['edge_cases'][name]}"

    for rows, cols in SIZES:
        label = f"{rows}x{cols}"
        w, x = make_inputs(rows, cols)
        expected = (np.array(w, dtype=np.int64).reshape(rows, cols) @ np.array(x, dtype=np.int64)).tolist()
        if rows * cols <= PYTHON_TIMED_MAX_CELLS:
            assert python_matvec(w, x, rows, cols) == expected
        case = NativeCase(w, x, rows, cols)
        parity = {}
        for iid, spec in {**impls, "numpy": None}.items():
            case.y[:] = 0
            got = case.caller(iid, spec)()
            parity[iid] = [int(v) for v in got] == expected
        ids = list(impls) + ["numpy"] + (["python"] if rows * cols <= PYTHON_TIMED_MAX_CELLS else [])
        callers = {iid: case.caller(iid, impls.get(iid)) for iid in ids}
        for _ in range(WARMUPS):
            for iid in ids:
                callers[iid]()
        samples: dict[str, list[int]] = {iid: [] for iid in ids}
        for s in range(SAMPLES):
            order = ids[s % len(ids):] + ids[:s % len(ids)]
            for iid in order:
                call = callers[iid]
                t0 = time.perf_counter_ns()
                call()
                samples[iid].append(time.perf_counter_ns() - t0)
        directory = out / "data" / label
        write_case(directory, w, x, expected)
        wasm = run_wasm(art, directory, rows, cols, WARMUPS, SAMPLES)
        report["node"] = wasm["node"]
        all_samples = {**samples, **wasm["ns"]}
        all_parity = {**parity, **wasm["parity"]}
        assert all(all_parity.values()), f"parity fail {label}: {all_parity}"
        comps: dict[str, object] = {}
        seed = SEED
        pairs = [
            ("s3_i64_mul", "s3_base_mul"),
            ("s3_i64_mul", "c_o2"),
            ("s3_i64_mul", "c_o3"),
            ("s3_i64_mul", "numpy"),
            ("s3_i64_match", "s3_base_match"),
            ("s3_i64_match", "c_o2"),
            ("s3_trit_mul", "s3_base_mul"),
            ("s3_trit_mul", "c_packed_o3"),
            ("s3_trit_mul", "c_o3"),
            ("s3_trit_mul", "numpy"),
            ("s3_trit_match", "s3_base_match"),
            ("s3_trit_match", "c_packed_o3"),
            ("s3_bitnet2b", "s3_base_mul"),
            ("s3_bitnet2b", "c_bitnet2b_o3"),
            ("s3_bitnet2b", "c_o3"),
            ("s3_bitnet2b", "numpy"),
            ("wasm_s3_mul", "js"),
            ("wasm_s3_mul", "js_num"),
            ("wasm_s3_match", "js"),
            ("wasm_s3_trit_mul", "js"),
            ("wasm_s3_trit_mul", "js_num"),
            ("wasm_s3_trit_match", "js"),
            ("wasm_s3_trit_match", "js_num"),
            ("wasm_s3_bitnet2b", "js"),
        ]
        for cand, ref in pairs:
            seed += 1
            comps[f"{cand}_vs_{ref}"] = {
                "baseline_median_ms": statistics.median(all_samples[ref]) / 1e6,
                "s3_median_ms": statistics.median(all_samples[cand]) / 1e6,
                **compare(all_samples[ref], all_samples[cand], seed),
            }
        report["sizes"][label] = {
            "parity": all_parity,
            "summary": {k: summarize(v) for k, v in all_samples.items()},
            "comparisons": comps,
        }
        print(f"=== {label} ===", flush=True)
        for k in ("s3_base_mul", "s3_i64_mul", "s3_i64_match", "c_o2", "c_o3", "numpy", "s3_trit_mul", "s3_trit_match", "c_packed_o3", "s3_bitnet2b", "c_bitnet2b_o3", "wasm_s3_mul", "wasm_s3_match", "wasm_s3_trit_mul", "wasm_s3_trit_match", "js", "js_num"):
            s_obj = report["sizes"][label]["summary"][k]
            print(f"  {k:18s}: {s_obj['median_ms']:8.3f} ms  (IQR {s_obj['q1_ms']:.3f}-{s_obj['q3_ms']:.3f})", flush=True)

    raw = out / "campaign_v130.json"
    payload = json.dumps(report, indent=2) + "\n"
    raw.write_text(payload, encoding="utf-8")
    print("RAW_JSON:", raw, "SHA256:", hashlib.sha256(payload.encode()).hexdigest(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
