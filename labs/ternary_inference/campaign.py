"""Ternary 1.58-bit matvec campaign, following CRITERIO.md.

Builds the S3 workload with the official CLI (`s3 ffi-build` and
`s3 build-wasm`), checks exact parity against pure Python, then times the
native arm (S3 .so, C -O2/-O3, NumPy, pure Python) through ctypes and the wasm
arm (S3 .wasm, plain JS) in Node. Raw samples stay outside Git; the report
carries the summary, the command and the SHA-256 of the raw JSON.

    python labs/ternary_inference/campaign.py --out-dir /tmp/ternary-campaign --commit <sha>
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
SOURCE = HERE / "ternary_matvec.s3"
C_SOURCE = HERE / "ternary_matvec.c"
WASM_RUNNER = HERE / "bench_wasm.mjs"

SEED = 1401
SIZES = ((256, 256), (1024, 1024), (2048, 2048))
PYTHON_TIMED_MAX_CELLS = 1024 * 1024
WARMUPS = 5
SAMPLES = 31
BOOTSTRAP_REPLICATES = 5000
MATERIALITY = 0.05
NATIVE_BUDGET = 10**12  # s3 ffi-build --max-instructions
WASM_FUEL = 10**15  # s3 build-wasm --fuel
EDGE = 64

I64P = ctypes.POINTER(ctypes.c_int64)
ARGTYPES = [I64P, ctypes.c_int64, I64P, ctypes.c_int64, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]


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


def run(command: list[str], **kwargs: object) -> str:
    done = subprocess.run(command, check=True, capture_output=True, text=True, **kwargs)
    return done.stdout


def build(out: Path) -> dict[str, object]:
    cli = [sys.executable, "-m", "bootstrap.s3.cli"]
    s3_so, s3_wasm = out / "libternary_s3.so", out / "ternary_s3.wasm"
    t0 = time.perf_counter()
    run([*cli, "ffi-build", "-O", "1", "--max-instructions", str(NATIVE_BUDGET), "-o", str(s3_so), str(SOURCE)], cwd=REPO)
    t1 = time.perf_counter()
    run([*cli, "build-wasm", "-O", "1", "--fuel", str(WASM_FUEL), "-o", str(s3_wasm), str(SOURCE)], cwd=REPO)
    t2 = time.perf_counter()
    cc = shutil.which("gcc") or "cc"
    libs = {}
    for level in ("O2", "O3"):
        lib = out / f"libternary_c_{level.lower()}.so"
        run([cc, f"-{level}", "-mavx2", "-fno-fast-math", "-fPIC", "-shared", str(C_SOURCE), "-o", str(lib)])
        libs[f"c_{level.lower()}"] = lib
    return {
        "s3_so": s3_so,
        "s3_wasm": s3_wasm,
        "c": libs,
        "s3_build_seconds": {"ffi_build": round(t1 - t0, 2), "build_wasm": round(t2 - t1, 2)},
        "artifact_bytes": {
            "s3_so": s3_so.stat().st_size,
            "s3_wasm": s3_wasm.stat().st_size,
            **{name: path.stat().st_size for name, path in libs.items()},
        },
        "gcc": run([cc, "--version"]).splitlines()[0],
    }


def native_impls(artifacts: dict[str, object]) -> dict[str, object]:
    s3 = ctypes.CDLL(str(artifacts["s3_so"]))
    impls: dict[str, object] = {}
    for name in ("ternary_matvec_match", "ternary_matvec_mul"):
        fn = getattr(s3, name)
        fn.argtypes, fn.restype = ARGTYPES, ctypes.c_int64
        impls["s3_" + name.rsplit("_", 1)[1]] = fn
    for key, path in artifacts["c"].items():
        fn = ctypes.CDLL(str(path)).ternary_matvec_mul
        fn.argtypes, fn.restype = ARGTYPES, ctypes.c_int64
        impls[key] = fn
    return impls


class NativeCase:
    def __init__(self, w: list[int], x: list[int], rows: int, cols: int) -> None:
        self.rows, self.cols, self.w_list, self.x_list = rows, cols, w, x
        self.w = np.array(w, dtype=np.int64)
        self.x = np.array(x, dtype=np.int64)
        self.w2 = self.w.reshape(rows, cols)
        self.y = np.zeros(rows, dtype=np.int64)

    def caller(self, impl_id: str, fn: object):
        if impl_id == "numpy":
            return lambda: self.w2 @ self.x
        if impl_id == "python":
            return lambda: python_matvec(self.w_list, self.x_list, self.rows, self.cols)
        wp, xp, yp = (a.ctypes.data_as(I64P) for a in (self.w, self.x, self.y))
        args = (wp, self.rows * self.cols, xp, self.cols, yp, self.rows, self.rows, self.cols)

        def call() -> object:
            rc = fn(*args)
            if rc != 0:
                raise RuntimeError(f"{impl_id} returned {rc}")
            return self.y
        return call


def native_parity(case: NativeCase, impls: dict[str, object], expected: list[int]) -> dict[str, bool]:
    result = {}
    for impl_id, fn in {**impls, "numpy": None}.items():
        case.y[:] = 0
        got = case.caller(impl_id, fn)()
        result[impl_id] = [int(v) for v in got] == expected
    return result


def time_native(case: NativeCase, impls: dict[str, object], with_python: bool) -> dict[str, list[int]]:
    ids = list(impls) + ["numpy"] + (["python"] if with_python else [])
    callers = {impl_id: case.caller(impl_id, impls.get(impl_id)) for impl_id in ids}
    for _ in range(WARMUPS):
        for impl_id in ids:
            callers[impl_id]()
    samples: dict[str, list[int]] = {impl_id: [] for impl_id in ids}
    for s in range(SAMPLES):
        order = ids[s % len(ids):] + ids[:s % len(ids)]
        for impl_id in order:
            call = callers[impl_id]
            t0 = time.perf_counter_ns()
            call()
            samples[impl_id].append(time.perf_counter_ns() - t0)
    return samples


def write_case(directory: Path, w: list[int], x: list[int], y: list[int]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, values in (("w", w), ("x", x), ("y", y)):
        np.array(values, dtype="<i8").tofile(directory / f"{name}.bin")


def run_wasm(wasm: Path, directory: Path, rows: int, cols: int, warmups: int, samples: int) -> dict[str, object]:
    node = shutil.which("node") or "/usr/local/bin/node"
    out = run([node, str(WASM_RUNNER), str(wasm), str(directory), str(rows), str(cols), str(warmups), str(samples)])
    return json.loads(out)


def summarize(ns: list[int]) -> dict[str, float]:
    q = statistics.quantiles(ns, n=4)
    return {"median_ms": statistics.median(ns) / 1e6, "q1_ms": q[0] / 1e6, "q3_ms": q[2] / 1e6}


def compare(ref: list[int], s3: list[int], seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    n = len(ref)
    ratios = []
    for _ in range(BOOTSTRAP_REPLICATES):
        idx = [rng.randrange(n) for _ in range(n)]
        ratios.append(statistics.median([ref[i] for i in idx]) / statistics.median([s3[i] for i in idx]))
    ratios.sort()
    low = ratios[int(0.025 * BOOTSTRAP_REPLICATES)]
    high = ratios[int(0.975 * BOOTSTRAP_REPLICATES) - 1]
    if low > 1 + MATERIALITY:
        verdict = "S3 faster"
    elif high < 1 - MATERIALITY:
        verdict = "S3 slower"
    else:
        verdict = "tie within 5%"
    return {
        "ratio_ref_over_s3": statistics.median(ref) / statistics.median(s3),
        "ci95": [low, high],
        "verdict": verdict,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--sizes", default=",".join(f"{r}x{c}" for r, c in SIZES))
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sizes = [tuple(int(v) for v in item.split("x")) for item in args.sizes.split(",")]

    artifacts = build(out)
    impls = native_impls(artifacts)
    report: dict[str, object] = {
        "schema_version": "s3.ternary-campaign.v1",
        "criteria": "labs/ternary_inference/CRITERIO.md",
        "commit": args.commit,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), "unknown"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "gcc": artifacts["gcc"],
        "artifact_bytes": artifacts["artifact_bytes"],
        "s3_build_seconds": artifacts["s3_build_seconds"],
        "config": {"seed": SEED, "warmups": WARMUPS, "samples": SAMPLES, "bootstrap": BOOTSTRAP_REPLICATES,
                   "native_budget": NATIVE_BUDGET, "wasm_fuel": WASM_FUEL},
        "edge_cases": {},
        "sizes": {},
    }

    for name, (w, x) in edge_cases().items():
        expected = python_matvec(w, x, EDGE, EDGE)
        case = NativeCase(w, x, EDGE, EDGE)
        parity = native_parity(case, impls, expected)
        directory = out / "data" / f"edge-{name}"
        write_case(directory, w, x, expected)
        wasm = run_wasm(artifacts["s3_wasm"], directory, EDGE, EDGE, 0, 1)
        report["edge_cases"][name] = {**parity, **wasm["parity"]}

    for rows, cols in sizes:
        label = f"{rows}x{cols}"
        w, x = make_inputs(rows, cols)
        expected = python_matvec(w, x, rows, cols)
        case = NativeCase(w, x, rows, cols)
        parity = native_parity(case, impls, expected)
        with_python = rows * cols <= PYTHON_TIMED_MAX_CELLS
        native = time_native(case, impls, with_python)
        directory = out / "data" / label
        write_case(directory, w, x, expected)
        wasm = run_wasm(artifacts["s3_wasm"], directory, rows, cols, WARMUPS, SAMPLES)
        report["node"] = wasm["node"]
        samples = {**native, **wasm["ns"]}
        entry: dict[str, object] = {
            "parity": {**parity, **wasm["parity"]},
            "summary": {impl: summarize(ns) for impl, ns in samples.items()},
            "comparisons": {},
            "samples_ns": samples,
        }
        seed = SEED
        pairs = [(s3, ref) for s3 in ("s3_match", "s3_mul") for ref in ("python", "numpy", "c_o2", "c_o3") if ref in samples]
        pairs += [(s3, "js") for s3 in ("wasm_s3_match", "wasm_s3_mul")]
        for s3, ref in pairs:
            if not (entry["parity"].get(s3) and entry["parity"].get(ref, True)):
                entry["comparisons"][f"{s3}_vs_{ref}"] = {"verdict": "disqualified by parity"}
                continue
            seed += 1
            entry["comparisons"][f"{s3}_vs_{ref}"] = {
                "baseline_median_ms": statistics.median(samples[ref]) / 1e6,
                "s3_median_ms": statistics.median(samples[s3]) / 1e6,
                **compare(samples[ref], samples[s3], seed),
            }
        report["sizes"][label] = entry
        print(label, json.dumps({k: v.get("verdict") for k, v in entry["comparisons"].items()}), flush=True)

    raw = out / "campaign.json"
    payload = json.dumps(report, indent=2) + "\n"
    raw.write_text(payload, encoding="utf-8")
    print("raw", raw, "sha256", hashlib.sha256(payload.encode()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
