"""Honest v1.8.0 campaign: compare identical BitNet work against v1.7.0 and strong C.

Primary speedups are v1.8.0 / v1.7.0 on the same shapes. Strong C is a 4-row tiled
2-bit kernel compiled with gcc -O3 -march=native. The naive one-trit C loop and JS
BigInt baselines are recorded only as labeled weak references.

    python labs/ternary_inference/campaign_v180.py --out labs/ternary_inference/evidence/campaign_v180.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bootstrap.s3.backends.wasm_core.backend import compile_source_to_wasm
from bootstrap.s3.optimizer import OptimizationLevel

LAB_DIR = ROOT / "labs" / "ternary_inference"
V170_COMMIT = "cd1e900"


def bootstrap_ratio_ci(a: list[float], b: list[float], *, n_boot: int = 5000, seed: int = 180) -> dict[str, float]:
    rng = random.Random(seed)
    n = min(len(a), len(b))
    point = statistics.median(a) / statistics.median(b)
    ratios = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ratios.append(statistics.median(a[i] for i in idx) / statistics.median(b[i] for i in idx))
    ratios.sort()
    return {"ratio": point, "ci_low": ratios[int(0.025 * n_boot)], "ci_high": ratios[int(0.975 * n_boot)]}


def cpu_flags() -> dict[str, object]:
    flags = ""
    model = platform.processor()
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not flags:
                flags = line.split(":", 1)[1].strip()
            if model and flags:
                break
    except OSError:
        pass
    wanted = ["avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni"]
    present = {name: (name in flags.split()) for name in wanted}
    return {"model": model, "flags_present": present, "flags": flags}


def gen_packed(rows: int, cols: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    words = cols // 32
    packed = np.empty(rows * words, dtype=np.int64)
    dense = np.empty((rows, cols), dtype=np.int16)
    st = seed & 0xFFFFFFFF
    for r in range(rows):
        for k in range(words):
            word = 0
            for b in range(32):
                st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
                code = st % 3
                word |= code << (2 * b)
                dense[r, k * 32 + b] = code - 1
            packed[r * words + k] = np.array([word], dtype=np.uint64).view(np.int64)[0]
    return packed, dense


def gen_x(cols: int, max_abs: int, seed: int) -> np.ndarray:
    st = seed & 0xFFFFFFFF
    x = np.empty(cols, dtype=np.int16)
    for c in range(cols):
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        x[c] = (st % (2 * max_abs + 1)) - max_abs
    return x


def time_samples(fn, warmups: int, samples: int, reps: int) -> list[float]:
    for _ in range(warmups):
        fn()
    out: list[float] = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        out.append((time.perf_counter() - t0) * 1000.0 / reps)
    return out


def ffi_build(root: Path, source: Path, out: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    env["S3_NATIVE_CACHE"] = "0"
    subprocess.run(
        [
            sys.executable, "-m", "bootstrap.s3.cli", "ffi-build", str(source),
            "-O1", "--max-instructions", "1000000000000",
            "--instruction-budget-mode", "loop-hybrid", "--selective-hp",
            "-o", str(out),
        ],
        cwd=root, check=True, env=env,
    )


def compile_wasm(root: Path, source: Path, out: Path, enable_simd: bool) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    code = (
        "from bootstrap.s3.backends.wasm_core.backend import compile_source_to_wasm;"
        "from bootstrap.s3.optimizer import OptimizationLevel;"
        "from pathlib import Path;"
        f"src=Path({str(source)!r}).read_text();"
        f"Path({str(out)!r}).write_bytes(compile_source_to_wasm(src, OptimizationLevel.O1,"
        f" allow_packed_slices=True, enable_simd={enable_simd}).module_bytes)"
    )
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True, env=env)


def ensure_v170_tree(tmp: Path) -> Path | None:
    marker = tmp / "v170"
    try:
        subprocess.run(
            ["git", "-C", str(ROOT), "worktree", "add", "--detach", str(marker), V170_COMMIT],
            check=True, capture_output=True, text=True,
        )
        # v1.7.0 emits `movsx rax, eax`, rejected by GNU as 2.42; patch only the baseline build.
        emitter = marker / "bootstrap" / "s3" / "backends" / "x86_64" / "emitter.py"
        emitter.write_text(emitter.read_text(encoding="utf-8").replace("movsx rax, eax", "movsxd rax, eax"), encoding="utf-8")
        return marker
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f"WARN: could not create v1.7.0 worktree: {exc}")
        return None


def bind_matvec(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.ternary_matvec_bitnet2b.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int16), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
    ]
    lib.ternary_matvec_bitnet2b.restype = ctypes.c_int64
    return lib


def bind_ffn(path: Path, symbol: str, packed_lens: bool):
    lib = ctypes.CDLL(str(path))
    fn = getattr(lib, symbol)
    if packed_lens:
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int16), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ]
    else:
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ]
    fn.restype = ctypes.c_int64
    return fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, default=None)
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="s3_campaign_v180_"))
    v170_root = args.baseline_root or ensure_v170_tree(tmp)

    s3_180_mv = tmp / "v180_matvec.so"
    s3_180_ffn = tmp / "v180_ffn.so"
    ffi_build(ROOT, LAB_DIR / "ternary_matvec_packed.s3", s3_180_mv)
    ffi_build(ROOT, LAB_DIR / "bitnet_transformer_block.s3", s3_180_ffn)

    s3_170_mv = s3_170_ffn = None
    if v170_root is not None:
        s3_170_mv = tmp / "v170_matvec.so"
        s3_170_ffn = tmp / "v170_ffn.so"
        ffi_build(v170_root, v170_root / "labs/ternary_inference/ternary_matvec_packed.s3", s3_170_mv)
        ffi_build(v170_root, v170_root / "labs/ternary_inference/bitnet_transformer_block.s3", s3_170_ffn)

    c_opt = tmp / "c_opt.so"
    c_naive = tmp / "c_naive.so"
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(LAB_DIR / "bitnet_block_ref_opt.c"), "-lm", "-o", str(c_opt)],
        check=True,
    )
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(LAB_DIR / "bitnet_block_ref.c"), "-lm", "-o", str(c_naive)],
        check=True,
    )

    wasm_180_simd = tmp / "v180_simd.wasm"
    wasm_180_scalar = tmp / "v180_scalar.wasm"
    wasm_180_ffn = tmp / "v180_ffn.wasm"
    compile_wasm(ROOT, LAB_DIR / "ternary_matvec_packed.s3", wasm_180_simd, True)
    compile_wasm(ROOT, LAB_DIR / "ternary_matvec_packed.s3", wasm_180_scalar, False)
    compile_wasm(ROOT, LAB_DIR / "bitnet_transformer_block.s3", wasm_180_ffn, True)
    wasm_170_simd = wasm_170_ffn = None
    if v170_root is not None:
        wasm_170_simd = tmp / "v170_simd.wasm"
        wasm_170_ffn = tmp / "v170_ffn.wasm"
        compile_wasm(v170_root, v170_root / "labs/ternary_inference/ternary_matvec_packed.s3", wasm_170_simd, True)
        compile_wasm(v170_root, v170_root / "labs/ternary_inference/bitnet_transformer_block.s3", wasm_170_ffn, True)

    ffn_blocks = [
        {"name": "d512_ff1024", "d_model": 512, "d_ff": 1024},
        {"name": "d1024_ff2048", "d_model": 1024, "d_ff": 2048},
    ]
    node_cfg = {
        "wasm_v180_simd": str(wasm_180_simd),
        "wasm_v180_scalar": str(wasm_180_scalar),
        "wasm_v180_ffn": str(wasm_180_ffn),
        "wasm_v170_simd": str(wasm_170_simd) if wasm_170_simd else None,
        "wasm_v170_ffn": str(wasm_170_ffn) if wasm_170_ffn else None,
        "matvec_shapes": [[1024, 1024], [2048, 2048]],
        "ffn_blocks": ffn_blocks,
        "samples": args.samples,
        "warmups": args.warmups,
    }
    node_cfg_path = tmp / "node_cfg.json"
    node_cfg_path.write_text(json.dumps(node_cfg), encoding="utf-8")
    node_data = json.loads(subprocess.check_output(["node", str(LAB_DIR / "bench_wasm_v180.mjs"), str(node_cfg_path)], text=True))

    lib180 = bind_matvec(s3_180_mv)
    lib170 = bind_matvec(s3_170_mv) if s3_170_mv else None
    copt = ctypes.CDLL(str(c_opt))
    copt.c_bitnet2b_matvec_opt.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64, ctypes.c_int64,
    ]
    copt.c_bitnet2b_matvec_opt.restype = None

    p_i64 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    p_i16 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
    p_f64 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    matvec: dict[str, object] = {}
    for rows, cols, max_abs in ((1024, 1024, 127), (1024, 1024, 364), (2048, 2048, 127), (2048, 2048, 364)):
        packed, dense = gen_packed(rows, cols, 1800 + rows + max_abs)
        x = gen_x(cols, max_abs, 99 + max_abs)
        y180 = np.zeros(rows, dtype=np.int64)
        y170 = np.zeros(rows, dtype=np.int64)
        yc = np.zeros(rows, dtype=np.int64)
        want = dense.astype(np.int64) @ x.astype(np.int64)

        def run180() -> None:
            assert lib180.ternary_matvec_bitnet2b(p_i64(packed), packed.size, p_i16(x), x.size, p_i64(y180), y180.size, rows, cols) == 0

        def run170() -> None:
            assert lib170.ternary_matvec_bitnet2b(p_i64(packed), packed.size, p_i16(x), x.size, p_i64(y170), y170.size, rows, cols) == 0

        def run_c() -> None:
            copt.c_bitnet2b_matvec_opt(p_i64(packed), p_i16(x), p_i64(yc), rows, cols)

        run180()
        run_c()
        assert np.array_equal(y180, want) and np.array_equal(yc, want)
        if lib170:
            run170()
            assert np.array_equal(y170, want)
        reps = 20 if rows <= 1024 else 8
        samples = {
            "s3_v180": time_samples(run180, args.warmups, args.samples, reps),
            "c_opt_o3_native": time_samples(run_c, args.warmups, args.samples, reps),
        }
        if lib170:
            samples["s3_v170"] = time_samples(run170, args.warmups, args.samples, reps)
        key = f"{rows}x{cols}_abs{max_abs}"
        med = {k: statistics.median(v) for k, v in samples.items()}
        ratios = {"s3_v180_vs_c_opt": bootstrap_ratio_ci(samples["c_opt_o3_native"], samples["s3_v180"])}
        if "s3_v170" in samples:
            ratios["s3_v170_over_v180"] = bootstrap_ratio_ci(samples["s3_v170"], samples["s3_v180"])
        matvec[key] = {
            "parity_exact": True,
            "medians_ms": med,
            "gtrits_per_s": {k: (rows * cols) / (m * 1e6) for k, m in med.items()},
            "ratios": ratios,
            "samples_ms": samples,
        }

    ffn180 = bind_ffn(s3_180_ffn, "bitnet_ffn_block", True)
    ffn170 = bind_ffn(s3_170_ffn, "bitnet_ffn_block", True) if s3_170_ffn else None
    cffn = bind_ffn(c_opt, "c_bitnet_ffn_block_opt", False)
    cnaive = bind_ffn(c_naive, "c_bitnet_ffn_block", False)

    native_ffn: dict[str, object] = {}
    for bcfg in ffn_blocks:
        d, ff = bcfg["d_model"], bcfg["d_ff"]
        x = np.array([math.sin(i * 0.37) * 1.5 for i in range(d)], dtype=np.float64)
        gamma = np.array([0.8 + 0.01 * (i % 17) for i in range(d)], dtype=np.float64)
        wg, _ = gen_packed(ff, d, 111)
        wu, _ = gen_packed(ff, d, 222)
        wd, _ = gen_packed(d, ff, 333)
        max_d = max(d, ff)
        outs = {name: np.empty(d, dtype=np.float64) for name in ("v180", "v170", "copt", "naive")}
        scratches = {
            name: (np.empty(max_d, dtype=np.float64), np.empty(max_d, dtype=np.int16), np.empty(ff, dtype=np.int64), np.empty(ff, dtype=np.int64))
            for name in outs
        }

        def run_s3(fn, name: str) -> None:
            sf, sq, ga, ua = scratches[name]
            rc = fn(
                p_f64(x), d, p_f64(gamma), d,
                p_i64(wg), wg.size, p_i64(wu), wu.size, p_i64(wd), wd.size,
                p_f64(outs[name]), d, p_f64(sf), max_d, p_i16(sq), max_d,
                p_i64(ga), ff, p_i64(ua), ff,
                d, ff, 1e-6, 0.05, 0.04, 0.03,
            )
            assert rc == 0

        def run_c(fn, name: str) -> None:
            sf, sq, ga, ua = scratches[name]
            rc = fn(
                p_f64(x), p_f64(gamma), p_i64(wg), p_i64(wu), p_i64(wd),
                p_f64(outs[name]), p_f64(sf), p_i16(sq), p_i64(ga), p_i64(ua),
                d, ff, 1e-6, 0.05, 0.04, 0.03,
            )
            assert rc == 0

        run_s3(ffn180, "v180")
        run_c(cffn, "copt")
        run_c(cnaive, "naive")
        err_c = float(np.max(np.abs(outs["v180"] - outs["copt"])))
        err_n = float(np.max(np.abs(outs["v180"] - outs["naive"])))
        err_w = abs(float(outs["v180"][0]) - float(node_data["ffn"][bcfg["name"]]["sample_out0"]))
        assert err_c < 1e-11 and err_n < 1e-11 and err_w < 1e-12, (err_c, err_n, err_w)
        samples = {
            "s3_v180_ffn": time_samples(lambda: run_s3(ffn180, "v180"), args.warmups, args.samples, 8),
            "c_opt_ffn": time_samples(lambda: run_c(cffn, "copt"), args.warmups, args.samples, 8),
            "c_naive_ffn_weak": time_samples(lambda: run_c(cnaive, "naive"), args.warmups, args.samples, 4),
        }
        if ffn170:
            run_s3(ffn170, "v170")
            assert float(np.max(np.abs(outs["v180"] - outs["v170"]))) < 1e-12
            samples["s3_v170_ffn"] = time_samples(lambda: run_s3(ffn170, "v170"), args.warmups, args.samples, 8)
        samples["wasm_v180_ffn"] = node_data["ffn"][bcfg["name"]]["samples_ms"]["wasm_v180_ffn"]
        if "wasm_v170_ffn" in node_data["ffn"][bcfg["name"]]["samples_ms"]:
            samples["wasm_v170_ffn"] = node_data["ffn"][bcfg["name"]]["samples_ms"]["wasm_v170_ffn"]
        med = {k: statistics.median(v) for k, v in samples.items()}
        ratios = {
            "s3_v180_vs_c_opt": bootstrap_ratio_ci(samples["c_opt_ffn"], samples["s3_v180_ffn"]),
            "s3_v180_vs_c_naive_weak": bootstrap_ratio_ci(samples["c_naive_ffn_weak"], samples["s3_v180_ffn"]),
        }
        if "s3_v170_ffn" in samples:
            ratios["s3_v170_over_v180"] = bootstrap_ratio_ci(samples["s3_v170_ffn"], samples["s3_v180_ffn"])
        if "wasm_v170_ffn" in samples:
            ratios["wasm_v170_over_v180"] = bootstrap_ratio_ci(samples["wasm_v170_ffn"], samples["wasm_v180_ffn"])
        native_ffn[bcfg["name"]] = {
            "max_abs_err_s3_vs_c_opt": err_c,
            "max_abs_err_s3_vs_c_naive": err_n,
            "max_abs_err_s3_vs_wasm_out0": err_w,
            "medians_ms": med,
            "ratios": ratios,
            "samples_ms": samples,
        }

    wasm_summary = {}
    for key, entry in node_data["matvec"].items():
        sm = entry["samples_ms"]
        med = {k: statistics.median(v) for k, v in sm.items()}
        ratios = {
            "wasm_v180_simd_vs_scalar": bootstrap_ratio_ci(sm["wasm_v180_scalar"], sm["wasm_v180_simd"]),
            "wasm_v180_simd_vs_js_number": bootstrap_ratio_ci(sm["js_number_2b"], sm["wasm_v180_simd"]),
        }
        if "wasm_v170_simd" in sm:
            ratios["wasm_v170_over_v180"] = bootstrap_ratio_ci(sm["wasm_v170_simd"], sm["wasm_v180_simd"])
        wasm_summary[key] = {"parity_exact": entry["parity_exact"], "medians_ms": med, "ratios": ratios, "samples_ms": sm}

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    report = {
        "version": "1.8.0",
        "methodology": {
            "primary_baseline": "S3 v1.7.0 on identical work",
            "strong_c": "labs/ternary_inference/bitnet_block_ref_opt.c gcc -O3 -march=native",
            "weak_baselines_labeled": ["c_naive_ffn_weak from bitnet_block_ref.c", "JS BigInt omitted"],
            "samples": args.samples,
            "warmups": args.warmups,
            "paired": False,
            "lm_tokens_per_sec": "not claimed; trained S3BN weights are not in the repository",
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "gcc": gcc_ver,
            "node": node_data["node_version"],
            "cpu": cpu_flags(),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "artifact_bytes": {
            "s3_v180_matvec_so": s3_180_mv.stat().st_size,
            "s3_v180_ffn_so": s3_180_ffn.stat().st_size,
            "wasm_v180_simd": wasm_180_simd.stat().st_size,
            "wasm_v180_ffn": wasm_180_ffn.stat().st_size,
        },
        "matvec_native": matvec,
        "matvec_wasm": wasm_summary,
        "ffn": native_ffn,
        "v170_commit": V170_COMMIT if v170_root is not None else None,
    }
    raw = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(raw, encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"CAMPAIGN_V180_JSON={args.out}")
    print(f"CAMPAIGN_V180_SHA256={digest}")
    for key, mv in matvec.items():
        m = mv["medians_ms"]
        extra = f" vs_v170={mv['ratios']['s3_v170_over_v180']['ratio']:.2f}x" if "s3_v170_over_v180" in mv["ratios"] else ""
        print(f"[MATVEC {key}] v180={m['s3_v180']:.4f}ms c_opt={m['c_opt_o3_native']:.4f}ms{extra}")
    for name, bf in native_ffn.items():
        m = bf["medians_ms"]
        extra = f" vs_v170={bf['ratios']['s3_v170_over_v180']['ratio']:.2f}x" if "s3_v170_over_v180" in bf["ratios"] else ""
        print(f"[FFN {name}] v180={m['s3_v180_ffn']:.4f}ms c_opt={m['c_opt_ffn']:.4f}ms{extra}")
    for key, mv in wasm_summary.items():
        extra = f" vs_v170={mv['ratios']['wasm_v170_over_v180']['ratio']:.2f}x" if "wasm_v170_over_v180" in mv["ratios"] else ""
        print(f"[WASM {key}] simd={mv['medians_ms']['wasm_v180_simd']:.4f}ms{extra}")


if __name__ == "__main__":
    main()
