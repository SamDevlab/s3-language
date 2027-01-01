"""Paired v1.4.0 benchmark campaign: WASM SIMD (v128) & End-to-End 1.58-bit BitNet Transformer Block.

Run inside WSL Linux x86-64 (with gcc, node v24+, numpy):
    python labs/ternary_inference/campaign_v140.py --out <path.json>
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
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


def bootstrap_ratio_ci(
    a_samples: list[float],
    b_samples: list[float],
    *,
    n_boot: int = 5000,
    seed: int = 140,
) -> dict[str, float]:
    """Bootstrap 95% CI for ratio median(a) / median(b)."""
    rng = random.Random(seed)
    n = min(len(a_samples), len(b_samples))
    point = statistics.median(a_samples) / statistics.median(b_samples)
    ratios: list[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ma = statistics.median(a_samples[i] for i in idx)
        mb = statistics.median(b_samples[i] for i in idx)
        ratios.append(ma / mb)
    ratios.sort()
    return {
        "ratio": point,
        "ci_low": ratios[int(0.025 * n_boot)],
        "ci_high": ratios[int(0.975 * n_boot)],
    }


def gen_packed_and_float(rows: int, cols: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic LCG matching bench_wasm_v140.mjs exactly."""
    words = cols // 32
    packed = np.empty(rows * words, dtype=np.int64)
    dense = np.empty((rows, cols), dtype=np.float64)
    st = seed & 0xFFFFFFFF
    for r in range(rows):
        for k in range(words):
            word = 0
            xbase = k * 32
            for b in range(32):
                st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
                code = st % 3
                word |= code << (2 * b)
                dense[r, xbase + b] = float(code - 1)
            if word >= (1 << 63):
                word -= 1 << 64
            packed[r * words + k] = word
    return packed, dense


def quant_abs_tryte_np(vals: np.ndarray) -> np.ndarray:
    """Exact match to S3's quantize_abs_tryte round-half-away-from-zero."""
    am = float(np.max(np.abs(vals)))
    if am <= 0.0:
        return np.zeros(vals.shape, dtype=np.int16)
    s = vals * (364.0 / am)
    mag = np.floor(np.minimum(np.abs(s) + 0.5, 364.0)).astype(np.int16)
    return np.where(s >= 0.0, mag, -mag)


def numpy_bitnet_ffn(
    x: np.ndarray,
    gamma: np.ndarray,
    wg_f: np.ndarray,
    wu_f: np.ndarray,
    wd_f: np.ndarray,
    eps: float,
    ag: float,
    au: float,
    ad: float,
) -> np.ndarray:
    rms = math.sqrt(float(np.mean(x * x)) + eps)
    norm = (x / rms) * gamma
    am = float(np.max(np.abs(norm)))
    sc_in = am / 364.0 if am > 0.0 else 0.0
    q_in = quant_abs_tryte_np(norm).astype(np.float64)
    gate = (wg_f @ q_in) * (sc_in * ag)
    up = (wu_f @ q_in) * (sc_in * au)
    mid = np.where(gate > 0.0, gate * gate * up, 0.0)
    am2 = float(np.max(np.abs(mid)))
    sc_mid = am2 / 364.0 if am2 > 0.0 else 0.0
    q_mid = quant_abs_tryte_np(mid).astype(np.float64)
    down = (wd_f @ q_mid) * (sc_mid * ad)
    return x + down


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="s3_campaign_v140_"))

    # 1. Build WASM artifacts (scalar & SIMD v128 for matvec, SIMD v128 for BitNet Transformer block)
    packed_src = (LAB_DIR / "ternary_matvec_packed.s3").read_text(encoding="utf-8")
    block_src = (LAB_DIR / "bitnet_transformer_block.s3").read_text(encoding="utf-8")

    wasm_scalar = tmp / "packed_scalar.wasm"
    wasm_simd = tmp / "packed_simd.wasm"
    wasm_block = tmp / "bitnet_block_simd.wasm"

    wasm_scalar.write_bytes(
        compile_source_to_wasm(packed_src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=False).module_bytes
    )
    wasm_simd.write_bytes(
        compile_source_to_wasm(packed_src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=True).module_bytes
    )
    wasm_block.write_bytes(
        compile_source_to_wasm(block_src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=True).module_bytes
    )

    # 2. Build native Linux x86-64 shared libraries (S3 AVX2 + GCC -O3 -march=native)
    s3_block_so = tmp / "libs3_bitnet_block.so"
    c_block_so = tmp / "libc_bitnet_block.so"
    subprocess.run(
        [
            sys.executable, "-m", "bootstrap.s3.cli", "ffi-build",
            str(LAB_DIR / "bitnet_transformer_block.s3"),
            "-O1", "--max-instructions", "10000000000",
            "--instruction-budget-mode", "loop-hybrid", "--selective-hp",
            "-o", str(s3_block_so),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            "gcc", "-O3", "-march=native", "-shared", "-fPIC",
            str(LAB_DIR / "bitnet_block_ref.c"), "-lm", "-o", str(c_block_so),
        ],
        check=True,
    )

    ffn_blocks = [
        {
            "name": "d512_ff1024",
            "d_model": 512,
            "d_ff": 1024,
            "eps": 1e-6,
            "alpha_gate": 0.05,
            "alpha_up": 0.04,
            "alpha_down": 0.03,
        },
        {
            "name": "d1024_ff2048",
            "d_model": 1024,
            "d_ff": 2048,
            "eps": 1e-6,
            "alpha_gate": 0.05,
            "alpha_up": 0.04,
            "alpha_down": 0.03,
        },
    ]

    # 3. Run Node v24 WASM SIMD + JS campaign
    node_cfg = {
        "wasm_packed_scalar": str(wasm_scalar),
        "wasm_packed_simd": str(wasm_simd),
        "wasm_bitnet_block": str(wasm_block),
        "matvec_shapes": [[1024, 1024], [2048, 2048]],
        "ffn_blocks": ffn_blocks,
        "samples": args.samples,
        "warmups": args.warmups,
    }
    node_cfg_path = tmp / "node_cfg.json"
    node_cfg_path.write_text(json.dumps(node_cfg), encoding="utf-8")
    node_raw = subprocess.check_output(
        ["node", str(LAB_DIR / "bench_wasm_v140.mjs"), str(node_cfg_path)],
        text=True,
    )
    node_data = json.loads(node_raw)

    # 4. Run native x86-64 BitNet Transformer Block campaign (S3 AVX2 vs GCC -O3 -march=native vs NumPy)
    s3_lib = ctypes.CDLL(str(s3_block_so))
    s3_lib.bitnet_ffn_block.argtypes = [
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
    s3_lib.bitnet_ffn_block.restype = ctypes.c_int64

    c_lib = ctypes.CDLL(str(c_block_so))
    c_lib.c_bitnet_ffn_block.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    c_lib.c_bitnet_ffn_block.restype = ctypes.c_int64

    native_ffn: dict[str, object] = {}
    for bcfg in ffn_blocks:
        name = bcfg["name"]
        d_model, d_ff = bcfg["d_model"], bcfg["d_ff"]
        eps, ag, au, ad = bcfg["eps"], bcfg["alpha_gate"], bcfg["alpha_up"], bcfg["alpha_down"]
        max_d = max(d_model, d_ff)

        x = np.array([math.sin(i * 0.37) * 1.5 for i in range(d_model)], dtype=np.float64)
        gamma = np.array([0.8 + 0.01 * (i % 17) for i in range(d_model)], dtype=np.float64)
        wg_p, wg_f = gen_packed_and_float(d_ff, d_model, 111)
        wu_p, wu_f = gen_packed_and_float(d_ff, d_model, 222)
        wd_p, wd_f = gen_packed_and_float(d_model, d_ff, 333)

        out_s3 = np.empty(d_model, dtype=np.float64)
        out_c = np.empty(d_model, dtype=np.float64)
        sf = np.empty(max_d, dtype=np.float64)
        sq = np.empty(max_d, dtype=np.int16)
        ga = np.empty(d_ff, dtype=np.int64)
        ua = np.empty(d_ff, dtype=np.int64)

        p_f64 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        p_i64 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        p_i16 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))

        def run_s3() -> None:
            rc = s3_lib.bitnet_ffn_block(
                p_f64(x), d_model, p_f64(gamma), d_model,
                p_i64(wg_p), wg_p.size, p_i64(wu_p), wu_p.size, p_i64(wd_p), wd_p.size,
                p_f64(out_s3), d_model, p_f64(sf), max_d, p_i16(sq), max_d,
                p_i64(ga), d_ff, p_i64(ua), d_ff,
                d_model, d_ff, eps, ag, au, ad,
            )
            assert rc == 0

        def run_c() -> None:
            rc = c_lib.c_bitnet_ffn_block(
                p_f64(x), p_f64(gamma), p_i64(wg_p), p_i64(wu_p), p_i64(wd_p),
                p_f64(out_c), p_f64(sf), p_i16(sq), p_i64(ga), p_i64(ua),
                d_model, d_ff, eps, ag, au, ad,
            )
            assert rc == 0

        def run_np() -> np.ndarray:
            return numpy_bitnet_ffn(x, gamma, wg_f, wu_f, wd_f, eps, ag, au, ad)

        run_s3()
        run_c()
        out_np = run_np()
        err_s3_np = float(np.max(np.abs(out_s3 - out_np)))
        err_s3_c = float(np.max(np.abs(out_s3 - out_c)))
        err_s3_wasm = abs(float(out_s3[0]) - float(node_data["ffn"][name]["sample_out0"]))
        assert err_s3_np < 1e-11 and err_s3_c < 1e-11 and err_s3_wasm < 1e-12, (
            err_s3_np, err_s3_c, err_s3_wasm
        )

        impls = {"s3_avx2_ffn": run_s3, "c_o3_native_ffn": run_c, "numpy_f64_ffn": run_np}
        names = list(impls)
        samples: dict[str, list[float]] = {k: [] for k in names}
        rng = random.Random(1400 + d_model)
        for _ in range(args.warmups):
            for k in names:
                impls[k]()
        for _ in range(args.samples):
            order = names[:]
            rng.shuffle(order)
            for k in order:
                t0 = time.perf_counter()
                impls[k]()
                samples[k].append((time.perf_counter() - t0) * 1000.0)

        # Combine with Node WASM & JS FFN samples
        samples["wasm_simd_ffn"] = node_data["ffn"][name]["samples_ms"]["wasm_simd_ffn"]
        samples["js_ffn_2b"] = node_data["ffn"][name]["samples_ms"]["js_ffn_2b"]
        medians = {k: statistics.median(v) for k, v in samples.items()}
        tok_per_s = {k: 1000.0 / m for k, m in medians.items()}
        weights_2b_bytes = int((wg_p.size + wu_p.size + wd_p.size) * 8)
        weights_f64_bytes = int((wg_f.size + wu_f.size + wd_f.size) * 8)
        native_ffn[name] = {
            "d_model": d_model,
            "d_ff": d_ff,
            "total_weights": int(wg_f.size + wu_f.size + wd_f.size),
            "weights_2b_bytes": weights_2b_bytes,
            "weights_f64_bytes": weights_f64_bytes,
            "memory_reduction_x": weights_f64_bytes / weights_2b_bytes,
            "max_abs_err_s3_vs_numpy": err_s3_np,
            "max_abs_err_s3_vs_c": err_s3_c,
            "max_abs_err_s3_vs_wasm_out0": err_s3_wasm,
            "medians_ms": medians,
            "tokens_per_sec": tok_per_s,
            "ratios": {
                "s3_avx2_vs_c_o3": bootstrap_ratio_ci(samples["c_o3_native_ffn"], samples["s3_avx2_ffn"]),
                "s3_avx2_vs_numpy": bootstrap_ratio_ci(samples["numpy_f64_ffn"], samples["s3_avx2_ffn"]),
                "wasm_simd_vs_js": bootstrap_ratio_ci(samples["js_ffn_2b"], samples["wasm_simd_ffn"]),
                "wasm_simd_vs_c_o3": bootstrap_ratio_ci(samples["c_o3_native_ffn"], samples["wasm_simd_ffn"]),
                "wasm_simd_vs_numpy": bootstrap_ratio_ci(samples["numpy_f64_ffn"], samples["wasm_simd_ffn"]),
            },
            "samples_ms": samples,
        }

    # Summarize WASM matvec ratios
    matvec_summary: dict[str, object] = {}
    for key, entry in node_data["matvec"].items():
        sm = entry["samples_ms"]
        meds = {k: statistics.median(v) for k, v in sm.items()}
        matvec_summary[key] = {
            "parity_exact": entry["parity_exact"],
            "exact_fuel_parity": entry["exact_fuel_parity"],
            "wasm_scalar_bytes": entry["wasm_scalar_bytes"],
            "wasm_simd_bytes": entry["wasm_simd_bytes"],
            "medians_ms": meds,
            "ratios": {
                "simd_trit_mul_vs_js_bigint": bootstrap_ratio_ci(sm["js_bigint"], sm["wasm_simd_trit_mul"]),
                "simd_trit_mul_vs_js_number": bootstrap_ratio_ci(sm["js_number"], sm["wasm_simd_trit_mul"]),
                "simd_trit_mul_vs_wasm_scalar": bootstrap_ratio_ci(sm["wasm_scalar_trit_mul"], sm["wasm_simd_trit_mul"]),
                "simd_trit_match_vs_js_bigint": bootstrap_ratio_ci(sm["js_bigint"], sm["wasm_simd_trit_match"]),
                "simd_bitnet2b_vs_js_bigint": bootstrap_ratio_ci(sm["js_bigint"], sm["wasm_simd_bitnet2b"]),
                "simd_bitnet2b_vs_js_number": bootstrap_ratio_ci(sm["js_number"], sm["wasm_simd_bitnet2b"]),
                "simd_bitnet2b_vs_wasm_scalar": bootstrap_ratio_ci(sm["wasm_scalar_bitnet2b"], sm["wasm_simd_bitnet2b"]),
            },
            "samples_ms": sm,
        }

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    report = {
        "version": "1.4.0",
        "samples": args.samples,
        "warmups": args.warmups,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "gcc": gcc_ver,
            "node": node_data["node_version"],
        },
        "artifact_bytes": {
            "wasm_packed_scalar": wasm_scalar.stat().st_size,
            "wasm_packed_simd": wasm_simd.stat().st_size,
            "wasm_bitnet_block_simd": wasm_block.stat().st_size,
            "s3_bitnet_block_so": s3_block_so.stat().st_size,
            "c_bitnet_block_so": c_block_so.stat().st_size,
        },
        "matvec_wasm_simd": matvec_summary,
        "bitnet_ffn_block": native_ffn,
    }
    raw = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(raw, encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"CAMPAIGN_V140_JSON={args.out}")
    print(f"CAMPAIGN_V140_SHA256={digest}")
    for key, mv in matvec_summary.items():
        m = mv["medians_ms"]
        r = mv["ratios"]
        print(
            f"[WASM MATVEC {key}] js_big={m['js_bigint']:.3f}ms js_num={m['js_number']:.3f}ms "
            f"sc_trit={m['wasm_scalar_trit_mul']:.3f}ms simd_trit={m['wasm_simd_trit_mul']:.3f}ms "
            f"({r['simd_trit_mul_vs_js_bigint']['ratio']:.1f}x JS_big, {r['simd_trit_mul_vs_js_number']['ratio']:.1f}x JS_num) "
            f"simd_b2b={m['wasm_simd_bitnet2b']:.3f}ms "
            f"({r['simd_bitnet2b_vs_js_bigint']['ratio']:.1f}x JS_big, {r['simd_bitnet2b_vs_wasm_scalar']['ratio']:.1f}x sc_b2b)"
        )
    for name, bf in native_ffn.items():
        m = bf["medians_ms"]
        t = bf["tokens_per_sec"]
        r = bf["ratios"]
        print(
            f"[BITNET FFN {name} ({bf['weights_2b_bytes']//1024}KB vs {bf['weights_f64_bytes']//1024}KB)] "
            f"s3_avx2={m['s3_avx2_ffn']:.3f}ms ({t['s3_avx2_ffn']:.0f} tok/s) "
            f"wasm_simd={m['wasm_simd_ffn']:.3f}ms ({t['wasm_simd_ffn']:.0f} tok/s) "
            f"c_o3={m['c_o3_native_ffn']:.3f}ms ({t['c_o3_native_ffn']:.0f} tok/s) "
            f"numpy={m['numpy_f64_ffn']:.3f}ms ({t['numpy_f64_ffn']:.0f} tok/s) "
            f"js_2b={m['js_ffn_2b']:.3f}ms ({t['js_ffn_2b']:.0f} tok/s) | "
            f"s3/c={r['s3_avx2_vs_c_o3']['ratio']:.2f}x s3/np={r['s3_avx2_vs_numpy']['ratio']:.2f}x "
            f"wasm/js={r['wasm_simd_vs_js']['ratio']:.2f}x wasm/c={r['wasm_simd_vs_c_o3']['ratio']:.2f}x"
        )


if __name__ == "__main__":
    main()
