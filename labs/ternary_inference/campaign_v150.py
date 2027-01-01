"""Paired v1.5.0 benchmark campaign for full BitNet b1.58 Causal Transformer LM with KV-Cache.

Compares S3 WASM SIMD v128 (.wasm) vs S3 Native Linux x86-64 AVX2 (.so) vs NumPy f64 vs JS 2-bit (Node v24)
on autoregressive 64-token KV-cache generation across:
  1. Trained S3-code mini-LLM (2L, d=128, H=4, ff=256, 327K ternary weights = 80 KB 2-bit)
  2. Larger 4-layer Transformer (4L, d=256, H=4, ff=512, 2.62M ternary weights = 640 KB 2-bit vs 20.9 MB f64)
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
import struct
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
from labs.ternary_inference.train_bitnet_s3_lm import BitNetTinyLM

LAB_DIR = ROOT / "labs" / "ternary_inference"


def bootstrap_ratio_ci(a: list[float], b: list[float], *, n_boot: int = 5000, seed: int = 150) -> dict[str, float]:
    rng = random.Random(seed)
    n = min(len(a), len(b))
    point = statistics.median(a) / statistics.median(b)
    ratios = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ratios.append(statistics.median(a[i] for i in idx) / statistics.median(b[i] for i in idx))
    ratios.sort()
    return {"ratio": point, "ci_low": ratios[int(0.025 * n_boot)], "ci_high": ratios[int(0.975 * n_boot)]}


def load_s3bn(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    magic, ver, n_layers, d_model, n_heads, d_ff, vocab, max_seq, w_words, eps = struct.unpack_from("<4sIIIIIIIIf", raw, 0)
    assert magic == b"S3BN" and ver == 1
    off = 40
    def take_f64(n: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f4", count=n, offset=off).astype(np.float64)
        off += n * 4
        return np.ascontiguousarray(arr)
    tok_emb = take_f64(vocab * d_model)
    pos_emb = take_f64(max_seq * d_model)
    gammas = take_f64((2 * n_layers + 1) * d_model)
    alphas = take_f64(n_layers * 7)
    w_2bit = np.ascontiguousarray(np.frombuffer(raw, dtype="<i8", count=w_words, offset=off).copy())
    return {
        "n_layers": n_layers, "d_model": d_model, "n_heads": n_heads, "d_ff": d_ff,
        "vocab": vocab, "max_seq": max_seq, "eps": float(eps),
        "tok_emb": tok_emb, "pos_emb": pos_emb, "gammas": gammas, "alphas": alphas, "w_2bit": w_2bit,
        "total_bytes": len(raw),
    }


def unpack_2b_to_float(w_2bit: np.ndarray, n_layers: int, d_model: int, d_ff: int) -> list[tuple[np.ndarray, ...]]:
    words_d, words_ff = d_model // 32, d_ff // 32
    off = 0
    def take_mat(rows: int, cols: int) -> np.ndarray:
        nonlocal off
        ws = cols // 32
        chunk = w_2bit[off : off + rows * ws].reshape(rows, ws).view(np.uint64)
        off += rows * ws
        shifts = np.arange(0, 64, 2, dtype=np.uint64)
        codes = ((chunk[:, :, None] >> shifts[None, None, :]) & np.uint64(3)).astype(np.int8) - 1
        return codes.reshape(rows, cols).astype(np.float64)
    layers = []
    for _ in range(n_layers):
        layers.append((
            take_mat(d_model, d_model), take_mat(d_model, d_model), take_mat(d_model, d_model), take_mat(d_model, d_model),
            take_mat(d_ff, d_model), take_mat(d_ff, d_model), take_mat(d_model, d_ff),
        ))
    return layers


def make_numpy_lm_runner(m: dict[str, object]):
    n_layers, d_model, n_heads, d_ff, vocab, max_seq, eps = (
        m["n_layers"], m["d_model"], m["n_heads"], m["d_ff"], m["vocab"], m["max_seq"], m["eps"]
    )
    tok_emb = m["tok_emb"].reshape(vocab, d_model)
    pos_emb = m["pos_emb"].reshape(max_seq, d_model)
    gammas = m["gammas"].reshape(2 * n_layers + 1, d_model)
    alphas = m["alphas"].reshape(n_layers, 7)
    layers = unpack_2b_to_float(m["w_2bit"], n_layers, d_model, d_ff)
    hd = d_model // n_heads
    inv_sqrt_hd = 1.0 / math.sqrt(hd)
    k_cache = np.zeros((n_layers, max_seq, d_model), dtype=np.float64)
    v_cache = np.zeros((n_layers, max_seq, d_model), dtype=np.float64)

    def quant_tryte(v: np.ndarray) -> tuple[np.ndarray, float]:
        am = float(np.max(np.abs(v)))
        if am <= 0.0:
            return np.zeros_like(v), 0.0
        s = v * (364.0 / am)
        mag = np.floor(np.minimum(np.abs(s) + 0.5, 364.0))
        return np.where(s >= 0.0, mag, -mag), am / 364.0

    def step(tok_id: int, pos: int) -> np.ndarray:
        x = tok_emb[tok_id] + pos_emb[pos]
        for l in range(n_layers):
            wq, wk, wv, wo, wg, wu, wd = layers[l]
            xn = (x / math.sqrt(float(np.mean(x * x)) + eps)) * gammas[2 * l]
            xq, sca = quant_tryte(xn)
            q = (wq @ xq) * (sca * alphas[l, 0])
            k_cache[l, pos] = (wk @ xq) * (sca * alphas[l, 1])
            v_cache[l, pos] = (wv @ xq) * (sca * alphas[l, 2])
            attn = np.empty(d_model, dtype=np.float64)
            for h in range(n_heads):
                sl = slice(h * hd, (h + 1) * hd)
                sc = (k_cache[l, : pos + 1, sl] @ q[sl]) * inv_sqrt_hd
                sc -= np.max(sc)
                p = np.exp(sc)
                p /= np.sum(p)
                attn[sl] = p @ v_cache[l, : pos + 1, sl]
            aq, sco = quant_tryte(attn)
            x = x + (wo @ aq) * (sco * alphas[l, 3])
            xf = (x / math.sqrt(float(np.mean(x * x)) + eps)) * gammas[2 * l + 1]
            fq, scf = quant_tryte(xf)
            gv = (wg @ fq) * (scf * alphas[l, 4])
            uv = (wu @ fq) * (scf * alphas[l, 5])
            mid = np.where(gv > 0.0, gv * gv * uv, 0.0)
            mq, scm = quant_tryte(mid)
            x = x + (wd @ mq) * (scm * alphas[l, 6])
        xf_out = (x / math.sqrt(float(np.mean(x * x)) + eps)) * gammas[2 * n_layers]
        return tok_emb @ xf_out

    return step


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained-weights", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="s3_campaign_v150_"))
    src_path = LAB_DIR / "bitnet_transformer_lm.s3"
    src = src_path.read_text(encoding="utf-8")

    # 1. Build WASM SIMD v128 & Linux x86-64 AVX2 .so
    wasm_path = tmp / "bitnet_lm_simd.wasm"
    wasm_path.write_bytes(
        compile_source_to_wasm(src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=True).module_bytes
    )
    so_path = tmp / "libbitnet_lm.so"
    subprocess.run(
        [
            sys.executable, "-m", "bootstrap.s3.cli", "ffi-build", str(src_path),
            "-O1", "--max-instructions", "1000000000000000",
            "--instruction-budget-mode", "loop-hybrid", "--selective-hp",
            "-o", str(so_path),
        ],
        cwd=ROOT, check=True,
    )

    # 2. Also export a larger 4L d=256 ff=512 (2.62M weights = 640 KB 2-bit vs 20.9 MB f64) model for scaling benchmark
    large_path = tmp / "bitnet_4L_d256.bin"
    BitNetTinyLM(n_layers=4, d_model=256, n_heads=4, d_ff=512, vocab_size=96, max_seq=128, seed=256).export_s3bn(large_path)

    models_cfg = [
        {
            "name": "s3_mini_2L_d128",
            "weights_path": str(args.trained_weights),
            "bench_tokens": 64,
            "gen_tokens": 72,
            "prompts": ["fn soma(", "fn fib(", "fn bitnet_dot(", "fn fatorial("],
        },
        {
            "name": "bitnet_4L_d256",
            "weights_path": str(large_path),
            "bench_tokens": 64,
            "gen_tokens": 0,
            "prompts": [],
        },
    ]

    # 3. Run Node v24 WASM SIMD vs JS 2-bit
    node_cfg_path = tmp / "node_cfg.json"
    node_cfg_path.write_text(
        json.dumps({"wasm_lm_simd": str(wasm_path), "models": models_cfg, "samples": args.samples, "warmups": args.warmups}),
        encoding="utf-8",
    )
    node_data = json.loads(
        subprocess.check_output(["node", str(LAB_DIR / "bench_lm_v150.mjs"), str(node_cfg_path)], text=True)
    )

    # 4. Run Native x86-64 AVX2 vs NumPy f64
    lib = ctypes.CDLL(str(so_path))
    lib.bitnet_lm_forward_token.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int16), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_double,
    ]
    lib.bitnet_lm_forward_token.restype = ctypes.c_int64
    pf = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    pi64 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    pi16 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))

    summary_models: dict[str, object] = {}
    for mc in models_cfg:
        name = mc["name"]
        m = load_s3bn(Path(mc["weights_path"]))
        n_layers, d_model, n_heads, d_ff, vocab, max_seq, eps = (
            m["n_layers"], m["d_model"], m["n_heads"], m["d_ff"], m["vocab"], m["max_seq"], m["eps"]
        )
        seq_n = mc["bench_tokens"]
        k_c = np.zeros(n_layers * max_seq * d_model, dtype=np.float64)
        v_c = np.zeros(n_layers * max_seq * d_model, dtype=np.float64)
        sf = np.zeros(4 * d_model + d_ff + max_seq, dtype=np.float64)
        sq = np.zeros(max(d_model, d_ff), dtype=np.int16)
        sa = np.zeros(2 * d_ff, dtype=np.int64)
        lo = np.zeros(vocab, dtype=np.float64)
        np_step = make_numpy_lm_runner(m)

        def s3_step(tid: int, pos: int) -> np.ndarray:
            rc = lib.bitnet_lm_forward_token(
                pf(m["tok_emb"]), m["tok_emb"].size, pf(m["pos_emb"]), m["pos_emb"].size,
                pf(m["gammas"]), m["gammas"].size, pi64(m["w_2bit"]), m["w_2bit"].size,
                pf(m["alphas"]), m["alphas"].size, pf(k_c), k_c.size, pf(v_c), v_c.size,
                pf(sf), sf.size, pi16(sq), sq.size, pi64(sa), sa.size, pf(lo), lo.size,
                tid, pos, n_layers, d_model, n_heads, d_ff, vocab, max_seq, eps,
            )
            assert rc == 0
            return lo

        # Verify parity across 8 tokens
        max_err_x86_np = 0.0
        tok = 12
        for pos in range(8):
            a = s3_step(tok, pos).copy()
            b = np_step(tok, pos)
            max_err_x86_np = max(max_err_x86_np, float(np.max(np.abs(a - b))))
            tok = int(np.argmax(a))
        assert max_err_x86_np < 1e-11, max_err_x86_np

        def bench_s3() -> None:
            t = 12
            for p in range(seq_n):
                t = int(np.argmax(s3_step(t, p)))

        def bench_np() -> None:
            t = 12
            for p in range(seq_n):
                t = int(np.argmax(np_step(t, p)))

        for _ in range(args.warmups):
            bench_s3()
            bench_np()
        s_s3, s_np = [], []
        for s in range(args.samples):
            if s % 2 == 0:
                t0 = time.perf_counter(); bench_s3(); s_s3.append(((time.perf_counter() - t0) * 1000.0) / seq_n)
                t0 = time.perf_counter(); bench_np(); s_np.append(((time.perf_counter() - t0) * 1000.0) / seq_n)
            else:
                t0 = time.perf_counter(); bench_np(); s_np.append(((time.perf_counter() - t0) * 1000.0) / seq_n)
                t0 = time.perf_counter(); bench_s3(); s_s3.append(((time.perf_counter() - t0) * 1000.0) / seq_n)

        nd = node_data["models"][name]
        samples = {
            "s3_avx2_lm": s_s3,
            "wasm_simd_lm": nd["samples_ms_per_token"]["wasm_simd_lm"],
            "numpy_f64_lm": s_np,
            "js_2b_lm": nd["samples_ms_per_token"]["js_2b_lm"],
        }
        meds = {k: statistics.median(v) for k, v in samples.items()}
        toks = {k: 1000.0 / v for k, v in meds.items()}
        ternary_weights = int(m["w_2bit"].size * 32)
        summary_models[name] = {
            "config": {"n_layers": n_layers, "d_model": d_model, "n_heads": n_heads, "d_ff": d_ff, "vocab": vocab, "max_seq": max_seq},
            "ternary_weights": ternary_weights,
            "weights_2bit_bytes": int(m["w_2bit"].nbytes),
            "weights_f64_equiv_bytes": ternary_weights * 8,
            "model_file_bytes": m["total_bytes"],
            "max_abs_err_x86_vs_numpy": max_err_x86_np,
            "max_abs_err_wasm_vs_js": nd["max_abs_err_wasm_vs_js"],
            "medians_ms_per_token": meds,
            "tokens_per_sec": toks,
            "ratios": {
                "wasm_simd_vs_js": bootstrap_ratio_ci(samples["js_2b_lm"], samples["wasm_simd_lm"]),
                "wasm_simd_vs_numpy": bootstrap_ratio_ci(samples["numpy_f64_lm"], samples["wasm_simd_lm"]),
                "s3_avx2_vs_numpy": bootstrap_ratio_ci(samples["numpy_f64_lm"], samples["s3_avx2_lm"]),
                "s3_avx2_vs_js": bootstrap_ratio_ci(samples["js_2b_lm"], samples["s3_avx2_lm"]),
            },
            "generations": nd["generations"],
            "samples_ms_per_token": samples,
        }

    report = {
        "version": "1.5.0",
        "samples": args.samples,
        "warmups": args.warmups,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "node": node_data["node_version"],
        },
        "artifact_bytes": {
            "wasm_lm_simd": wasm_path.stat().st_size,
            "s3_lm_avx2_so": so_path.stat().st_size,
        },
        "models": summary_models,
    }
    raw = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(raw, encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"CAMPAIGN_V150_JSON={args.out}")
    print(f"CAMPAIGN_V150_SHA256={digest}")
    for name, md in summary_models.items():
        m_ms = md["medians_ms_per_token"]
        t_ps = md["tokens_per_sec"]
        r = md["ratios"]
        print(
            f"[LM {name} ({md['ternary_weights']//1000}K trits = {md['weights_2bit_bytes']//1024}KB 2-bit)] "
            f"wasm_simd={m_ms['wasm_simd_lm']:.3f}ms ({t_ps['wasm_simd_lm']:.0f} tok/s) "
            f"s3_avx2={m_ms['s3_avx2_lm']:.3f}ms ({t_ps['s3_avx2_lm']:.0f} tok/s) "
            f"numpy={m_ms['numpy_f64_lm']:.3f}ms ({t_ps['numpy_f64_lm']:.0f} tok/s) "
            f"js_2b={m_ms['js_2b_lm']:.3f}ms ({t_ps['js_2b_lm']:.0f} tok/s) | "
            f"wasm/js={r['wasm_simd_vs_js']['ratio']:.2f}x wasm/np={r['wasm_simd_vs_numpy']['ratio']:.2f}x "
            f"s3/np={r['s3_avx2_vs_numpy']['ratio']:.2f}x"
        )
        for pr, gen in md["generations"].items():
            print(f"  GEN[{pr!r}] => {gen!r}")


if __name__ == "__main__":
    main()
