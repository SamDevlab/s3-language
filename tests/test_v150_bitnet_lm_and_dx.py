"""Tests for S3 v1.5.0: s3 --version, built-in s3 demo-bitnet CLI, full Causal BitNet b1.58
Transformer LM (KV-Cache + Multi-Head Attention + 2-bit BitNet) in WASM SIMD v128 & x86-64 AVX2,
bitnet.html Playground surface, and GitHub community templates."""

from __future__ import annotations

import ctypes
import json
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bootstrap.s3.backends.wasm_core.backend import compile_source_to_wasm
from bootstrap.s3.optimizer import OptimizationLevel
from labs.ternary_inference.bitnet_block_py import pack_ternary_2bit

ROOT = Path(__file__).resolve().parents[1]
LAB_DIR = ROOT / "labs" / "ternary_inference"
PLAYGROUND_DIR = ROOT / "tools" / "playground"
LM_SOURCE = LAB_DIR / "bitnet_transformer_lm.s3"


def _node_bin() -> str | None:
    return shutil.which("node")


def _quant_abs_tryte(v: float) -> int:
    if v >= 364.0:
        return 364
    q = 0
    for bit in (256, 128, 64, 32, 16, 8, 4, 2, 1):
        if v >= float(bit):
            q += bit
            v -= float(bit)
    return q


def _quant_tryte_vec(vec: list[float]) -> tuple[list[int], float]:
    am = max((abs(v) for v in vec), default=0.0)
    if am <= 0.0:
        return [0] * len(vec), 0.0
    inv = 364.0 / am
    out = [
        _quant_abs_tryte(v * inv + 0.5) if v >= 0.0 else -_quant_abs_tryte(-v * inv + 0.5)
        for v in vec
    ]
    return out, am / 364.0


def _rmsnorm(x: list[float], g: list[float], eps: float) -> list[float]:
    inv = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [x[i] * inv * g[i] for i in range(len(x))]


def _matvec_int(mat: list[list[int]], xq: list[int]) -> list[int]:
    return [sum(row[c] * xq[c] for c in range(len(xq))) for row in mat]


def _make_mini_lm_fixture():
    n_layers, d_model, n_heads, d_ff, vocab, max_seq, eps = 2, 32, 2, 64, 32, 16, 1e-6
    tok_emb = [[math.sin((v * d_model + c) * 0.13) * 0.25 for c in range(d_model)] for v in range(vocab)]
    pos_emb = [[math.cos((p * d_model + c) * 0.17) * 0.1 for c in range(d_model)] for p in range(max_seq)]
    gammas = [[0.9 + 0.01 * ((r + c) % 13) for c in range(d_model)] for r in range(2 * n_layers + 1)]
    alphas = [[0.03 + 0.005 * (l * 7 + k) for k in range(7)] for l in range(n_layers)]
    layer_mats = []
    w_packed: list[int] = []
    for l in range(n_layers):
        def mk(rows: int, cols: int, salt: int) -> list[list[int]]:
            return [[((r * 7 + c * 11 + l * 13 + salt) % 3) - 1 for c in range(cols)] for r in range(rows)]
        mats = (
            mk(d_model, d_model, 1), mk(d_model, d_model, 2), mk(d_model, d_model, 3), mk(d_model, d_model, 4),
            mk(d_ff, d_model, 5), mk(d_ff, d_model, 6), mk(d_model, d_ff, 7),
        )
        layer_mats.append(mats)
        for m in mats:
            w_packed.extend(pack_ternary_2bit(m))

    tokens = [3, 14, 7, 25]
    hd = d_model // n_heads
    inv_sqrt_hd = 1.0 / math.sqrt(hd)
    k_cache = [[[0.0] * d_model for _ in range(max_seq)] for _ in range(n_layers)]
    v_cache = [[[0.0] * d_model for _ in range(max_seq)] for _ in range(n_layers)]
    want_logits = []
    for pos, tid in enumerate(tokens):
        x = [tok_emb[tid][i] + pos_emb[pos][i] for i in range(d_model)]
        for l in range(n_layers):
            wq, wk, wv, wo, wg, wu, wd = layer_mats[l]
            xn = _rmsnorm(x, gammas[2 * l], eps)
            xq, sca = _quant_tryte_vec(xn)
            q = [v * sca * alphas[l][0] for v in _matvec_int(wq, xq)]
            k_cache[l][pos] = [v * sca * alphas[l][1] for v in _matvec_int(wk, xq)]
            v_cache[l][pos] = [v * sca * alphas[l][2] for v in _matvec_int(wv, xq)]
            attn = [0.0] * d_model
            for h in range(n_heads):
                ho = h * hd
                scs = [
                    sum(q[ho + di] * k_cache[l][t][ho + di] for di in range(hd)) * inv_sqrt_hd
                    for t in range(pos + 1)
                ]
                ms = max(scs)
                ex = [math.exp(s - ms) for s in scs]
                se = sum(ex)
                for t in range(pos + 1):
                    p = ex[t] / se
                    for di in range(hd):
                        attn[ho + di] += p * v_cache[l][t][ho + di]
            aq, sco = _quant_tryte_vec(attn)
            o_proj = [v * sco * alphas[l][3] for v in _matvec_int(wo, aq)]
            x = [x[i] + o_proj[i] for i in range(d_model)]

            xf = _rmsnorm(x, gammas[2 * l + 1], eps)
            fq, scf = _quant_tryte_vec(xf)
            gv = [v * scf * alphas[l][4] for v in _matvec_int(wg, fq)]
            uv = [v * scf * alphas[l][5] for v in _matvec_int(wu, fq)]
            mid = [gv[j] * gv[j] * uv[j] if gv[j] > 0.0 else 0.0 for j in range(d_ff)]
            mq, scm = _quant_tryte_vec(mid)
            d_proj = [v * scm * alphas[l][6] for v in _matvec_int(wd, mq)]
            x = [x[i] + d_proj[i] for i in range(d_model)]
        xf_out = _rmsnorm(x, gammas[2 * n_layers], eps)
        want_logits.append([sum(xf_out[k] * tok_emb[v][k] for k in range(d_model)) for v in range(vocab)])

    return {
        "n_layers": n_layers, "d_model": d_model, "n_heads": n_heads, "d_ff": d_ff,
        "vocab": vocab, "max_seq": max_seq, "eps": eps, "tokens": tokens,
        "tok_emb": [v for row in tok_emb for v in row],
        "pos_emb": [v for row in pos_emb for v in row],
        "gammas": [v for row in gammas for v in row],
        "alphas": [v for row in alphas for v in row],
        "w_2bit": w_packed,
        "want_logits": want_logits,
    }


@pytest.mark.s3_fast
def test_cli_version_and_demo_bitnet_command(tmp_path: Path) -> None:
    ver = subprocess.run(
        [sys.executable, "-m", "bootstrap.s3.cli", "--version"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert ver.stdout.strip().startswith("s3-bootstrap ")

    out_wasm = tmp_path / "demo_simd.wasm"
    proc = subprocess.run(
        [
            sys.executable, "-m", "bootstrap.s3.cli", "demo-bitnet",
            "--size", "256", "--wasm-out", str(out_wasm), "--json",
        ],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    data = json.loads(proc.stdout)
    assert data["emulator_check_value"] == 85
    assert data["wasm_simd_bytes"] > data["wasm_scalar_bytes"] > 1000
    assert out_wasm.is_file() and out_wasm.stat().st_size == data["wasm_simd_bytes"]
    if _node_bin() is not None:
        nb = data["node_benchmark"]
        assert nb["parity_bit_exact"] is True
        assert nb["exact_fuel_parity"] is True
        assert nb["wasm_simd_trit_ms"] > 0


@pytest.mark.s3_fast
def test_bitnet_causal_transformer_lm_wasm_simd_parity(tmp_path: Path) -> None:
    src = LM_SOURCE.read_text(encoding="utf-8")
    art_sc = compile_source_to_wasm(src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=False)
    art_si = compile_source_to_wasm(src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=True)
    assert len(art_si.module_bytes) > len(art_sc.module_bytes)

    node = _node_bin()
    if node is None:
        pytest.skip("node not installed")

    fx = _make_mini_lm_fixture()
    wasm_path = tmp_path / "lm.wasm"
    wasm_path.write_bytes(art_si.module_bytes)
    payload = dict(fx)
    payload["w_2bit"] = [str(v) for v in fx["w_2bit"]]
    data_path = tmp_path / "fx.json"
    data_path.write_text(json.dumps(payload), encoding="utf-8")

    js = r"""
    import fs from "fs";
    const bytes = fs.readFileSync(process.argv[2]);
    const d = JSON.parse(fs.readFileSync(process.argv[3], "utf-8"));
    if (!WebAssembly.validate(bytes)) throw new Error("invalid wasm");
    const { instance } = await WebAssembly.instantiate(bytes);
    const mem = instance.exports.memory;
    let cur = (Number(instance.exports.s3_heap_base.value) + 63) & ~63;
    function alloc(n) {
      const o = cur; cur = (cur + n + 63) & ~63;
      if (cur > mem.buffer.byteLength) mem.grow(Math.ceil((cur - mem.buffer.byteLength) / 65536));
      return o;
    }
    const { n_layers, d_model, n_heads, d_ff, vocab, max_seq, eps } = d;
    const tokO = alloc(d.tok_emb.length * 8), posO = alloc(d.pos_emb.length * 8), gamO = alloc(d.gammas.length * 8);
    const wO = alloc(d.w_2bit.length * 8), alpO = alloc(d.alphas.length * 8);
    const kvLen = n_layers * max_seq * d_model;
    const kO = alloc(kvLen * 8), vO = alloc(kvLen * 8);
    const sfLen = 4 * d_model + d_ff + max_seq;
    const sfO = alloc(sfLen * 8), sqO = alloc(Math.max(d_model, d_ff) * 2), saO = alloc(2 * d_ff * 8), loO = alloc(vocab * 8);
    new Float64Array(mem.buffer, tokO, d.tok_emb.length).set(d.tok_emb);
    new Float64Array(mem.buffer, posO, d.pos_emb.length).set(d.pos_emb);
    new Float64Array(mem.buffer, gamO, d.gammas.length).set(d.gammas);
    new BigInt64Array(mem.buffer, wO, d.w_2bit.length).set(d.w_2bit.map(BigInt));
    new Float64Array(mem.buffer, alpO, d.alphas.length).set(d.alphas);
    const out = [];
    for (let pos = 0; pos < d.tokens.length; pos++) {
      instance.exports.s3_set_fuel(10_000_000_000n);
      const rc = instance.exports.bitnet_lm_forward_token(
        BigInt(tokO), BigInt(d.tok_emb.length), BigInt(posO), BigInt(d.pos_emb.length), BigInt(gamO), BigInt(d.gammas.length),
        BigInt(wO), BigInt(d.w_2bit.length), BigInt(alpO), BigInt(d.alphas.length),
        BigInt(kO), BigInt(kvLen), BigInt(vO), BigInt(kvLen),
        BigInt(sfO), BigInt(sfLen), BigInt(sqO), BigInt(Math.max(d_model, d_ff)),
        BigInt(saO), BigInt(2 * d_ff), BigInt(loO), BigInt(vocab),
        BigInt(d.tokens[pos]), BigInt(pos), BigInt(n_layers), BigInt(d_model), BigInt(n_heads),
        BigInt(d_ff), BigInt(vocab), BigInt(max_seq), eps
      );
      if (rc !== 0n) throw new Error("rc=" + rc);
      out.push(Array.from(new Float64Array(mem.buffer, loO, vocab)));
    }
    console.log(JSON.stringify(out));
    """
    mjs = tmp_path / "run_lm.mjs"
    mjs.write_text(js, encoding="utf-8")
    got = json.loads(subprocess.check_output([node, str(mjs), str(wasm_path), str(data_path)], text=True))
    max_err = max(
        abs(got[p][v] - fx["want_logits"][p][v])
        for p in range(len(fx["tokens"]))
        for v in range(fx["vocab"])
    )
    assert max_err < 1e-12, max_err


@pytest.mark.s3_fast
def test_v150_playground_bitnet_llm_and_community_templates() -> None:
    bitnet_html = (PLAYGROUND_DIR / "bitnet.html").read_text(encoding="utf-8")
    index_html = (PLAYGROUND_DIR / "index.html").read_text(encoding="utf-8")
    docs_html = (PLAYGROUND_DIR / "docs.html").read_text(encoding="utf-8")
    assert "bitnet_transformer_lm.wasm" in bitnet_html
    assert "bitnet_s3_lm.bin" in bitnet_html
    assert "bitnet.html" in index_html
    assert "v1.7.0" in index_html
    assert "S3 v1.7.0" in docs_html
    assert (ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.md").is_file()
    assert (ROOT / ".github" / "ISSUE_TEMPLATE" / "feature_request.md").is_file()
    assert (ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").is_file()


@pytest.mark.s3_native
def test_bitnet_causal_transformer_lm_native_x86_avx2_parity(tmp_path: Path) -> None:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("Linux x86-64 native test")
    so_path = tmp_path / "libbitnet_lm.so"
    subprocess.run(
        [
            sys.executable, "-m", "bootstrap.s3.cli", "ffi-build", str(LM_SOURCE),
            "-O1", "--max-instructions", "10000000000",
            "--instruction-budget-mode", "loop-hybrid", "--selective-hp",
            "-o", str(so_path),
        ],
        cwd=ROOT, check=True,
    )
    fx = _make_mini_lm_fixture()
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

    n_layers, d_model, n_heads, d_ff, vocab, max_seq, eps = (
        fx["n_layers"], fx["d_model"], fx["n_heads"], fx["d_ff"], fx["vocab"], fx["max_seq"], fx["eps"]
    )
    c_tok = (ctypes.c_double * len(fx["tok_emb"]))(*fx["tok_emb"])
    c_pos = (ctypes.c_double * len(fx["pos_emb"]))(*fx["pos_emb"])
    c_gam = (ctypes.c_double * len(fx["gammas"]))(*fx["gammas"])
    c_w = (ctypes.c_int64 * len(fx["w_2bit"]))(*fx["w_2bit"])
    c_alp = (ctypes.c_double * len(fx["alphas"]))(*fx["alphas"])
    kv_len = n_layers * max_seq * d_model
    c_k = (ctypes.c_double * kv_len)()
    c_v = (ctypes.c_double * kv_len)()
    sf_len = 4 * d_model + d_ff + max_seq
    c_sf = (ctypes.c_double * sf_len)()
    c_sq = (ctypes.c_int16 * max(d_model, d_ff))()
    c_sa = (ctypes.c_int64 * (2 * d_ff))()
    c_lo = (ctypes.c_double * vocab)()

    max_err = 0.0
    for pos, tid in enumerate(fx["tokens"]):
        rc = lib.bitnet_lm_forward_token(
            c_tok, len(c_tok), c_pos, len(c_pos), c_gam, len(c_gam),
            c_w, len(c_w), c_alp, len(c_alp),
            c_k, kv_len, c_v, kv_len, c_sf, sf_len, c_sq, len(c_sq), c_sa, len(c_sa), c_lo, vocab,
            tid, pos, n_layers, d_model, n_heads, d_ff, vocab, max_seq, eps,
        )
        assert rc == 0
        for v in range(vocab):
            max_err = max(max_err, abs(c_lo[v] - fx["want_logits"][pos][v]))
    assert max_err < 1e-12, max_err
