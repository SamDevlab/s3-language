"""Quantization-Aware Training (BitNet b1.58 STE) for a real 2-bit S3-code mini-LLM.

Trains a 2-layer causal Transformer decoder (d_model=128, n_heads=4, d_ff=256,
vocab_size=96, max_seq=128; 327,680 ternary weights packed into 80 KB 2-bit)
using pure NumPy + AdamW + BitNet b1.58 Straight-Through Estimator (STE) with
exact S3 `tryte` ([-364, +364]) activation quantization and ReLU^2 FFN gating.

Exports:
  - Compact binary weights file (magic `S3BN`, ~195 KB total, 80 KB 2-bit weights)
  - Standalone `bitnet_transformer_lm.wasm` compiled by S3 with `--wasm-simd` (v128)
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Vocab: 96 tokens -> idx 0 = '\n', idx 1..95 = ASCII 32..126 (' '..'~')
VOCAB_SIZE = 96


def encode_text(text: str) -> list[int]:
    out: list[int] = []
    for ch in text:
        if ch == "\n":
            out.append(0)
        else:
            o = ord(ch)
            if 32 <= o <= 126:
                out.append(o - 31)
    return out


def decode_tokens(tokens: list[int]) -> str:
    chars: list[str] = []
    for t in tokens:
        if t == 0:
            chars.append("\n")
        elif 1 <= t <= 95:
            chars.append(chr(t + 31))
    return "".join(chars)


CORPUS_SNIPPETS = [
    """# S3 balanced ternary: trit in {-1, 0, +1}, tryte in [-364, +364]
fn soma(a: tryte, b: tryte) -> tryte:
    return a + b

fn dobro(x: tryte) -> tryte:
    return x + x

fn main() -> tryte:
    return soma(dobro(10), 1)
""",
    """# Fibonacci iterativo em S3 (checked i64, sem overflow silencioso)
fn fib(n: i64) -> i64:
    mut a: i64 = 0
    mut b: i64 = 1
    for i: i64 in 0..n:
        next: i64 = a + b
        a = b
        b = next
    return a

fn main() -> i64:
    return fib(10)
""",
    """# Fatorial e lacos com for/continue/break em S3 V0.6
fn fatorial(n: i64) -> i64:
    mut acc: i64 = 1
    for i: i64 in 1..n:
        acc *= i
    return acc

fn soma_pares(limite: i64) -> i64:
    mut total: i64 = 0
    for i: i64 in 0..limite:
        if i == 2:
            continue
        if i >= 8 and total > 10:
            break
        total += i * 2
    return total
""",
    """# Inferencia ternaria 1.58-bit (BitNet b1.58) sem multiplicador
fn bitnet_dot(w: &[trit], x: &[tryte], n: i64) -> i64:
    mut acc: i64 = 0
    for j: i64 in 0..n:
        match w[j] <=> 0:
            -1:
                acc -= to_i64(x[j])
            0:
                acc = acc
            1:
                acc += to_i64(x[j])
    return acc
""",
    """# Pesos 2-bit empacotados: 32 trits por palavra i64 (32x menos RAM)
export fn bitnet_linear_2b(w_packed: &[i64], x: &[tryte], y: &mut [i64], rows: i64, cols: i64) -> i64:
    words: i64 = cols / 32
    mut r: i64 = 0
    while r < rows:
        mut acc: i64 = 0
        mut k: i64 = 0
        while k < words:
            mut word: i64 = w_packed[r * words + k]
            for b: i64 in 0..32:
                code: i64 = i64_and(word, 3) - 1
                acc += code * to_i64(x[k * 32 + b])
                word = i64_shr(word, 2)
            k += 1
        y[r] = acc
        r += 1
    return 0
""",
    """# RMSNorm e ReLU^2 deterministico em f64 (x86-64 AVX2 e WASM SIMD v128)
fn relu2(g: f64, u: f64) -> f64:
    if g > 0.0:
        return g * g * u
    return 0.0

fn clamp_tryte(v: i64) -> tryte:
    if v > 364:
        return 364
    if v < -364:
        return -364
    return to_tryte(v)
""",
    """# Comparacao ternaria balanceada (<=>) retornando trit {-1, 0, +1}
fn sinal(x: i64) -> trit:
    match x <=> 0:
        -1:
            return -1
        0:
            return 0
        1:
            return 1

fn abs_i64(x: i64) -> i64:
    if x < 0:
        return 0 - x
    return x
""",
    """# S3 compiler pipeline: source -> IR -> verifier -> SSA -> AVX2 & WASM SIMD
# pip install s3-bootstrap
# s3 demo-bitnet
# s3 build-wasm programa.s3 -O1 --allow-packed-slices --wasm-simd
fn max_tryte(a: tryte, b: tryte) -> tryte:
    if a > b:
        return a
    return b
""",
]


def quantize_weights_ste(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """BitNet b1.58 weight quantization: alpha = mean(|W|), W_q in {-1, 0, +1}."""
    alpha = float(np.mean(np.abs(w)))
    if alpha < 1e-8:
        alpha = 1e-8
    w_q = np.clip(np.round(w / alpha), -1.0, 1.0).astype(np.float32)
    return w_q * alpha, w_q, alpha


def quantize_act_tryte_ste(x: np.ndarray) -> np.ndarray:
    """Exact S3 online AbsMax activation quantization to tryte [-364, +364]."""
    am = np.max(np.abs(x), axis=-1, keepdims=True)
    safe = np.where(am > 1e-12, am, 1.0)
    s = x * (364.0 / safe)
    q = np.where(s >= 0.0, np.floor(np.minimum(s + 0.5, 364.0)), -np.floor(np.minimum(-s + 0.5, 364.0)))
    return np.where(am > 1e-12, q * (safe / 364.0), 0.0).astype(np.float32)


def rmsnorm_fwd(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x * inv_rms * gamma).astype(np.float32), inv_rms.astype(np.float32)


def rmsnorm_bwd(
    dy: np.ndarray, x: np.ndarray, gamma: np.ndarray, inv_rms: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    dgamma = np.sum(dy * x * inv_rms, axis=tuple(range(dy.ndim - 1)))
    dx_hat = dy * gamma
    mean_dot = np.mean(dx_hat * x * inv_rms, axis=-1, keepdims=True)
    dx = inv_rms * (dx_hat - x * inv_rms * mean_dot)
    return dx.astype(np.float32), dgamma.astype(np.float32)


class BitNetTinyLM:
    def __init__(
        self,
        *,
        n_layers: int = 2,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        vocab_size: int = VOCAB_SIZE,
        max_seq: int = 128,
        seed: int = 150,
    ) -> None:
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff
        self.vocab_size = vocab_size
        self.max_seq = max_seq
        self.eps = 1e-6

        rng = np.random.default_rng(seed)
        s_d = 1.0 / math.sqrt(d_model)
        s_f = 1.0 / math.sqrt(d_ff)
        self.params: dict[str, np.ndarray] = {
            "tok_emb": (rng.standard_normal((vocab_size, d_model)) * 0.15).astype(np.float32),
            "pos_emb": (rng.standard_normal((max_seq, d_model)) * 0.08).astype(np.float32),
            "gamma_final": np.ones(d_model, dtype=np.float32),
        }
        for l in range(n_layers):
            self.params[f"l{l}_ga"] = np.ones(d_model, dtype=np.float32)
            self.params[f"l{l}_gf"] = np.ones(d_model, dtype=np.float32)
            for name in ("wq", "wk", "wv", "wo"):
                self.params[f"l{l}_{name}"] = (rng.standard_normal((d_model, d_model)) * s_d).astype(np.float32)
            self.params[f"l{l}_wg"] = (rng.standard_normal((d_ff, d_model)) * s_d).astype(np.float32)
            self.params[f"l{l}_wu"] = (rng.standard_normal((d_ff, d_model)) * s_d).astype(np.float32)
            self.params[f"l{l}_wd"] = (rng.standard_normal((d_model, d_ff)) * s_f).astype(np.float32)

        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_num = 0

    def forward_backward(self, x_ids: np.ndarray, y_ids: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        B, T = x_ids.shape
        D, H, HD, FF = self.d_model, self.n_heads, self.head_dim, self.d_ff
        inv_sqrt_hd = np.float32(1.0 / math.sqrt(HD))
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

        # Embedding
        x = self.params["tok_emb"][x_ids] + self.params["pos_emb"][:T][None, :, :]
        caches = []

        for l in range(self.n_layers):
            x_in = x
            xn, inv_a = rmsnorm_fwd(x_in, self.params[f"l{l}_ga"], self.eps)
            xq = quantize_act_tryte_ste(xn)

            wq_s, _, _ = quantize_weights_ste(self.params[f"l{l}_wq"])
            wk_s, _, _ = quantize_weights_ste(self.params[f"l{l}_wk"])
            wv_s, _, _ = quantize_weights_ste(self.params[f"l{l}_wv"])
            wo_s, _, _ = quantize_weights_ste(self.params[f"l{l}_wo"])

            q = (xq @ wq_s.T).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
            k = (xq @ wk_s.T).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
            v = (xq @ wv_s.T).reshape(B, T, H, HD).transpose(0, 2, 1, 3)

            scores = (q @ k.transpose(0, 1, 3, 2)) * inv_sqrt_hd + mask[None, None, :, :]
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)

            attn_h = (probs @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
            aq = quantize_act_tryte_ste(attn_h)
            x_mid = x_in + aq @ wo_s.T

            xf, inv_f = rmsnorm_fwd(x_mid, self.params[f"l{l}_gf"], self.eps)
            fq = quantize_act_tryte_ste(xf)

            wg_s, _, _ = quantize_weights_ste(self.params[f"l{l}_wg"])
            wu_s, _, _ = quantize_weights_ste(self.params[f"l{l}_wu"])
            wd_s, _, _ = quantize_weights_ste(self.params[f"l{l}_wd"])

            g = fq @ wg_s.T
            u = fq @ wu_s.T
            pos_g = np.maximum(g, 0.0)
            mid = pos_g * pos_g * u
            mq = quantize_act_tryte_ste(mid)
            x = x_mid + mq @ wd_s.T

            caches.append(
                (x_in, inv_a, xq, wq_s, wk_s, wv_s, wo_s, q, k, v, probs, aq, x_mid, inv_f, fq, wg_s, wu_s, wd_s, g, u, pos_g, mq)
            )

        x_pre_final = x
        xf_out, inv_final = rmsnorm_fwd(x_pre_final, self.params["gamma_final"], self.eps)
        logits = xf_out @ self.params["tok_emb"].T  # (B, T, V)

        # Cross-entropy loss
        logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits_shift)
        p_out = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        nll = -np.log(np.maximum(p_out[np.arange(B)[:, None], np.arange(T)[None, :], y_ids], 1e-12))
        loss = float(np.mean(nll))

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        dlogits = p_out
        dlogits[np.arange(B)[:, None], np.arange(T)[None, :], y_ids] -= 1.0
        dlogits /= float(B * T)

        # Tied LM head backward
        grads["tok_emb"] += dlogits.reshape(-1, self.vocab_size).T @ xf_out.reshape(-1, D)
        dxf_out = dlogits @ self.params["tok_emb"]
        dx, grads["gamma_final"] = rmsnorm_bwd(dxf_out, x_pre_final, self.params["gamma_final"], inv_final)

        for l in range(self.n_layers - 1, -1, -1):
            (x_in, inv_a, xq, wq_s, wk_s, wv_s, wo_s, q, k, v, probs, aq, x_mid, inv_f, fq, wg_s, wu_s, wd_s, g, u, pos_g, mq) = caches[l]

            # FFN backward (STE through tryte quant & BitNet weights)
            grads[f"l{l}_wd"] += dx.reshape(-1, D).T @ mq.reshape(-1, FF)
            dmid = dx @ wd_s
            dg = dmid * (2.0 * pos_g * u) * (g > 0.0)
            du = dmid * (pos_g * pos_g)
            grads[f"l{l}_wg"] += dg.reshape(-1, FF).T @ fq.reshape(-1, D)
            grads[f"l{l}_wu"] += du.reshape(-1, FF).T @ fq.reshape(-1, D)
            dfq = dg @ wg_s + du @ wu_s
            dx_ffn, grads[f"l{l}_gf"] = rmsnorm_bwd(dfq, x_mid, self.params[f"l{l}_gf"], inv_f)
            dx_mid = dx + dx_ffn

            # Attention backward
            grads[f"l{l}_wo"] += dx_mid.reshape(-1, D).T @ aq.reshape(-1, D)
            dattn = (dx_mid @ wo_s).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
            dprobs = dattn @ v.transpose(0, 1, 3, 2)
            dv = probs.transpose(0, 1, 3, 2) @ dattn
            dscores = probs * (dprobs - np.sum(dprobs * probs, axis=-1, keepdims=True))
            dq = (dscores @ k) * inv_sqrt_hd
            dk = (dscores.transpose(0, 1, 3, 2) @ q) * inv_sqrt_hd

            dq_f = dq.transpose(0, 2, 1, 3).reshape(B, T, D)
            dk_f = dk.transpose(0, 2, 1, 3).reshape(B, T, D)
            dv_f = dv.transpose(0, 2, 1, 3).reshape(B, T, D)
            grads[f"l{l}_wq"] += dq_f.reshape(-1, D).T @ xq.reshape(-1, D)
            grads[f"l{l}_wk"] += dk_f.reshape(-1, D).T @ xq.reshape(-1, D)
            grads[f"l{l}_wv"] += dv_f.reshape(-1, D).T @ xq.reshape(-1, D)
            dxq = dq_f @ wq_s + dk_f @ wk_s + dv_f @ wv_s
            dx_attn, grads[f"l{l}_ga"] = rmsnorm_bwd(dxq, x_in, self.params[f"l{l}_ga"], inv_a)
            dx = dx_mid + dx_attn

        # Embedding backward
        np.add.at(grads["tok_emb"], x_ids, dx)
        grads["pos_emb"][:T] += np.sum(dx, axis=0)
        return loss, grads

    def adamw_step(self, grads: dict[str, np.ndarray], lr: float, wd: float = 0.01) -> None:
        self.step_num += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        # Global grad norm clipping
        gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        scale = 1.0 / gnorm if gnorm > 1.0 else 1.0
        bc1 = 1.0 - b1 ** self.step_num
        bc2 = 1.0 - b2 ** self.step_num
        for k, p in self.params.items():
            g = grads[k] * scale
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            if p.ndim >= 2:
                p *= 1.0 - lr * wd
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def export_s3bn(self, out_path: Path) -> dict[str, object]:
        """Export model into compact `S3BN` v1 binary format (real 2-bit packed BitNet weights!)."""
        gammas_list = []
        alphas_list = []
        w_packed_parts = []
        total_trits = 0

        def pack_2b(mat_q: np.ndarray) -> np.ndarray:
            rows, cols = mat_q.shape
            words = cols // 32
            out = np.empty(rows * words, dtype=np.int64)
            q_int = mat_q.astype(np.int8)
            for r in range(rows):
                for k in range(words):
                    w = 0
                    xb = k * 32
                    for b in range(32):
                        w |= (int(q_int[r, xb + b]) + 1) << (2 * b)
                    if w >= (1 << 63):
                        w -= 1 << 64
                    out[r * words + k] = w
            return out

        for l in range(self.n_layers):
            gammas_list.append(self.params[f"l{l}_ga"])
            gammas_list.append(self.params[f"l{l}_gf"])
            for name in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                _, wq, alpha = quantize_weights_ste(self.params[f"l{l}_{name}"])
                alphas_list.append(alpha)
                w_packed_parts.append(pack_2b(wq))
                total_trits += wq.size
        gammas_list.append(self.params["gamma_final"])

        gammas_f32 = np.concatenate(gammas_list).astype("<f4")
        alphas_f32 = np.array(alphas_list, dtype="<f4")
        tok_f32 = self.params["tok_emb"].astype("<f4")
        pos_f32 = self.params["pos_emb"].astype("<f4")
        w2b_i64 = np.concatenate(w_packed_parts).astype("<i8")

        header = struct.pack(
            "<4sIIIIIIIIf",
            b"S3BN",
            1,
            self.n_layers,
            self.d_model,
            self.n_heads,
            self.d_ff,
            self.vocab_size,
            self.max_seq,
            int(w2b_i64.size),
            float(self.eps),
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        blob = (
            header
            + tok_f32.tobytes()
            + pos_f32.tobytes()
            + gammas_f32.tobytes()
            + alphas_f32.tobytes()
            + w2b_i64.tobytes()
        )
        out_path.write_bytes(blob)
        return {
            "total_bytes": len(blob),
            "ternary_weights": total_trits,
            "weights_2bit_bytes": w2b_i64.nbytes,
            "weights_f64_equivalent_bytes": total_trits * 8,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "vocab_size": self.vocab_size,
            "max_seq": self.max_seq,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq", type=int, default=96)
    parser.add_argument("--lr", type=float, default=6e-3)
    parser.add_argument("--out-weights", type=Path, required=True)
    args = parser.parse_args()

    # Build token stream from curated S3 code corpus
    docs = [encode_text(s) for s in CORPUS_SNIPPETS]
    stream = []
    for doc in docs:
        stream.extend(doc)
        stream.append(0)
    data = np.array(stream * 4, dtype=np.int64)
    n_tok = len(data)
    seq = min(args.seq, 127)

    model = BitNetTinyLM(n_layers=2, d_model=128, n_heads=4, d_ff=256, vocab_size=VOCAB_SIZE, max_seq=128, seed=150)
    rng = np.random.default_rng(150)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        starts = rng.integers(0, n_tok - seq - 1, size=args.batch)
        x_b = np.stack([data[s : s + seq] for s in starts])
        y_b = np.stack([data[s + 1 : s + seq + 1] for s in starts])
        # Cosine LR decay with 80-step linear warmup
        if step <= 80:
            lr = args.lr * (step / 80.0)
        else:
            progress = (step - 80) / max(1, args.steps - 80)
            lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        loss, grads = model.forward_backward(x_b, y_b)
        model.adamw_step(grads, lr=lr)
        if step in (1, 100, 300, 600, 1000, args.steps):
            print(f"step={step:4d}/{args.steps} loss={loss:.4f} lr={lr:.5f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    meta = model.export_s3bn(args.out_weights)
    print(f"EXPORTED={args.out_weights} META={meta}")


if __name__ == "__main__":
    main()
