# Relatório v1.5.0 — Transformer Causal BitNet b1.58 Completo (KV-Cache + Atenção Multi-Head + Mini-LLM ao Vivo em `.wasm`)

Campanha pareada reproduzível executada por [`campaign_v150.py`](campaign_v150.py) e [`bench_lm_v150.mjs`](bench_lm_v150.mjs) sobre um **Transformer Decoder Causal BitNet b1.58 completo** escrito em 260 linhas de S3 puro ([`bitnet_transformer_lm.s3`](bitnet_transformer_lm.s3)):
`Embedding + Pos` → `N × [RMSNorm → Quantização tryte → Q/K/V 2-bit → KV-Cache → Atenção Causal Multi-Head (softmax determinístico) → W_o 2-bit → Residual → RMSNorm → Gate/Up 2-bit → ReLU² → W_down 2-bit → Residual]` → `RMSNorm Final → LM Head (tied)`.

- **Ambiente:** Linux x86-64 (WSL, AMD Ryzen 5 3400G), Python 3.12.3, NumPy 2.5.5, Node `v24.21.0`.
- **Protocolo:** 21 amostras pareadas de sequências autoregressivas de **64 tokens com KV-Cache** (`1.344` passos/motor), 3 warmups, ICs de 95% via bootstrap (5.000 reamostragens).
- **Evidência bruta:** `campaign_v150.json` (`SHA-256: 69a1253c762e79acd6fcc9b58562e4653a0bf1fd239e9da1e9c91cbf799cffae`).
- **Artefatos compilados de um único fonte S3:**
  - **WebAssembly SIMD `v128`:** `34.219 B` (`34,2 KB`, zero imports, zero `libm`)
  - **Linux x86-64 AVX2 `.so`:** `114.096 B` (`114 KB`)
- **Paridade numérica verificada:**
  - `s3_mini_2L_d128`: `S3 AVX2 vs NumPy <= 1,33e-14`, `S3 WASM vs JS <= 6,79e-14`, `S3 AVX2 vs S3 WASM = 0,0`.
  - `bitnet_4L_d256`: `S3 AVX2 vs NumPy <= 2,53e-14`.

---

## 1. Benchmark Autoregressivo (64 tokens com KV-Cache, single-core)

| Modelo (pesos 2-bit vs `f64`) | Implementação | Mediana / token | Throughput | vs NumPy `f64` [IC 95%] | vs JS 2-bit [IC 95%] |
|---|---|---:|---:|---:|---:|
| **`s3_mini_2L_d128`** (`327K` trits · **`80 KB`** 2-bit vs `2,5 MB` `f64`, arquivo total `199 KB`, treinado via QAT/STE) | **S3 Native x86-64 AVX2** (`.so`) | **`0,300 ms`** | **`3.331 tok/s`** | **`2,20×`** `[2,05; 2,40]` | **`1,84×`** `[1,70; 2,07]` |
| | **S3 WASM SIMD `v128`** (`.wasm` 34,2 KB) | **`0,420 ms`** | **`2.381 tok/s`** | **`1,57×`** `[1,47; 1,72]` | **`1,31×`** `[1,21; 1,42]` |
| | JS 2-bit (Node `v24` V8) | `0,552 ms` | `1.812 tok/s` | `1,20×` | `1,00×` |
| | NumPy `f64` (OpenBLAS) | `0,661 ms` | `1.513 tok/s` | `1,00×` | `0,83×` |
| **`bitnet_4L_d256`** (`2,62M` trits · **`640 KB`** 2-bit vs `20,9 MB` `f64`, `32×` menos RAM) | **S3 Native x86-64 AVX2** (`.so`) | **`1,086 ms`** | **`921 tok/s`** | **`2,63×`** `[2,50; 2,78]` | **`4,14×`** `[3,81; 4,53]` |
| | **S3 WASM SIMD `v128`** (`.wasm` 34,2 KB) | **`1,739 ms`** | **`575 tok/s`** | **`1,64×`** `[1,60; 1,74]` | **`2,58×`** `[2,42; 2,83]` |
| | NumPy `f64` (OpenBLAS) | `2,860 ms` | `350 tok/s` | `1,00×` | `1,57×` |
| | JS 2-bit (Node `v24` V8) | `4,493 ms` | `223 tok/s` | `0,64×` | `1,00×` |

---

## 2. Treinamento QAT/STE real e geração ao vivo em `.wasm` ([`train_bitnet_s3_lm.py`](train_bitnet_s3_lm.py))

O modelo `s3_mini_2L_d128` foi treinado com **Quantization-Aware Training (BitNet b1.58 STE)** e quantização de ativação *online* exata em `tryte` (`[-364, +364]`): `loss` caiu de **`6,3549` → `0,1626`** em 420 passos (`166,8 s`), exportando **327.680 pesos ternários reais em `80 KB` de 2-bit** (`199 KB` totais no formato `S3BN`).

Exemplos reais gerados token a token pelo `.wasm` (`34,2 KB`) compilado pelo S3 (100% idênticos à referência):

```s3
# Prompt: "fn soma("
fn soma(a: tryte, b: tryte) -> tryte:
     return a + b

fn dobro(x: tryte) -> t

# Prompt: "fn bitnet_dot("
fn bitnet_dot(w: &[trit], x: &[tryte], n: i64) -> i64:
    mut acc: i64 = 0
     for j

# Prompt: "fn fatorial("
fn fatorial(n: i64) -> i64:
     mut acc: i64 = 1
      for i: i64 in 1..n:
```

Disponível ao vivo no navegador (sem Pyodide e sem servidor) em `https://samdevlab.github.io/s3-playground/bitnet.html`.
