# Relatório v1.6.0 — Micro-Kernel 2D 4-Linhas BitNet 2-bit, Intrínsecos Nativos (`sqrt` / `f64_trunc_i64`) e SIMD `f64` Dot/AXPY (AVX2 + WASM `v128`)

A `S3 v1.6.0` introduz quatro otimizações gerais de compilador (sem qualquer mudança de formato nos pesos 2-bit `S3BN` e mantendo 100% da aritmética *checked*, guardas de bounds, anti-aliasing e contabilidade exata de fuel):

1. **Intrínsecos inline de hardware `sqrt(f64)` e `f64_trunc_i64(f64)`:** `sqrtsd` / `cvttsd2si` no Linux x86-64 e `f64.sqrt` (`0x9F`) / `i64.trunc_f64_s` (`0xB0`) no WebAssembly Core, substituindo 28 divisões Newton-Raphson e 9 branches seriais na quantização *online* `tryte`.
2. **Micro-kernel 2D 4-linhas × 32-trits para BitNet 2-bit (`x86-64 AVX2` e `WASM SIMD v128`):** iça prólogo, guardas, fuel, constantes e `sum(x)` para fora do loop de linhas; elimina `vpand`/`v128.and` e `vpsubw`/`i16x8.sub` via desempacotamento algébrico `mul[16384,4096,1024,256] >> 14` + `− sum(x)`; compartilha cada carga de `x_q` entre 4 linhas simultâneas com redução paralela `vphaddd` e atravessa cadeias de guardas HP-03 (`__hp03_guard_*`).
3. **Abaixamento estrutural SIMD `f64` Dot Product e `f64` AXPY:** `AVX2 f64x4` (8-wide) e `WASM SIMD f64x2` (4-wide) aplicados automaticamente em RMSNorm, Atenção Causal Multi-Head (`Q·K` e `P·V`) e LM Head compartilhada (`lm_head_tied_off`).
4. **Eliminação de `dispatcher` (`br_table`) em `lm_quantize_tryte_off` no WASM** + extração de helpers element-wise em `bitnet_transformer_lm.s3` — **reduzindo o tamanho do `.wasm` de `34.219 B` → `31.232 B` (`-8,7%`) e do `.so` de `114.096 B` → `107.840 B` (`-5,5%`)**.

- **Ambiente:** Linux x86-64 (WSL, AMD Ryzen 5 3400G), Python 3.12.3, NumPy 2.5.5, GCC 13.3, Node `v24.21.0`.
- **Protocolo:** 21 amostras pareadas, 5 warmups, ICs de 95% via bootstrap (5.000 reamostragens).
- **Evidência bruta:**
  - Transformer Causal LM (64 tokens autoregressivos com KV-Cache): `campaign_v160_lm.json` (`SHA-256: 0dd11afc957ad4d63d2fe1b62c222a91da46804160443eeda8006b9db5393ee8`).
  - Bloco FFN BitNet b1.58 & MatVec WASM SIMD: `campaign_v160_ffn.json` (`SHA-256: 2a0dc8993e91c0ac69fdeaa02d1e654b3096f780f99b4d8f76baee7062a67835`).

---

## 1. Transformer Causal BitNet b1.58 Completo (64 tokens com KV-Cache, single-core)

Paridade numérica verificada: `s3_mini_2L_d128` (`<= 1,42e-14` vs NumPy, `<= 7,18e-14` vs JS), `bitnet_4L_d256` (`<= 2,35e-14` vs NumPy).

| Modelo (pesos 2-bit vs `f64`) | Implementação | Mediana / token | Throughput | vs `v1.5.0` | vs NumPy `f64` [IC 95%] | vs JS 2-bit [IC 95%] |
|---|---|---:|---:|---:|---:|---:|
| **`s3_mini_2L_d128`** (`327K` trits · **`80 KB`** 2-bit vs `2,5 MB` `f64`, QAT/STE) | **S3 WASM SIMD `v128`** (`31,2 KB .wasm`) | **`0,084 ms`** | **`11.843 tok/s`** | **`5,00×`** | **`7,54×`** `[6,93; 8,21]` | **`5,78×`** `[5,16; 6,26]` |
| | **S3 Native x86-64 AVX2** (`105 KB .so`, via `ctypes`)* | **`0,123 ms`** | **`8.141 tok/s`** | **`2,44×`** | **`5,18×`** `[4,69; 5,63]` | **`3,98×`** `[3,50; 4,38]` |
| | JS 2-bit (Node `v24` V8) | `0,488 ms` | `2.048 tok/s` | `—` | `1,30×` | `1,00×` |
| | NumPy `f64` (OpenBLAS) | `0,637 ms` | `1.570 tok/s` | `—` | `1,00×` | `0,77×` |
| **`bitnet_4L_d256`** (`2,62M` trits · **`640 KB`** 2-bit vs `20,9 MB` `f64`, `32×` menos RAM) | **S3 WASM SIMD `v128`** (`31,2 KB .wasm`) | **`0,438 ms`** | **`2.282 tok/s`** | **`3,97×`** | **`7,05×`** `[6,38; 7,58]` | **`8,75×`** `[8,30; 9,02]` |
| | **S3 Native x86-64 AVX2** (`105 KB .so`, via `ctypes`)* | **`0,441 ms`** | **`2.268 tok/s`** | **`2,46×`** | **`7,01×`** `[6,47; 7,30]` | **`8,70×`** `[7,91; 9,10]` |
| | NumPy `f64` (OpenBLAS) | `3,088 ms` | `324 tok/s` | `—` | `1,00×` | `1,24×` |
| | JS 2-bit (Node `v24` V8) | `3,835 ms` | `261 tok/s` | `—` | `0,81×` | `1,00×` |

*\*Nota C-ABI direta:* na campanha Python, cada passo paga marshaling `ctypes`; em chamada C direta ao `.so` (`pos=32`, sem Python), o mesmo binário S3 AVX2 mede **`0,061 ms/tok` (`16.340 tok/s`)** em `2L_d128` e **`0,313 ms/tok` (`3.196 tok/s`)** em `4L_d256`.

---

## 2. Bloco Transformer BitNet b1.58 FFN & MatVec 2-bit (`v1.4.0` → `v1.6.0`)

Paridade numérica verificada: **`0,0`** vs NumPy em `d512→ff1024` e `d1024→ff2048`; **`<= 3,55e-15`** vs GCC `-O3`; fuel 100% idêntico no WASM.

| Workload (pesos 2-bit vs `f64`) | S3 WASM SIMD `v128` | S3 x86-64 AVX2 | NumPy `f64` | JS 2-bit (V8) | GCC `-O3 -march=native` (2-bit C) | Ganho WASM SIMD |
|---|---:|---:|---:|---:|---:|---|
| **FFN `d512 → ff1024`** (`1,57M` · `384 KB` vs `12 MB`) | **`0,196 ms` (`5.112 tok/s`)** | **`0,315 ms` (`3.176 tok/s`)** | `0,952 ms` (`1.050 tok/s`) | `2,114 ms` (`473 tok/s`) | `2,507 ms` (`399 tok/s`) | **`12,82×`** GCC `-O3` · **`10,81×`** JS · **`4,87×`** NumPy |
| **FFN `d1024 → ff2048`** (`6,29M` · `1,5 MB` vs `48 MB`) | **`0,587 ms` (`1.704 tok/s`)** | **`0,971 ms` (`1.030 tok/s`)** | `3,227 ms` (`310 tok/s`) | `7,071 ms` (`141 tok/s`) | `9,439 ms` (`106 tok/s`) | **`16,08×`** GCC `-O3` · **`12,05×`** JS · **`5,50×`** NumPy |
| **MatVec 2-bit `1024×1024`** (`256 KB` vs `8 MB`) | **`0,098 ms`** | **`0,117 ms`** | `1,59 ms` | `8,49 ms` (BigInt) | `1,59 ms` | **`86,2×`** JS BigInt · **`49,3×`** WASM escalar |

Disponível ao vivo no navegador (sem Pyodide e sem servidor) em `https://samdevlab.github.io/s3-playground/bitnet.html`.
