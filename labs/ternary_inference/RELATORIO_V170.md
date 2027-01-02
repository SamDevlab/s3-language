# Relatório v1.7.0 — "Hardware Limit Edition": AVX2 `vpmaddubsw` Deinterleaved BitNet 2-bit, FMA3 `vfmadd231pd`, 6 Kernels Vetoriais (`AVX2` + `WASM SIMD v128`), Projeções Fundidas e 0 Dispatchers

A `S3 v1.7.0` leva tanto o backend nativo **Linux x86-64 (`AVX2 + FMA3`)** quanto o backend **WebAssembly SIMD (`v128`)** ao limite micro-arquitetural de um núcleo, mantendo **zero mudança de formato** nos pesos 2-bit `S3BN`, **zero quebra de C-ABI / WASM-ABI**, 100% da aritmética *checked*, guardas de bounds/aliasing e contabilidade exata de fuel:

1. **Kernel AVX2 `vpmaddubsw` deinterleaved para BitNet 2-bit (32 bytes = 128 trits por carga `ymm`, zero repacking):** opera diretamente sobre a matriz 2-bit row-major existente (`4` linhas simultâneas, `0` `vpmullw`, `0` `vpshufb`, redução diferida `vpmaddwd` uma vez a cada `1.024` trits) com dois caminhos automáticos exatos:
   - **Fast Path A (`|x_q| <= 127`, detectado de graça no pré-passe `sum(x)` via `vpabsw`/`vpmaxsw`):** passo único `vpmaddubsw` — até **`25,0 Gtrits/s`** single-core (`0,0533 ms` em `1024²`, `0,1676 ms` em `2048²`).
   - **Fast Path B (`tryte [-364, +364]` completo):** decomposição 100% bit-exata `x = 4*(x >> 2) + (x & 3)` (`hi ∈ [-91, +91]`, `lo ∈ [0, 3]`) com operando de memória L1 fundido em `vpmaddubsw` — **`0,0847 ms`** em `1024²` (`12,4 Gtrits/s`) e **`0,3107 ms`** em `2048²` (`13,5 Gtrits/s`, **`3,78×`** mais rápido que `v1.3.0`), preservando inclusive `code=3`.
2. **Intrínsecos IEEE-754 de hardware `f64_abs`, `f64_min`, `f64_max`, `f64_copysign`:** abaixados inline para `minsd`/`maxsd`/máscara de bit (zero chamadas a `libm`) no x86-64 e `f64.abs` (`0x99`), `f64.min` (`0xA4`), `f64.max` (`0xA5`), `f64.copysign` (`0xA6`) no WebAssembly Core.
3. **FMA3 `vfmadd231pd` + 6 novos kernels estruturais SIMD (tanto em x86-64 `AVX2/FMA3` quanto em `WASM SIMD v128`):**
   - `f64` MatVec 2D 4-linhas (`lm_head_tied_off`, `vfmadd231pd` / `f64x2`, **`27,65×`** sobre WASM escalar);
   - `f64` Dot Product e AXPY atualizados para FMA3 `vfmadd231pd` com cache CPUID `__s3_cpu_cap_fma`;
   - `f64` Absmax (`vandpd`/`vmaxpd`, `f64x2.abs`/`f64x2.max`) + Quantização branchless `f64 → tryte` (`vcvttpd2dq`/`vpackssdw` 8-wide; `i32x4.trunc_sat_f64x2_s_zero` no WASM com guarda exata de NaN/trap);
   - `f64` RMSNorm Pass 2 (`out = x * s * g`, 8-wide AVX2 / 4-wide `f64x2`);
   - Conversões vetorizadas `i64 → f64` (`lm_scale_store_off`, `lm_scale_add_off`, `bitnet_residual_dequant` e `lm_relu2_gate_off` com `vcvtdq2pd` + fallback automático para `|acc| >= 2³¹`).
4. **Projeções BitNet fundidas (`Q+K+V` e `Gate+Up`) + 0 dispatchers no `.wasm`:** reduz 5 chamadas `lm_linear_2b_off` por camada para 3 (compartilhando o deinterleaving de `x_q` e `sum(x)` entre `Q/K/V` e entre `Gate/Up`) e elimina o último `br_table` em `exp_nonpos` e `lm_relu2_gate_off` — **0 funções `dispatcher` em todo o `bitnet_transformer_lm.wasm` (`33,4 KB`)**.

- **Ambiente:** Linux x86-64 (WSL, AMD Ryzen 5 3400G, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`), Python 3.12.3, NumPy 2.5.5, GCC 13.3, Node `v24.21.0`.
- **Protocolo:** 21 amostras pareadas, 5 warmups, ICs de 95% via bootstrap (5.000 reamostragens). Nota de reprodutibilidade: em notebook com frequência variável, os **ratios pareados** (`S3 / referência` medidos na mesma janela) cancelam variações de clock.
- **Evidência bruta:**
  - Transformer Causal LM (64 tokens autoregressivos com KV-Cache): `campaign_v170_lm.json` (`SHA-256: d909a6793af450fb07d5aaa063a4c38d8a1325197d23583aaa33ce5da814aa3e`).
  - Bloco FFN BitNet b1.58 & MatVec WASM SIMD: `campaign_v170_ffn.json` (`SHA-256: f9b6a8ffb816beefc28519df60345ea3b0979946c90dbfa227beff6a6962f91b`).
  - Chamada C-ABI direta nativa (`dlopen`, zero overhead `ctypes`): `campaign_v170_direct_c.json` (`SHA-256: 6a8f5a70d1f04bce4a8fc18bfb8aa29cc9771a284832b6a20b97d316d87f7e2f`).

---

## 1. Transformer Causal BitNet b1.58 Completo (64 tokens com KV-Cache, single-core)

Paridade numérica verificada: `s3_mini_2L_d128` (`<= 1,42e-14` vs NumPy, `<= 7,19e-14` vs JS), `bitnet_4L_d256` (`<= 2,31e-14` vs NumPy, **`0,0` exato** WASM vs JS).

| Modelo (pesos 2-bit vs `f64`) | Implementação | Mediana / token | Throughput | vs NumPy `f64` [IC 95%] | vs JS 2-bit [IC 95%] | Evolução ratio vs `v1.6.0` |
|---|---|---:|---:|---:|---:|---|
| **`s3_mini_2L_d128`** (`327K` trits · **`80 KB`** 2-bit vs `2,5 MB` `f64`, QAT/STE) | **S3 WASM SIMD `v128`** (`33,4 KB .wasm`, **0 dispatchers**) | **`0,114 ms`** | **`8.780 tok/s`** | **`9,76×`** `[8,55; 11,22]` | **`9,14×`** `[8,52; 10,56]` | **`+29%`** vs NumPy · **`+58%`** vs JS |
| | **S3 Native x86-64 AVX2/FMA3** (`118,8 KB .so`, `ctypes`)* | **`0,169 ms`** | **`5.920 tok/s`** | **`6,58×`** `[5,92; 7,33]` | **`6,16×`** `[5,43; 7,41]` | **`+27%`** vs NumPy · **`+55%`** vs JS |
| | JS 2-bit (Node `v24` V8) | `1,041 ms` | `960 tok/s` | `1,07×` | `1,00×` | — |
| | NumPy `f64` (OpenBLAS 1-thread) | `1,111 ms` | `900 tok/s` | `1,00×` | `0,94×` | — |
| **`bitnet_4L_d256`** (`2,62M` trits · **`640 KB`** 2-bit vs `20,9 MB` `f64`, `32×` menos RAM) | **S3 Native x86-64 AVX2/FMA3** (`118,8 KB .so`, `ctypes`)* | **`0,551 ms`** | **`1.815 tok/s`** | **`7,68×`** `[6,93; 9,27]` | **`14,33×`** `[12,62; 17,81]` | **`+65%`** vs JS · **supera WASM via ctypes!** |
| | **S3 WASM SIMD `v128`** (`33,4 KB .wasm`, **0 dispatchers**) | **`0,642 ms`** | **`1.557 tok/s`** | **`6,59×`** `[5,67; 7,42]` | **`12,29×`** `[10,91; 13,03]` | **`+40%`** vs JS |
| | NumPy `f64` (OpenBLAS 1-thread) | `4,233 ms` | `236 tok/s` | `1,00×` | `1,87×` | — |
| | JS 2-bit (Node `v24` V8) | `7,896 ms` | `127 tok/s` | `0,54×` | `1,00×` | — |

*\*Chamada C-ABI direta (sem marshaling `ctypes`, `campaign_v170_direct_c.json`):* o mesmo `.so` nativo mede **`0,0852 ms/tok` (`11.740 tok/s`)** em `s3_mini_2L_d128` e **`0,4308 ms/tok` (`2.321 tok/s`)** em `bitnet_4L_d256`.

---

## 2. Bloco Transformer BitNet b1.58 FFN & MatVec AVX2 `vpmaddubsw` / WASM SIMD `v128`

Paridade numérica verificada: `<= 8,88e-16` vs NumPy, `<= 2,66e-15` vs GCC `-O3`, **`0,0` exato** S3 vs WASM em `d1024→ff2048`; fuel 100% idêntico no WASM.

| Workload (pesos 2-bit vs `f64`) | S3 Native AVX2/FMA3 (`ctypes` / C direta) | S3 WASM SIMD `v128` | NumPy `f64` (1-thr) | JS 2-bit (V8) | GCC `-O3 -march=native` (2-bit C) | Ganho S3 Native (pareado) |
|---|---:|---:|---:|---:|---:|---|
| **FFN `d512 → ff1024`** (`1,57M` · `384 KB` vs `12,6 MB`) | **`0,275 ms` (`3.631 tok/s`)** / **`0,153 ms` (`6.553 tok/s`)** | **`0,263 ms` (`3.807 tok/s`)** | `1,371 ms` (`729 tok/s`) | `4,700 ms` (`213 tok/s`) | `2,307 ms` (`433 tok/s`) | **`8,38×`** GCC · **`4,98×`** NumPy · **`17,07×`** JS (`17,89×` WASM/JS) |
| **FFN `d1024 → ff2048`** (`6,29M` · `1,54 MB` vs `50,3 MB`) | **`0,586 ms` (`1.707 tok/s`)** / **`0,531 ms` (`1.884 tok/s`)** | `1,326 ms` (`754 tok/s`) | `3,782 ms` (`264 tok/s`) | `14,383 ms` (`70 tok/s`) | `8,943 ms` (`112 tok/s`) | **`15,27×`** GCC · **`6,46×`** NumPy (**`+95%`** vs `v1.6.0`!) · **`24,55×`** JS |
| **MatVec 2-bit `1024×1024`** (`1,05M` · `256 KB` vs `8 MB`) | **`0,0847 ms`** (`tryte`) / **`0,0533 ms`** (`|x|<=127`) | **`0,167 ms`** (`91,8×` JS BigInt) | — | `15,33 ms` (BigInt) | `1,59 ms` | **`12,4–19,7 Gtrits/s`** single-core (**`2,47×–3,92×`** vs `v1.3.0`) |
| **MatVec 2-bit `2048×2048`** (`4,19M` · `1,0 MB` vs `32 MB`) | **`0,3107 ms`** (`tryte`) / **`0,1676 ms`** (`|x|<=127`) | **`0,843 ms`** (`65,9×` JS BigInt) | — | `55,49 ms` (BigInt) | `7,75 ms` | **`13,5–25,0 Gtrits/s`** single-core (**`3,78×–7,00×`** vs `v1.3.0`) |

Disponível ao vivo no navegador (sem Pyodide e sem servidor) em `https://samdevlab.github.io/s3-playground/bitnet.html`.
