# Relatório v1.4.0 — WebAssembly SIMD (`v128`) & Bloco Transformer BitNet b1.58 Ponta a Ponta

Campanha pareada reproduzível executada por [`campaign_v140.py`](campaign_v140.py) e [`bench_wasm_v140.mjs`](bench_wasm_v140.mjs), preservando **100% de paridade numérica** (exata em inteiros e `<= 3.55e-15` em `f64`), **contabilidade exata de combustível/instruções** e **todos os traps de runtime** (overflow, bounds e fuel).

- **Ambiente:** Linux x86-64 (WSL, AMD Ryzen 5 3400G), GCC 13.3.0, NumPy 2.5.5, Python 3.12.3, Node `v24.21.0`.
- **Protocolo:** 31 amostras pareadas com ordem embaralhada por amostra, 5 warmups, ICs de 95% via bootstrap (5.000 reamostragens).
- **Evidência bruta:** `campaign_v140.json` (`SHA-256: 3b73dbe5a7f8335792cd951584b19d4c0b1972ed52f644b254793c2ebd1da361`).

---

## 1. WebAssembly SIMD (`v128`) — `s3 build-wasm --allow-packed-slices --wasm-simd`

Abaixamento W3C WebAssembly SIMD 1.0 (`v128.load8x8_s`, `v128.load`, `v128.load32_zero`, `i8x16.swizzle`, `i16x8.extend_{low,high}_i8x16_u`, `i32x4.dot_i16x8_s`) em blocos de 1024/2048 elementos provadamente livres de overflow em `i32x4`, com cauda escalar exata e fallback automático para o loop genérico em qualquer borda ou exaustão de fuel.

- **Tamanho do `.wasm` (`ternary_matvec_packed.s3`):** `6.701 B` (escalar) → **`7.674 B`** (`v128` SIMD, inclui os 3 kernels).
- **Paridade:** 100% bit-a-bit idêntica em todos os elementos **e** `s3_remaining_fuel()` idêntico entre escalar e `v128`.

| Kernel (Node `v24.21.0`) | `1024×1024` | Ganho vs JS `BigInt` [IC 95%] | Ganho vs JS `Number` [IC 95%] | `2048×2048` | Ganho vs JS `BigInt` [IC 95%] | Ganho vs JS `Number` [IC 95%] |
|---|---:|---:|---:|---:|---:|---:|
| `js_bigint` (`BigInt64Array`) | `7,632 ms` | `1,00×` | — | `32,012 ms` | `1,00×` | — |
| `js_number` (`Int8` × `Int16` → `double`) | `1,560 ms` | `4,89×` | `1,00×` | `6,171 ms` | `5,19×` | `1,00×` |
| `wasm_scalar_trit_mul` (`v1.3.0`) | `0,811 ms` | `9,41×` | `1,92×` | `3,234 ms` | `9,90×` | `1,91×` |
| **`wasm_simd_trit_mul` (`v1.4.0` `v128`)** | **`0,086 ms`** | **`88,64×`** `[76,70; 104,04]` | **`18,12×`** `[16,19; 22,20]` | **`0,332 ms`** | **`96,33×`** `[93,04; 98,96]` | **`18,57×`** `[17,90; 19,03]` |
| **`wasm_simd_trit_match` (`v1.4.0` `v128`)** | **`0,127 ms`** | **`60,19×`** `[55,28; 65,98]` | **`12,30×`** | **`0,441 ms`** | **`72,56×`** `[68,81; 75,67]` | **`13,99×`** |
| `wasm_scalar_bitnet2b` (`v1.3.0`, 2-bit) | `4,695 ms` | `1,63×` | `0,33×` | `18,521 ms` | `1,73×` | `0,33×` |
| **`wasm_simd_bitnet2b` (`v1.4.0` `v128`, 2-bit)** | **`0,115 ms`** (`256 KB`) | **`66,31×`** `[60,29; 68,92]` | **`13,55×`** `[12,65; 14,62]` | **`0,415 ms`** (`1,0 MB`) | **`77,21×`** `[76,50; 78,38]` | **`14,88×`** `[14,72; 15,05]` |

- Aceleração direta de `v128` sobre WASM escalar: **`9,42×–9,73×`** em `trit×tryte` e **`40,79×–44,67×`** em **BitNet 2-bit real (`32 trits/i64`)**.

---

## 2. Bloco Transformer BitNet b1.58 Ponta a Ponta ([`bitnet_transformer_block.s3`](bitnet_transformer_block.s3))

Um único código-fonte S3 de 135 linhas implementa o bloco FFN completo:
`RMSNorm (f64)` → `Quantização AbsMax Online para tryte [-364, +364]` → `W_gate (2-bit)` + `W_up (2-bit)` → `ReLU² Gating` → `Re-quantização tryte` → `W_down (2-bit)` → `Dequantização + Conexão Residual`.

Compilado diretamente para:
- **Linux x86-64 AVX2 `.so`** (`44.304 B`, com AVX2 `f64x4` automático no RMSNorm + AVX2 2-bit BitNet nas 3 projeções);
- **WebAssembly SIMD `v128` `.wasm`** (`18.938 B`, com `v128` 2-bit BitNet nas 3 projeções).

### Paridade numérica medida
- `d_model=512, d_ff=1024`: erro máximo absoluto `S3 AVX2 vs NumPy = 0.0`, `vs GCC -O3 = 4.44e-16`, `vs WASM SIMD = 0.0`.
- `d_model=1024, d_ff=2048`: erro máximo absoluto `S3 AVX2 vs NumPy = 3.55e-15`, `vs GCC -O3 = 8.88e-16`, `vs WASM SIMD = 0.0`.

### Latência e throughput (single-core, `tokens/s`)

| Configuração (pesos 2-bit vs `f64`) | Implementação | Mediana | Throughput | vs GCC `-O3 -march=native` | vs NumPy `f64` | vs JS 2-bit |
|---|---|---:|---:|---:|---:|---:|
| **`d512 → ff1024`** (`1,57M` pesos · **`384 KB`** vs `12 MB`, `32×` menos RAM) | **S3 WASM SIMD `v128`** (`.wasm` 18,9 KB) | **`0,403 ms`** | **`2.483 tok/s`** | **`5,56×`** `[5,32; 5,75]` | **`1,92×`** `[1,80; 2,03]` | **`4,86×`** `[4,20; 4,99]` |
| | **S3 Native x86-64 AVX2** (`.so` 44,3 KB) | **`0,466 ms`** | **`2.145 tok/s`** | **`4,81×`** `[4,64; 4,96]` | **`1,66×`** `[1,57; 1,75]` | `4,20×` |
| | NumPy `f64` (OpenBLAS) | `0,774 ms` | `1.292 tok/s` | `2,90×` | `1,00×` | `2,53×` |
| | JS 2-bit (Node `v24` V8) | `1,957 ms` | `511 tok/s` | `1,14×` | `0,40×` | `1,00×` |
| | GCC 13.3 `-O3 -march=native` (2-bit C) | `2,240 ms` | `446 tok/s` | `1,00×` | `0,35×` | `0,87×` |
| **`d1024 → ff2048`** (`6,29M` pesos · **`1,5 MB`** vs `48 MB`, `32×` menos RAM) | **S3 WASM SIMD `v128`** (`.wasm` 18,9 KB) | **`1,061 ms`** | **`943 tok/s`** | **`8,23×`** `[8,09; 8,37]` | **`2,51×`** `[2,44; 2,55]` | **`6,19×`** `[6,09; 6,30]` |
| | **S3 Native x86-64 AVX2** (`.so` 44,3 KB) | **`1,429 ms`** | **`700 tok/s`** | **`6,11×`** `[6,00; 6,21]` | **`1,86×`** `[1,81; 1,89]` | `4,59×` |
| | NumPy `f64` (OpenBLAS) | `2,660 ms` | `376 tok/s` | `3,28×` | `1,00×` | `2,47×` |
| | JS 2-bit (Node `v24` V8) | `6,563 ms` | `152 tok/s` | `1,33×` | `0,41×` | `1,00×` |
| | GCC 13.3 `-O3 -march=native` (2-bit C) | `8,729 ms` | `115 tok/s` | `1,00×` | `0,30×` | `0,75×` |

> **Nota metodológica honesta:** as referências C usam o mesmo laço 2-bit idiomático em C (`bitnet_block_ref.c`, sem intrínsecos AVX2 escritos à mão); um kernel C com intrínsecos AVX2 manuais alcançaria desempenho equivalente ao AVX2 emitido pelo compilador S3. O destaque aqui é que o próprio compilador S3 emite automaticamente tanto o código AVX2 nativo quanto o código WebAssembly SIMD `v128` a partir de código S3 limpo e checado.
