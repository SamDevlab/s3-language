# Relatório v1.3.0 — Salto 10×–110× em Inferência Ternária 1.58-bit e WebAssembly (2027-01-01)

Campanha pareada completa usando exclusivamente a CLI oficial (`s3 ffi-build` e `s3 build-wasm`),
com paridade bit-a-bit contra Python puro / NumPy em **100% das 19 implementações**, nos 3 tamanhos
(`256×256`, `1024×1024`, `2048×2048`) e nos 3 casos de borda (`zeros`, `plus_one_max`, `minus_one_min`).

Arquivo bruto `campaign_v130.json` (mantido fora do Git):
- SHA-256: `ea815c71306fc0729297d584fcbea21542ffdefc13fe79a1df29c61309be4946`
- Máquina: AMD Ryzen 5 3400G (Zen+ x86-64 AVX2), WSL Linux x86-64, GCC 13.3.0, NumPy 2.5.5, Node v24.21.0
- Protocolo: 5 aquecimentos, 31 amostras pareadas em ordem rotativa, bootstrap pareado de 5.000 réplicas (semente 1401)
- Artefatos: `s3_base_so` 53.456 B · `s3_i64_so` 23.304 B · `s3_packed_so` 28.176 B · `s3_wasm_i64` **6.502 B** (era 12.979 B) · `s3_wasm_packed` **6.711 B** · `c_i64_o3` 15.128 B · `c_pk_o3` 15.240 B

## Resumo dos ganhos verificados

1. **Mesmo layout `i64` (`s3 ffi-build -O 1 --instruction-budget-mode loop-hybrid --selective-hp`):**
   - `1024×1024`: `s3_i64_mul` cai de **12,762 ms → 1,224 ms** (**10,43×**, IC 95% `[8,82; 12,47]`), superando **`c_o2` (1,589 ms, `1,30×` mais rápido, IC `[1,14; 1,48]`)** e empatando/superando `c_o3` (1,377 ms) e `NumPy` (1,591 ms) **sem trocar o layout `i64`**.
   - `2048×2048`: `s3_i64_mul` cai de **55,813 ms → 5,067 ms** (**11,02×**, IC `[9,90; 13,56]`), superando **`c_o2` (`1,50×`, IC `[1,36; 1,91]`)** e **`NumPy` (`1,52×`, IC `[1,27; 1,93]`)**.
   - `s3_i64_match` (forma `match w <=> 0` sem multiplicação, branchless `cmov`) cai **9,72×** em `1024×1024` (1,918 ms) e **10,04×** em `2048×2048` (8,465 ms).
2. **Layout ternário nativo S3 (`&[trit]` 1 byte × `&[tryte]` 2 bytes → `i64`, AVX2 `vpmaddwd`):**
   - `1024×1024`: `s3_trit_match` chega a **0,173 ms** (**107,77×** sobre `s3_base_match`, IC `[84,07; 148,20]`) e `s3_trit_mul` a **0,196 ms** (**65,25×** sobre `s3_base_mul`, IC `[56,46; 85,49]`) — **3,20× a 3,62× mais rápidos que `c_packed_o3` (GCC `-O3 -mavx2` no mesmo layout `int8`/`int16`, 0,626 ms)** e **8,13× mais rápidos que `NumPy`**.
   - `2048×2048`: `s3_trit_mul` chega a **0,753 ms** (**74,07×**) e `s3_trit_match` a **0,771 ms** (**110,21×** sobre `s3_base_match`) — **4,22× a 4,31× mais rápidos que `c_packed_o3` (3,249 ms)** e **10,23× mais rápidos que `NumPy` (7,710 ms)**.
3. **BitNet 1.58-bit real empacotado em 2 bits (`32 trits/i64`, `0,25 B/peso`, 32× menos RAM que `i64`):**
   - `1024×1024` (256 KB de pesos): `s3_bitnet2b` roda em **0,209 ms** (**60,98×** sobre `s3_base_mul`, **7,60× mais rápido que `c_bitnet2b_o3` GCC `-O3 -mavx2` (1,590 ms)** e **7,60× mais rápido que `NumPy`**).
   - `2048×2048` (1,0 MB de pesos vs 32 MB em `i64`): `s3_bitnet2b` roda em **1,173 ms** (**47,59×** sobre `s3_base_mul`, **6,60× mais rápido que `c_bitnet2b_o3` (7,745 ms)** e **6,57× mais rápido que `NumPy`**).
4. **WebAssembly no Node V8 (`s3 build-wasm -O 1`, laços aninhados estruturados + `fuel_local` + fast-path):**
   - `1024×1024`: `wasm_s3_mul` cai para **2,659 ms** (**4,76× mais rápido que JS `BigInt64Array`**, e **1,55× mais rápido que JS `Number`/`double`**); `wasm_s3_match` cai para **3,470 ms** (**3,65× vs JS**); `wasm_s3_trit_mul` chega a **1,268 ms** (**9,99× mais rápido que JS `BigInt64Array` e `3,25×` mais rápido que JS `Number`/`double`**!).
   - `2048×2048`: `wasm_s3_mul` **12,954 ms** (**3,89× vs JS**, **1,27× vs JS `Number`**) e `wasm_s3_trit_mul` **6,467 ms** (**7,80× vs JS**, **2,54× vs JS `Number`**).

## Provas de segurança (nenhuma checagem desligada sem prova)

1. **Limites afins `w[base + j]` (HP-03):** guarda no pré-cabeçalho sem trap (`0 ≤ base ≤ w_len`, `0 ≤ bound ≤ w_len - base`, `0 ≤ bound ≤ x_len`, `0 ≤ start`). Qualquer falha desvia para o laço lento original com todas as checagens intactas.
2. **Overflow em `i64` (x86-64 e WASM):** toda operação `imul`/`add`/`neg` em `i64` preserva checagem exata (`jo` no x86-64; guarda de faixa 32-bit + fallback exato em WASM). Em qualquer overflow ou `INT64_MIN`, o estado `(r15/fuel, acc, iv)` é restaurado integralmente e o laço escalar lento dispara o diagnóstico exato original.
3. **Overflow em `trit` × `tryte` e 2-bit BitNet:** guardado por `n ≤ 2^30` (`2^25` palavras) e `|acc| ≤ 2^60` + redução chunked a cada 2.048 elementos (`i32` máximo `64 × 2 × 128 × 32768 = 2^29 < 2^31`; `i64` máximo `2^30 × 4.194.304 = 2^52 ≪ 2^63`), provando impossibilidade matemática de overflow mesmo para bytes arbitrários em `int8_t × int16_t`.
4. **Orçamento de instruções:** pré-dedução exata por contagem de iterações (e reembolso de slack nos braços neutros em WASM); orçamento insuficiente desvia ao caminho lento antes de deduzir.
5. **CPUID AVX2:** verificado em tempo de execução via cache `.bss` (`__s3_cpu_cap_avx2`), com fallback automático ao laço escalar em CPUs sem AVX2.

## Tabelas completas (31 amostras pareadas)

### 1024×1024

| Implementação | Layout | Mediana (ms) | IQR (ms) | vs `s3_base_mul` | Comparação justa |
|---|---|---:|---:|---:|---|
| `s3_base_mul` | `i64` (padrão v1.2.0) | 12,762 | 10,459–15,331 | 1,00× | linha de base |
| `s3_i64_mul` | `i64` (`loop-hybrid --selective-hp`) | **1,224** | 0,940–1,491 | **10,43×** | **1,30× `c_o2`** · 1,13× `c_o3` · 1,30× `numpy` |
| `s3_i64_match` | `i64` (`match`, sem `*`) | **1,918** | 1,560–2,359 | 6,65× (**9,72×** vs base `match`) | 0,83× `c_o2` |
| `c_o2` | `i64` (GCC `-O2 -mavx2`) | 1,589 | 1,248–1,815 | 8,03× | ref C `-O2` |
| `c_o3` | `i64` (GCC `-O3 -mavx2`) | 1,377 | 1,007–1,688 | 9,27× | ref C `-O3` |
| `numpy` | `i64` (`W @ x`) | 1,591 | 1,124–1,898 | 8,02× | ref NumPy |
| `s3_trit_match` | `trit`/`tryte` (AVX2 `match`) | **0,173** | 0,114–0,253 | **73,77×** (**107,77×** vs base `match`) | **3,62× `c_packed_o3`** |
| `s3_trit_mul` | `trit`/`tryte` (AVX2 `mul`) | **0,196** | 0,130–0,237 | **65,25×** | **3,20× `c_packed_o3`** · **8,13× `numpy`** |
| `c_packed_o3` | `int8`/`int16` (GCC `-O3 -mavx2`) | 0,626 | 0,454–0,892 | 20,39× | ref C empacotada |
| `s3_bitnet2b` | **2-bit** (`32 trits/i64`, AVX2) | **0,209** | 0,160–0,311 | **60,98×** | **7,60× `c_bitnet2b_o3`** · **7,60× `numpy`** |
| `c_bitnet2b_o3` | **2-bit** (GCC `-O3 -mavx2`) | 1,590 | 1,081–2,441 | 8,03× | ref C 2-bit |
| `wasm_s3_trit_mul` | WASM `trit`/`tryte` (Node V8) | **1,268** | 1,068–1,731 | — | **9,99× `js`** · **3,25× `js_num`** |
| `wasm_s3_mul` | WASM `i64` (Node V8) | **2,659** | 1,939–3,564 | — | **4,76× `js`** · **1,55× `js_num`** |
| `wasm_s3_trit_match` | WASM `trit`/`tryte` `match` | **2,878** | 2,112–4,381 | — | **4,40× `js`** · **1,43× `js_num`** |
| `wasm_s3_match` | WASM `i64` `match` | **3,470** | 2,632–5,133 | — | **3,65× `js`** · 1,19× `js_num` |
| `js_num` | JS `Int8Array × Int16Array` (`Number`) | 4,121 | 2,937–5,263 | — | ref JS `double` |
| `js` | JS `BigInt64Array` | 12,661 | 10,135–14,082 | — | ref JS `BigInt` |

### 2048×2048

| Implementação | Layout | Mediana (ms) | IQR (ms) | vs `s3_base_mul` | Comparação justa |
|---|---|---:|---:|---:|---|
| `s3_base_mul` | `i64` (padrão v1.2.0) | 55,813 | 50,137–61,275 | 1,00× | linha de base |
| `s3_i64_mul` | `i64` (`loop-hybrid --selective-hp`) | **5,067** | 3,776–6,094 | **11,02×** | **1,50× `c_o2`** · 1,08× `c_o3` · **1,52× `numpy`** |
| `s3_i64_match` | `i64` (`match`, sem `*`) | **8,465** | 6,520–9,441 | 6,59× (**10,04×** vs base `match`) | 0,90× `c_o2` |
| `c_o2` | `i64` (GCC `-O2 -mavx2`) | 7,611 | 6,610–8,339 | 7,33× | ref C `-O2` |
| `c_o3` | `i64` (GCC `-O3 -mavx2`) | 5,491 | 4,829–6,783 | 10,16× | ref C `-O3` |
| `numpy` | `i64` (`W @ x`) | 7,710 | 6,602–8,851 | 7,24× | ref NumPy |
| `s3_trit_mul` | `trit`/`tryte` (AVX2 `mul`) | **0,753** | 0,526–0,919 | **74,07×** | **4,31× `c_packed_o3`** · **10,23× `numpy`** |
| `s3_trit_match` | `trit`/`tryte` (AVX2 `match`) | **0,771** | 0,597–1,020 | **72,39×** (**110,21×** vs base `match`) | **4,22× `c_packed_o3`** |
| `c_packed_o3` | `int8`/`int16` (GCC `-O3 -mavx2`) | 3,249 | 2,269–4,208 | 17,18× | ref C empacotada |
| `s3_bitnet2b` | **2-bit** (`32 trits/i64`, AVX2) | **1,173** | 0,691–1,483 | **47,59×** | **6,60× `c_bitnet2b_o3`** · **6,57× `numpy`** |
| `c_bitnet2b_o3` | **2-bit** (GCC `-O3 -mavx2`) | 7,745 | 6,185–10,095 | 7,21× | ref C 2-bit |
| `wasm_s3_trit_mul` | WASM `trit`/`tryte` (Node V8) | **6,467** | 5,090–7,160 | — | **7,80× `js`** · **2,54× `js_num`** |
| `wasm_s3_mul` | WASM `i64` (Node V8) | **12,954** | 10,482–14,333 | — | **3,89× `js`** · **1,27× `js_num`** |
| `js_num` | JS `Int8Array × Int16Array` (`Number`) | 16,404 | 13,525–19,664 | — | ref JS `double` |
| `js` | JS `BigInt64Array` | 50,414 | 46,190–54,688 | — | ref JS `BigInt` |

## Como reproduzir

```bash
python labs/ternary_inference/campaign_v130.py --out-dir /tmp/ternary-v130 --commit "$(git rev-parse HEAD)"
```
