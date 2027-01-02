# Relatório v1.8.0 — AVX-512BW/VNNI BitNet 2-bit, fallback AVX2 e metodologia honesta vs v1.7.0

A `S3 v1.8.0` acelera o MatVec BitNet 2-bit nativo com um caminho **AVX-512BW** e, quando disponível, **AVX-512 VNNI `vpdpbusd`**, mantendo o kernel AVX2 `vpmaddubsw` da v1.7.0 como fallback seguro. A detecção de CPU é feita em tempo de execução (`CPUID` + `XGETBV`); se AVX-512F/BW ou o estado OS ZMM não existirem, o código cai no caminho AVX2 já validado. Formato 2-bit `S3BN`, C-ABI, WASM-ABI, traps e fuel permanecem iguais.

Otimizações desta versão:

1. **Kernel AVX-512 BitNet 2-bit** (`vpdpbusd` com VNNI; `vpmaddubsw`+`vpmaddwd` sem VNNI), 4 linhas × 64 bytes, Fast Path A (`|x_q|<=127`) e Fast Path B (`tryte [-364,+364]`), ativado só com `W % 8 == 0` (colunas múltiplas de 256). Colunas 128 (LM `d=128`) continuam no AVX2.
2. **Fallback AVX2 intacto** da v1.7.0, mais o caminho escalar/mul14 quando os guardas falham.
3. **Correção de montagem** `movsx rax, eax` → `movsxd rax, eax` nos testes CPUID compactos (GNU as 2.42 rejeitava o FFN nativo).
4. **WASM:** desenrolamento de dois blocos de 32 trits no MatVec 4 linhas. Um bloqueio 8 linhas foi medido e **revertido** porque piorava formas pequenas. O ganho WASM vs v1.7.0 ficou em ~1,00×.
5. **Metodologia:** speedup principal = v1.8.0 / v1.7.0 no mesmo trabalho; referência C forte = `bitnet_block_ref_opt.c` (`gcc -O3 -march=native`, ladrilho 4 linhas). O laço C ingênuo de `bitnet_block_ref.c` e o JS `BigInt` **não** entram como manchete.

- **Ambiente:** Linux x86-64 KVM, Intel Xeon (AVX2, FMA3, AVX-512F/BW/VL, AVX-512 VNNI), 4 vCPU, campanha fixada em `taskset -c 0`. Python 3.12.3, NumPy 1.26.4, GCC 13.3.0, Node v24.24.0.
- **Protocolo:** 21 amostras, 5 warmups, medianas, IC 95% bootstrap (5.000). ctypes no nativo (mesmo overhead nas duas versões S3).
- **Evidência:**
  - `labs/ternary_inference/evidence/campaign_v180.json` (`SHA-256: 051ab6c4f9673d79803200d0571ef2639e30aaea88a00fa8ffdb86a323ef1e5b`)
  - `labs/ternary_inference/evidence/campaign_v170_vs_v160.json` (`SHA-256: a0e0ac4b37b2a3cd9226427cfc00882f1d19662bdaf50611c3664e8fe268e134`)
- **LM tokens/s:** não reivindicado. Os pesos treinados `S3BN` não estão no repositório.

Paridade: MatVec inteiro exato (inclui `code=3`); FFN `<= 2,67e-15` vs C forte e `0,0` vs WASM no `out[0]` de `d1024`.

---

## Tabela de reivindicações

| Afirmação | Comando | Mediana medida | Baseline |
|---|---|---|---|
| MatVec 1024² `\|x\|<=127` nativo v1.8.0 | `python labs/ternary_inference/campaign_v180.py --out labs/ternary_inference/evidence/campaign_v180.json` | **0,0258 ms** (40,7 Gtrits/s); **1,26×** vs v1.7.0 `[1,25; 1,31]` | v1.7.0 no mesmo MatVec (0,0326 ms) |
| MatVec 1024² tryte nativo v1.8.0 | mesmo | **0,0198 ms** (53,0 Gtrits/s); **1,51×** vs v1.7.0 `[1,47; 1,58]` | v1.7.0 (0,0299 ms) |
| MatVec 2048² `\|x\|<=127` nativo v1.8.0 | mesmo | **0,0402 ms** (104,5 Gtrits/s); **1,58×** vs v1.7.0 `[1,57; 1,59]` | v1.7.0 (0,0634 ms) |
| MatVec 2048² tryte nativo v1.8.0 | mesmo | **0,0522 ms** (80,3 Gtrits/s); **1,82×** vs v1.7.0 `[1,80; 1,85]` | v1.7.0 (0,0950 ms) |
| MatVec 1024² / 2048² vs C forte | mesmo | **7,42×–7,58×** (1024²); **11,16×–14,36×** (2048²) | `bitnet_block_ref_opt.c` `-O3 -march=native` |
| FFN `d512→ff1024` nativo | mesmo | **0,0443 ms**; **1,37×** vs v1.7.0 | v1.7.0 (0,0608 ms); C forte 0,242 ms (**5,47×**) |
| FFN `d1024→ff2048` nativo | mesmo | **0,1070 ms**; **1,57×** vs v1.7.0 | v1.7.0 (0,1684 ms); C forte 0,901 ms (**8,42×**) |
| WASM SIMD MatVec 1024² / 2048² vs v1.7.0 | mesmo + `bench_wasm_v180.mjs` | **0,0801 / 0,3149 ms**; **1,00× / 1,00×** | WASM SIMD v1.7.0 |
| WASM SIMD vs WASM escalar (mesmo trabalho 2-bit) | mesmo | **47,6× / 48,3×** | WASM escalar v1.8.0 |
| WASM SIMD vs JS Number 2-bit | mesmo | **14,8× / 15,2×** | JS `Number` (não BigInt) |
| Backfill v1.7.0 vs v1.6.0 MatVec 1024²/2048² | `python labs/ternary_inference/campaign_v170.py --out labs/ternary_inference/evidence/campaign_v170_vs_v160.json` | **1,72×–2,96×** | v1.6.0 reconstruído do commit `5813fa2` |

Números fracos, só para rastreio (não são manchete): FFN v1.8.0 vs C ingênuo `bitnet_block_ref.c` = **10,13×** (`d512`) e **16,08×** (`d1024`). Esse C não vetoriza; o C forte já é ~1,9× mais rápido que o ingênuo.

---

## 1. MatVec BitNet 2-bit nativo (ctypes, single-core)

| Forma | v1.7.0 | v1.8.0 | v1.7/v1.8 | C forte | v1.8 vs C forte |
|---|---:|---:|---:|---:|---:|
| 1024² `\|x\|<=127` | 0,0326 ms | **0,0258 ms** | **1,26×** | 0,191 ms | 7,42× |
| 1024² tryte | 0,0299 ms | **0,0198 ms** | **1,51×** | 0,150 ms | 7,58× |
| 2048² `\|x\|<=127` | 0,0634 ms | **0,0402 ms** | **1,58×** | 0,577 ms | 14,36× |
| 2048² tryte | 0,0950 ms | **0,0522 ms** | **1,82×** | 0,583 ms | 11,16× |

O caminho AVX-512 exige `cols` múltiplo de 256. Em `cols=128` o binário usa o AVX2 da v1.7.0.

## 2. Bloco FFN BitNet b1.58

| Bloco | S3 nativo v1.8.0 | S3 nativo v1.7.0 | WASM SIMD v1.8.0 | C forte | C ingênuo (fraco) |
|---|---:|---:|---:|---:|---:|
| `d512 → ff1024` | **0,0443 ms** | 0,0608 ms | 0,1296 ms | 0,242 ms | 0,449 ms |
| `d1024 → ff2048` | **0,1070 ms** | 0,1684 ms | 0,4929 ms | 0,901 ms | 1,721 ms |

WASM FFN vs v1.7.0: **1,00×** (sem ganho material).

## 3. Backfill v1.7.0 vs v1.6.0

Reconstrução a partir dos commits `5813fa2` (v1.6.0) e `cd1e900` (v1.7.0). Os emissores antigos foram ajustados só de `movsx rax, eax` para `movsxd`, senão o GNU as desta máquina recusa o `.so`.

| Forma | v1.6.0 | v1.7.0 | v1.6/v1.7 |
|---|---:|---:|---:|
| 1024² `\|x\|<=127` | 0,0583 ms | 0,0222 ms | 2,63× |
| 1024² tryte | 0,0520 ms | 0,0301 ms | 1,72× |
| 2048² `\|x\|<=127` | 0,1921 ms | 0,0649 ms | 2,96× |
| 2048² tryte | 0,2064 ms | 0,1056 ms | 1,96× |

Isso reproduz a ordem de grandeza do ganho real v1.6→v1.7 (~1,8×–2,3× no BitNet 2-bit) sem usar o C ingênuo como denominador.

## 4. O que não mudou / limites

- Sem tag, GitHub Release ou publicação PyPI.
- Sem pesos LM treinados no repositório: tokens/s do mini-LLM não são reafirmados.
- WASM continua no kernel `v128` 4 linhas; o desenrolamento não moveu a mediana além do ruído.
- Comparações NumPy `f64` denso vs 2-bit medem trabalhos diferentes e não entram nesta tabela.
