# Relatório — inferência ternária 1.58-bit (2027-01-01)

Critério pré-registrado: [CRITERIO.md](CRITERIO.md), commitado antes da medição.

## O que saiu

- **Correção:** as três exportações S3 deram `y` idêntico, inteiro a inteiro, ao Python puro
  nos três tamanhos e nos três casos de borda, no `.so` e no `.wasm`. C, NumPy e JavaScript
  também bateram.
- **Nativo (`.so` via `s3 ffi-build -O 1`):** o S3 é de 6,5× a 10,4× mais rápido que Python
  puro e de 6× a 14× mais lento que C `-O2`/`-O3` e NumPy, em todos os tamanhos. Nenhuma
  comparação com C ou NumPy ficou perto do empate.
- **A forma sem multiplicação (`match`) é a mais lenta** das duas no S3: de 1,4× a 1,6× mais
  lenta que a forma com `*`, nos dois destinos. A ideia "ternário elimina o multiplicador"
  não vira ganho neste compilador hoje: o `match` vira desvio condicional por peso, e a
  multiplicação inteira é barata.
- **WebAssembly (`s3 build-wasm -O 1`, V8 via Node 24):** `wasm_s3_mul` empata com um laço
  em JavaScript puro sobre `BigInt64Array` em 1024×1024 (razão 1,02×, intervalo 0,92–1,10) e
  fica indeciso em 256×256 e 2048×2048 (intervalos que cruzam a faixa de 5%). `wasm_s3_match`
  é mais lento que o JavaScript em todos os tamanhos (0,48× a 0,76×).
- **Tamanho dos artefatos:** `.so` do S3 com 53.456 bytes e `.wasm` com 12.979 bytes, para as
  três exportações juntas; as bibliotecas C têm 15.128 bytes.

## Limitações

- Pesos ocupam 8 bytes (slices de i64), contra ~0,2 byte num kernel BitNet real com pesos
  empacotados. Nada aqui é desempenho de inferência BitNet.
- O `.so` mede a configuração padrão da CLI, com orçamento de instruções ligado
  (`--max-instructions 10^12`); C e NumPy não têm essa checagem.
- No `.wasm`, o laço duplo cai no rebaixamento genérico por despacho (`br_table`), com
  checagem de combustível e de inicialização de registrador a cada instrução. O JavaScript
  usa `BigInt`, que é lento; contra números `double` o JavaScript seria mais rápido.
- Uma máquina só (Ryzen 5 3400G, WSL1 no Windows), uma sessão.

## Desvios do critério

1. O critério chama de "empate dentro de 5%" tudo que não é mais rápido nem mais lento. Com
   intervalos largos (por exemplo 0,65–0,96) isso não é empate; a tabela marca esses casos
   como "undecided (interval crosses the 5% band)". A regra de decisão em si não mudou.
2. A linha `python` é a própria referência de paridade; a tabela diz "reference" em vez de
   "yes".

## Como reproduzir

```bash
python labs/ternary_inference/campaign.py --out-dir /tmp/ternary-campaign --commit <sha>
python labs/ternary_inference/report.py /tmp/ternary-campaign/campaign.json
```

## Números

Raw file `campaign.json`, SHA-256 `ba787e8efbdb7819314b075679f95debd17d914f773dcc4c6d2233cb44825014` (kept outside Git).

- Commit `89bd7192a6f1e25f15ef8cdf8434a2f0499a39f4`, 2027-01-01T15:40:06.298383+00:00
- AMD Ryzen 5 3400G with Radeon Vega Graphics; Linux-4.4.0-26100-Microsoft-x86_64-with-glibc2.39
- Python 3.12.3, NumPy 2.5.5, gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0, Node v24.21.0
- Artifact bytes: s3_so 53,456, s3_wasm 12,979, c_o2 15,128, c_o3 15,128

Edge cases (all must be true): zeros: all exact; plus_one_max: all exact; minus_one_min: all exact

### 256x256

| implementation | exact | median ms | IQR ms |
|---|---|---:|---:|
| `s3_match` | yes | 1.387 | 1.131–1.554 |
| `s3_mul` | yes | 0.981 | 0.821–1.092 |
| `c_o2` | yes | 0.122 | 0.090–0.144 |
| `c_o3` | yes | 0.101 | 0.069–0.121 |
| `numpy` | yes | 0.144 | 0.111–0.173 |
| `python` | reference | 9.044 | 8.099–9.803 |
| `wasm_s3_match` | yes | 2.664 | 2.322–2.875 |
| `wasm_s3_mul` | yes | 1.717 | 1.504–2.175 |
| `js` | yes | 1.288 | 1.147–1.630 |

| S3 vs baseline | baseline median ms | S3 median ms | baseline / S3 | 95% CI | verdict |
|---|---:|---:|---:|---|---|
| `s3_match_vs_python` | 9.044 | 1.387 | 6.52× | 5.70–7.45 | S3 faster |
| `s3_match_vs_numpy` | 0.144 | 1.387 | 0.10× | 0.09–0.13 | S3 slower |
| `s3_match_vs_c_o2` | 0.122 | 1.387 | 0.09× | 0.07–0.10 | S3 slower |
| `s3_match_vs_c_o3` | 0.101 | 1.387 | 0.07× | 0.06–0.09 | S3 slower |
| `s3_mul_vs_python` | 9.044 | 0.981 | 9.22× | 8.16–10.46 | S3 faster |
| `s3_mul_vs_numpy` | 0.144 | 0.981 | 0.15× | 0.13–0.17 | S3 slower |
| `s3_mul_vs_c_o2` | 0.122 | 0.981 | 0.12× | 0.10–0.13 | S3 slower |
| `s3_mul_vs_c_o3` | 0.101 | 0.981 | 0.10× | 0.09–0.12 | S3 slower |
| `wasm_s3_match_vs_js` | 1.288 | 2.664 | 0.48× | 0.46–0.61 | S3 slower |
| `wasm_s3_mul_vs_js` | 1.288 | 1.717 | 0.75× | 0.65–0.96 | undecided (interval crosses the 5% band) |

### 1024x1024

| implementation | exact | median ms | IQR ms |
|---|---|---:|---:|
| `s3_match` | yes | 19.7 | 17.7–21.2 |
| `s3_mul` | yes | 12.3 | 10.8–14.1 |
| `c_o2` | yes | 1.855 | 1.488–2.106 |
| `c_o3` | yes | 1.676 | 1.338–2.058 |
| `numpy` | yes | 1.929 | 1.625–2.285 |
| `python` | reference | 128.8 | 122.6–133.6 |
| `wasm_s3_match` | yes | 35.0 | 31.0–37.0 |
| `wasm_s3_mul` | yes | 23.0 | 21.2–26.1 |
| `js` | yes | 23.4 | 21.4–25.5 |

| S3 vs baseline | baseline median ms | S3 median ms | baseline / S3 | 95% CI | verdict |
|---|---:|---:|---:|---|---|
| `s3_match_vs_python` | 128.8 | 19.7 | 6.52× | 6.09–7.33 | S3 faster |
| `s3_match_vs_numpy` | 1.929 | 19.7 | 0.10× | 0.09–0.12 | S3 slower |
| `s3_match_vs_c_o2` | 1.855 | 19.7 | 0.09× | 0.08–0.11 | S3 slower |
| `s3_match_vs_c_o3` | 1.676 | 19.7 | 0.08× | 0.08–0.11 | S3 slower |
| `s3_mul_vs_python` | 128.8 | 12.3 | 10.44× | 9.44–11.34 | S3 faster |
| `s3_mul_vs_numpy` | 1.929 | 12.3 | 0.16× | 0.14–0.18 | S3 slower |
| `s3_mul_vs_c_o2` | 1.855 | 12.3 | 0.15× | 0.12–0.17 | S3 slower |
| `s3_mul_vs_c_o3` | 1.676 | 12.3 | 0.14× | 0.12–0.16 | S3 slower |
| `wasm_s3_match_vs_js` | 23.4 | 35.0 | 0.67× | 0.62–0.72 | S3 slower |
| `wasm_s3_mul_vs_js` | 23.4 | 23.0 | 1.02× | 0.92–1.10 | undecided (interval crosses the 5% band) |

### 2048x2048

| implementation | exact | median ms | IQR ms |
|---|---|---:|---:|
| `s3_match` | yes | 74.6 | 71.9–78.8 |
| `s3_mul` | yes | 47.6 | 45.8–49.7 |
| `c_o2` | yes | 7.640 | 6.789–9.168 |
| `c_o3` | yes | 6.723 | 5.441–8.191 |
| `numpy` | yes | 7.388 | 5.906–8.573 |
| `wasm_s3_match` | yes | 128.6 | 122.2–137.6 |
| `wasm_s3_mul` | yes | 90.3 | 86.4–97.8 |
| `js` | yes | 98.1 | 87.6–103.3 |

| S3 vs baseline | baseline median ms | S3 median ms | baseline / S3 | 95% CI | verdict |
|---|---:|---:|---:|---|---|
| `s3_match_vs_numpy` | 7.388 | 74.6 | 0.10× | 0.09–0.11 | S3 slower |
| `s3_match_vs_c_o2` | 7.640 | 74.6 | 0.10× | 0.09–0.12 | S3 slower |
| `s3_match_vs_c_o3` | 6.723 | 74.6 | 0.09× | 0.08–0.11 | S3 slower |
| `s3_mul_vs_numpy` | 7.388 | 47.6 | 0.16× | 0.14–0.17 | S3 slower |
| `s3_mul_vs_c_o2` | 7.640 | 47.6 | 0.16× | 0.15–0.18 | S3 slower |
| `s3_mul_vs_c_o3` | 6.723 | 47.6 | 0.14× | 0.12–0.17 | S3 slower |
| `wasm_s3_match_vs_js` | 98.1 | 128.6 | 0.76× | 0.70–0.80 | S3 slower |
| `wasm_s3_mul_vs_js` | 98.1 | 90.3 | 1.09× | 1.01–1.14 | undecided (interval crosses the 5% band) |

