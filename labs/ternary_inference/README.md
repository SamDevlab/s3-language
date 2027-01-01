# Ternary inference lab (1.58-bit matvec)

- **Dono:** autor do S3.
- **Hipótese:** o S3 compila um workload real de inferência ternária (camada linear estilo
  BitNet b1.58: pesos em {-1, 0, +1}, ativações inteiras) para `.so` (C-ABI, x86-64) e para
  `.wasm`, com resultado idêntico às referências. Critério e regra de decisão escritos antes
  de medir em [CRITERIO.md](CRITERIO.md).
- **Estado:** medido em 2027-01-01; linha de base `v1.2.0` em [RELATORIO.md](RELATORIO.md) e campanha otimizada `v1.3.0` (`i64` 10×–11×, `trit`/`tryte` AVX2 65×–110×, BitNet 2-bit 48×–61× e WASM 4×–10× vs JS) em [RELATORIO_V130.md](RELATORIO_V130.md).

## Arquivos

| arquivo | papel |
|---|---|
| `ternary_matvec.s3` | três exportações `i64`: `ternary_matvec_match`, `ternary_matvec_mul` e `ternary_matvec_scaled` (saída f64) |
| `ternary_matvec_packed.s3` | exportações empacotadas `v1.3.0`: `ternary_matvec_packed_match`/`mul` (`&[trit]` × `&[tryte]`) e `ternary_matvec_bitnet2b` (2-bit, 32 trits por `i64`) |
| `ternary_matvec.c` / `ternary_matvec_packed.c` | referências em C (`i64`, `int8`/`int16` e 2-bit BitNet) com a mesma C-ABI |
| `campaign.py` / `campaign_v130.py` | compilam com a CLI oficial (`s3 ffi-build`, `s3 build-wasm`), conferem paridade e medem |
| `bench_wasm.mjs` / `bench_wasm_v130.mjs` | rodam os `.wasm` contra JS `BigInt64Array` e JS `Number` no mesmo processo Node |
| `report.py` | transforma o `campaign.json` bruto nas tabelas do relatório |

## Como rodar

Precisa de Linux x86-64 (ou WSL), `gcc`, Node e NumPy.

```bash
python labs/ternary_inference/campaign.py --out-dir /tmp/ternary-campaign --commit "$(git rev-parse HEAD)"
python labs/ternary_inference/report.py /tmp/ternary-campaign/campaign.json
```

Só compilar:

```bash
python -m bootstrap.s3.cli ffi-build -O 1 --max-instructions 1000000000000 -o build/libternary.so labs/ternary_inference/ternary_matvec.s3
python -m bootstrap.s3.cli build-wasm -O 1 --fuel 1000000000000000 -o build/ternary.wasm labs/ternary_inference/ternary_matvec.s3
```

`build-wasm` grava também `build/ternary.wasm.json`, o manifesto com as exportações, os tipos
vistos pelo host e a ABI de slices (`s3_heap_base`, memória exportada, regras de trap).
