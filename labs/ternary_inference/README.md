# Ternary inference lab (1.58-bit matvec)

- **Dono:** autor do S3.
- **Hipótese:** o S3 compila um workload real de inferência ternária (camada linear estilo
  BitNet b1.58: pesos em {-1, 0, +1}, ativações inteiras) para `.so` (C-ABI, x86-64) e para
  `.wasm`, com resultado idêntico às referências. Critério e regra de decisão escritos antes
  de medir em [CRITERIO.md](CRITERIO.md).
- **Estado:** medido em 2027-01-01; linha de base `v1.2.0` em [RELATORIO.md](RELATORIO.md), campanha `v1.3.0` (`i64` 10×–11×, `trit`/`tryte` AVX2 65×–110×, BitNet 2-bit 48×–61×) em [RELATORIO_V130.md](RELATORIO_V130.md), campanha `v1.4.0` (WASM SIMD `v128` `0,086 ms` + bloco FFN BitNet `943 tok/s`) em [RELATORIO_V140.md](RELATORIO_V140.md), campanha `v1.5.0` (**Transformer Causal BitNet b1.58 completo com KV-Cache + mini-LLM treinado via QAT/STE**, `2.381–3.331 tok/s` em `2L d128` e `575–921 tok/s` em `4L d256`) em [RELATORIO_V150.md](RELATORIO_V150.md), campanha `v1.6.0` (MatVec BitNet 2D 4-linhas + `f64` Dot/AXPY SIMD + `sqrt`/`f64_trunc_i64` nativos) em [RELATORIO_V160.md](RELATORIO_V160.md) campanha `v1.7.0` (**"Hardware Limit Edition": AVX2 `vpmaddubsw` deinterleaved até `25,0 Gtrits/s` + FMA3 `vfmadd231pd` + 6 kernels vetoriais AVX2/WASM `v128` + projeções fundidas `Q+K+V`/`Gate+Up` + 0 dispatchers**, `9,76×` NumPy / `9,14×` JS em `2L d128` WASM `33,4 KB`, `14,33×` JS / `7,68×` NumPy em `4L d256` nativo e `15,27×` GCC `-O3` / `6,46×` NumPy em FFN `d1024→ff2048`) em [RELATORIO_V170.md](RELATORIO_V170.md) e campanha `v1.8.0` (**AVX-512BW/VNNI BitNet 2-bit com fallback AVX2**, **1,26×–1,82×** vs v1.7.0 no MatVec nativo e **1,37×–1,57×** no FFN; WASM ~**1,00×**; metodologia honesta e JSON reproduzível) em [RELATORIO_V180.md](RELATORIO_V180.md).

## Arquivos

| arquivo | papel |
|---|---|
| `ternary_matvec.s3` | três exportações `i64`: `ternary_matvec_match`, `ternary_matvec_mul` e `ternary_matvec_scaled` (saída f64) |
| `ternary_matvec_packed.s3` | exportações empacotadas `v1.3.0`: `ternary_matvec_packed_match`/`mul` (`&[trit]` × `&[tryte]`) e `ternary_matvec_bitnet2b` (2-bit, 32 trits por `i64`) |
| `bitnet_transformer_block.s3` | bloco Transformer FFN BitNet b1.58 ponta a ponta (`v1.4.0`): RMSNorm + quantização online `tryte` + projeções 2-bit Gate/Up/Down + ReLU² + residual |
| `bitnet_transformer_lm.s3` | Transformer Decoder Causal BitNet b1.58 completo (`v1.5.0`): KV-Cache + Atenção Multi-Head + softmax determinístico + FFN 2-bit + LM Head |
| `train_bitnet_s3_lm.py` | treino QAT/STE em NumPy exportando pesos 2-bit (`S3BN`, `80 KB` ternários) para execução ao vivo no navegador |
| `bitnet_block_py.py` | wrapper Python (`BitNetFFNBlockNative`, `compile_bitnet_block_wasm`, `pack_ternary_2bit`) |
| `ternary_matvec.c` / `ternary_matvec_packed.c` / `bitnet_block_ref.c` | referências em C (`i64`, `int8`/`int16`, 2-bit BitNet e bloco FFN completo) com a mesma C-ABI |
| `campaign.py` / `campaign_v130.py` / `campaign_v140.py` / `campaign_v150.py` | compilam com a CLI oficial (`s3 ffi-build`, `s3 build-wasm --wasm-simd`), conferem paridade e medem |
| `bench_wasm.mjs` / `bench_wasm_v130.mjs` / `bench_wasm_v140.mjs` / `bench_lm_v150.mjs` | rodam os `.wasm` (escalar e `v128` SIMD) contra JS no mesmo processo Node |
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
