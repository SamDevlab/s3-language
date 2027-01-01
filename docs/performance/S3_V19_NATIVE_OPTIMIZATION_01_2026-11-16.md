# S3 V19 — qualificação nativa 01 (2026-11-16)

**Base e ambiente:** `main` em `27fa689763926f41ad3a00dbda96162d774d74d5`, árvore limpa antes da campanha; Linux x86-64 em VM KVM, AMD EPYC 9V74 (3 vCPUs visíveis), Python 3.12.14, GCC 14.2.0, binutils 2.44, pytest 9.2.0. QBE 1.3 não foi instalado: a distribuição oficial respondeu HTTP 503 e, portanto, seu checksum não pôde ser verificado. Não houve tentativa de substituir a fonte.

**Escopo:** confirmar o baseline V19 no ambiente Codex, comparar os três modos de orçamento com o mesmo harness, e auditar a evidência de segurança nativa disponível. Não foi alterado codegen ou política padrão.

## Reprodução

```bash
python tools/s3_15_native_workload_benchmark.py \
  --output-dir /tmp/s3-v19-native-baseline \
  --iterations 250 --warmups 3 --samples 21

python tools/s3_native_optimization_experiments.py \
  --output-dir /tmp/s3-v19-native-baseline/experiments

bash tools/s3_native_release_gate.sh --quick \
  -n 4 --dist=load --timeout=300 --maxfail=5
```

No gate, `PATH` deve apontar para `.venv/bin` para o runner selecionar o ambiente virtual. Foram instalados `.[dev]`, `pytest-timeout` e `numpy` apenas nesse ambiente; os módulos GPU requerem NumPy durante a coleta. O arquivo bruto do benchmark foi mantido em `/tmp`, fora do repositório, conforme a política de metadados locais.

## Resultados pareados

Razões acima de 1 em `S3 O1/C O1` significam que S3 foi mais lento. Em `PER/HYBRID`, acima de 1 significa que `loop-hybrid` foi mais rápido. O protocolo usa 21 amostras alternadas, 250 chamadas por amostra e bootstrap pareado de 10.000 réplicas. Tempos abaixo são medianas em ns por chamada.

| Workload | S3 O1 / C O1 | 95% bootstrap | PER / HYBRID | 95% bootstrap | Medianas S3 PER → HYBRID (ns) | CV PER |
|---|---:|---:|---:|---:|---:|---:|
| Nuvem de pontos | 4,285× | [3,600; 4,747] | 2,001× | [1,946; 2,127] | 4.064 → 1.942 | 14,0% |
| Estatísticas raster | 2,835× | [2,585; 3,185] | 1,565× | [1,395; 1,882] | 4.118 → 2.525 | 26,8% |
| Série fotovoltaica | 3,760× | [3,024; 4,287] | 1,694× | [1,408; 1,755] | 4.855 → 3.047 | 204,0% |

Todos os artefatos passaram a comparação numérica (`PASS_ALL_BUILDS`). `loop-hybrid` foi mais rápido nos três pares nesta execução; a campanha não demonstra ganho universal. A medição de energia foi especialmente instável, e a VM virtualizada não é um host controlado para baseline de release. As razões absolutas S3/C diferem do relatório anterior e não devem ser comparadas entre máquinas como experimento pareado.

O harness não registra duração da compilação em campo próprio. Assim, compilação não foi medida/reportada; as chamadas de kernel excluem compilação, link e startup. `perf` não estava instalado, então contadores de hardware ficaram indisponíveis.

## Mudanças estruturais

| Workload | Instruções Assembly IR (O1) | Máquinas S3 O1 PER → HYBRID | Texto `.text` S3 O1 PER → HYBRID | Instruções de referência ao orçamento PER → HYBRID |
|---|---:|---:|---:|---:|
| Nuvem de pontos | 360 | 1.420 → 1.876 | 21.312 → 23.911 B | 8 → 8 |
| Estatísticas raster | 391 | 1.655 → 2.162 | 23.212 → 26.032 B | 18 → 20 |
| Série fotovoltaica | 192 | 836 → 1.033 | 14.947 → 16.080 B | 12 → 14 |

`loop-hybrid` troca custo dinâmico por maior código estático nesses casos; não reduz a contagem de instruções IR. O C de referência foi compilado com `-O1 -fno-fast-math -ffp-contract=off -fno-tree-vectorize`.

## Correção e segurança

- Gate nativo rápido: **324 passed, 3 skipped, 0 failed**, 177,81 s. Os 3 skips vieram de `tests/test_qbe_oracle.py:1554`, porque QBE não estava disponível. GCC estava instalado; o skip foi específico à ausência de QBE nesse gate. O motivo foi preservado; não contado como PASS.
- O gate cobre os testes diferenciais existentes de `per-instruction`, `exact-segment` e `loop-hybrid`. A suíte focal `tests/test_exact_segment_instruction_budget.py` inclui limites `W−1/W/W+1`, limite zero, laços e chamadas, traps de bounds e comparação de código nativo. `tests/test_ffi_instruction_budget_v4_1.py` cobre reset por chamada, orçamento compartilhado em chamadas aninhadas e os três modos.
- O experimento de forwarding foi rejeitado: 119 loads mutáveis observados, 0 candidatos encaminhados, 119 mantidos.
- O runner original do gate não encontrou pytest porque o shell inicial selecionou Python do runtime. A execução válida foi repetida com `.venv/bin` à frente do `PATH`.

A matriz existente não altera semântica; nesta rodada não se adicionaram casos. O modo padrão continua `per-instruction`. `loop-hybrid` permanece experimental e opt-in. A qualificação QBE e a suíte completa com S3C-NG B→C→D continuam pendentes neste ambiente.

## Hipótese e decisão

**Hipótese:** a contabilização escalar por instrução em laços quentes é um custo relevante; o precharge de segmentos/loops já implementado em `loop-hybrid` reduz esse custo sem violar os limites exatos.

**Resultado:** os resultados de execução sustentam a hipótese nesta VM e o gate nativo passou, mas esta rodada não contém uma implementação nova: o backend já possui `loop-hybrid`, e nenhuma simplificação de codegen foi identificada que pudesse ser isolada e medida com evidência estável. A mudança de tempo em energia fotovoltaica tem variabilidade alta. Portanto não se promove o modo, não se altera o default e não se declara ganho geral.

**Próximo passo recomendado:** executar a matriz diferencial exata também em Linux x86-64 não virtualizado e com QBE 1.3 qualificado; depois perfilar o kernel raster/ponto de nuvem com contadores disponíveis e escolher uma única redução comprovadamente redundante de instruções no caminho quente. Só então preparar uma alteração de implementação com comparação no mesmo host.
