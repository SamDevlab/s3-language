# S3 V19 — campanha inicial de desempenho nativo (diagnóstico)

**Data:** 16 de novembro de 2026  
**Repositório:** `SamDevlab/S3`  
**Commit-base exato:** `5b12c7553eb6c474dd1a59374565fdeb37f7a475` (S3 V18.1 na `main`)  
**Escopo:** apenas o compilador S3 e seus backends x86-64, sem alterações no S3 Computer.  
**Status da evidência:** **exploratória**, não é baseline de release aprovado, nem justifica mudar o modo padrão.

## Protocolo executado

No computador Windows, através de WSL Linux x86-64, foram reutilizadas as ferramentas do próprio repositório. A execução começou em uma worktree limpa e permaneceu associada ao commit acima.

```bash
python tools/s3_15_native_workload_benchmark.py \
  --output-dir /tmp/s3-v19-baseline-20261116 \
  --iterations 250 --warmups 3 --samples 21

python tools/s3_native_optimization_experiments.py \
  --output-dir /tmp/s3-v19-baseline-20261116/experiments
```

O runner compilou programas S3 e uma referência C, realizou chamadas nativas pela mesma ABI, alternou a ordem de amostragem e verificou os resultados dos três workloads científicos. Todos foram classificados como **`PASS_ALL_BUILDS`** na correção. As 21 amostras medem chamadas do kernel sem contabilizar compilação, linking ou inicialização do processo. A política de referência C mantém ponto flutuante estrito; não foi ativado `fast-math`.

Os arquivos JSON brutos ficaram **fora do repositório**, no caminho temporário informado, porque incluem metadados do computador. Não foram inseridos em `benchmarks/baselines/`; a política do projeto exige revisão humana e qualificação controlada para baseline oficial.

## Resultados relativos (uma campanha exploratória)

| Workload | S3 O1 / C O1 | Aceleração de O1 sobre O0 | PER / EXACT | PER / HYBRID |
|---|---:|---:|---:|---:|
| Engenharia: resumo de nuvem de pontos | **2,434×** | 1,276× | 1,103× | **1,147×** |
| Geoespacial: estatísticas de janela raster | **1,809×** | 1,418× | 1,034× | **1,231×** |
| Energia: agregação de série fotovoltaica | **2,655×** | 1,244× | 1,141× | **1,410×** |

**Como ler:** `S3 O1/C O1` acima de 1 significa **S3 mais lento** que a referência C no workload medido. `O0/O1` acima de 1 significa que o código S3 O1 executou mais rápido que O0. `PER/EXACT` e `PER/HYBRID` acima de 1 significam que o modo experimental de orçamento de instruções executou mais rápido que o modo padrão `per-instruction` naquela amostra.

Os valores são razões medidas, não porcentagens de compilação nem ganhos garantidos para todos os programas. A classificação de significância e intervalos bootstrap completos está no JSON temporário; este documento **não afirma significância estatística** sem revisão dos intervalos e replicação num ambiente controlado. O WSL, a frequência dinâmica de CPU, caches e processos concorrentes podem distorcer tempos absolutos.

## Hipóteses testadas

### 1. Otimização de orçamento em laços — candidata principal

Os três workloads apresentaram tempo menor com o modo existente `loop-hybrid`, com razões PER/HYBRID de **1,147× a 1,410×**. Trata-se de uma pista forte para investigação: verificações por instrução podem representar custo relevante no backend nativo.

**Não habilitar `loop-hybrid` por padrão.** Antes disso, realizar uma matriz diferencial `per-instruction` × `loop-hybrid` cobrindo orçamento de instruções na fronteira exata, laços, interrupções, chamadas, retorno, FFI, overflow, bounds, traps e equivalência da execução. Uma aceleração isolada não é evidência de preservação da semântica do orçamento.

### 2. `exact-segment` — candidato secundário

As razões PER/EXACT foram 1,034× a 1,141×. Também exige comprovação de orçamento e semântica; não promover automaticamente.

### 3. Forwarding de loads mutáveis — rejeitado neste corpus

O experimento existente `tools/s3_native_optimization_experiments.py` terminou com:

```text
OPTIMIZATION_EXPERIMENT=REJECTED_NO_ELIGIBLE_REPEATED_MUTABLE_LOADS
MUTABLE_LOADS_BEFORE=119
MUTABLE_LOADS_FORWARDED=0
MUTABLE_LOADS_AFTER=119
```

Portanto, **não integrar esse passe com base nesses três workloads**. O experimento manteve a correção, mas não demonstrou redução de operações nesse corpus.

## Verificações e limites da campanha

- **PASS:** execução das variantes nativas com comparação dos resultados esperados dos três workloads.
- **PASS:** seleção de modos de orçamento de instruções já existentes, sem alterações no compilador.
- **Não repetido nesta campanha:** suite completa da V18.1, ponto fixo S3C-NG e GPU; pertencem aos gates anteriores e não foram alterados.
- **Não realizado:** avaliação independente dos intervalos bootstrap, testes diferenciais adicionais para habilitação de `loop-hybrid` em produção e qualificação de ARM64.
- **Sem mudança de código:** esse primeiro passo da V19 congela uma referência de investigação; nenhuma otimização foi promovida.

## Próxima implementação da V19

1. Ampliar os testes diferenciais do planejador de orçamento `bootstrap/s3/backends/x86_64/instruction_budget.py`, com atenção às fronteiras de blocos e aos traps de execução.
2. Repetir a campanha em ambiente controlado, preservando identidade dos workloads e a política de correção; registrar intervalos de confiança e tamanhos de código.
3. Apenas se o modo experimental preservar todas as garantias: avaliar ativação **opt-in** em mais workloads e quantificar regressões/casos neutros. Mudança do default dependerá de uma revisão separada.
4. Depois, investigar redução de instruções e acessos à memória no codegen SSA/O1 com orçamento de otimização e paridade nativa.

**Decisão desta etapa:** continuar a V19 pelo estudo de `loop-hybrid`; não prometer ganho geral, não mesclar o S3 Computer e não alterar o default do runtime.
