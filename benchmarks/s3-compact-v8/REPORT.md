# S3 Compact V8 — relatório de campanha

## Resultado

M1–M7 foram concluídos com os limites descritos abaixo. O corpus CPython foi compactado, listado, verificado e extraído nos três perfis, sem ultrapassar o orçamento de uma operação. A V8 não altera o contador nativo, os kernels RLE/LZ, o seletor V6 ou os formatos de arquivo. A integração do dicionário continua NO-GO. A suíte completa e os workflows remotos seguem bloqueados por problemas documentados. A entrega Git ainda será registrada no fechamento desta campanha.

Base: `feat/s3-compact-v7` em `16798db296a1bd009d0a1797de6dd907dd32a81a`; trabalho isolado em `feat/s3-compact-v8`. O commit de implementação `342a421417e18a34150cbc1bdd15048690da6389` abriu a PR #345 contra V7. Nenhum merge ou implantação foi feito.

## M1 — causa do limite nativo

O limite é **50.000.000.000 instruções lógicas de S3 Assembly por artefato nativo carregado**. O backend debita uma unidade por instrução lógica instrumentada. Esse valor não representa instruções de CPU: instruções x86, verificações de argumentos, cópias, alocações e conversões da ponte C não são debitadas. A instrumentação segue através de chamadas S3 e FFI; as entradas seriais aos kernels RLE e LZ no mesmo artefato consomem o mesmo contador estático. A instância de `NativeS3Engine` usa um artefato por processo, portanto as chamadas ao mesmo engine compartilham o orçamento. Não há reinício por chamada nem por kernel. O esgotamento chama `syscall exit(1)` e termina o processo.

O harness V7 cria um `NativeS3Codec` antes do laço de variantes e o reutiliza em S3SOLID V1, V2, V3/file-sha256 e V3/group-sha256. Testes, extrações e chamadas nativas dessas variantes são executados no mesmo processo. O contador do artefato não é reiniciado entre elas. Assim, os erros V7 em `find_match` e RLE não demonstram que um `pack` CPython isolado exceda o limite. A conclusão é sustentada pelo escopo de vida no backend/testes, pela estrutura de `bench_integrity_runtime.py` e pelo replay V8 que completou um `pack` CPython em 19,3B BALANCED ou 11,7B FAST. Não foi registrado no JSON V7 o nome da variante/etapa exata em que a soma cruzou o limite; essa atribuição exata é inferência, não um dado do log.

Um contador somente-leitura foi anexado a artefatos diagnósticos separados. Ele não altera o valor, não reinicia o contador e não remove os limites de bloco, CPU ou memória. Os testes do backend de chamadas seriais confirmam a vida útil existente. A expressão “per invocation” em `docs/s3-compact-v3-format.md` foi corrigida para refletir o contrato por artefato carregado documentado no backend e nos testes.

## M2 — CPython em operações independentes

Entrada CPython 3.12.3, subset PSF-2.0 fixado: 951 arquivos, 21.557.119 bytes, SHA-256 da árvore `f9f79ddec0db6553946a673db4cf2130cfe0ab817bfe8677dadfb666159d87f9`; SHA-256 do arquivo fonte pinado `56bfef1fdfc1221ce6720e43a661e3eb41785dd914ce99698d8c7896af4bdaa1`. Cada `pack`, `list`, `test` e `extract` rodou em um filho novo; dentro de cada fase, todas as chamadas nativas usaram o mesmo limite de 50B. `list` não chama os kernels nativos. Os tempos abaixo são do primeiro replay sem getter adicional; as contagens estão no segundo replay, com getter somente-leitura. Em ambos, todos os estados passaram e a árvore extraída coincidiu com a fonte.

| Perfil / formato | Grupos / codec selecionado | Arquivo | Razão | Pack wall / CPU / pico RSS | List | Test wall / CPU | Extract wall / CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| BALANCED V2 file SHA | 21 / LZ 21 | 7.358.348 B | 0,34134 | 25,62 / 24,91 s / 57,54 MiB | 1,97 s | 5,84 / 4,72 s | 8,07 / 7,03 s |
| BALANCED V3 file SHA | 21 / LZ 21 | 7.358.350 B | 0,34134 | 24,36 / 23,44 s / 57,67 MiB | 2,03 s | 4,84 / 4,22 s | 7,29 / 6,58 s |
| BALANCED V3 group SHA | 21 / LZ 21 | 7.328.506 B | 0,33996 | 25,68 / 24,36 s / 57,38 MiB | 1,81 s | 5,43 / 4,52 s | 7,72 / 6,84 s |
| FAST V3 group SHA, grupos de 64 KiB | 329 / LZ 329 | 9.863.077 B | 0,45753 | 18,56 / 17,73 s / 44,78 MiB | 1,88 s | 5,59 / 4,80 s | 8,08 / 6,94 s |
| EXTREME V3 group SHA | 21 / LZ 21 | 6.494.901 B | 0,30129 | 56,94 / 50,81 s / 58,31 MiB | 2,11 s | 5,10 / 4,30 s | 7,71 / 6,88 s |

`pack` consumiu 19.289.061.652 instruções em BALANCED, 11.669.806.499 em FAST e 38.141.139.963 em EXTREME. `test` e `extract` consumiram, respectivamente, 1.181.837.240, 1.299.257.008 e 1.134.708.761 instruções. Cada operação começou em um processo novo com 50B. EXTREME obteve o menor arquivo S3, mas gastou 57 s e usou 76,3% do orçamento no pack; FAST foi o mais rápido e produziu o maior arquivo. Nenhum fallback RAW foi usado para esconder falha: todos os grupos escolheram o codec nativo LZ Extended (ID 3). RLE também é executado como candidato pelo seletor e seu custo está incluído no contador do pack.

Relatórios reproduzíveis: [`results_cpython_pack_test_extract.json`](results_cpython_pack_test_extract.json), [`results_cpython_pack_test_extract_instructions.json`](results_cpython_pack_test_extract_instructions.json) e [`results_cpython_instruction_sweep.json`](results_cpython_instruction_sweep.json). O sweep mede blocos de 1 KiB, 4 KiB, 16 KiB, 64 KiB, 256 KiB e 1 MiB, dados repetitivos, incompressíveis, adversariais e CPython, além de chamadas seriadas e alternadas. O teste de 100 blocos RLE/LZ no mesmo artefato passou sem reset. O contador é lógico, não um contador de hardware; `perf` não estava instalado no WSL.

## M3/M4 — perfil e extração

`SolidExtractionProfile` é opcional e acumula tempo, chamadas, itens e bytes. Mede inspeção do arquivo, leitura e integridade dos metadados, decodificação de páginas, identificação/leitura/descompressão de grupos, CRC/SHA de grupos, diretórios, escrita, hash por arquivo, preflight, promoção e limpeza. O tempo total da API sobrepõe os estágios. Extração não faz `fsync`; fechamento dos arquivos é contado em escrita e `os.replace` em promoção.

As três medições de perfil usaram uma fixture sintética, 951 arquivos e 21.557.119 bytes, com árvore SHA `1361005c8081551095cd17c75b33a83899c3adf6b00522b1bd3cb8fb34625c83`, em `/tmp` no filesystem WSL `wslfs`. Medianas da chamada de extração completa: V2 4,016 s, V3/file SHA 3,784 s e V3/group SHA 3,993 s. No V3/group SHA, hash de 21 grupos levou 13,1 ms; CRC V2 levou 8,7 ms. Escrita levou 1,33–1,50 s, promoção 1,60–1,89 s e preflight 0,41–0,49 s, portanto o hash de grupo não domina o tempo. O estágio de update incremental de hashes de arquivo ficou em ~18 ms. A otimização remove a segunda leitura dos arquivos staged e evita repetidas criações/checks de diretórios; verificação do grupo continua antes da escrita e a promoção continua depois das validações.

Em cinco pares alternados V7/V8 sobre a mesma fixture V2 RAW e o mesmo `/tmp`, a mediana de extração seletiva foi 95,8/78,8 ms e a completa 3,746/3,446 s (redução direcional de 17,7% e 8,0%). Os tempos variaram de 3,16 a 4,44 s, então isto não é uma alegação estável. O hash recuperado foi idêntico. A fixture pareada não substitui o corpus original de 6.497 arquivos, e a comparação V7/V8 não foi repetida em `/mnt/c`. O CPython mede pack a partir de `/mnt/c` e grava/extrai em `/tmp`; essas condições não devem ser confundidas com o perfil sintético em filesystem Linux local.

Dados e scripts: [`README.md`](README.md), [`results_synthetic_extraction_profile.json`](results_synthetic_extraction_profile.json) e [`bench_extraction_profile.py`](bench_extraction_profile.py).

## M5 — protótipo de dicionário nativo

O protótipo isolado foi corrigido e passou round-trip nativo, frames independentes/RAW, blocos vazios e incompressíveis, limites de argumentos, corrupção, distâncias inválidas e preservação de estado após decode falho. Checkpoints 8/16/32/64 e replay aleatório foram exercitados. A semântica foi reproduzida: `<` e `>` retornam booleanos trit (`-1` verdadeiro, `0` falso), enquanto `<=>` retorna ordenação `-1/0/+1`.

Decisão: GO para pesquisa isolada; **NO-GO para integração S3C/S3SOLID**. O protótipo não participa do carregamento automático `native_*.s3`, não altera o seletor ou os formatos, e ainda precisa de benchmarks de compressão/replay, análise de memória e contrato de frame. Detalhes em [`dictionary/REPORT.md`](dictionary/REPORT.md) e [`dictionary/shared_dictionary.s3`](dictionary/shared_dictionary.s3).

## M6 — compatibilidade, Huffman e seleção

Semântica e leitura dos formatos anteriores foram mantidas. A matriz focada de versões concluiu 13 módulos e 114 testes V1–V7; a rodada final adicional aprovou 58 testes, incluindo dicionário/extrator V8, S3SOLID V2/V3 e testes de orçamento serial/FFI. O Huffman existente permanece inalterado; codec experimental `0x80` segue opt-in. Não houve microbenchmark que justificasse reescrever o kernel Huffman. O seletor V6 de produção permanece inalterado.

## Concorrentes na mesma sessão CPython

Todos os concorrentes passaram sua verificação e extração e recuperaram a mesma árvore CPython. Uma execução por ferramenta; é uma referência pontual, não ranking estatístico. Zstd/Brotli/LZ4 comprimem um tar GNU determinístico (tar medido à parte); ZIP e 7-Zip arquivam diretamente a mesma pasta. Os headers dos contêineres diferem. Níveis: Zstd 3, Brotli 5, LZ4 1, ZIP 6, LZMA2 5 com uma thread.

| Ferramenta | Arquivo | Razão/raw | Pack wall (com tar) | Test | Extract | Pico RSS de extração |
|---|---:|---:|---:|---:|---:|---:|
| Zstandard 1.5.5 | 5.009.400 B | 0,2324 | 0,46 s | 0,04 s | 5,75 s | 13,1 MiB |
| Brotli 1.1.0 | 4.362.889 B | 0,2024 | 2,27 s | 0,09 s | 9,70 s | 18,6 MiB |
| LZ4 1.9.4 | 8.105.192 B | 0,3760 | 0,37 s | 0,05 s | 1,67 s | 13,1 MiB |
| ZIP / Info-ZIP | 5.486.809 B | 0,2545 | 1,53 s | 0,16 s | 1,94 s | 13,0 MiB |
| 7-Zip 23.01 LZMA2 | 3.626.339 B | 0,1682 | 10,80 s | 0,26 s | 1,62 s | 27,4 MiB |

Métricas completas, hashes, versões de ferramentas e condições estão em [`results_cpython_competitors.json`](results_cpython_competitors.json). As durações variaram entre execuções, especialmente em `/mnt/c`; use o JSON de uma sessão para comparações controladas posteriores.

## Seleção experimental por orçamento

O wrapper isolado [`bench_cpython_budget_selector.py`](bench_cpython_budget_selector.py) usa o custo RLE/LZ medido por perfil na varredura CPython, CPU por byte medido na campanha e o orçamento exato restante. Ele estima os bytes de grupos ainda por processar com margem de 25%, reserva 5% do contador para trabalho adicional do archive/index e escolhe RAW apenas se a projeção de instruções ou o orçamento de CPU configurado não comporta a compressão. O limite é configurado em bytes de bloco, e o processo observado é comparado com o teto RSS de 128 MiB; não foi aplicada uma cota OS de memória/CPU a esse ensaio. A heurística de incompressibilidade V6 continua sendo usada. O limite nativo de 50B continua ativo e não é resetado. Huffman não tem custo disponível porque `0x80` permanece opt-in.

No CPython com limite estimado de CPU de 60 s e memória de 128 MiB, FAST e BALANCED não precisaram de fallback. EXTREME selecionou RAW para 3 de 21 grupos e LZ para os 18 restantes: o arquivo ficou em 8.537.547 B (razão 0,3960), o pack consumiu 32,06B instruções e 35,59 s de CPU (contra 38,14B e 50,81 s no EXTREME sem guard), e test/extract recuperaram o hash exato. A projeção não substitui os limites reais: uma estimativa baixa ainda pode encerrar o processo pelo orçamento normal. O wrapper é um experimento para esta fonte/perfil, não foi integrado ao seletor de produção e não é uma garantia para outros corpora.

Resultados: [`results_budget_selector.json`](results_budget_selector.json) e o fragmento de execução FAST/BALANCED [`results_budget_selector_fast_balanced.json`](results_budget_selector_fast_balanced.json). Comando:

```sh
python3 benchmarks/s3-compact-v8/bench_cpython_budget_selector.py
```

## M7 — validação, segurança e CI

- Matriz V1–V7: **PASS**, 13 módulos / 114 testes; entrada permaneceu estável.
- Testes direcionados finais: **PASS**, 58 testes em 5 módulos.
- Suíte completa: **INCOMPLETE**. Coletou 5.411 testes e parou após 91 passes em fixture CRLF comparada com saída LF. Git reporta `i/lf w/crlf`; nenhuma fixture foi alterada. O restante não foi executado.
- Renderer com fonte estável e fingerprint aprovado: 1 módulo passou (3 testes); adapter, readiness e compare expiraram em 60 s cada. O adapter mostrou marcadores de falha antes do timeout, mas não chegou a imprimir o resumo do pytest. A suíte completa identificou uma falha de fixture CRLF/LF como primeiro bloqueio; os marcadores sem traceback não foram atribuídos a uma causa adicional.
- WSL Git não consegue resolver o ponteiro `.git` desta worktree Windows; o Git de Windows foi usado para estado, revisão e line endings. O harness de testes WSL registra esta limitação.
- ASan/UBSan: **PASS** para a ponte C, com stubs determinísticos nas funções S3 externas. O ensaio verifica validação de argumentos, alocação/cópia e lifecycle de workspace; não é um teste sanitizado dos kernels S3. Os kernels reais foram testados separadamente em Linux x86-64.
- Fuzzing nativo: **PASS**, 4.096 pacotes LZ malformados/aleatórios (seed `0x56385638`, payload e saída esperada até 128 B), todos rejeitados como erro de codec, com limite de memória 1 GiB e orçamento nativo normal mantido.
- PRs #344 (V7) e #345 (V8): em 2026-11-08 23:33 UTC, 14 jobs sem etapas executadas em cada PR; ambas receberam a anotação de billing/spending limit. A observação V8 foi no head `342a421417e18a34150cbc1bdd15048690da6389`; a PR estava OPEN e `UNSTABLE` sem resultado remoto. Classificação `BLOCKED_BY_BILLING / JOB_NOT_STARTED`, não falha de teste. Sem rerun ou bypass.

Relatórios: [`README_qa.md`](README_qa.md), [`results_versioned_matrix_final.json`](results_versioned_matrix_final.json), [`results_renderer_matrix_final.json`](results_renderer_matrix_final.json), [`results_full_suite_first_failure.json`](results_full_suite_first_failure.json), [`results_bridge_sanitizers.json`](results_bridge_sanitizers.json), [`results_native_lz_fuzz.json`](results_native_lz_fuzz.json) e [`results_github_actions.json`](results_github_actions.json).

## Alterações e riscos restantes

- Alterado: perfil opt-in e otimizações seguras de extração em `s3_compact/solid_archive.py`; esclarecimento da semântica em `docs/s3-compact-v3-format.md`.
- Nenhum código do compilador, ponte C, kernels RLE/LZ, Huffman ou formatos foi modificado. Nenhum projeto externo/protegido ou deploy foi alterado.
- Não foi medido novamente o pack do corpus pequeno V7 (6.497 arquivos). A extração V7/V8 pareada é da fixture sintética e directional only.
- Não há contador de instruções de hardware porque `perf` não está instalado. A medição do getter é de instruções Assembly lógicas.
- EXTREME é o perfil mais compacto neste corpus, porém lento e com menor margem de budget. Para uso geral, BALANCED oferece margem substancial; FAST troca razão de compressão por tempo.
- O limite é persistente por artefato carregado. Uma aplicação que reutilize o mesmo artefato para muitos arquivos/processamentos deve respeitar a vida útil existente; a V8 não reinicia nem eleva o orçamento.

## Comandos de reprodução

No WSL, a partir da raiz do repositório:

```sh
python3 benchmarks/s3-compact-v8/instruction_counter_probe.py --stress
python3 benchmarks/s3-compact-v8/cpython_instruction_sweep.py
python3 benchmarks/s3-compact-v8/bench_cpython_process_isolation.py
python3 benchmarks/s3-compact-v8/bench_cpython_process_isolation.py --output benchmarks/s3-compact-v8/results_cpython_pack_test_extract_instructions.json
python3 benchmarks/s3-compact-v8/bench_cpython_competitors.py
python3 benchmarks/s3-compact-v8/bench_cpython_budget_selector.py
python3 benchmarks/s3-compact-v8/bench_extraction_profile.py --source /tmp/s3c-v8-fixture --output /tmp/s3c-v8-results --group-size 1048576 --runs 3
python3 benchmarks/s3-compact-v8/run_bridge_sanitizers.py
python3 benchmarks/s3-compact-v8/fuzz_native_lz_decoder.py
python3 -m pytest -q -o addopts= tests/test_s3_compact_v8_dictionary.py tests/test_s3_compact_v8_extraction_profile.py tests/test_exact_segment_instruction_budget.py tests/test_s3_compact_v6_solid.py tests/test_s3_compact_v7_integrity.py
```

Todos os 13 arquivos de benchmark rastreados da V7 permaneceram idênticos ao HEAD de origem (diff vazio). O manifesto por arquivo está em [`results_v7_benchmark_hashes.json`](results_v7_benchmark_hashes.json), SHA-256 `0814ed335ec451bc5c1f80ee8e704179f17afa7a21f732fe8b200ad8c2b45edf`.
