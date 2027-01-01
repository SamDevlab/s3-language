# S3 Core V18 — revisão geral de contratos (2026-11-15)

**Escopo:** S3 compiler, IR, assembly, runtime nativo, otimização O1, Predictive Compute, testes de integração e fixtures.
**Base de comparação:** `main` em `7b810815`.
**Candidata:** PR #420 (`integration/s3-final-reconciled-20261115`).
**Critério:** não alterar testes apenas para produzir verde. Separar mudanças intencionais de regressões reais e demonstrar compatibilidade.

## Inventário transversal

A varredura estática examinou **585 módulos de testes**. Os números abaixo são **ocorrências de padrões**, não testes quebrados, e têm sobreposição:

| Classe | Ocorrências | Interpretação |
|---|---:|---|
| Catálogo fechado de opcodes/enums | 7 | Verificar se é inventário normativo ou enum interno extensível |
| Assinatura/estrutura/pass manager | 57 | Preservar parâmetros legados e validar novas opções opt-in |
| Referências golden, bytes, checksums | 790 | Preservar conteúdo e normalização binária/textual |
| Contagens exatas | 348 | Distinguir invariantes de ABI de métricas de otimização |
| Padrões de registradores físicos | 100 | Preservar ABI e comportamento, não exigir alocação incidental |

Total do relatório atual: **1.302 ocorrências candidatas**. A soma conta padrões encontrados, não contratos únicos; uma linha pode corresponder a mais de um padrão e muitos resultados são snapshots internos legítimos.

Reproduzir sem dependências extras: `python tools/s3_contract_audit.py`. A auditoria foi repetida sobre o working tree baseado no HEAD `5868771d`, já com as correções finais de testes posteriormente commitadas em `82aaff12` e `9b851455`, usando `python tools/s3_contract_audit.py --json --output /tmp/s3-contract-review-final.json`. Resultado: 585 módulos, 1.302 ocorrências candidatas e as mesmas contagens por categoria; são padrões lexicais, não contratos únicos.

## Decisões por classe de contrato

### C1 — Invariantes que devem continuar estritos

- **Semântica da linguagem:** overflow assinado de i64, limites de buffers, trits, ordem de avaliação e de operações f64 (sem reassociação por padrão).
- **ABI nativa:** argumentos, retornos, stack alignment, registros preservados, interoperabilidade FFI e erros determinísticos. Uma mudança de registrador temporário não justifica ignorar `jo`, o resultado ou o trap esperado.
- **IR/SSA:** cada opcode deve ter classificação de efeito de memória correta; `VEC_STORE_*` são escritas, operações vetoriais puras não; `SLICE_NO_ALIAS` não escreve memória.
- **Serialização:** esquema, versão, codificações e rejeição de artefatos malformados continuam invariantes de compatibilidade.
- **Golden:** bytes/hashes realmente normativos não devem ser atualizados por conveniência. Arquivos de teste de texto são versionados com LF, inclusive em checkout Windows.
- **S3C-NG:** comprovar equivalência B→C→D, execução real e diagnósticos antes de promover o compilador.
- **Segurança de otimização:** o Predictive exato, reassociação FP e demais passes experimentais ficam desligados por padrão; opt-in e certificados continuam verificáveis.

### C2 — Contratos internos que podem evoluir, desde que testados

- O catálogo `IROpcode` inclui operações vetoriais; testes de funcionalidades antigas exigem presença dos opcodes-base, não igualdade com um inventário obsoleto.
- A API `compile_source` mantém os argumentos anteriores e adiciona opções de Predictive/FP como parâmetros opcionais; os defaults precisam ser explicitamente verificados.
- O inventário de builtins dinâmicos deve coincidir entre assinatura, registro, IR e runtime; a contagem literal não é a garantia.
- Os nomes e a ordem de passes O1 devem espelhar a composição real, com verificação separada das propriedades semânticas.
- As métricas do stencil e o uso de stack/registers são indicadores de performance sujeitos a evolução, mas regressões de desempenho devem ser investigadas, não simplesmente aceitas.

### C3 — Verificações dependentes do ambiente

- Fixtures de assembly, IR JSON e fontes S3 de `tests/golden` recebem `text eol=lf` em `.gitattributes`. Isso evita que `core.autocrlf` produza falsos negativos de bytes no Windows.
- Um erro de checkout Git/CRLF não substitui testes de renderização byte-a-byte no ambiente correto.

### Classificação A–F aplicada aos candidatos

O auditor é lexical: ele localiza padrões para triagem, mas não decide sozinho se uma igualdade é contrato. A classificação depende do significado da asserção e da API ou formato protegido.

| Classe | Política usada nesta revisão |
|---|---|
| **A — API e compatibilidade** | Manter assinaturas públicas, esquemas, formatos serializados e bytes normativos. Novos parâmetros são opcionais e os defaults são verificados. |
| **B — correção e segurança** | Manter ou fortalecer overflow, bounds, memória, aliasing, ABI/FFI, equivalência numérica e certificados; os testes de RELATE estrito e bounds pertencem aqui. |
| **C — arquitetura interna** | Atualizar a expectativa quando opcodes ou passes evoluem, preservando inventários exaustivos, efeitos de memória e semântica verificável. |
| **D — snapshots de desempenho** | Tratar contagens de instruções, frame, registradores e stencil como métricas: comparar com a base e medir; não congelar alocação incidental nem aceitar regressão sem investigação. |
| **E — infraestrutura** | Corrigir line endings e preparação do ambiente sem reescrever goldens; medir timeouts sob carga e isolar casos que sofrem contenção. |
| **F — regressão funcional** | Corrigir a implementação quando a candidata diverge de `main` em comportamento exigido; acrescentar teste de regressão e executar o grupo afetado. |

O mapeamento das cinco categorias lexicais para A–F é contextual: uma igualdade de bytes versionados pode ser A, um LF de checkout pode ser E, e um registrador físico pode ser B se for parte da ABI ou D se for escolha incidental do alocador. Portanto, as 1.302 ocorrências não são declaradas como 1.302 contratos revisados. Os padrões ambíguos de contagem e registrador foram mantidos; as alterações concretas, classificadas pelo comportamento protegido, e suas evidências estão listadas abaixo. A saída JSON preserva cada arquivo, linha e trecho para revisão posterior.

| Categoria lexical do auditor | Classes A–F que podem se aplicar | Regra de decisão |
|---|---|---|
| Catálogo fechado de opcodes/enums (7) | A ou C | A se o valor estiver serializado/publicado; C para inventário interno, mantendo cobertura exaustiva da enumeração vigente. |
| Assinatura/estrutura/pass manager (57) | A, B ou C | A para APIs e formatos públicos; B para contratos de segurança; C para composição interna de passes e estruturas. |
| Golden/bytes/checksums (790) | A, C ou E | A para bytes normativos; C para snapshots internos com mudança justificada; E para normalização de line endings sem alterar o conteúdo esperado. |
| Contagens exatas (348) | A, B, C ou D | Preservar limites/ABI em A/B; validar formato interno em C; medir contagens de otimização em D. |
| Registradores físicos (100) | A, B ou D | Preservar registros definidos pela ABI e sequências de segurança; classificar o restante como D e não congelar escolha incidental do alocador. |

## Linguagem dos testes e custo

- O checkout contém **585 módulos pytest**, **6 arquivos `.s3` sob `tests/`** e **24 workloads `.s3` em `benchmarks/workloads/`**. Uma busca lexical encontrou sintaxe/fonte S3 embutida em 377 módulos; 253 mencionam APIs de compilação. Esses números descrevem padrões, não classificações exclusivas.
- Os testes de linguagem já passam fontes `.s3` pelo compilador e pelo runtime. Python continua necessário para testar APIs internas, inspecionar IR/assembly, verificar relatórios e comparar com oráculos. Converter os 585 módulos para S3 apagaria parte dessas garantias e não removeria o custo de compilar/executar os workloads.
- `run_source_with_buffer_capture` agora separa compilação de execução. O harness do renderer mantém até oito resultados compilados por fonte e reutiliza a mesma compilação ao executar entradas distintas; cada execução e comparação golden continua acontecendo.
- Perfil isolado da fonte `assembly_renderer_generic_text.s3`, nas entradas `first_generic`, `simple_call_generic` e `sign_generic`: antes, **83,00 s**; depois, **74,11 s** (**10,7% menos**). As três saídas mantiveram tamanho e bytes do golden. Este microperfil não representa o ganho total da suíte.

### Distribuição dos testes por grupo

| Seleção e ambiente | Duração | Resultado |
|---|---:|---|
| Renderer e consumidores diretos de captura, 6 workers, `--dist=load` | 323,68 s | 189 testes e 572 subtestes aprovados |
| Mesma seleção, 6 workers, `--dist=loadfile` | 219,56 s | 189 testes e 572 subtestes aprovados |
| Piloto S3C-NG anterior, `--dist=loadfile` | 108 s | aprovado |
| Mesmo piloto S3C-NG, `--dist=load` | 36 s | aprovado |

`loadfile` reduziu em **32,2%** o tempo do grupo renderer por manter fixtures e setup de cada módulo no mesmo worker. `load` foi **3× mais rápido** no piloto S3C-NG parametrizado. Usar a distribuição medida para cada grupo; não extrapolar esses ganhos para a suíte inteira.

## Achados confirmados da integração

| Contrato/teste | Evidência e resolução |
|---|---|
| `test_s3_bounded_bce.py` | O1 passava de COMPARE para RELATE e a prova de laço deixava de reconhecer o cabeçalho. Reconhecimento RELATE adicionado; testes focados aprovados em `435e4a69` |
| `test_p4_relational_diamond_and_trel_fusion.py` | Novo caminho gera 169 instruções, 3 objetos de memória e frame 1264 no stencil; teste atualizado junto com validação de bounds |
| `test_assembly_program_text_adapter.py` | Suporte explícito a TREL; comparação de golden preservada |
| `test_compilation_context.py`, `test_internal_architecture_contracts.py` | Assinaturas e composição O1 incluem novos parâmetros e passes; revisão em `e16254f8` |
| `test_memory_value_availability.py` | Cobertura ampliada para opcodes vetoriais e `SLICE_NO_ALIAS`; classificação continua exaustiva |
| `test_compiler.py`, `test_integration_milestone_02/03.py` | Não rejeitar opcodes novos pelo nome de uma família SIMD; manter proibição da operação legada `subtract` |
| `test_numeric_source_parser.py` | Evitar dependência de `add rax, r10` enquanto se preserva a exigência de overflow checado |
| `test_s3_static_text_concatenation_ir.py` | Exigir vocabulário antigo e comportamento correto sem exigir enum global fechado |
| `test_assembly_dynamic_runtime_parity.py` | Removida contagem fixa redundante; igualdade de catálogos, assinaturas e runtime permanece estrita |
| `tools/s3_111_loop_predicate_diagnostics.py` | Reconhecer RELATE (<) nos diagnósticos do O1 com verificação fail-closed do código de relação; 16 testes focados aprovados junto com P1; há teste adicional de rejeição de RELATE <= na prova estrita |
| `test_p1_compact_indexed_lowering.py` | Validar exatamente um compare unsigned seguido de jae por função, sem congelar os registradores físicos; os três casos passaram |
| `bootstrap/s3/pipeline.py`, `tools/s3_renderer_contract.py` | Separar execução de compilação e reutilizar a compilação de um mesmo fonte S3 em entradas distintas; goldens byte a byte aprovados e perfil caiu de 83,00 s para 74,11 s |

## Estado da validação e bloqueios

- Na v5, dez falhas foram reproduzidas, classificadas e tratadas; **86 testes relacionados** passaram após a correção.
- Suítes de BCE, fusion/stencil e adapter também passaram na worktree com LF correto.
- A campanha geral v6 em `e16254f8` foi interrompida após registrar nove falhas até 41%; esse log é anterior às correções de P1, pass manager, reconhecimento de RELATE e rejeição de RELATE não estrito. Não é evidência de resultado do HEAD atual e não é PASS. Renderer readiness passou isoladamente em 172 segundos no HEAD `9d5305f4`, enquanto sob concorrência atingiu o limite configurado.
- Gate direcionado pós-correções: 26 testes de pass manager, P1, provas de slices e diagnósticos de laços passaram no HEAD `4f67ffa8`.
- Gate de contratos Predictive/contexto: 18 testes de auditoria, seleção e certificados passaram no HEAD `4f67ffa8`.
- Renderer readiness isolado: PASS em 172 segundos no HEAD `9d5305f4`, sem alterar implementação ou expectativas do renderer.
- No HEAD `b80b26f7`, o grupo atual de P1, BCE, pass manager e analisadores S3.111 passou em 40 testes; inclui o caso que permite RELATE `<` e rejeita RELATE `<=` para a prova estrita.
- No HEAD `b80b26f7` com a mudança local de cache do harness, os testes de captura, renderer, event proof, decimais e JSMN passaram: 189 testes e 572 subtestes. Não houve falhas nem skips reportados.
- Os testes especiais QBE, ponto fixo S3C-NG e matriz diferencial longa exigem avaliação própria, sem esconder skips ou reclassificar falhas como sucesso.
- A PR #420 **não deve ser mesclada** enquanto qualquer teste crítico falhar, estiver pendente ou mostrar alteração sem evidência de compatibilidade.

## Política para mudanças futuras

1. **Confirmar a intenção:** contrato público/ABI, formato estável, verificação de segurança, snapshot interno ou benchmark?
2. **Comparar com `main`:** caso que falha em ambos não é automaticamente regressão da integração; caso que passa na `main` requer diagnóstico da diferença.
3. **Atualizar o contrato correto:** verificar novas opções por defaults e semântica, não apenas remover asserts; adicionar teste de comportamento quando mudar catálogo.
4. **Proteger equivalência:** testes de execução S3 para programas, testes Python para APIs internas e provas de serialização; não substituir uma camada pela outra.
5. **Medir a velocidade dos testes:** usar `--dist=load` ou `--dist=loadfile` conforme o grupo; preservar limites explícitos e isolar testes pesados sob contenção.
6. **Integrar só com gates completos:** sem GitHub Actions neste fluxo; evidências locais reproduzíveis e `main` intacta até aprovação.

## Atualização final dos gates — 2026-11-16

# S3 Core V18 — relatório final de validação

**Data:** 2026-11-16
**Repositório:** `SamDevlab/S3`
**PR:** [#420](https://github.com/SamDevlab/s3-language/pull/420)
**Branch:** `integration/s3-final-reconciled-20261115`
**Main verificada:** `7b810815e9cd67c7ddf2f57caed75e1ab151e7de`
**HEAD da candidata ao registrar os resultados:** `9b851455`; o commit deste relatório acrescenta somente documentação.

## Resultado

A auditoria abrangeu 585 módulos e 1.302 ocorrências lexicais candidatas, com sobreposição; não são 1.302 contratos únicos. Os gates locais disponíveis passaram por grupos. A PR #420 permanece **aberta e em Draft**; não houve merge.

Dois gates críticos de execução não puderam ser qualificados neste computador:

- **QBE nativo:** o executável `qbe` não está instalado; 179 casos de execução/cross-target foram pulados. A geração/verificação de IR e o teste de IDs de registradores esparsos passaram.
- **GPU física:** o WSL não expõe `/dev/dri` nem ICD Vulkan e o ambiente não tem o pacote opcional `wgpu`. Os quatro testes de hardware foram pulados explicitamente; Compute em CPU passou.

Como esses gates ficaram sem qualificação, a PR não foi marcada pronta e não foi mesclada.

## Mudanças desta continuação

- `tests/test_s3_v7_native_predictive_parity.py`: a comparação convencional vai até T=100.000, dentro do limite nativo de 50 milhões de instruções. Em T=1.000.000, o caminho preditivo continua sendo comparado com fórmulas matemáticas independentes e ELF nativo. Os traps nativos verificam casos de execução curta; os contratos IR existentes continuam cobrindo overflow/fallback polinomial.
- Quatro testes de GPU chamam `pytest.importorskip("wgpu")` antes da descoberta do dispositivo. A falta do extra opcional agora produz skip explícito, sem mascarar o bloqueio de hardware.
- Os 585 módulos Python não foram convertidos. As fontes S3 continuam nos testes de compilação, execução e paridade; Python permanece nos oráculos, APIs, estruturas e integração.

## Evidência por grupo

| Grupo | Resultado | Duração | Observações |
|---|---:|---:|---|
| Contratos/APIs (`-m s3_contract`) | 277 passaram; 78 subtestes passaram | 129,07 s | Sem falhas |
| Correção rápida (`-m s3_fast`) | 216 passaram | 12,59 s | Sem falhas |
| RELATE, bounds, P1 e pass manager | 40 passaram | ~5,2 s | Inclui aceitar `RELATE <` e rejeitar `RELATE <=` na prova estrita |
| Backend/runtime nativo (`-m s3_native`) | 325 passaram; 3 pulados | 1.322,69 s (22:02) | O log salvo não preserva os motivos individuais dos 3 skips |
| Predictive/equivalência | 68 passaram | 131,02 s | Sem falhas ou skips |
| S3 Compact | 127 passaram | 14,66 s | Sem falhas |
| QBE oracle | 137 passaram; 179 pulados | 53,53 s | Executável QBE e cross-target indisponíveis |
| Compute/GPU | 71 passaram; 6 pulados | 14,58 s | 2 por Bubblewrap; 4 por `wgpu` ausente |
| Renderer/captura, `--dist=load` | 189 testes + 572 subtestes passaram | 323,68 s | Sem falhas |
| Renderer/captura, `--dist=loadfile` | 189 testes + 572 subtestes passaram | 219,56 s | 32,2% menor que `load` neste grupo |
| Renderer readiness isolado | PASS | ~161 s | Todos os passos passaram no código de `5868771d` |
| S3C-NG B→C→D | PASS | 1.186,93 s | Incluído no grupo nativo |

O grupo nativo também aprovou a matriz diferencial do verificador (134,67 s), o laço i64 de um milhão (114,39 s) e a preservação das localizações S3C-NG. O teste de ponto fixo representa a maior parte dos 22 minutos; não foi repetido.

## Duração e causa do bloqueio

A execução preditiva paralela inicial perdeu o resumo porque um teste chamava o runtime convencional em T=1.000.000, ultrapassava o limite de 50 milhões de instruções e encerrava o processo com `exit(1)`. Isso deixava o worker do xdist zumbi. A mensagem foi reproduzida isoladamente. Depois de ajustar o caso, a suíte completa terminou: **68 passaram em 131,02 s**.

O teste ELF afetado caiu de **166,19 s para 3,18 s** (~98,1% menor), mantendo comparação convencional até 100 mil, oráculo matemático e validação do caminho preditivo em um milhão. A igualdade no domínio medido foi preservada.

Outras medidas da revisão: o perfil de três entradas do renderer caiu de 83,00 s para 74,11 s (10,7%), com bytes golden iguais. O piloto S3C-NG levou 108 s com `loadfile` e 36 s com `load`; a distribuição continua sendo escolhida por grupo.

## Auditoria e classificação A–F

As ocorrências auditadas foram: 100 expectativas de registradores físicos, 348 contagens exatas, 57 assinaturas/formatos/passos, 790 golden/checksum e 7 catálogos fechados. São padrões lexicais sobrepostos, não contratos únicos nem testes quebrados.

As mudanças desta continuação são **E (infraestrutura de teste)**: respeitar o orçamento nativo e reportar a ausência do runtime GPU como skip explícito. As correções anteriores de RELATE/bounds e renderer permanecem documentadas no relatório de contratos. O conjunto completo não filtrado **não foi executado**; os gates foram divididos para evitar duplicar validações longas. Não foram criados GitHub Actions.

## Estado final

- `main` continua em `7b810815e9cd67c7ddf2f57caed75e1ab151e7de`; nenhum merge ocorreu.
- Commits desta continuação: `82aaff12` (oráculos Predictive dentro do orçamento) e `9b851455` (skip explícito sem `wgpu`).
- **Merge bloqueado:** repetir o QBE nativo com o executável/cross-tools necessários e qualificar GPU em host com WebGPU e dispositivo físico. Atualizar a evidência da PR após esses gates.
