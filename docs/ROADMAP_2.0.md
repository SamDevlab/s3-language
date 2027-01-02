# ROADMAP 2.0 — Plano Completo para Fechar o Compilador S3 (100% Estável)

> **Base auditada:** `SamDevlab/s3-language` @ `8ba3b49` (PR #5 `v1.8.0` + fix `AVX512VL`) e `SamDevlab/S3-Benchmarks` @ `main`.
> **Objetivo:** eliminar todas as pontas soltas de linguagem, paridade entre backends, corretude, cobertura, CI, desempenho mensurável, reprodutibilidade e acabamento até o S3 estar pronto para a **v2.0.0 estável**.

## Regras Permanentes da Campanha (Invioláveis)

1. **Comparação justa:** todo ganho de desempenho é medido **contra a versão anterior do S3 fazendo o mesmo trabalho** e **contra uma baseline forte** (C vetorizado/intrínsecos, NumPy equivalente). Qualquer baseline fraca é explicitamente rotulada como fraca (nunca manchete).
2. **Evidência versionada:** todo número de relatório tem script, JSON (com medianas, IC 95%, flags da CPU e binários) e comando exato **commitados no repositório**.
3. **Integridade absoluta de testes:** **nunca** afrouxar, pular ou apagar teste para passar. Se algum limite (ex.: tamanho de wheel) precisar crescer, justificar tecnicamente no relatório antes — e, quando possível, recuperar margem enxugando código morto.
4. **Entrega disciplinada:** cada fase é entregue em **PR separado**, e a fase seguinte só começa após merge e testes verdes da anterior. **Tag, GitHub Release e PyPI somente com aprovação explícita.**
5. **Regra TDD para bugs do roadmap:** para cada bug listado, **primeiro escrever um teste de regressão que falha na `main` atual (RED)**, e só depois corrigir (GREEN). Se o teste não falhar na `main`, o item sai do roadmap.
6. **Fronteira do Núcleo Portátil 2.0 vs Extensões de Host:** o **Núcleo Portátil S3 2.0** exige **100% de paridade** entre Emulador, x86-64 ELF, `.so` FFI e WebAssembly Core. Coleções de host (`bytes_*`, `text_*`, `*_vector_*`, `*_map_*`, `i64_set_*`, `resource_*`, `host_capability_grant`) e `async`/`await` ficam explicitamente isolados e documentados como **Extensões de Host** (runtime linear-memory no WASM planejado para a **v2.1**).

---

## Inventário Completo de Pendências (Impacto × Esforço)

> **Escala:** Impacto = `Crítico` / `Alto` / `Médio` / `Baixo` · Esforço = `P` (pequeno, horas) / `M` (médio, 1–2 dias) / `G` (grande, múltiplos módulos).

### 1. Linguagem & Frontend (`bootstrap/s3/lexer.py`, `parser.py`, `semantic.py`, `lowering.py`, `diagnostics.py`, `generics.py`, `module_compilation.py`, `async_frontend.py`)

| ID | Problema / Pendência (verificado em código) | Impacto | Esforço |
|---|---|---|---|
| **L1** | **Divergência IEEE-754 & NaN entre frontend e backends:** `semantic.py:4381-4402` rewrites `x + 0 -> x` violam `-0.0 + 0.0 == +0.0`; `TCMP` (`<=>`) em `NaN` retorna `0` nos emuladores/WASM mas **`-1`** no x86-64 (`emitter.py:4500-4512`, `ucomisd; cmovb`); `f64_min`/`f64_max` divergem em 3 caminhos (`NaN` engolido por `minsd`/`maxsd` no x86-64 em `emitter.py:4835`; `-0.0` difere entre WASM e emuladores). | **Crítico** | `P` |
| **L2** | **Crashes ao vivo (`AttributeError` / `AssertionError`) no frontend/lowering:** `p.x += 1` crashea em `semantic.py:2161` (`.array_name`); `e1 == e2` em enum com payload crashea em `lowering.py:3140-3144`; `a[i].b.c = v;` (V0.5) crashea por typo `TokenKind.IDENT` (`parser.py:778`); compound assign em record/enum dispara `AssertionError` (`semantic.py:2132,2188`). | **Crítico** | `P` |
| **L3** | **Erros de semântica silenciosos / mutabilidade vazada:** `_analyze_address_of` (`semantic.py:2613-2620`) permite `&mut array_imutavel` e `&mut param`; `_register_owner_borrow` (`semantic.py:2668-2702`) ignora conflito de alias `(&mut x, &mut x)` em escalares/arrays; `len(arr_365)` estoura `tryte` (`TRYTE_MAX=364`, mas `T[365]` é aceito); `for` com passo dinâmico negativo ou `0` itera errado ou entra em loop infinito (`lowering.py:2837-2846`). | **Crítico** | `M` |
| **L4** | **Bug de lookahead `<` / `>` no parser (`parser.py:982-1020`):** `_is_generic_call_start` escaneia indefinidamente entre linhas sem restringir tokens internos a tipos — `if a < b:` seguido adiante no arquivo por `c > (d)` falha com falso erro de chamada genérica. | **Alto** | `P` |
| **L5** | **Assimetrias e lacunas básicas de sintaxe/literais:** `0 < x` / `-1 + x` falham para `x: i64` ou `trit` (literal defaulta para `tryte` em `semantic.py:3790-3826`); impossível escrever `I64_MIN` (`-9223372036854775808` falha em `semantic.py:4620`); falta operador `%` (módulo) e `s[i] += 1` em slices (`semantic.py:2165`); `text_i64_map` não é parseável como tipo direto (`parser.py:318-341`); `string` aceita só 3 escapes (`\\`, `\"`, `\n` em `static_text.py:131`); sem `pass`/bloco vazio, literais `0x`/`0b`/`_`, nem `void`/unit. | **Alto** | `M` |
| **L6** | **Classificação errada de efeitos/dinâmico:** `sqrt(x)` marca `contains_dynamic = True` (`semantic.py:83,3249`), desviando para `ir_emulator` sem limites de instrução/frame; `f64_trunc_i64` está marcado `PURE` em `builtin_effects.py:18` apesar de dar trap em NaN/Inf/overflow; 69+ builtins dinâmicos ficam `UNKNOWN`. | **Alto** | `P` |
| **L7** | **Módulos e genéricos incompletos:** `module_compilation.py:173-179` descarta `foreign fn` silenciosamente; rewriter de módulos omite `DereferenceTarget`, `FieldTarget`, `AddressOfExpression`, `DereferenceExpression`, `GenericTypeExpression`; genéricos rejeitam records/enums/slices/arrays como argumentos de tipo (`generics.py:130-156`) e descartam corpos não instanciados sem typecheck (`generics.py:612`). | **Alto** | `M` |
| **L8** | **Diagnósticos e spans:** 99/210 `SemanticError` e 26/45 `ParseError` omitem `diagnostic_code` (colapsam em códigos genéricos); `end_line`/`end_column` existem no schema (`diagnostics.py:165`) mas têm **0** preenchimentos no compilador; `emulator.py:553` não captura `NumericError` (vaza `ValueError`); `cli.py:501` (`build-wasm`) e `ir_emulator.py:45` não emitem o schema `s3-diagnostic 1.0.0`. | **Alto** | `M` |
| **L9** | **Features parciais de linguagem para decidir/fechar na 2.0:** `async`/`await` hoje é pré-processador por deleção de tokens (`async_frontend.py:100`) restrito ao interpretador Python; `enum` com payloads heterogêneos (`Int(i64) \| Float(f64)`) é rejeitado (`semantic.py:727`); arrays fixos limitados a 365 elementos e sem slicing `arr[a:b]`; `stdlib/s3/v1/` sem `sin/cos/exp/log/pow` e sem I/O básico. | **Médio** | `G` |

---

### 2. Paridade entre Backends (Emulador, x86-64 ELF, x86-64 `.so` FFI, WebAssembly Core)

> **Regra de 2.0:** nenhuma operação da linguagem S3 2.0 pode existir em um backend e falhar/faltar em outro. Todo recurso precisa ou funcionar com semântica idêntica em todos os backends suportados, ou ser explicitamente removido/isolado fora da superfície 2.0.

| ID | Lacuna de Paridade (verificada na matriz 52 opcodes / 11 tipos) | Impacto | Esforço |
|---|---|---|---|
| **B1** | **Opcodes escalares/referência faltando no WASM Core (`wasm_core/backend.py:76-96` — hoje só 19/52 opcodes):** faltam `TMIN`/`TMAX` (`&`/`|` ternário balanceado!), `TADDR`/`TREFLOAD`/`TREFSTORE` (`&T`/`&mut T` escalar), local `&arr` → slice, `TCONST_STR`/`STRING`, e `TSLICE_NO_ALIAS`. | **Crítico** | `G` |
| **B2** | **Referências a agregados (`TAGGADDR`/`TAGGLOAD`/`TAGGFIELDADDR` — `&Record`) quebradas em 3 de 4 backends:** funcionam só no `ir_emulator`; falham no `emulator.py`, no `x86_64/emitter.py:4610` (`NativeBackendError`) e no `wasm_core`. | **Crítico** | `M` |
| **B3** | **Emulador de assembly (`s3 run` / `emulator.py` — 22/52 opcodes):** não suporta slices (`TSLEN`/`TSLOAD`/`TSSTORE`), `&Record`, nem opcodes `TVEC_*` gerados em `-O1`; `main` com retorno multi-célula descarta células `1..N` (`emulator.py:517`); `s3 run` chama `Emulator` direto em vez de unificar com o pipeline. | **Crítico** | `M` |
| **B4** | **Divergências de tipos e `main` entre ELF, `.so` e WASM:** x86-64 ELF rejeita `main -> f64` (`x86_64/backend.py:124`) enquanto WASM aceita; WASM rejeita arrays `i64`/`f64` sem flag API-only `allow_i64_arrays=True` (ausente em `s3 build-wasm`); WASM crashea em constantes `f64` `NaN`/`Inf` (`json.dumps(..., allow_nan=False)` em `backend.py:7939`); `x86_64/toolchain.py:86` tem typo `.string_id` (crashing digest com `STRING`). | **Crítico** | `P` |
| **B5** | **Limites de execução e flags inconsistentes entre backends:** `ir_emulator` ignora silenciosamente `max_instructions` e `max_frames`; `s3 ffi-build` e `s3 build-wasm` ignoram `--max-frames` (`ffi.py:310` fixa 1024; `wasm_core` fixa 32 com teto 64); `.so` usa `__s3_instruction_count` global do processo (não reentrante/resetável entre chamadas sem reset explícito); `x86_64` `.so` passa `f64` em GPRs quando `result_width > 1` (`emitter.py:2332`). | **Alto** | `M` |
| **B6** | **Isolamento explícito de Extensões de Host (`bytes_*`, `text_*`, `*_vector_*`, `*_map_*`, `i64_set_*`, `resource_*`, `host_capability_grant`, `async`/`await`):** hoje rejeitados sem fronteira formal no WASM (`backend.py:1194`). Na 2.0, isolar e documentar explicitamente como **Extensões de Host** (com diagnóstico claro de contrato fora do Núcleo Portátil 2.0); o runtime linear-memory em WASM fica agendado para a **v2.1**. | **Alto** | `M` |
| **B7** | **Round-trip `.s3asm` incompleto (`assembly.py:446,600`):** parser textual de `.s3asm` não consegue ler `TSLICE_NO_ALIAS`, `TVEC_*` (23 opcodes) nem tipos `F64X2`/`F64X4`/`VECTOR` — impede serializar/reler assembly `-O1` de forma determinística. | **Médio** | `P` |
| **B8** | **Decisão de escopo sobre `foreign fn` e `async` no WASM:** `foreign fn` hoje funciona só em x86-64 (WASM é zero-imports) — na 2.0, mapear `foreign fn` para imports explícitos de módulo WASM (ou definir contrato claro de host-FFI) e remover o hack de deleção de tokens de `async` (ou promover apenas o que tem paridade real). | **Médio** | `G` |

---

### 3. Corretude, Fuzzing, Cobertura & CI (`tests/`, `.github/workflows/`)

| ID | Problema / Pendência (verificado) | Impacto | Esforço |
|---|---|---|---|
| **C1** | **CI de PR cobre apenas 51 / 510 arquivos de teste:** `quick.yml` roda `-m "s3_fast or s3_contract"` (ignora `s3_native`, `s3_differential`, `test_v120`, `test_v130`, `test_ssa_per_pass_verification.py`, `test_qbe_oracle.py`, `labs/`). `tests.yml` (suíte completa) **nunca rodou** no `s3-language` (só `schedule`/`workflow_dispatch`) e seu job `native-x86-64` só roda 3 arquivos (deixa de fora `test_v130..v180`!). | **Crítico** | `M` |
| **C2** | **Ausência de fuzzer diferencial cross-backend (Emulador × x86-64 ELF × `.so` × WASM escalar × WASM SIMD × referência Python):** 0 usos de `hypothesis` ou gerador AST/IR com shrinking; testes diferenciais existentes cobrem apenas templates fixos. | **Crítico** | `M` |
| **C3** | **Cobertura de testes não medida (0% instrumentação):** nem `coverage`/`pytest-cov` nem threshold mínimo estão configurados em `pyproject.toml`, `tools/` ou CI. | **Alto** | `P` |
| **C4** | **Verificação SSA por passe desligada por padrão e pouco testada:** `test_ssa_per_pass_verification.py` tem só 3 testes triviais (`1 + 2`); precisa rodar sobre corpus rico + fuzzer. | **Alto** | `P` |
| **C5** | **Falhas silenciosas de governança nos workflows:** `release-candidate.yml` imprime `byte_identical=` sem dar `assert`; `publish-pypi.yml` não tem `if: github.event_name == 'release'` no job de upload; `tests.yml` puxa `git://c9x.me/qbe.git` sem criptografia (SPOF externo); `m138-docker.yml` não usa `setup-python`. | **Alto** | `P` |

---

### 4. Desempenho (Metodologia Honesta — vs Versão Anterior + Baseline Forte)

| ID | Otimização / Benchmark (com base no código real) | Impacto | Esforço |
|---|---|---|---|
| **P1** | **Baseline C forte real com intrínsecos (`<immintrin.h>` AVX2/AVX-512 VNNI):** hoje **0/23** arquivos `.c` usam intrínsecos SIMD; `bitnet_block_ref_opt.c` ainda extrai 1 trit por deslocamento (`p0 >>= 2`). Criar `bitnet_block_ref_simd.c` (AVX2 `vpmaddubsw` + AVX-512 VNNI `vpdpbusd` + FMA3) como **teto real de hardware** para medir a eficiência real do compilador S3 (ex.: `85%–100%` do teto C-intrínsecos). | **Crítico** | `M` |
| **P2** | **WASM Relaxed SIMD (`i32x4.relaxed_dot_i8x16_i7x16_add_s` `0xFD 0x113` + `f64x2.relaxed_madd` `0xFD 0x10D`) com fallback automático para `v128`:** bit-exato para pesos 2-bit `{0,1,2,3} ⊂ i7x16`, dobra trits/operação (16 vs 8), abaixa para VNNI/`sdot` no V8; despachado via flag `--wasm-relaxed-simd` + `WebAssembly.validate(probe)` no host JS com fallback `v128` garantido. | **Alto** | `M` |
| **P3** | **Reduzir custo da fronteira JS↔WASM:** hoje cada token cruza JS↔WASM 2× com **30 conversões `BigInt`** + alocação de `Float64Array` (`bench_lm_v150.mjs:214`, `bitnet.html:333`). Adicionar loop de decodificação multi-token dentro do `.wasm` (`bitnet_lm_decode_greedy`) e wrapper de lote no MatVec/FFN, medindo o ganho contra `v1.8.0` no mesmo trabalho. | **Alto** | `P` |
| **P4** | **Cache blocking / tiling L1–L2 no nativo para `> 2048²` (`4096²`, `8192²`) sem piorar `1024²`/`2048²`:** hoje `ternary_simd.py:1933` e `bitnet_avx512_v180.py:8` têm teto fixo `W <= 512` (`16.384` colunas) por alocar todo `x` deinterleaved na pilha (`33 KB`) e sem K-tiling/prefetch; `emit_f64_matvec_kernel` estoura L1d em `cols >= 4096`. Implementar K-tiling com buffer fixo L1 (`K_tile = 256–512` words) só ativado para `W > tile` (zero overhead em `1024²`/`2048²`!) e testar `prefetcht0` medido. | **Alto** | `M` |
| **P5** | **Benchmark ponta a ponta de um Bloco Transformer Completo (RMSNorm + Q/K/V + KV-Cache + Atenção Causal Multi-Head + `W_o` + Residual + FFN + Residual):** hoje só existe benchmark C para FFN isolado; implementar referência C forte equivalente para o bloco completo (incluindo atenção/softmax/KV-cache) + campanha S3 nativo × S3 WASM × C forte com script e JSON commitados. | **Alto** | `M` |

---

### 5. Reprodutibilidade & Ecossistema Externo (`S3-Benchmarks`)

| ID | Pendência (verificada) | Impacto | Esforço |
|---|---|---|---|
| **R1** | **Tornar `tok/s` do LM 100% reproduzível no repositório:** hoje os pesos `S3BN` não estão no repo e falta `bitnet_lm_py.py`; `train_bitnet_s3_lm.py` (420 steps = `166,8 s`) gera `s3_mini_2L_d128` (`195 KB`) ou um modelo compacto `2L d64` (`61 KB`). Entregar: (a) gerador/pesos determinísticos de exemplo commitados (ou modo `--quick-train` + checksum verificado) + (b) `campaign_lm_repro.py` com JSON commitado e paridade conferida contra referência C e Python. | **Alto** | `P` |
| **R2** | **Atualizar `SamDevlab/S3-Benchmarks` para `SamDevlab/s3-language`:** `.github/workflows/tests.yml` ainda baixa `SamDevlab/S3` no commit antigo `85541b78...` (nov/2026) e `README.md` está congelado em `2026-11-25`. Abrir PR no `S3-Benchmarks` apontando para `SamDevlab/s3-language`, validando JSMN ponta a ponta e adicionando o benchmark BitNet honesto com baseline forte. | **Alto** | `P` |

---

### 6. Acabamento, Empacotamento, Playground & Documentação para 2.0

| ID | Pendência (verificada) | Impacto | Esforço |
|---|---|---|---|
| **A1** | **Corrigir contradições de docs e superfícies `v1.8.0`:** `tools/playground/docs.html` tem cabeçalhos `v1.8.0` mas tabelas e manchetes `v1.7.0` com baselines fracas (`JS BigInt`, C ingênuo); `README.md` anuncia release/PyPI `1.8.0` antes de existir e sua seção de evolução para em `v1.4.0`; `labs/README.md` omite `labs/ternary_inference`; `labs/ternary_inference/README.md` omite arquivos `v1.7`/`v1.8`; `docs/releasing-pypi.md` ainda documenta `twine` manual antigo. | **Alto** | `P` |
| **A2** | **Recuperar o orçamento do slim wheel (`< 235 KB`) sem afrouxar teste:** o wheel slim está em `249.434 B` (`10,6 KB` abaixo do teto `260 KB` afrouxado na v1.7), mas empacota ~`20 KB` comprimidos de módulos inutilizados no navegador (`async_language.py`, `async_ir.py`, `dynamic.py`). Excluí-los em `tools/playground/build.py` devolve o wheel para `< 235 KB`, permitindo re-apertar o teste de tamanho e documentar o orçamento exato. | **Alto** | `P` |
| **A3** | **Polimento de CLI e versão única como fonte de verdade:** corrigir fallback hardcoded `"1.5.0"` em `bootstrap/s3/cli.py:73` (e checar em `test_release_version_surfaces.py`); remover manchete `JS BigInt` em `s3 demo-bitnet` (`_demo_bitnet.py:250-261`); incluir `wasm32`/SIMD/Node em `s3 targets` e `s3 doctor`; unificar `--diagnostic-format json` em `build-wasm` e `--max-frames` em `ffi-build`/`build-wasm`. | **Alto** | `P` |
| **A4** | **Build reprodutível do Playground (`tools/playground/build.py`) + `s3-playground`:** `build.py` ainda não gera `dist/bitnet_transformer_lm.wasm` nem os pesos de exemplo (`bitnet.html` quebra localmente sem cópia manual); `tools/playground/README.md` está parado na `1.0.1 (protótipo)`. Unificar build de 1 comando para `index.html`, `bitnet.html` e `docs.html`. | **Médio** | `P` |
| **A5** | **Documentação de referência 2.0 + `CHANGELOG.md` + release notes `1.0.1 → 2.0.0`:** criar `CHANGELOG.md` na raiz, consolidar Especificação da Linguagem S3 2.0 (tipos, IEEE-754/NaN, traps, referências, módulos, ABI nativa e WASM) e fechar contrato de versionamento (`IR 2.0` / `S3ASM 2.0` ou compatibilidade explícita `0.6.x → 2.0`). | **Médio** | `M` |

---

## Ordem Proposta das Fases (1 PR por Fase · Sequencial)

> Cada fase só inicia após o merge e CI verde da anterior. **Nenhuma tag, release ou publicação PyPI é feita sem seu ok explícito.**

```mermaid
flowchart LR
    P0["Fase 0: Merge PR #5 + tests.yml"] --> P1["Fase 1: CI, Cobertura, Slim <235KB, ROADMAP & S3-Benchmarks"]
    P1 --> P2["Fase 2: Frontend, IEEE-754, Diagnósticos & Fuzzer Mínimo"]
    P2 --> P3["Fase 3: Paridade 100% Núcleo Portátil + Isolamento Host Ext."]
    P3 --> P4["Fase 4: Fuzzer Diferencial Expandido & Piso de Cobertura"]
    P4 --> P5["Fase 5: Performance 1.9 (C Intrínsecos, Relaxed SIMD, Tiling, Transformer)"]
    P5 --> P6["Fase 6: Reprodutibilidade LM & Build Unificado Playground"]
    P6 --> P7["Fase 7: Acabamento, Spec 2.0 & Candidato 2.0.0"]
```

### Fase 0 — Fechamento da `v1.8.0` (pré-requisito imediato)
- **Escopo:** squash-merge do PR #5 (`8ba3b49`, com fix `AVX512VL` validado em WSL + 4/4 checks verdes) na `main` do `s3-language` **sem tag e sem PyPI**; disparar `tests.yml` completo via `workflow_dispatch` para obter a linha de base real da suíte inteira.
- **Critério de Pronto:** PR #5 mesclado na `main`; log completo do `tests.yml` coletado (eventuais falhas pré-existentes catalogadas para a Fase 1).

### Fase 1 — Governança de CI, Cobertura, Slim Wheel `< 235 KB`, `docs/ROADMAP_2.0.md` & `S3-Benchmarks` (`C1`, `C3`, `C5`, `A2`, `R2`)
- **PR 1A (`SamDevlab/s3-language`):**
  - Commitar `docs/ROADMAP_2.0.md`.
  - Recuperar o orçamento do **slim wheel para `< 235 KB`** excluindo módulos inutilizados no navegador (`async_language.py`, `async_ir.py`, `dynamic.py`) em `tools/playground/build.py` e **re-apertando `test_v105` e `test_v110` de `< 260_000` para `< 235_000`** (sem afrouxar nenhum teste).
  - Ativar cobertura real (`coverage`/`pytest-cov`) com relatório por módulo em `bootstrap/s3/`; fazer os testes nativos SIMD (`test_v130..v180`) e `test_ssa_per_pass_verification` / `test_differential_correctness_matrix` rodarem em PR no CI; corrigir `release-candidate.yml` (assert real de `byte_identical`), `publish-pypi.yml` (`if: github.event_name == 'release'`), e estabilizar quaisquer falhas encontradas no `tests.yml` da Fase 0.
- **PR 1B (`SamDevlab/S3-Benchmarks`):** atualizar workflow e `README.md` de `SamDevlab/S3@85541b7` para `SamDevlab/s3-language` (`main` pós-PR #5), rodando `tools/runner.py --verify-only` e `--full` no CI.
- **Critério de Pronto:** PRs 1A e 1B mesclados; slim wheel `< 235 KB` determinístico (`226.370 B` / `221,1 KB`) com `test_v105`/`test_v110` re-apertados; `tests.yml` completo 100% verde no CI (com `timeout-minutes` em todos os jobs e `--timeout` em todos os `pytest`, eliminando o deadlock de `os.fork()` em workers multi-thread); baseline de cobertura de `bootstrap/s3/` medida (`61%` no núcleo `s3_fast or s3_contract`, `30.113 / 49.260` linhas); `S3-Benchmarks` CI verde sobre `s3-language`.

### Fase 2 — Endurecimento da Linguagem, IEEE-754, Diagnósticos & Fuzzer Diferencial Mínimo (`L1`–`L8`, `C2-min`)
- **Escopo (PR focado em frontend/semântica + fuzzer mínimo; regra TDD RED→GREEN para cada item):**
  - Fix IEEE-754 `-0.0` em `_simplify_binary_expression`, paridade `NaN` em `TCMP` (x86-64 `ucomisd` `jp`) e `f64_min`/`f64_max` (semântica unificada idêntica nos 4 backends).
  - Corrigir todos os crashes comprovados na `main` (`p.x += 1`, `e1 == e2` com payload, `TokenKind.IDENT`, compound assign em record/enum, `s[i] += 1`).
  - Corrigir `len(arr_365)`, passo dinâmico negativo/`0` em `for`, mutabilidade `&mut` em arrays/parâmetros, conflito de alias `&mut`, lookahead `<`/`>` no parser, simetria `0 < x` / `-1 + x`, literal `I64_MIN`, operador `%`, `text_i64_map`, `sqrt` não-dinâmico e `f64_trunc_i64` trapping em `builtin_effects.py`.
  - Corrigir `foreign fn` e rewriter em `module_compilation.py`; preencher `end_line`/`end_column` + códigos estruturados nos diagnósticos e capturar `NumericError` no emulador.
  - **Fuzzer diferencial mínimo (`tests/test_differential_fuzzer_v2.py`):** gerador determinístico inicial (~50 programas cobrindo aritmética `trit`/`tryte`/`i64`/`f64`, bordas `-0.0`/`NaN`/`±364`, controle de fluxo e loops simples) comparando O0 × O1 × Emulador × x86-64 × WASM.
- **Critério de Pronto:** cada bug comprovado em RED antes da correção (itens que não falharem na `main` removidos do roadmap); 0 crashes conhecidos; fuzzer diferencial mínimo passando no CI e no WSL; nenhum teste existente enfraquecido.

### Fase 3 — Paridade 100% do Núcleo Portátil 2.0 & Isolamento das Extensões de Host (`B1`–`B8`)
- **Escopo (2 PRs limpos: 3A Core/Emulador/x86-64 e 3B WASM Núcleo Portátil + Isolamento Host Extensions):**
  - **3A:** implementar `&Record` (`TAGGADDR`/`TAGGLOAD`/`TAGGFIELDADDR`) em x86-64 e `emulator.py`; adicionar slices (`TSLEN`/`TSLOAD`/`TSSTORE`) e `main` multi-célula no `emulator.py` (unificando `s3 run`); permitir `main -> f64` no x86-64 ELF; corrigir `.string_id` em `toolchain.py:86`, `sret` + `f64` ABI em `emitter.py:2332`, `--max-frames` em `ffi-build`/`build-wasm`, limites no `ir_emulator`, e round-trip completo de `.s3asm` (`TSLICE_NO_ALIAS` + `TVEC_*`).
  - **3B:** fechar 100% de paridade do **Núcleo Portátil 2.0** no WASM Core (`TMIN`/`TMAX`, `TADDR`/`TREFLOAD`/`TREFSTORE`, local `&arr` → slice, `TCONST_STR`/`STRING`, `TSLICE_NO_ALIAS`, arrays `i64`/`f64` habilitados por padrão na CLI, constantes `NaN`/`Inf` sem crash JSON); isolar formalmente coleções de host (`bytes_*`, `text_*`, `*_vector_*`, `*_map_*`, `i64_set_*`, `resource_*`, `host_capability_grant`) e `async`/`await` como **Extensões de Host** com diagnóstico explícito (runtime linear-memory WASM adiado para **v2.1**).
- **Critério de Pronto:** matriz de paridade automatizada (`tests/test_backend_parity_matrix.py`) provando **100% de paridade** (mesmo resultado e mesmos traps) entre IR Emulator, Asm Emulator, x86-64 ELF, x86-64 `.so` e WASM Core para TODA operação do Núcleo Portátil 2.0; Extensões de Host isoladas e diagnosticadas de forma explícita; CI + `tests.yml` verdes.

### Fase 4 — Fuzzing Diferencial Expandido & Piso de Cobertura (`C2`, `C4`)
- **Escopo (PR dedicado de corretude):**
  - Expandir o fuzzer diferencial da Fase 2 com *shrinking* automático de contraejemplos, cobertura de slices, arrays, records, enums, loops vetorizáveis, `f64` extremo e BitNet 2-bit, executando `O0` vs `O1` (`verify_each_pass=True`), Emulador vs x86-64 ELF vs `.so` vs WASM escalar vs WASM SIMD vs oráculo Python.
  - Rodar seed-corpus rápido no PR CI (`quick.yml`) e campanha estendida (`>= 500` programas) no `tests.yml`; travar piso mínimo de cobertura em `bootstrap/s3/`.
- **Critério de Pronto:** 0 divergências em `>= 500` programas aleatórios + contraejemplos salvos como regressões permanentes; cobertura medida e enforçada no CI; `tests.yml` 100% verde.

### Fase 5 — Campanha de Desempenho `v1.9.0` (Metodologia Honesta + Teto C Intrínsecos) (`P1`–`P5`)
- **Escopo (PRs fatiados ou PR único de performance com evidência completa):**
  1. **Teto C forte real (`bitnet_block_ref_simd.c`):** implementação com `<immintrin.h>` (AVX2 `vpmaddubsw` / AVX-512 VNNI `vpdpbusd` + FMA3) para medir % real do teto de hardware.
  2. **WASM Relaxed SIMD (`--wasm-relaxed-simd`) + fallback `v128`:** implementar `i32x4.relaxed_dot_i8x16_i7x16_add_s` (e `f64x2.relaxed_madd` opcional) com detecção JS `WebAssembly.validate()` e fallback automático `v128`.
  3. **Redução da fronteira JS↔WASM:** loop multi-token dentro do `.wasm` (`bitnet_lm_decode_greedy`) e batching no MatVec/FFN.
  4. **Cache blocking/tiling L1–L2 nativo (`> 2048²`):** K-tiling com buffer fixo L1 removendo teto `W <= 512` em AVX2, AVX-512 e `f64` MatVec, comprovando **>= 1,00× (zero regressão)** em `1024²`/`2048²` e ganho mensurável em `4096²`/`8192²`.
  5. **Benchmark de Bloco Transformer Completo ponta a ponta:** RMSNorm + Q/K/V + KV-Cache + MHA + `W_o` + residual + FFN + residual em S3 nativo × S3 WASM × C forte equivalente.
- **Critério de Pronto:** `campaign_v190.py` + `evidence/campaign_v190.json` + `RELATORIO_V190.md` commitados com medianas (21 amostras, 5 warmups, `taskset -c 0`), IC 95%, flags CPU, comparação direta `v1.9.0 vs v1.8.0` no mesmo trabalho e vs `bitnet_block_ref_simd.c` (teto) + `bitnet_block_ref_opt.c`; experimentos que regredirem revertidos e registrados; CI + WSL nativo verdes.

### Fase 6 — Reprodutibilidade do LM & Build Unificado do Playground (`R1`, `A4`)
- **Escopo (PR dedicado):**
  - Commitar pesos de exemplo compactos e determinísticos (`2L d64` `~61 KB` ou script determinístico rápido + `bitnet_lm_py.py`) + `campaign_lm_repro.py` + `evidence/campaign_lm_repro.json` para que `tok/s` do LM seja 100% reproduzível com 1 comando a partir do repo.
  - Fazer `tools/playground/build.py` construir também `dist/bitnet_transformer_lm.wasm` e os pesos de exemplo localmente, atualizar `tools/playground/docs.html` (removendo todas as manchetes `v1.7.0`/fracas) e `tools/playground/README.md`.
- **Critério de Pronto:** `bitnet.html` funciona 100% a partir de `python tools/playground/build.py --slim`; `campaign_lm_repro.py` reproduz `tok/s` com paridade verificada e JSON commitado; slim wheel continua `< 235 KB`; CI verde.

### Fase 7 — Acabamento, Spec 2.0, `CHANGELOG.md` & Candidato `v2.0.0` (`A1`, `A3`, `A5`, `L9`)
- **Escopo (PR final de preparação `v2.0.0` — sem tag nem PyPI até aprovação):**
  - Corrigir `cli.py:73` (versão única derivada de `pyproject.toml`/metadata, testada em `test_release_version_surfaces.py`), `s3 demo-bitnet` (baseline justa: JS `Number` + WASM escalar, rotulando/omitindo `BigInt`), `s3 targets` / `s3 doctor` (reportando Linux x86-64, WASM/SIMD, flags CPU e Node), e JSON diagnostic uniforme em todos os subcomandos.
  - Criar `CHANGELOG.md` (`v1.0.0 → v2.0.0`), Especificação da Linguagem S3 2.0 (`docs/spec/S3_2.0_SPEC.md`, documentando claramente Núcleo Portátil 2.0 vs Extensões de Host e roadmap `v2.1` para WASM linear-memory), atualizar `README.md`, `labs/README.md`, `labs/ternary_inference/README.md`, `docs/releasing-pypi.md` (OIDC) e `docs/releases/2.0.0.md`.
- **Critério de Pronto:** 0 links quebrados, 0 versões divergentes, `tests.yml` completo + matriz Python 3.11/3.12/3.13 + x86-64 + ARM64 QBE + WSL nativo + Playground ao vivo 100% verdes; PR pronto para sua aprovação final de **merge, tag `v2.0.0`, GitHub Release e PyPI**.
