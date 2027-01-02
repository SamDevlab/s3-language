# S3

[![Tests](https://github.com/SamDevlab/s3-language/actions/workflows/tests.yml/badge.svg)](https://github.com/SamDevlab/s3-language/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/s3-bootstrap)](https://pypi.org/project/s3-bootstrap/)
[![Playground](https://img.shields.io/badge/Playground-Live%20WebAssembly-1f6f5b)](https://samdevlab.github.io/s3-playground/)
[![BitNet LLM](https://img.shields.io/badge/BitNet%20LLM-Live%20in%20Browser-0f766e)](https://samdevlab.github.io/s3-playground/bitnet.html)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**S3 é uma linguagem experimental de sistemas baseada em ternário balanceado (`{-1, 0, +1}`)**, criada para explorar semântica explícita, aritmética *checked*, verificação forte do pipeline, geração nativa **Linux x86-64 / AVX2** e compilação **WebAssembly SIMD (`v128`)** no navegador.

> **Release atual: S3 v1.7.0 ("Hardware Limit Edition")** — disponível no PyPI (`pip install s3-bootstrap && s3 demo-bitnet`), com [**Mini-LLM BitNet b1.58 gerando código S3 ao vivo no navegador (`33,4 KB .wasm`, 0 dispatchers, `9,76×` NumPy / `9,14×` JS, sem servidor)**](https://samdevlab.github.io/s3-playground/bitnet.html), **AVX2 `vpmaddubsw` até `25,0 Gtrits/s`**, **FMA3 `vfmadd231pd`** e [**Playground S3 (WASM SIMD `v128`)**](https://samdevlab.github.io/s3-playground/). O compilador de referência é escrito em Python; binários nativos ELF/`.so` e módulos `.wasm` gerados pelo S3 não dependem de Python para executar.

> Comece pelo [tutorial do primeiro programa](docs/tutorial/primeiro-programa.md) (10 minutos), pelos [docs e benchmarks ao vivo](https://samdevlab.github.io/s3-playground/docs.html) ou pelos relatórios completos em [RELATORIO_V170.md](labs/ternary_inference/RELATORIO_V170.md) e [RELATORIO_V160.md](labs/ternary_inference/RELATORIO_V160.md).

## In 60 seconds (English)

S3 is an experimental systems language built on **balanced ternary** (`{-1, 0, +1}`). Its reference compiler, written
in Python, compiles S3 through a lexer, typed IR, verifier, CFG/SSA and conservative optimizations, then runs it in an
emulator or emits **native Linux x86-64 ELF / `.so` (C-ABI + AVX2)** and **WebAssembly (`.wasm`)**. Integers never wrap
around silently: overflow, division by zero, and out-of-bounds slice accesses trap deterministically with source line
and column, or are rejected at compile time.

```bash
pip install s3-bootstrap
s3 demo-bitnet                                                            # compile + benchmark 2-bit BitNet WASM SIMD locally!
s3 run examples/tutorial/02-funcoes.s3                                    # program returned: 21
s3 build-wasm examples/tutorial/02-funcoes.s3 --wasm-simd                 # standalone .wasm (W3C SIMD v128)
s3 run-native examples/tutorial/02-funcoes.s3                             # native Linux x86-64 ELF
```

```s3
fn dobro(x: tryte) -> tryte:
    return x + x

fn soma(a: tryte, b: tryte) -> tryte:
    return a + b

fn main() -> tryte:
    return soma(dobro(10), 1)
```

Try the [**live BitNet b1.58 Mini-LLM in your browser**](https://samdevlab.github.io/s3-playground/bitnet.html) (a complete causal Transformer compiled from pure S3 into a **`33.4 KB` `.wasm`** binary with **0 dispatchers** and `80 KB` of real 2-bit packed weights, generating S3 code client-side with zero server!) or open the [**S3 Playground**](https://samdevlab.github.io/s3-playground/), [10-minute tutorial](docs/tutorial/first-program.md), and [v1.7.0 Hardware Limit report](labs/ternary_inference/RELATORIO_V170.md).

### Highlights in `v1.7.0` (measured, exact / 1-ULP parity)

Measured across paired 21-sample campaigns on AMD Ryzen 5 3400G Linux x86-64 (`OPENBLAS_NUM_THREADS=1`) / Node `v24.21.0` / NumPy 2.5.5 / GCC 13.3, with exact integer parity, `<= 2.31e-14` LM logit parity, `<= 8.88e-16` FFN parity vs NumPy, and all runtime traps & exact fuel preserved ([RELATORIO_V170.md](labs/ternary_inference/RELATORIO_V170.md), [RELATORIO_V160.md](labs/ternary_inference/RELATORIO_V160.md)):

| Workload / Target | Small (`2L d128` / `d512` / `1024²`) | Large (`4L d256` / `d1024` / `2048²`) | Reference comparison |
|---|---|---|---|
| **Causal BitNet b1.58 LM — x86-64 AVX2/FMA3** (`118.8 KB .so`) | **`0.169 ms` (`5,920 tok/s`)*** | **`0.551 ms` (`1,815 tok/s`)*** | **6.58×–7.68×** vs NumPy; **6.16×–14.33×** vs JS (`11.7K`/`2.3K tok/s` direct C-ABI) |
| **Causal BitNet b1.58 LM — WASM SIMD `v128`** (`33.4 KB .wasm`, 0 disp.) | **`0.114 ms` (`8,780 tok/s`)** | **`0.642 ms` (`1,557 tok/s`)** | **9.14×–12.29×** vs JS 2-bit; **6.59×–9.76×** vs NumPy (fused QKV/Gate+Up) |
| **BitNet FFN Block — x86-64 AVX2/FMA3** (`52.7 KB .so`, 6.3M trits) | **`0.275 ms` (`3,631 tok/s`)*** | **`0.586 ms` (`1,707 tok/s`)*** | **15.27×** vs GCC `-O3`; **6.46×** vs NumPy; **24.55×** vs JS (`6.55K`/`1.88K` C-ABI) |
| **Raw BitNet 2-bit MatVec — AVX2 `vpmaddubsw`** (direct C-ABI) | **`0.085`** / **`0.053 ms`** (`|x|<=127`) | **`0.311`** / **`0.168 ms`** (`|x|<=127`) | **12.4–25.0 Gtrits/s** single-core (0 repacking; **3.8×–7.0×** vs `v1.3.0`) |
| **WASM SIMD `v128` `trit×tryte` & 2-bit** (`9.1 KB .wasm`) | **`0.173`** / **`0.167 ms`** | **`0.607`** / **`0.843 ms`** | **88.5×–91.8×** vs JS `BigInt`; **44.8×** vs scalar WASM (2-bit `256 KB`) |

*Scope note:* these numbers apply to the measured kernels with explicit opt-in optimization flags (`--instruction-budget-mode loop-hybrid --selective-hp` for native, `--allow-packed-slices --wasm-simd` for WebAssembly SIMD). S3 remains an experimental language, not a general-purpose production replacement for C/Rust.

## Pipeline

```mermaid
flowchart LR
    A[Source S3] --> B[Lexer / Parser]
    B --> C[Semantic Analysis]
    C --> D[Typed IR]
    D --> E[Verifier]
    E --> F[CFG / SSA]
    F --> G[O0 / O1]
    G --> H[S3 Assembly]
    H --> I[Assembly Emulator]
    H --> J[Linux x86-64 / AVX2 Backend]
    H --> W[WebAssembly Core Backend]
    J --> K[Native ELF / .so]
    W --> M[Standalone .wasm]
```

## Estado estável

```text
GitHub release          v1.7.0
Python distribution     s3-bootstrap 1.7.0
PyPI                    https://pypi.org/project/s3-bootstrap/
Live Playground         https://samdevlab.github.io/s3-playground/
Live BitNet Mini-LLM    https://samdevlab.github.io/s3-playground/bitnet.html
Source syntax default   0.6
IR JSON                 0.6.0
S3 Assembly             0.6.0
Diagnostic schema       1.0.0
Reference compiler      Python
Primary native target   Linux x86-64 (ELF / C-ABI .so / AVX2)
WebAssembly target      wasm32 + W3C SIMD v128 (s3 build-wasm --wasm-simd)
Full self-hosting       Deferred research
```

A release `v1.0.0` foi congelada e certificada antes da publicação com um T4 full-lineage de `393/393`, além de matriz Python 3.11/3.12/3.13 e certificação Linux x86-64. Os detalhes ficam em [`docs/releases/1.0.0.md`](docs/releases/1.0.0.md) e nos relatórios de estabilização.

## Capacidades principais

- `trit` e `tryte` balanceados;
- `i64` checked e `f64` IEEE-754;
- funções, recursão, loops e `match`;
- arrays com bounds checking;
- records e enums nominais;
- módulos com imports/exports explícitos;
- referências tipadas `&T` e `&mut T`;
- IR tipada, CFG, dominância e SSA;
- verifier e serialização determinística;
- otimizações O1 conservadoras;
- S3 Assembly e emulador;
- backend Linux x86-64 / System V AMD64;
- differential testing e gates nativos.

## Princípios

1. **Correção antes de performance** — otimização não pode alterar comportamento observável.
2. **Semântica explícita** — operações importantes possuem contratos próprios.
3. **Evidência end-to-end** — capacidades são promovidas apenas quando frontend, IR, verifier e backends aplicáveis demonstram o mesmo contrato.
4. **Fail closed** — caminhos não certificados ou providers indisponíveis não devem virar sucesso implícito.

## Tipos numéricos

### `trit` e `tryte`

Os tipos ternários balanceados permanecem centrais à linguagem. Um `tryte` possui seis trits e representa valores de `-364` a `364`.

### `i64`

Inteiro assinado de 64 bits com operações checked. Overflow, divisão por zero e `INT64_MIN / -1` não fazem wrap silencioso.

### `f64`

Segue IEEE-754 binary64. No backend x86-64, operações floating-point usam SSE2/XMM dentro do contrato nativo certificado.

### Conversões explícitas

```text
to_i64(trit|tryte) -> i64
to_f64(trit|tryte|i64) -> f64
to_tryte(i64) -> tryte
```

Não existem casts referência ↔ inteiro.

## Referências e memória

S3 possui referências tipadas:

```text
&T
&mut T
```

O modelo evita null references, raw pointers, pointer arithmetic e casts referência ↔ inteiro. `&mut` representa capacidade de escrita sem prometer automaticamente o mesmo modelo de exclusividade/noalias de Rust.

## Exemplo

```s3
fn score(logp: f64, mw: f64, aromatic: f64, tpsa: f64) -> f64:
    return -3.0 + logp * -0.35 + (mw / 100.0) * -0.2 + aromatic * -0.4 + (tpsa / 50.0) * 0.15

fn main() -> trit:
    mut counter: i64 = 0
    while counter < 1000000:
        counter = counter + 1

    return (counter == 1000000) & (score(2.0, 300.0, 2.0, 50.0) < -4.54)
```

## Instalação

### Via PyPI (recomendado)

```bash
pip install s3-bootstrap
s3 --help
s3 run examples/tutorial/01-primeiro.s3
s3 build-wasm examples/tutorial/01-primeiro.s3 -o primeiro.wasm
```

### A partir do código-fonte

```bash
git clone https://github.com/SamDevlab/s3-language.git
cd s3-language
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install .
```

PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install .
```

Depois:

```bash
s3 --help
s3 check examples/first.s3
s3 run examples/first.s3
```

Para aprender a linguagem passo a passo, siga o [tutorial do primeiro programa](docs/tutorial/primeiro-programa.md).

Para desenvolvimento no `main`:

```bash
python -m pip install -e ".[dev]"
python -m pytest
python tools/golden_inspect.py check
```

## CLI

```bash
s3 targets
s3 doctor
s3 check examples/first.s3
s3 inspect examples/first.s3
s3 inspect examples/first.s3 --emit ir
s3 inspect examples/first.s3 --emit assembly
s3 tokens examples/static_array.s3
s3 ast examples/static_array.s3
s3 ir examples/static_array.s3
s3 verify-ir build/array.s3ir.json
s3 asm examples/first.s3 -O1
s3 run examples/static_array.s3
s3 build examples/first.s3 -o build/first
s3 run-native examples/first.s3 -O1
s3 build-wasm examples/tutorial/01-primeiro.s3 -o build/primeiro.wasm
s3 ffi-build labs/ternary_inference/ternary_matvec_packed.s3 -O1 --instruction-budget-mode loop-hybrid --selective-hp -o build/ternary.so
```

## Testes e certificação

Categorias principais:

```text
s3_fast
s3_contract
s3_differential
s3_native
s3_slow
s3_benchmark
```

A matriz do projeto cobre Python 3.11, 3.12 e 3.13, além de gates para SSA, diferencial determinístico, goldens, benchmark smoke e Linux x86-64 nativo.

Benchmarks são caracterização; **correção e equivalência são gates**.

## Backend nativo

O target nativo principal certificado é **Linux x86-64**. O backend gera GNU Assembly e usa `cc`, `gcc` ou `clang` para montar e linkar ELF.

```bash
s3 native-asm examples/first.s3 -o build/first.s
s3 build examples/first.s3 -o build/first
s3 run-native examples/first.s3
```

Outros targets só devem ser tratados como suportados quando houver evidência de execução correspondente.

A `main` inclui capacidades pós-v1.0.0 já integradas, entre elas a superfície
source-level `s3.v1.science`, workloads científicos determinísticos e
contabilidade nativa opcional. `PER_INSTRUCTION` continua sendo o modo padrão;
nenhuma hipótese de desempenho de uma branch ou campanha histórica deve ser
tratada como capacidade atual sem a revisão e a evidência correspondentes.

A separação entre o núcleo do compilador e os laboratórios já está integrada (veja [`labs/README.md`](labs/README.md)).

## Self-hosting

O repositório preserva componentes experimentais escritos em S3, mas **full compiler self-hosting está fora do caminho crítico**. Python continua sendo o compilador de referência e default.

A `main` pós-#313 também contém fatias S3-native limitadas: frontend derivado
de source e estrutura de programa, execução semântica delimitada, protocolos de
valores tipados/dados indexados, referências agregadas read-only no caminho de
compilação nativo e um workload RMSD executado no backend Linux x86-64. Essas
fatias são compiladas pelo compilador Python de referência; não constituem um
compilador S3 que compila a si próprio nem alteram o status de full self-hosting.

Uma futura retomada exige primeiro uma arquitetura genérica completa — `source -> lexer -> parser -> AST/HIR -> semantics -> IR -> verifier -> emitter -> compile_program` — e os gates de reentrada documentados em [`docs/selfhost/REENTRY_CRITERIA.md`](docs/selfhost/REENTRY_CRITERIA.md).

Veja também [`docs/selfhost/STATUS.md`](docs/selfhost/STATUS.md) e [`docs/selfhost/FUTURE_ARCHITECTURE.md`](docs/selfhost/FUTURE_ARCHITECTURE.md).

## Evolução pós-v1.0.0

Desde a base estável `v1.0.0`, o S3 evoluiu até a **`v1.4.0`** com ergonomia `V0_6` (`for`, `and`/`or`/`not`, operadores compostos), compilação **WebAssembly + W3C SIMD (`v128`)** de 1ª classe (`s3 build-wasm --wasm-simd` + Playground ao vivo), kernels SIMD **AVX2/SSE2**, inferência ternária **1.58-bit / BitNet 2-bit** e bloco **Transformer BitNet b1.58** ponta a ponta documentados em [`labs/ternary_inference/RELATORIO_V140.md`](labs/ternary_inference/RELATORIO_V140.md) e [`RELATORIO_V130.md`](labs/ternary_inference/RELATORIO_V130.md).

## Limitações atuais

S3 ainda é experimental e não deve ser apresentado como linguagem de produção geral.

Limitações relevantes:

- sem raw pointers, null ou pointer arithmetic;
- sem garbage collector;
- sem generics gerais;
- sem concorrência madura de linguagem;
- sem backend completo certificado para Windows, macOS ou ARM64;
- sem JIT;
- full self-hosting não concluído.

## Estrutura do repositório

```text
bootstrap/s3/    frontend, IR, verifier, Assembly, emuladores e backends
spec/            especificações e contratos normativos
docs/            milestones, decisões e documentação técnica
examples/        programas e fixtures oficiais
tests/           regressão, contratos, diferencial, nativo e benchmarks
selfhost/        pesquisa e componentes S3 escritos para diferencial/bootstrap
stdlib/          biblioteca padrão em evolução
```

## Documentação

- [Mini-LLM BitNet b1.58 ao vivo no navegador (`34 KB .wasm`)](https://samdevlab.github.io/s3-playground/bitnet.html) — geração de código S3 com KV-Cache + comparador ao vivo contra JS;
- [Playground ao vivo (WebAssembly)](https://samdevlab.github.io/s3-playground/) & [Docs e Benchmarks](https://samdevlab.github.io/s3-playground/docs.html) — rode S3, **Demo 1.58-bit** e **BitNet Block** direto no navegador;
- [`docs/tutorial/primeiro-programa.md`](docs/tutorial/primeiro-programa.md) — tutorial do primeiro programa, em 10 minutos ([English](docs/tutorial/first-program.md));
- [`labs/ternary_inference/RELATORIO_V150.md`](labs/ternary_inference/RELATORIO_V150.md) — campanha pareada `v1.5.0` (Transformer Causal BitNet b1.58 completo com KV-Cache);
- [`labs/ternary_inference/RELATORIO_V140.md`](labs/ternary_inference/RELATORIO_V140.md) — campanha pareada `v1.4.0` (WebAssembly SIMD `v128` e bloco Transformer BitNet b1.58);
- [`labs/ternary_inference/RELATORIO_V130.md`](labs/ternary_inference/RELATORIO_V130.md) — campanha pareada `v1.3.0` (nativo x86-64/AVX2, BitNet 2-bit e WebAssembly);
- [`docs/releases/1.0.0.md`](docs/releases/1.0.0.md) — baseline da linha estável `1.x`;
- [`docs/releasing-pypi.md`](docs/releasing-pypi.md) — build reproduzível e publicação no PyPI;
- [`labs/README.md`](labs/README.md) — laboratórios integrados e seus estados;
- [`tools/check.py`](tools/check.py) — verificação local de core e laboratórios;
- [`spec/`](spec/) — especificações normativas;
- [`docs/decisions/`](docs/decisions/) — decisões arquiteturais;
- [`docs/selfhost/STATUS.md`](docs/selfhost/STATUS.md) — política atual de self-hosting.

## Licença

Apache-2.0.
