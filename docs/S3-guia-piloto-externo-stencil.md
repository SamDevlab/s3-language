# Guia do Piloto Externo — S3 Verified Compute (`stencil5point`)

Este guia é autocontido para uma pessoa externa reproduzir o kernel **stencil 2D de 5 pontos** do S3 em **Linux x86-64 limpo**, conferir a saída bit a bit contra a referência independente em C `-O2` e avaliar os diagnósticos de entrada inválida.

> **Acesso ao repositório:** o repositório `SamDevlab/S3` é privado; confirme acesso de leitura antes de iniciar.

## Pré-requisitos

- Linux x86-64 (`glibc`)
- `git`, `python3` (3.11+) com `venv`/`pip`, e `gcc`

## Passo a passo (em um diretório vazio)

### 1. Clonar na revisão fixada

```bash
WORK="$(mktemp -d /tmp/s3-piloto-XXXXXX)"
cd "$WORK"
git clone https://github.com/SamDevlab/s3-language.git
cd S3
git fetch origin feat/verified-compute-stencil-v1
git checkout 54c08c0aba4758304aac0519e4bc38d8e7d7f154
```

*(Após o merge da PR #434, use o commit correspondente na `main`.)*

### 2. Executar o fluxo completo fora do repositório

```bash
bash tools/repro_verified_stencil_linux.sh "$WORK"
```

Saída esperada:
- `reference_parity=PASS` (4.096 valores finais idênticos a C `-O2` em cada um dos dois padrões de entrada `64×64`, após 10 gerações por padrão).
- `INVALID_DIM_DIAGNOSTIC rc=2 msg='invalid matrix dimensions'`
- `INVALID_DOMAIN_DIAGNOSTIC rc=2 msg='input contains a value outside the kernel state domain'`
- `VERIFIED_COMPUTE_STENCIL_LINUX_REPRO=PASS`

### 3. Validar instalação limpa via wheel (`site-packages`)

```bash
python3 -m venv "$WORK/venv"
"$WORK/venv/bin/pip" install --no-deps "$WORK/S3"
cd "$WORK"
"$WORK/venv/bin/python" -c 'from bootstrap.s3.stdlib import standard_library_sources; print(sorted(standard_library_sources().keys()))'
```

Saída esperada: lista com os 7 módulos `stdlib/s3/v1/*.s3`, incluindo `s3/v1/science.s3`.

---

## Registro do piloto (para encerrar o `KB-0036`)

Anote e devolva apenas estes 5 itens:
1. **Ambiente:** distribuição Linux, `python3 --version`, `gcc --version | head -n 1`.
2. **Até onde chegou sem ajuda:** (ex.: clonou, rodou o script, instalou o wheel, concluiu tudo).
3. **Primeiro ponto em que precisou de ajuda** *(mesmo que depois tenha conseguido concluir)*: qual passo, mensagem de erro ou dúvida.
4. **Interpretação dos dois diagnósticos de entrada inválida:** ficou claro o motivo do erro para largura `2` e valor `300`?
5. **Uso futuro:** você usaria esse fluxo para validar um kernel numérico próprio? O que mais pesou (instalação, documentação ou desempenho)?
