# S3 Verified Compute — Reprodução em Linux Limpo (`stencil5point`)

Este guia registra a verificação reproduzível do kernel científico **stencil 2D de 5 pontos** (difusão térmica inteira) em Linux x86-64: compilação nativa S3, biblioteca host ABI C (`libs3compute_host.so`), paridade bit-exata contra a referência C `-O2` e diagnósticos determinísticos de entrada inválida.

## Pré-requisitos (Linux x86-64)

- Linux x86-64 com `glibc`, Python 3.11+ e GCC.

## Comando único de reprodução

```bash
bash tools/repro_verified_stencil_linux.sh /tmp
```

O script cria um subdiretório exclusivo via `mktemp -d` dentro do diretório-base informado (sem remover arquivos já existentes no diretório do usuário) e executa:
1. Compilação de `examples/compute/stencil5point.s3` em pacote nativo V3 (`stencil5point/kernel.so` + `manifest.json` com hashes SHA-256).
2. Compilação da biblioteca host ABI C (`libs3compute_host.so`).
3. Compilação do executável `scientific_host_demo` linkado à referência C `-O2` (`examples/compute/scientific_stencil_reference.c`).
4. Execução isolada fora do repositório (`64×64`, 2 padrões × 10 gerações), conferindo todos os 4.096 valores por padrão contra C (`reference_parity=PASS`).
5. Conferência de dois diagnósticos determinísticos de entrada inválida:
   - dimensão inválida (`width=2`, `rc=2`, `invalid matrix dimensions`);
   - valor fora do domínio `[0, 255]` (`300`, rejeitado por `s3_compute_session_reset` com `S3_COMPUTE_ERR_ARGUMENT`, `rc=2`).

## Empacotamento wheel (`pyproject.toml`)

O wheel `s3-bootstrap` inclui `stdlib/s3/v1/*.s3` (incluindo `s3.v1.science`) e os fontes C/H/INC nativos de `bootstrap/s3` (`standalone_loader.c`, `compute_host.h`, `compute_host_api.inc`), permitindo compilar `libs3compute_host.so` diretamente a partir de `site-packages` em um ambiente virtual limpo fora do checkout.

## Estado do diagnóstico M0 (`S3#418`)

- **Paridade funcional:** reproduzida (`reference_parity=PASS`, 4.096/4.096 valores idênticos a C `-O2` em dois padrões de entrada).
- **Inspeção estática (`S3@88f0e85c`, WSL Ubuntu 24.04, GCC 13.3.0 `-O2`):** `s3_stencil_value` emite 111 instruções (com 20 pares `dec r15` + `js` = 40 instruções estáticas, 9 `jo` e 5 `jae/jb`) e é chamada via PLT a cada célula interior; `stencil5point_reference_step` em C `-O2` emite 67 instruções para o loop 2D completo.
- **Limitação metodológica preservada:** `kernel_ns` medido por `compute_host_api.inc` engloba também a validação dos valores de saída por geração; portanto, a parcela exata do tempo atribuível ao orçamento `r15` permanece em aberto. O diagnóstico de desempenho segue como `DIAGNOSTIC_CANDIDATE` em [S3 #418](https://github.com/SamDevlab/s3-language/issues/418), sem otimização especulativa promovida.
