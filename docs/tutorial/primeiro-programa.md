# Seu primeiro programa S3

Este tutorial leva uns 10 minutos. Você instala o S3, roda cinco programas pequenos e vê o que o compilador faz com
eles. Cada programa está em [`examples/tutorial/`](../../examples/tutorial/), e um teste
([`tests/test_tutorial_examples.py`](../../tests/test_tutorial_examples.py)) confere que todos os resultados desta
página continuam certos.

English version: [first-program.md](first-program.md).

## 1. Instalar

Você precisa de Python 3.11 ou mais novo. O pacote ainda não está no PyPI, então a instalação é pelo repositório:

```bash
git clone https://github.com/SamDevlab/s3-language.git
cd S3
python -m venv .venv
source .venv/bin/activate        # no PowerShell: .venv\Scripts\Activate.ps1
python -m pip install .
s3 doctor
```

`s3 doctor` mostra a versão do Python e se a máquina tem o que o backend nativo precisa (Linux x86-64 e um
compilador C). Sem isso, tudo deste tutorial ainda funciona no emulador.

## 2. O primeiro programa

O S3 usa **ternário balanceado**: cada dígito, um `trit`, vale -1, 0 ou 1. Um `tryte` tem seis trits e guarda
valores de -364 a 364. Todo programa começa em `main`, e o valor que `main` devolve é o resultado.

```s3
fn main() -> tryte:
    a: tryte = 10
    b: tryte = 4
    return a - b
```

```bash
s3 run examples/tutorial/01-primeiro.s3
```

```text
program returned: 6
```

`s3 run` executa o programa no emulador. Para gerar e rodar um executável nativo Linux x86-64, use
`s3 run-native examples/tutorial/01-primeiro.s3`; o resultado é o mesmo.

## 3. Funções

Funções declaram o tipo de cada parâmetro e do retorno. O corpo é marcado pela indentação, como em Python.

```s3
fn dobro(x: tryte) -> tryte:
    return x + x

fn soma(a: tryte, b: tryte) -> tryte:
    return a + b

fn main() -> tryte:
    return soma(dobro(10), 1)
```

`s3 run examples/tutorial/02-funcoes.s3` devolve:

```text
program returned: 21
```

`dobro` usa `x + x` porque o `tryte` não tem multiplicação. Para multiplicar, use `i64`, como no passo 6.

## 4. A comparação de três vias

Em vez de `if`, o S3 usa `match` com o operador `<=>`, que devolve -1, 0 ou 1. Um único teste já diz se o valor é
menor, igual ou maior, e o compilador exige que você trate os três casos ou use `else`.

```s3
fn compara(a: tryte, b: tryte) -> tryte:
    match a <=> b:
        -1:
            return -1

        0:
            return 0

        1:
            return 1

fn main() -> tryte:
    mut placar: tryte = 0
    placar = placar + compara(3, 7)
    placar = placar + compara(7, 7)
    placar = placar + compara(9, 2)
    placar = placar + compara(5, 1)
    return placar
```

`s3 run examples/tutorial/03-comparacao.s3` soma -1 + 0 + 1 + 1:

```text
program returned: 1
```

## 5. Laços

`while` repete enquanto a condição for verdadeira. Variáveis que mudam precisam de `mut`.

```s3
fn main() -> tryte:
    mut i: tryte = 1
    mut total: tryte = 0
    while i <= 10:
        total = total + i
        i = i + 1
    return total
```

`s3 run examples/tutorial/04-lacos.s3` soma de 1 a 10:

```text
program returned: 55
```

## 6. Arrays, recursão e `i64`

Arrays têm tamanho fixo no tipo. `i64` é um inteiro de 64 bits com operações verificadas, e aceita multiplicação.

```s3
fn fatorial(n: i64) -> i64:
    match n <=> 1:
        1:
            return n * fatorial(n - 1)

        else:
            return 1

fn main() -> i64:
    mut valores: i64[4] = [1, 2, 3, 4]
    valores[3] = fatorial(5)
    return valores[0] + valores[1] + valores[2] + valores[3]
```

`s3 run examples/tutorial/05-arrays-recursao.s3` soma 1 + 2 + 3 + 120:

```text
program returned: 126
```

## 7. Condicionais com `if`, `elif` e `else`

Além de `match`, a sintaxe `V0_6` aceita cadeias `if` / `elif` / `else` diretamente sobre comparações booleanas (`<`, `<=`, `==`, `!=`, `>`, `>=`):

```s3
fn classificar(x: tryte) -> tryte:
    if x < 0:
        return -10
    elif x == 0:
        return 0
    elif x < 10:
        return 10
    else:
        return 20

fn main() -> tryte:
    return classificar(-3) + classificar(0) + classificar(5) + classificar(42)
```

`s3 run examples/tutorial/06-condicionais-if.s3` soma `-10 + 0 + 10 + 20`:

```text
program returned: 20
```

## 8. Laços `for ... in a..b` e lógica `and`, `or`, `not`

Para percorrer intervalos sem escrever `while` manual, use `for i in 0..6:` (ou `for i: i64 in 0..n:` para contadores `i64`). Nas condições, `and` e `or` têm avaliação em curto-circuito e `not` inverte o resultado lógico:

```s3
fn main() -> tryte:
    valores: tryte[6] = [-5, 4, 12, 7, 20, 3]
    mut soma: tryte = 0
    for i in 0..6:
        v: tryte = valores[i]
        if v > 0 and v <= 10:
            soma = soma + v
        elif not (v <= 15) or v == -5:
            soma = soma + 1
    return soma
```

`s3 run examples/tutorial/07-for-e-logica.s3` soma `1 + 4 + 7 + 1 + 3`:

```text
program returned: 16
```

## 9. O que acontece quando um valor não cabe

O S3 nunca deixa um número "dar a volta" em silêncio. Aqui `soma(300, 100)` daria 400, que não cabe num `tryte`:

```s3
fn soma(a: tryte, b: tryte) -> tryte:
    return a + b

fn main() -> tryte:
    return soma(300, 100)
```

```bash
s3 run examples/tutorial/overflow.s3
```

```text
error: function 'soma', block 'entry', TADD, source 2:14: tryte overflow: 300 + 100 = 400
```

O programa para com um erro que aponta a linha e a coluna. Quando o estouro aparece direto no código, como
`364 + 1`, o compilador recusa o programa antes mesmo de rodar.

## 10. Por dentro do compilador

O mesmo programa passa por várias etapas, e você pode ver cada uma:

```bash
s3 tokens  examples/tutorial/01-primeiro.s3    # palavras do código
s3 ir      examples/tutorial/01-primeiro.s3    # representação intermediária tipada
s3 asm     examples/tutorial/01-primeiro.s3    # assembly do S3
s3 native-asm examples/tutorial/01-primeiro.s3 -o primeiro.s   # assembly x86-64
```

O assembly do S3 do primeiro programa termina assim. O compilador já calculou `10 - 4` e só devolve 6:

```text
    TCONST r0, 10 ; source=2:16:35
    TMOV   r1, r0 ; source=2:5:24
    TCONST r2, 4 ; source=3:16:53
    TMOV   r3, r2 ; source=3:5:42
    TCONST r4, 6 ; source=4:14:68
    TRET   r4 ; source=4:5:59
```

## Próximos passos

- Os outros exemplos em [`examples/`](../../examples/) e a gramática em [`spec/grammar.ebnf`](../../spec/grammar.ebnf).
- A visão geral do projeto no [README](../../README.md) e o estado atual em [docs/STATUS.md](../STATUS.md).
- Encontrou um erro ou algo confuso? Abra uma issue no repositório.
