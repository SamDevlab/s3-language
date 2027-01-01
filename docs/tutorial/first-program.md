# Your first S3 program

This tutorial takes about 10 minutes. You install S3, run five small programs and see what the compiler does with
them. Each program is in [`examples/tutorial/`](../../examples/tutorial/), and a test
([`tests/test_tutorial_examples.py`](../../tests/test_tutorial_examples.py)) checks that every result on this page
still holds. The example names are in Portuguese; the code is the same in both versions.

Versão em português: [primeiro-programa.md](primeiro-programa.md).

## 1. Install

You need Python 3.11 or newer. The package is not on PyPI yet, so install it from the repository:

```bash
git clone https://github.com/SamDevlab/s3-language.git
cd S3
python -m venv .venv
source .venv/bin/activate        # PowerShell: .venv\Scripts\Activate.ps1
python -m pip install .
s3 doctor
```

`s3 doctor` shows your Python version and whether the machine has what the native backend needs (Linux x86-64 and a
C compiler). Without it, everything in this tutorial still works in the emulator.

## 2. The first program

S3 uses **balanced ternary**: each digit, a `trit`, is -1, 0 or 1. A `tryte` holds six trits, from -364 to 364.
Every program starts at `main`, and the value `main` returns is the result.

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

`s3 run` runs the program in the emulator. To build and run a native Linux x86-64 executable, use
`s3 run-native examples/tutorial/01-primeiro.s3`; the result is the same.

## 3. Functions

Functions declare the type of each parameter and of the result. Indentation marks the body, as in Python.

```s3
fn dobro(x: tryte) -> tryte:
    return x + x

fn soma(a: tryte, b: tryte) -> tryte:
    return a + b

fn main() -> tryte:
    return soma(dobro(10), 1)
```

`s3 run examples/tutorial/02-funcoes.s3` returns:

```text
program returned: 21
```

`dobro` ("double") uses `x + x` because `tryte` has no multiplication. To multiply, use `i64`, as in step 6.

## 4. Three-way comparison

Instead of `if`, S3 uses `match` with the `<=>` operator, which returns -1, 0 or 1. A single test tells you whether a
value is smaller, equal or larger, and the compiler makes you handle all three cases or use `else`.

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

`s3 run examples/tutorial/03-comparacao.s3` adds -1 + 0 + 1 + 1:

```text
program returned: 1
```

## 5. Loops

`while` repeats while the condition is true. Variables that change need `mut`.

```s3
fn main() -> tryte:
    mut i: tryte = 1
    mut total: tryte = 0
    while i <= 10:
        total = total + i
        i = i + 1
    return total
```

`s3 run examples/tutorial/04-lacos.s3` adds 1 through 10:

```text
program returned: 55
```

## 6. Arrays, recursion and `i64`

Arrays have a fixed size in their type. `i64` is a 64-bit integer with checked operations, and it supports
multiplication.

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

`s3 run examples/tutorial/05-arrays-recursao.s3` adds 1 + 2 + 3 + 120:

```text
program returned: 126
```

## 7. Conditionals with `if`, `elif` and `else`

In addition to `match`, `V0_6` syntax supports `if` / `elif` / `else` chains directly on boolean comparisons (`<`, `<=`, `==`, `!=`, `>`, `>=`):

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

`s3 run examples/tutorial/06-condicionais-if.s3` adds `-10 + 0 + 10 + 20`:

```text
program returned: 20
```

## 8. `for ... in a..b` loops and `and`, `or`, `not` logic

To iterate over an exclusive range without writing a manual `while` loop, use `for i in 0..6:` (or `for i: i64 in 0..n:` for `i64` counters). In conditions, `and` and `or` short-circuit and `not` negates a boolean `trit` result:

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

`s3 run examples/tutorial/07-for-e-logica.s3` adds `1 + 4 + 7 + 1 + 3`:

```text
program returned: 16
```

## 9. When a value does not fit

S3 never lets a number wrap around silently. Here `soma(300, 100)` would be 400, which does not fit in a `tryte`:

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

The program stops with an error that points at the line and column. When the overflow is written directly in the
code, as in `364 + 1`, the compiler rejects the program before it runs.

## 10. Inside the compiler

The same program goes through several stages, and you can look at each one:

```bash
s3 tokens  examples/tutorial/01-primeiro.s3    # tokens
s3 ir      examples/tutorial/01-primeiro.s3    # typed intermediate representation
s3 asm     examples/tutorial/01-primeiro.s3    # S3 assembly
s3 native-asm examples/tutorial/01-primeiro.s3 -o primeiro.s   # x86-64 assembly
```

The S3 assembly of the first program ends like this. The compiler has already computed `10 - 4` and just returns 6:

```text
    TCONST r0, 10 ; source=2:16:35
    TMOV   r1, r0 ; source=2:5:24
    TCONST r2, 4 ; source=3:16:53
    TMOV   r3, r2 ; source=3:5:42
    TCONST r4, 6 ; source=4:14:68
    TRET   r4 ; source=4:5:59
```

## Next steps

- The other programs in [`examples/`](../../examples/) and the grammar in [`spec/grammar.ebnf`](../../spec/grammar.ebnf).
- The project overview in the [README](../../README.md) and the current state in [docs/STATUS.md](../STATUS.md).
- Found a bug or something confusing? Open an issue in the repository.
