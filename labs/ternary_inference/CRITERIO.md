# Critério pré-registrado — workload de inferência ternária 1.58-bit

Escrito em 2027-01-01, antes de qualquer medição. Este arquivo não é editado depois
que os números saem; correções vão numa seção "Desvios" no relatório, com motivo.

## Pergunta

O S3 compila um workload real de inferência ternária (produto matriz-vetor com pesos em
{-1, 0, +1}, como numa camada linear estilo BitNet b1.58) para dois destinos — biblioteca
nativa `.so` (C-ABI, x86-64) e módulo `.wasm` — com resultado idêntico às referências, e a
que custo frente a Python puro, NumPy, C `-O2`/`-O3` e (no destino wasm) JavaScript?

## Workload

- `y[r] = Σ_j W[r, j] · x[j]`, `W` com `rows × cols` pesos em {-1, 0, +1}, `x` com ativações
  inteiras em [-127, 127] (faixa int8 da quantização absmax do BitNet), `y` em i64.
- Distribuição dos pesos: sorteio uniforme em {-1, 0, +1} com semente fixa (≈1/3 de zeros).
- Tamanhos: 256×256, 1024×1024 e 2048×2048. Semente 1401.
- **Limitação declarada antes de medir:** os slices exportáveis do S3 são de i64/f64. Cada
  peso ocupa 8 bytes, contra ~0,2 byte num kernel BitNet real com pesos empacotados em 2
  bits. Nenhum número daqui vale como desempenho de inferência BitNet; vale como
  comparação entre compiladores no mesmo layout de memória.

## Implementações

| id | o que é |
|---|---|
| `s3_match` | S3, sem multiplicação: `match w <=> 0` soma, ignora ou subtrai `x[j]` |
| `s3_mul` | S3, `acc = acc + w * x[j]` |
| `c_o2`, `c_o3` | C, `acc += w[j] * x[j]` em int64, GCC com `-O2`/`-O3 -mavx2`, `restrict` |
| `numpy` | `W @ x` com arrays int64 (NumPy do venv `s3-core-py312`) |
| `python` | laço duplo em Python puro sobre listas (só 256×256 e 1024×1024) |
| `wasm_s3_match`, `wasm_s3_mul` | mesmas fontes S3 compiladas para `.wasm`, rodando no V8 via Node |
| `js` | mesmo laço em JavaScript puro sobre `BigInt64Array`, no mesmo processo Node |

Os destinos nativos são chamados via `ctypes`, uma chamada de matvec inteira por amostra.

## Medida e regra de decisão

- Correção é pré-condição: `y` de toda implementação tem de ser **igual, inteiro a inteiro**,
  ao `y` do Python puro (ou do NumPy onde o Python puro não roda), em todos os tamanhos, e
  também em três casos de borda: pesos todos zero, pesos todos +1 com `x = 127`, pesos todos
  -1 com `x = -127`. Uma divergência desclassifica a implementação daquele tamanho.
- Tempo: 5 aquecimentos, depois 31 amostras por implementação, ordem rotativa entre as
  implementações do mesmo destino. Reporto a mediana e o intervalo interquartil.
- Razão: `mediana(referência) / mediana(S3)`. Intervalo de 95% por bootstrap pareado das
  medianas (5000 réplicas, semente 1401).
- Alegação de "mais rápido que X" só quando o intervalo inteiro da razão fica acima de
  1,05; "mais lento" só quando fica abaixo de 0,95; no meio, "empate dentro de 5%". É a
  mesma materialidade de 5% das campanhas anteriores do repositório.
- Toda razão sai ao lado da linha de base (a mediana absoluta da referência).
- Nativo e wasm não são comparados entre si como se fossem a mesma pergunta; cada destino
  tem as suas referências.

## O que não entra

- Nenhum número de campanha anterior (incluindo o "5/5 AVX2 acima do GCC -O2" do v1.1.0)
  é usado aqui; esse benchmark mede uma chamada `ctypes` por amostra em vetores de 4096
  elementos, onde o custo da chamada pesa no tempo.
- Nada de publicação, PyPI ou anúncio.
