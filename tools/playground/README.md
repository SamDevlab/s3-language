# S3 playground (protótipo)

Página que compila e roda programas S3 no navegador, sem servidor: o compilador e o emulador, que são Python puro,
rodam dentro do [Pyodide](https://pyodide.org) 0.27.8. O backend nativo x86-64 não roda aqui.

## Rodar localmente

```bash
python tools/playground/build.py
python -m http.server --directory tools/playground 8000
```

Depois abra `http://localhost:8000`. O `build.py` gera em `tools/playground/dist/` (fora do Git) o wheel do S3 e um
`manifest.json` com os programas de `examples/tutorial/`.

## Em páginas com política de segurança restrita

Algumas hospedagens, como as páginas do claude.ai, só deixam a página baixar arquivos do próprio endereço. O
`pyodide.js` vem do CDN como script, mas os arquivos que ele busca em seguida (cerca de 13,8 MB: `pyodide.asm.wasm`,
`python_stdlib.zip`, `pyodide.asm.js` e o lock) são recusados, e o Pyodide fica esperando sem dar erro. Foi o que
travou o primeiro teste no celular, em 31/12/2026. Para esses lugares, sirva o Pyodide junto com a página:

```bash
npm install pyodide@0.27.8
python tools/playground/build.py --embed --vendor-pyodide=node_modules/pyodide
```

A página mostra o tamanho e os segundos enquanto baixa. Se o navegador bloquear um arquivo, ela diz qual. Se nada
terminar em 120 segundos, ela para e explica.

## Como foi verificado

- `tests/test_playground.py` roda `playground.py`, a parte Python da página, no CPython.
- `smoke.mjs` roda a mesma parte dentro do Pyodide 0.27.8 no Node, com o wheel gerado pelo `build.py`. Em
  30/12/2026 os seis programas do tutorial deram os mesmos resultados do CPython, entre 2 e 7 ms cada, e o Pyodide
  levou cerca de 2,5 s para carregar.
- Em 31/12/2026 a página foi aberta em navegador real via servidor local (`build.py --embed`, wheel `1.0.1`), validando `01-primeiro.s3` (`6`), `05-arrays-recursao.s3` (`126` + `.s3asm 0.6.0` com `TNDIFF`/`TMUL`) e `overflow.s3` (trap de overflow + `.s3asm 0.6.0`), sem erros de console.

## Limites conhecidos

- Publicar a página (por exemplo, no GitHub Pages) é uma decisão à parte; nada aqui publica.
