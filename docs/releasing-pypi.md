# Publicar o S3 no PyPI

O pacote `s3-bootstrap` está pronto para publicar: o build é reproduzível, passa no `twine check` e no gate de
metadados do `release-candidate.yml`, e o wheel instalado num ambiente limpo roda os exemplos do tutorial. Em
30/12/2026 o nome `s3-bootstrap` estava livre no PyPI. Publicar exige uma conta e um token do PyPI, então esse
passo é feito pelo dono do projeto.

## Antes de publicar

- Decida a versão. O código mudou desde a tag `v1.0.0` (tutorial, licença no formato SPDX, CI), então o natural é
  subir para `1.0.1` em `pyproject.toml` e nos lugares que `tests/test_release_version_surfaces.py` confere.
- O README usa links relativos (`docs/...`). No PyPI eles não abrem enquanto o repositório for privado.

## Comandos

```bash
python -m venv .release-venv
source .release-venv/bin/activate
python -m pip install --upgrade pip "build>=1.2" twine
SOURCE_DATE_EPOCH=1700000000 python -m build --wheel --sdist --outdir dist
python -m twine check dist/*
python -m twine upload --repository testpypi dist/*   # ensaio opcional no TestPyPI
python -m twine upload dist/*
```

O `twine upload` pede o token na hora. Não salve o token no repositório.

## Depois de publicar

```bash
python -m venv /tmp/s3-check && /tmp/s3-check/bin/pip install s3-bootstrap
/tmp/s3-check/bin/s3 run examples/tutorial/01-primeiro.s3   # program returned: 6
```
