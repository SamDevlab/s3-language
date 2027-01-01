#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
python_command="${S3_PYTHON:-python3}"

cd "${repo_root}"

"${python_command}" - <<'PY'
import sys

if sys.version_info < (3, 11):
    raise SystemExit("S3 Compute requires Python 3.11 or newer")
print(f"Python {sys.version.split()[0]} ({sys.executable})")
PY

for required_tool in git gcc as ld; do
    if ! command -v "${required_tool}" >/dev/null 2>&1; then
        echo "Required tool not found: ${required_tool} (Debian packages: git, gcc, binutils)" >&2
        exit 1
    fi
done

if ! command -v perf >/dev/null 2>&1; then
    echo "Optional profiler unavailable: perf"
fi

if [[ ! -d .venv ]]; then
    "${python_command}" -m venv .venv
fi
venv_python="${repo_root}/.venv/bin/python"
"${venv_python}" -m pip install -e '.[dev]'

"${venv_python}" - <<'PY'
from array import array
from pathlib import Path

import bootstrap.s3
from bootstrap.s3.compute import S3ComputeRuntime

root = Path.cwd()
print(f"S3 package import: {bootstrap.s3.__file__}")
print("S3 CLI import: ok")
source = (root / "examples/compute/conway.s3").read_text(encoding="utf-8")
runtime = S3ComputeRuntime(backend="native")
try:
    kernel = runtime.prepare_kernel(source)
    try:
        current = array("q", [1])
        output = array("q", [0])
        result = kernel.execute(current, 1, 1, output)
        if result.status != 0 or output[0] != 0:
            raise SystemExit("native Conway kernel smoke failed")
    finally:
        kernel.close()
finally:
    runtime.close()
print("Native S3 kernel smoke: ok")
PY

"${venv_python}" -m bootstrap.s3.cli --help >/dev/null
"${venv_python}" -m bootstrap.s3.cli check examples/compute/conway.s3
"${venv_python}" -m pytest --version
echo "S3 Compute Cloud environment is ready in ${repo_root}/.venv"
