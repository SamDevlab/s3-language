#!/usr/bin/env bash
# S3 native release gate; retain skip reasons instead of silent dots.
set -e -o pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"
export PYTHONPATH="$ROOT/bootstrap:$ROOT:$PYTHONPATH"
if [ "$#" -ge 1 ] && [ "$1" = "--quick" ]; then
  shift
  exec python -m pytest -m s3_native -k 'not reaches_native_compiler_fixed_point' -rs "$@"
fi
exec python -m pytest -m s3_native -rs "$@"
