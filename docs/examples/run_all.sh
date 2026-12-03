#!/usr/bin/env bash
# Run every example on CPU. Usage: docs/examples/run_all.sh [python]
set -e
PY=${1:-python}
cd "$(dirname "$0")"
for f in *.py; do
  echo "== $f"
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=../../src "$PY" "$f"
done
