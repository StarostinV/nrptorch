#!/usr/bin/env bash
# Run every example on CPU. Usage: docs/examples/run_all.sh [python]
set -e
PY=${1:-python}
cd "$(dirname "$0")"
for f in *.py; do
  if [ "$f" = stan_posteriordb.py ] && [ -z "$NRPTORCH_POSTERIORDB" ]; then
    echo "== $f skipped (needs nrptorch[stan] and NRPTORCH_POSTERIORDB)"; continue
  fi
  echo "== $f"
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=../../src "$PY" "$f"
done
