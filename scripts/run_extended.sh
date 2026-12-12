#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${1:?Usage: bash scripts/run_extended.sh /absolute/path/to/MIND_DATA [outdir]}"
OUT="${2:-results/runs/extended}"
PYTHONPATH="$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}" \
"${PYTHON:-python3}" experiments/extend_analysis.py --data-root "$DATA_ROOT" \
  --out-dir "$OUT" --bootstrap 500 --seed 42 \
  --max-features 50000 --halflives 3 10 30
