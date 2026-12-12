#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${1:?Usage: bash scripts/run_followups.sh /absolute/path/to/MIND_DATA [outdir]}"
OUT="${2:-results/runs/followups}"
"${PYTHON:-python3}" experiments/MIND_Reviewer_Followups/run_followups.py \
  --data-root "$DATA_ROOT" --out-dir "$OUT" --bootstrap 500 --seed 42 \
  --max-features 50000 --feature-budgets 1000 5000
