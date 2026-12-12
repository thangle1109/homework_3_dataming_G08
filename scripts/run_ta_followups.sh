#!/usr/bin/env bash
# Re-evaluating the inspected MIND-small holdout remains exploratory.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${1:?Usage: bash scripts/run_ta_followups.sh /absolute/path/to/MIND_DATA [outdir] [extra runner options]}"
OUT="${2:-results/runs/ta_followups}"
if [ "$#" -ge 2 ]; then shift 2; else shift; fi
"${PYTHON:-python3}" experiments/MIND_Reviewer_Followups/run_followups.py \
  --data-root "$DATA_ROOT" --out-dir "$OUT" --bootstrap 500 --seed 42 \
  --max-features 50000 --feature-budgets 1000 5000 \
  --zero-history-fallback --metadata-sensitivity --bootstrap-stability 2000 \
  --bpr "$@"
