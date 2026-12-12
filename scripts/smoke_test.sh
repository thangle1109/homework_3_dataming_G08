#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
"$PYTHON" -m unittest discover -s experiments/MIND_Reviewer_Followups -p 'test_*.py' -v
"$PYTHON" -m unittest discover -s tests -p 'test_*.py' -v
"$PYTHON" scripts/check_reference_results.py
"$PYTHON" scripts/check_data_layout.py --data-root tests/fixtures
"$PYTHON" historical_evaluation/evaluation/smoke_test.py
