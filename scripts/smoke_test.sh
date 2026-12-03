#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m unittest discover -s experiments/MIND_Reviewer_Followups -p test_followups.py -v
python scripts/check_reference_results.py
python scripts/check_data_layout.py --data-root tests/fixtures
