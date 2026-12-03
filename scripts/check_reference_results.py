#!/usr/bin/env python3
"""Validate transcribed numeric highlights, NOT reproduce the experiment."""
import json,math
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results/reference'
f=json.loads((root/'followups_results.json').read_text())
e=json.loads((root/'extra_results.json').read_text())
b=json.loads((root/'metrics.json').read_text())
full=f['metrics']['full']['test']; sub=f['metrics']['subcategory_only']['test']
assert math.isclose(full['AUC'],.6142723,abs_tol=1e-6)
assert math.isclose(full['nDCG@5'],.309622,abs_tol=1e-6)
assert math.isclose(sub['nDCG@5'],.3068447,abs_tol=1e-6)
assert e['statistics']['train_unique_users']==50000
assert e['statistics']['train_labeled_candidate_exposures']==5843444
assert e['recency_baseline']['selected_half_life_clicks']==30.0
assert e['protocol']['heldout'].find('exploratory')>=0
assert b['protocol']['debug_truncated'] is False
print('PASS: reference result files parse and selected paper values match')
