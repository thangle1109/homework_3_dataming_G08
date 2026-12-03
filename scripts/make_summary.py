#!/usr/bin/env python3
"""Regenerate compact Markdown summaries using committed result JSON; no experiments are rerun."""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[1]
f=json.loads((R/'results/reference/followups_results.json').read_text())
e=json.loads((R/'results/reference/extra_results.json').read_text())
cols=('AUC','MRR','nDCG@5','nDCG@10')
lines=['# Summary regenerated from archived output','', '| View | AUC | MRR | nDCG@5 | nDCG@10 |','|---|---:|---:|---:|---:|']
for view in ('category_only','subcategory_only','title','title_category','title_subcategory','full'):
 d=f['metrics'][view]['test'];lines.append('| '+view+' | '+' | '.join(f'{d[k]:.4f}' for k in cols)+' |')
lines += ['','## Recency-weighted holdout (exploratory)', '',f"Validation-selected half-life: {e['recency_baseline']['selected_half_life_clicks']} clicks",'',f"Held-out nDCG@5: {e['recency_baseline']['heldout_metrics']['nDCG@5']:.4f}"]
out=R/'results/reference/SUMMARY.md';out.write_text('\n'.join(lines)+'\n');print('Wrote',out)
