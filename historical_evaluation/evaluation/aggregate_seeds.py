#!/usr/bin/env python3
"""Summarize across trained seeds from evaluator metrics.json (not repeated user bootstrap).
Ablation comparisons should be performed WITHIN identical seeds/splits.
"""
import argparse,json,re
from collections import defaultdict
from pathlib import Path
import numpy as np
KEYS=('AUC','MRR','nDCG@5','nDCG@10')

def main():
 p=argparse.ArgumentParser();p.add_argument('--metrics',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('results/seed_summary.json'));p.add_argument('--split',choices=['validation','test'],default='test');a=p.parse_args()
 doc=json.loads(a.metrics.read_text());groups=defaultdict(list)
 for name,v in doc['splits'][a.split]['metrics'].items():
  match=re.match(r'^(NAML|NRMS)_(.+)_seed(\d+)$',name)
  if match:groups[match.group(1)+'_'+match.group(2)].append((int(match.group(3)),v))
 report={'split':a.split,'groups':{}}
 for group,items in sorted(groups.items()):
  items.sort();row={'seeds':[i for i,_ in items],'n_seeds':len(items),'metrics':{}}
  for k in KEYS:
   vals=np.array([x[k] for _,x in items])
   row['metrics'][k]={'mean':float(vals.mean()),'std':float(vals.std(ddof=1)) if len(vals)>1 else None,'per_seed':[float(v) for v in vals]}
  report['groups'][group]=row
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2))
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
