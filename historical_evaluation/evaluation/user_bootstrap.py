#!/usr/bin/env python3
"""Paired USER-cluster bootstrap on held-out impression metrics, streaming test_scores.csv.
Required columns emitted by evaluate_mind.py. Use to address repeated user impressions.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from evaluate_mind import metrics
KEYS=('AUC','MRR','nDCG@5','nDCG@10')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--scores',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('results/user_bootstrap.json'))
 p.add_argument('--baseline',default='MostPop');p.add_argument('--bootstrap',type=int,default=300);p.add_argument('--seed',type=int,default=42)
 a=p.parse_args()
 user_scores=defaultdict(lambda:defaultdict(list))
 def process(group):
  if not group:return
  uid=group[0]['user_id'];bm=defaultdict(list)
  for row in group:bm[row['model']].append((int(row['label']),float(row['score'])))
  for model,pairs in bm.items():
   r=metrics([p[0] for p in pairs],[p[1] for p in pairs])
   if r is not None:user_scores[uid][model].append(np.array([r[k] for k in KEYS]))
 with open(a.scores,newline='',encoding='utf-8') as f:
  reader=csv.DictReader(f);group=[];prev=None
  for row in reader:
   if prev is not None and row['impression_id']!=prev:
    process(group);group=[]
   group.append(row);prev=row['impression_id']
  process(group)
 models=sorted({m for d in user_scores.values() for m in d})
 rng=np.random.default_rng(a.seed);report={'baseline':a.baseline,'resampling_unit':'user','bootstrap':a.bootstrap,'seed':a.seed,'comparison':{}}
 for m in models:
  if m==a.baseline:continue
  # For each user, sum (model - baseline) across PAIRED impressions.
  # Model and baseline must both have predictions on exactly the same user impressions.
  # In current evaluator external scores are all-or-nothing per impression.
  sums=[];counts=[]
  for uid,d in user_scores.items():
   if m not in d or a.baseline not in d:continue
   if len(d[m])!=len(d[a.baseline]):continue
   diff=np.asarray(d[m])-np.asarray(d[a.baseline]);sums.append(diff.sum(axis=0));counts.append(len(diff))
  if not sums:continue
  sums=np.asarray(sums);counts=np.asarray(counts);value=sums.sum(axis=0)/counts.sum()
  result={'users':len(sums),'paired_impressions':int(counts.sum()),'metrics':{k:{'delta':float(v)} for k,v in zip(KEYS,value)}}
  if a.bootstrap:
   sampled=rng.integers(0,len(sums),(a.bootstrap,len(sums)))
   bs=sums[sampled].sum(axis=1)/counts[sampled].sum(axis=1)[:,None]
   for j,k in enumerate(KEYS):result['metrics'][k]['95CI']=[float(x) for x in np.percentile(bs[:,j],[2.5,97.5])]
  report['comparison'][f'{m} minus {a.baseline}']=result
 a.out.parent.mkdir(parents=True,exist_ok=True)
 with open(a.out,'w') as f:json.dump(report,f,indent=2)
 print('Saved',a.out)
if __name__=='__main__':main()
