#!/usr/bin/env python3
"""TRAIN-ONLY MIND EDA. Outputs reproducible contingency statistics and figures.
No dev/test labels or articles used. No causal interpretation of associations.
"""
import argparse,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate_mind import read_news,read_behaviors

def main():
 p=argparse.ArgumentParser();p.add_argument('--train-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,default=Path('results/eda'));a=p.parse_args()
 a.out_dir.mkdir(parents=True,exist_ok=True)
 news=read_news(a.train_dir/'news.tsv');rows=read_behaviors(a.train_dir/'behaviors.tsv')
 bycat=defaultdict(lambda:[0,0]);bybin=defaultdict(lambda:[0,0]);matched=defaultdict(lambda:[0,0]);lengths=[];click_counts=[]
 bins=['0','1-5','6-20','21+'];tally=Counter()
 for r in rows:
  n=len(r['history']);b='0' if n==0 else '1-5' if n<=5 else '6-20' if n<=20 else '21+'
  histcat={news[x]['category'] for x in r['history'] if x in news}
  labels=[y for _,y in r['candidates']]
  lengths.append(n);click_counts.append(sum(labels));tally[b]+=1
  for nid,y in r['candidates']:
   cat=news.get(nid,{}).get('category','[unknown]')
   bycat[cat][1]+=1;bycat[cat][0]+=y
   bybin[b][1]+=1;bybin[b][0]+=y
   key='topic_match' if cat in histcat else 'no_topic_match'
   matched[key][1]+=1;matched[key][0]+=y
 def records(d):return [{'group':k,'clicks':int(v[0]),'candidates':int(v[1]),'CTR':v[0]/v[1] if v[1] else None} for k,v in d.items()]
 cats=sorted(records(bycat),key=lambda x:-x['candidates'])
 binned=[next((v for v in records(bybin) if v['group']==b),{'group':b,'clicks':0,'candidates':0,'CTR':None}) for b in bins]
 topic=sorted(records(matched),key=lambda x:x['group'])
 contingency=np.array([[v['clicks'],v['candidates']-v['clicks']] for v in cats if v['candidates']>=20])
 chi2,pval,df,_=chi2_contingency(contingency) if len(contingency)>1 else (None,None,None,None)
 sp=spearmanr(lengths,click_counts) if len(set(lengths))>1 else None
 result={'provenance':'MIND-small train only','train_news':len(news),'train_impressions':len(rows),
   'categories':cats,'history_bins':binned,'topic_match':topic,'impressions_by_history_bin':dict(tally),
   'category_label_chi_square':{'chi2':float(chi2),'df':int(df),'p_value':float(pval),'note':'Observational CTR, confounded by impression exposure and candidate sampling'} if chi2 is not None else None,
   'history_length_vs_clicked_candidate_count_spearman':{'rho':float(sp.statistic),'p_value':float(sp.pvalue)} if sp else None}
 with open(a.out_dir/'train_eda.json','w') as f:json.dump(result,f,indent=2)
 top=cats[:12]
 fig,ax=plt.subplots(figsize=(9,4));ax.bar([c['group'] for c in top],[c['CTR'] for c in top]);ax.set_ylabel('Click fraction among exposed candidates');ax.set_xlabel('Candidate news category');ax.tick_params(axis='x',rotation=55);fig.tight_layout();fig.savefig(a.out_dir/'train_category_ctr.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(6,3.5));ax.bar([b['group'] for b in binned],[b['CTR'] or 0 for b in binned]);ax.set_ylabel('Click fraction among exposed candidates');ax.set_xlabel('Historical clicked articles per impression');fig.tight_layout();fig.savefig(a.out_dir/'train_history_ctr.png',dpi=170);plt.close(fig)
 print('Saved TRAIN-ONLY statistics and figures to',a.out_dir)
if __name__=='__main__':main()
