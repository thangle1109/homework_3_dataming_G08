#!/usr/bin/env python3
"""Controlled sparse TF-IDF ablation: identical train/dev/candidates, change ONLY
text input fields. Exports all dev scores in evaluator-compatible long format.
Views: title, title+category, title+subcategory, title+both.
Vocabulary/idf are fitted to TRAIN news only. No dev labels used.
"""
import argparse,csv,time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from evaluate_mind import read_news,read_behaviors

def view(d,kind):
 txt=d['title']
 if kind in ('title_category','full'):txt+=' category_'+d['category'].replace(' ','_')
 if kind in ('title_subcategory','full'):txt+=' subcategory_'+d['subcategory'].replace(' ','_')
 return txt

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--train-dir',type=Path,required=True);p.add_argument('--dev-dir',type=Path,required=True)
 p.add_argument('--out-dir',type=Path,default=Path('results/ablation'))
 p.add_argument('--views',nargs='+',choices=['title','title_category','title_subcategory','full'],default=['title','title_category','title_subcategory','full'])
 p.add_argument('--max-features',type=int,default=50000)
 p.add_argument('--max-dev-impressions',type=int,default=0,help='DEBUG ONLY - not reportable')
 a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
 train=read_news(a.train_dir/'news.tsv');all_news={**train,**read_news(a.dev_dir/'news.tsv')}
 rows=read_behaviors(a.dev_dir/'behaviors.tsv')
 if a.max_dev_impressions:rows=rows[:a.max_dev_impressions]
 ids=sorted(all_news);lookup={nid:i for i,nid in enumerate(ids)}
 for kind in a.views:
  start=time.perf_counter();model='TFIDF_'+kind
  vectorizer=TfidfVectorizer(stop_words='english',max_features=a.max_features,ngram_range=(1,2))
  vectorizer.fit([view(train[nid],kind) for nid in sorted(train)])
  matrix=vectorizer.transform([view(all_news[nid],kind) for nid in ids])
  path=a.out_dir/(model+'.csv');ct=0
  with open(path,'w',newline='',encoding='utf-8') as f:
   w=csv.writer(f);w.writerow(['impression_id','news_id','score','model'])
   for r in rows:
    hist=[lookup[n] for n in r['history'] if n in lookup]
    hv=np.asarray(matrix[hist].mean(axis=0)).ravel() if hist else None
    newsids=[n for n,_ in r['candidates']]
    cand=[lookup[n] for n in newsids if n in lookup]
    scores=(matrix[cand]@hv) if hv is not None and cand else []
    it=iter(np.asarray(scores).ravel())
    for nid in newsids:
     w.writerow((r['id'],nid,format(float(next(it)) if nid in lookup and hv is not None else 0.,'.9g'),model));ct+=1
  print(f'{model}: {len(rows)} impressions, {ct} candidate scores, {time.perf_counter()-start:.1f}s -> {path}',flush=True)
if __name__=='__main__':main()
