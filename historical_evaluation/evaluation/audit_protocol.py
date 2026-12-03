#!/usr/bin/env python3
"""Audit provenance and temporal boundaries; overlapping IDs/news/users are not
by themselves leakage. Do NOT infer leakage absence from this lightweight audit."""
import argparse,json
from pathlib import Path
from evaluate_mind import read_news,read_behaviors

def main():
 p=argparse.ArgumentParser();p.add_argument('--train-dir',type=Path,required=True);p.add_argument('--dev-dir',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('results/audit.json'));a=p.parse_args()
 train=read_behaviors(a.train_dir/'behaviors.tsv');dev=read_behaviors(a.dev_dir/'behaviors.tsv')
 train_news=read_news(a.train_dir/'news.tsv');dev_news=read_news(a.dev_dir/'news.tsv')
 dev.sort(key=lambda r:(r['time'],r['id']));cut=len(dev)//2
 it=lambda rs:{r['id'] for r in rs}
 users=lambda rs:{r['user'] for r in rs}
 res={'train_impressions':len(train),'dev_impressions':len(dev), 'validation_impressions':cut,'test_impressions':len(dev)-cut,
 'train_time_range':[str(min(r['time'] for r in train)),str(max(r['time'] for r in train))],
 'validation_time_range':[str(dev[0]['time']),str(dev[cut-1]['time'])],
 'test_time_range':[str(dev[cut]['time']),str(dev[-1]['time'])],
 'train_dev_impression_id_overlap':len(it(train)&it(dev)),'validation_test_impression_id_overlap':len(it(dev[:cut])&it(dev[cut:])),
 'train_dev_user_overlap':len(users(train)&users(dev)),
 'train_dev_news_id_overlap':len(set(train_news)&set(dev_news)),
 'train_most_recent_before_dev_first':max(r['time'] for r in train)<min(r['time'] for r in dev),
 'validation_last_before_test_first':dev[cut-1]['time']<=dev[cut]['time'],
 'warnings':['User/article overlap is expected in recommendation and not itself leakage',
 'This audit does not establish absence of content or future-time leakage',
 'Original official dev is divided internally into validation and test; not official hidden test']}
 a.out.parent.mkdir(parents=True,exist_ok=True)
 with open(a.out,'w') as f:json.dump(res,f,indent=2)
 print(json.dumps(res,indent=2))
if __name__=='__main__':main()
