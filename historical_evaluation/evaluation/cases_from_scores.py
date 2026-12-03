#!/usr/bin/env python3
"""Build three auditable observed cases from test_scores.csv without inventing reasons.
Select biggest TFIDF positive-rank improvement, deterioration, and both-fail cases.
Reads ~200MB CSV in streaming order. Tie convention uses 'rank' column from CSV.
"""
import argparse,csv,json
from pathlib import Path
from evaluate_mind import read_news,read_behaviors

def main():
 p=argparse.ArgumentParser();p.add_argument('--train-dir',type=Path,required=True);p.add_argument('--dev-dir',type=Path,required=True);p.add_argument('--scores',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('results/three_cases.json'));a=p.parse_args()
 news={**read_news(a.train_dir/'news.tsv'),**read_news(a.dev_dir/'news.tsv')}
 dev=read_behaviors(a.dev_dir/'behaviors.tsv');dev.sort(key=lambda x:(x['time'],x['id']))
 test=dev[len(dev)//2:];byid={r['id']:r for r in test}
 selections={'improved':None,'worsened':None,'both_miss':None};best={'improved':-float('inf'),'worsened':-float('inf'),'both_miss':-float('inf')}
 def consider(group):
  if not group:return
  iid=group[0]['impression_id'];r=byid.get(iid)
  if r is None:return
  data={}
  for row in group:
   key=(row['model'],row['news_id']);data[key]=row
  models=sorted({v['model'] for v in group})
  if 'MostPop' not in models or 'TitleTFIDF' not in models:return
  for nid,y in r['candidates']:
   if not y:continue
   pop=data.get(('MostPop',nid));tf=data.get(('TitleTFIDF',nid))
   if pop is None or tf is None:continue
   p_rank=int(pop['rank']);t_rank=int(tf['rank']);gap=p_rank-t_rank
   for mode,value in [('improved',gap),('worsened',-gap),('both_miss',min(p_rank,t_rank))]:
    if mode=='improved' and gap<=0:continue
    if mode=='worsened' and gap>=0:continue
    if mode=='both_miss' and min(p_rank,t_rank)<=10:continue
    if value<=best[mode]:continue
    best[mode]=value
    context=[]
    for model in models:
     top=sorted((x for x in group if x['model']==model),key=lambda x:int(x['rank']))[:5]
     context.append({'model':model,'top5':[{'news_id':x['news_id'],'title':news.get(x['news_id'],{}).get('title',''),'rank':int(x['rank']),'label':int(x['label'])} for x in top]})
    selections[mode]={'type':mode,'impression_id':iid,'time':str(r['time']),'user_id':r['user'],
      'history_length':len(r['history']),'last_five_history_titles':[news.get(x,{}).get('title','') for x in r['history'][-5:]],
      'clicked_item':{'news_id':nid,'title':news.get(nid,{}).get('title','')},'rank_MostPop':p_rank,'rank_TitleTFIDF':t_rank,
      'candidate_count':len(r['candidates']),'other_model_top5':context,
      'interpretation':'Observed ranking only; candidate relevance and causal failure mechanism are not independently verified.'}
 with open(a.scores,newline='',encoding='utf-8') as f:
  reader=csv.DictReader(f);group=[];prev=None
  for row in reader:
   if prev is not None and row['impression_id']!=prev:
    consider(group);group=[]
   group.append(row);prev=row['impression_id']
  consider(group)
 out={k:v for k,v in selections.items() if v is not None}
 a.out.parent.mkdir(parents=True,exist_ok=True)
 with open(a.out,'w') as f:json.dump(out,f,indent=2)
 print('Saved',list(out),'to',a.out)
if __name__=='__main__':main()
