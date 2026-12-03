#!/usr/bin/env python3
"""Auditable impression-level MIND-small ranking evaluation.
Independent of the supplied (partially broken) training runner.
Uses MIND-small train for popularity and title TF-IDF fitting;
chronologically partitions official MIND-small dev for validation/test.
Optional model score CSV: impression_id,news_id,score,model (one row per candidate).
No score, test-label or dev click is used to fit ranking baselines.
"""
import argparse, csv, json, math, re, time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from scipy.sparse import vstack

NEWS_FIELDS=['news_id','category','subcategory','title','abstract','url','title_entities','abstract_entities']

def read_news(path):
    out={}
    with open(path,encoding='utf-8') as f:
        for row in csv.reader(f,delimiter='\t'):
            if len(row)>=5 and row[0]!='News ID':
                out[row[0]]={'category':row[1], 'subcategory':row[2], 'title':row[3], 'abstract':row[4]}
    return out

def parse_time(v):
    for fmt in ('%m/%d/%Y %I:%M:%S %p','%m/%d/%Y %I:%M %p','%Y-%m-%d %H:%M:%S'):
        try:return datetime.strptime(v,fmt)
        except ValueError: pass
    raise ValueError('Unrecognized MIND timestamp: '+v)

def read_behaviors(path,require_labels=True):
    seen=set(); out=[]
    with open(path,encoding='utf-8') as f:
        for row in csv.reader(f,delimiter='\t'):
            if len(row)!=5:continue
            iid,uid,ts,hist,raw=row
            if not raw or iid in seen: continue
            seen.add(iid)
            candidates=[]
            for tok in raw.split():
                if '-' not in tok: continue
                nid,y=tok.rsplit('-',1)
                if y not in ('0','1'): continue
                candidates.append((nid,int(y)))
            if require_labels and not candidates: continue
            out.append({'id':iid,'user':uid,'time':parse_time(ts),'history':hist.split(), 'candidates':candidates})
    return out

def metrics(labels,scores):
    y=np.asarray(labels,dtype=int);s=np.asarray(scores,dtype=float)
    if len(y)<2 or y.sum()==0 or y.sum()==len(y): return None
    order=np.argsort(-s,kind='stable'); ranked=y[order]
    rr=float(np.mean(1/(np.flatnonzero(ranked)+1))) # multiple clicked items, matches original repo definition
    ans={'AUC':float(roc_auc_score(y,s)),'MRR':rr}
    for k in (5,10):
        discounts=1/np.log2(np.arange(2,min(k,len(y))+2))
        dcg=float(np.dot(ranked[:len(discounts)],discounts))
        ideal=float(np.sum(discounts[:min(int(y.sum()),len(discounts))]))
        ans[f'nDCG@{k}']=dcg/ideal if ideal else float('nan')
    return ans

def make_tfidf(news,train_ids,max_features=50000):
    ids=sorted(news)
    vectorizer=TfidfVectorizer(max_features=max_features,ngram_range=(1,2),min_df=1,stop_words='english')
    train_titles=[news[i]['title'] for i in train_ids if i in news]
    if not train_titles:raise RuntimeError('No training news titles found')
    vectorizer.fit(train_titles)
    x=vectorizer.transform([news[i]['title'] for i in ids])
    return {nid:i for i,nid in enumerate(ids)},x

def load_external(paths):
    out={}
    for path in paths:
        with open(path,encoding='utf-8',newline='') as f:
            reader=csv.DictReader(f)
            needed={'impression_id','news_id','score','model'}
            if not needed.issubset(reader.fieldnames or []):
                raise ValueError(f'{path} must contain {sorted(needed)}')
            for row in reader:
                key=(row['model'],row['impression_id'],row['news_id'])
                if key in out:raise ValueError(f'Duplicate score {key}')
                out[key]=float(row['score'])
    return out

def summarize(rows,models,boots,seed):
    data={m:{r['id']:r['results'][m] for r in rows if m in r['results']} for m in models}
    result={}; rng=np.random.default_rng(seed)
    for m,records in data.items():
        ids=list(records)
        if not ids:continue
        arr=np.array([[records[i][key] for key in ('AUC','MRR','nDCG@5','nDCG@10')] for i in ids])
        res={'n_impressions':len(ids)}
        for j,key in enumerate(('AUC','MRR','nDCG@5','nDCG@10')):
            res[key]=float(np.mean(arr[:,j]))
        if boots:
            draws=rng.integers(0,len(ids),size=(boots,len(ids)))
            bs=arr[draws].mean(axis=1)
            for j,key in enumerate(('AUC','MRR','nDCG@5','nDCG@10')):
                res[key+'_95CI']=[float(x) for x in np.percentile(bs[:,j],[2.5,97.5])]
        result[m]=res
    return result

def paired_delta_ci(rows,models,baseline='MostPop',boots=200,seed=42):
    rng=np.random.default_rng(seed); out={}
    for model in models:
        if model==baseline:continue
        records=[r for r in rows if model in r['results'] and baseline in r['results']]
        if not records:continue
        delta=np.array([[r['results'][model][k]-r['results'][baseline][k] for k in ('AUC','MRR','nDCG@5','nDCG@10')] for r in records])
        vals={}
        for j,k in enumerate(('AUC','MRR','nDCG@5','nDCG@10')):
            vals[k]={'delta':float(delta[:,j].mean())}
        if boots:
            draws=rng.integers(0,len(records),size=(boots,len(records)))
            means=delta[draws].mean(axis=1)
            for j,k in enumerate(('AUC','MRR','nDCG@5','nDCG@10')):
                vals[k]['95CI']=[float(x) for x in np.percentile(means[:,j],[2.5,97.5])]
        out[model+' minus '+baseline]={'n_paired_impressions':len(records),'metrics':vals}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-dir',type=Path,required=True,help='Official MINDsmall_train directory')
    p.add_argument('--dev-dir',type=Path,required=True,help='Official MINDsmall_dev directory')
    p.add_argument('--out-dir',type=Path,default=Path('evaluation_out'))
    p.add_argument('--score-csv',action='append',default=[],help='External model scores; csv fields impression_id,news_id,score,model')
    p.add_argument('--dev-fraction',type=float,default=.5,help='Earliest fraction of official dev reserved for validation')
    p.add_argument('--bootstrap',type=int,default=200)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-impressions',type=int,default=0,help='Debug only: earliest N dev impressions; label output nonfinal')
    args=p.parse_args()
    if not 0<args.dev_fraction<1:raise ValueError('dev-fraction must be between zero and one')
    t0=time.perf_counter();args.out_dir.mkdir(parents=True,exist_ok=True)
    train_news=read_news(args.train_dir/'news.tsv');dev_news=read_news(args.dev_dir/'news.tsv')
    all_news={**train_news,**dev_news}
    train=read_behaviors(args.train_dir/'behaviors.tsv');dev=read_behaviors(args.dev_dir/'behaviors.tsv')
    dev.sort(key=lambda r:(r['time'],r['id']))
    if args.max_impressions:dev=dev[:args.max_impressions]
    cut=int(len(dev)*args.dev_fraction)
    if cut<1 or len(dev)-cut<1: raise RuntimeError('Not enough dev impressions to split')
    split={'validation':dev[:cut],'test':dev[cut:]}
    # MIND impression IDs are identifiers within each source split, not globally unique.
    # Reused IDs across train/dev are expected and do NOT demonstrate leakage.
    # Keep the split provenance explicit; fit baselines exclusively on train data.
    overlap=set(r['id'] for r in train)&set(r['id'] for r in dev)
    pop=Counter()
    for r in train:
        pop.update(r['history'])
        pop.update(n for n,y in r['candidates'] if y)
    lookup,mat=make_tfidf(all_news,set(train_news))
    external=load_external(args.score_csv)
    model_names=sorted({k[0] for k in external})
    all_models=['MostPop','TitleTFIDF']+model_names
    report={'protocol':{'train':'official MIND-small train only','validation':'earliest official dev impressions','test':'latest official dev impressions','dev_fraction':args.dev_fraction,'seed':args.seed,'bootstrap':args.bootstrap,'debug_truncated':bool(args.max_impressions),'external_model_scores':model_names},'data':{'train_news':len(train_news),'dev_news':len(dev_news),'train_impressions':len(train),'validation_impressions':len(split['validation']),'test_impressions':len(split['test']),'train_clicked_candidates':sum(y for r in train for _,y in r['candidates']),'cross_split_impression_id_collisions':len(overlap)},'splits':{},'runtime_seconds':{}}
    for name,impressions in split.items():
        results=[];skipped=0
        start=time.perf_counter()
        with open(args.out_dir/f'{name}_scores.csv','w',newline='',encoding='utf-8') as csvfile:
            writer=csv.writer(csvfile)
            writer.writerow(['impression_id','user_id','time','history_length','news_id','label','model','score','rank','category'])
            for r in impressions:
                candidates=r['candidates'];labels=[y for _,y in candidates];newsids=[n for n,_ in candidates]
                if len(candidates)<2 or not 0<sum(labels)<len(labels):skipped+=1;continue
                scores={'MostPop':[float(pop.get(n,0)) for n in newsids]}
                hist_indices=[lookup[h] for h in r['history'] if h in lookup]
                if hist_indices:
                    hv=mat[hist_indices].mean(axis=0);hv=np.asarray(hv).ravel()
                    sc=(mat[[lookup[n] for n in newsids if n in lookup]]@hv)
                    fitted=iter(np.asarray(sc).ravel())
                    scores['TitleTFIDF']=[float(next(fitted)) if n in lookup else 0.0 for n in newsids]
                else:scores['TitleTFIDF']=[0.0]*len(newsids)
                for model in model_names:
                    keys=[(model,r['id'],n) for n in newsids]
                    if all(k in external for k in keys):scores[model]=[external[k] for k in keys]
                computed={m:metrics(labels,s) for m,s in scores.items()}
                results.append({'id':r['id'],'user':r['user'],'time':r['time'].isoformat(),'history':r['history'],'candidates':candidates,'scores':scores,'results':computed})
                for m,s in scores.items():
                    ranks=np.argsort(np.argsort(-np.asarray(s),kind='stable'),kind='stable')+1
                    for (nid,y),value,rank in zip(candidates,s,ranks):
                        writer.writerow((r['id'],r['user'],r['time'].isoformat(),len(r['history']),nid,y,m,round(value,8),int(rank),all_news.get(nid,{}).get('category','')))
        report['splits'][name]={'metrics':summarize(results,all_models,args.bootstrap,args.seed),'skipped_single_class_impressions':skipped,'number_scored':len(results)}
        report['splits'][name]['paired_vs_MostPop']=paired_delta_ci(results,all_models,'MostPop',args.bootstrap,args.seed)
        report['runtime_seconds'][name]=round(time.perf_counter()-start,3)
        if name=='test':
            # Genuine cases only; include clickable candidate labels and per-model rank, no inferred causes
            cases=[]
            for r in results:
                pos=[(n, y) for n,y in r['candidates'] if y]
                if not pos:continue
                for nid,_ in pos:
                    cases.append({'impression_id':r['id'],'user_id':r['user'],'time':r['time'],'history_ids':r['history'][-10:],'positive_item':nid,'positive_title':all_news.get(nid,{}).get('title',''),'candidate_labels':r['candidates'],'positive_item_ranks':{m:int(1+np.sum(np.asarray(sc)>sc[[n for n,_ in r['candidates']].index(nid)])) for m,sc in r['scores'].items()}})
            cases.sort(key=lambda c:(-c['positive_item_ranks'].get('MostPop',0),c['impression_id']))
            with open(args.out_dir/'test_cases.json','w',encoding='utf-8') as f:json.dump(cases[:20],f,indent=2)
            bins={'0':[], '1-5':[], '6-20':[], '21+':[]}
            for r in results:
                n=len(r['history']);bin_name='0' if n==0 else '1-5' if n<=5 else '6-20' if n<=20 else '21+'
                bins[bin_name].append(r)
            report['splits'][name]['history_slices']={k:summarize(v,all_models,0,args.seed) for k,v in bins.items() if v}
    report['runtime_seconds']['total']=round(time.perf_counter()-t0,3)
    with open(args.out_dir/'metrics.json','w',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
