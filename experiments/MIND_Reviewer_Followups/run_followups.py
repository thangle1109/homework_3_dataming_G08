#!/usr/bin/env python3
"""MIND-small reviewer follow-ups: matched TF-IDF views, paired USER cluster CIs,
slices, reproducible case ranks/feature contributions, cost and evidence audit.
Requires native headerless MIND news.tsv / behaviors.tsv. No held-out label fit.
This is a NEW run; report numbers only after running on full MIND-small.
"""
import argparse, csv, json, math, os, platform, resource, sys, time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy
import sklearn
from scipy import sparse
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer

VIEWS=['category_only','subcategory_only','title','title_category','title_subcategory','full']
METRICS=['AUC','MRR','nDCG@5','nDCG@10']
CASE_KEYS=[('62851','N34130'),('57964','N57560'),('20779','N28682')]

def load_news(path):
    items={}
    with open(path,encoding='utf-8') as f:
        for row in csv.reader(f,delimiter='\t'):
            if len(row)>=5 and row[0] != 'News ID':
                items[row[0]]={'category':row[1], 'subcategory':row[2], 'title':row[3], 'abstract':row[4], 'url':row[5] if len(row)>5 else ''}
    return items

def parse_date(s):
    for fmt in ('%m/%d/%Y %I:%M:%S %p','%m/%d/%Y %I:%M %p','%Y-%m-%d %H:%M:%S'):
        try:return datetime.strptime(s,fmt)
        except ValueError:pass
    raise ValueError('Unknown MIND date '+s)

def load_behaviors(path,require_mixed_labels=True):
    out=[]; seen=set()
    with open(path,encoding='utf-8') as f:
        for row in csv.reader(f,delimiter='\t'):
            if len(row)!=5:continue
            iid,user,ts,hist,cands=row
            if iid in seen:continue  # within-file unique; train/dev can reuse IDs
            seen.add(iid)
            pairs=[]
            for item in cands.split():
                if '-' not in item:continue
                nid,lab=item.rsplit('-',1)
                if lab in ('0','1'):pairs.append((nid,int(lab)))
            if require_mixed_labels and (len(pairs)<2 or not 0<sum(y for _,y in pairs)<len(pairs)):continue
            out.append({'id':iid,'user':user,'time':parse_date(ts),'history':hist.split(),'candidates':pairs})
    return out

def view_text(doc,kind):
    title=doc['title']; c=doc['category'].replace(' ','_'); s=doc['subcategory'].replace(' ','_')
    if kind=='category_only':return c
    if kind=='subcategory_only':return s
    if kind=='title':return title
    if kind=='title_category':return title+' category_'+c
    if kind=='title_subcategory':return title+' subcategory_'+s
    if kind=='full':return title+' category_'+c+' subcategory_'+s
    raise ValueError(kind)

def metrics(y,s):
    y=np.asarray(y,dtype=np.int8);s=np.asarray(s,dtype=np.float64)
    npos=int(y.sum()); nneg=len(y)-npos
    if not npos or not nneg:return np.full(4,np.nan)
    ranks=rankdata(s,method='average')
    auc=(ranks[y==1].sum()-npos*(npos+1)/2)/(npos*nneg)
    order=np.argsort(-s,kind='stable');yy=y[order]
    mr=float(np.mean(1.0/(np.flatnonzero(yy)+1)))
    nd=[]
    for k in (5,10):
        d=1/np.log2(np.arange(2,min(k,len(y))+2))
        dcg=float(np.dot(yy[:len(d)],d));ideal=float(d[:min(npos,len(d))].sum())
        nd.append(dcg/ideal if ideal else np.nan)
    return np.array([auc,mr,*nd],dtype=np.float64)

def mem_mb():
    v=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(v/(1024 if sys.platform.startswith('linux') else 1024*1024),1)

def rank_of(labels,scores,idx):
    order=np.argsort(-np.asarray(scores),kind='stable')
    return int(np.flatnonzero(order==idx)[0]+1)

def sparse_explain(vect,profile,item_vec,k=8):
    contrib=profile.multiply(item_vec).tocsr()
    ix=np.argsort(-contrib.data)[:k]
    terms=vect.get_feature_names_out()
    return [{'term':str(terms[contrib.indices[j]]),'contribution':round(float(contrib.data[j]),9),
             'history_weight':round(float(profile[0,contrib.indices[j]]),7),
             'item_weight':round(float(item_vec[0,contrib.indices[j]]),7)} for j in ix if contrib.data[j]>0]

def cluster_ci(a,b,users,bootstrap,seed):
    # Paired user-cluster resampling: each user's *whole group* of impressions resampled.
    good=np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
    a=a[good];b=b[good];uu=np.asarray(users)[good]
    uniq,inv=np.unique(uu,return_inverse=True)
    dif=a-b; sums=np.zeros((len(uniq),4)); np.add.at(sums,inv,dif)
    counts=np.bincount(inv,minlength=len(uniq)).astype(float)
    actual=sums.sum(axis=0)/counts.sum()
    rng=np.random.default_rng(seed);boot=np.empty((bootstrap,4))
    # Batch sizes remain moderate: O(B*number of users), no huge score CSV in RAM.
    for j in range(bootstrap):
        sampled=rng.integers(len(uniq),size=len(uniq))
        boot[j]=sums[sampled].sum(axis=0)/counts[sampled].sum()
    return {'users':int(len(uniq)),'paired_impressions':int(good.sum()),
            'metrics':{key:{'delta':round(float(actual[z]),8),
                            '95CI':[round(float(v),8) for v in np.percentile(boot[:,z],[2.5,97.5])]} for z,key in enumerate(METRICS)}}

def grouped_metric(arr,inds):
    if len(inds)==0:return None
    return {k:round(float(np.nanmean(arr[inds,j])),7) for j,k in enumerate(METRICS)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True,help='Directory containing MINDsmall_train and MINDsmall_dev')
    p.add_argument('--out-dir',type=Path,default=Path('results/reviewer_followups'))
    p.add_argument('--bootstrap',type=int,default=500)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-features',type=int,default=50000)
    p.add_argument('--feature-budgets',nargs='*',type=int,default=[],help='Optional capped-vocabulary matched-budget repeats')
    p.add_argument('--debug-limit',type=int,default=0,help='For smoke tests ONLY; NOT reportable')
    p.add_argument('--views',nargs='+',choices=VIEWS,default=VIEWS)
    p.add_argument('--validation-behaviors',type=Path,help='Explicit validation TSV; requires --test-behaviors')
    p.add_argument('--test-behaviors',type=Path,help='Explicit future/held-back TSV; never automatically establishes freshness')
    p.add_argument('--evaluation-news',action='append',type=Path,default=[],help='Additional evaluation news TSV (repeatable); never used to fit')
    p.add_argument('--synthetic',action='store_true',help='Mark explicitly synthetic inputs; their numbers are never research evidence')
    a=p.parse_args();root=a.data_root.expanduser().resolve();out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if bool(a.validation_behaviors)!=bool(a.test_behaviors):p.error('Supply both --validation-behaviors and --test-behaviors')
    train_dir=root/'MINDsmall_train';dev_dir=root/'MINDsmall_dev'
    required=[train_dir/'news.tsv',train_dir/'behaviors.tsv']
    if a.validation_behaviors:required.extend([a.validation_behaviors,a.test_behaviors])
    else:required.extend([dev_dir/'news.tsv',dev_dir/'behaviors.tsv'])
    for fp in required+a.evaluation_news:
        if not fp.is_file():p.error(f'Missing {fp}')
    t0=time.perf_counter()
    train_news=load_news(train_dir/'news.tsv');all_news=dict(train_news);news_merge_audit=[]
    # Train-first avoids silently using later versions of training article fields.
    eval_news_files=([dev_dir/'news.tsv'] if not a.validation_behaviors else [])+a.evaluation_news
    for fp in eval_news_files:
        added=0;conflicts=0
        for nid,doc in load_news(fp).items():
            if nid in all_news:
                conflicts+=int(doc!=all_news[nid])
            else:all_news[nid]=doc;added+=1
        news_merge_audit.append({'path':str(fp.resolve()),'added_items':added,'conflicting_existing_items':conflicts})
    train_behavior=load_behaviors(train_dir/'behaviors.tsv',require_mixed_labels=False)
    if not train_behavior:raise ValueError('No valid training behavior rows')
    if a.validation_behaviors:
        val=sorted(load_behaviors(a.validation_behaviors),key=lambda r:(r['time'],r['id']))
        test=sorted(load_behaviors(a.test_behaviors),key=lambda r:(r['time'],r['id']))
        if a.debug_limit:val=val[:a.debug_limit];test=test[:a.debug_limit]
        if not val or not test:raise ValueError('Explicit validation and test must each have eligible impressions')
        if max(r['time'] for r in train_behavior)>=min(r['time'] for r in val):raise ValueError('Explicit validation must be strictly after train')
        if max(r['time'] for r in val)>=min(r['time'] for r in test):raise ValueError('Explicit test must be strictly after validation')
        dev=val+test
    else:
        dev=load_behaviors(dev_dir/'behaviors.tsv');dev.sort(key=lambda r:(r['time'],r['id']))
        if a.debug_limit:dev=dev[:a.debug_limit]
        cut=len(dev)//2
        if cut<1:raise RuntimeError('Not enough dev samples')
        test=dev[cut:];val=dev[:cut]
        if max(r['time'] for r in val)>min(r['time'] for r in test):raise RuntimeError('Time split incorrect')
    missing_candidates={nid for row in dev for nid,_ in row['candidates'] if nid not in all_news}
    if missing_candidates:raise ValueError(f'{len(missing_candidates)} candidate news IDs unresolved; supply complete --evaluation-news')
    ids=sorted(all_news);lookup={nid:i for i,nid in enumerate(ids)}
    users=np.array([r['user'] for r in test])
    history_len=np.array([len(r['history']) for r in test])
    # Rarity: clicked-item SUBCATEGORY frequency in TRAIN positive candidate exposure.
    subpos=Counter();pop=Counter()
    for r in train_behavior:
        pop.update(r['history'])
        for nid,y in r['candidates']:
            if y:
                pop[nid]+=1
                if nid in all_news:subpos[all_news[nid]['subcategory']]+=1
    pos_subcat=[all_news.get(next((nid for nid,y in r['candidates'] if y),''),{}).get('subcategory','') for r in test]
    threshold=int(np.median(list(subpos.values()))) if subpos else 0
    rare=np.array([subpos[x]<=threshold for x in pos_subcat])
    actual_cases={key:{} for key in CASE_KEYS}
    # Fixed case IDs are from earlier user run. In addition select R2 by pairwise subcategory/full ranks.
    output={'protocol':{'data':'MIND-small native TSV','train_fit':'official train only',
        'validation':'explicit chronological validation file' if a.validation_behaviors else 'chronologically earlier half of official dev',
        'test':'explicit chronological test file; freshness not independently established' if a.test_behaviors else 'chronologically later half of official dev',
        'scope':'exploratory; no automatic claim of untouched or single-blind evaluation',
        'debug_not_for_paper':bool(a.debug_limit),'synthetic_not_for_paper':bool(a.synthetic or 'fixtures' in root.parts),
        'bootstrap_cluster':'user','bootstrap':a.bootstrap,
        'training_behavior_filter':'all deduplicated valid training rows retained, including single-class/empty candidate sets; histories retained',
        'evaluation_behavior_filter':'deduplicated impressions with at least one positive and one negative candidate',
        'seed':a.seed,'ngram_range':[1,2],'max_features':a.max_features,
        'score':'mean-pooled TF-IDF history dot candidate'},
        'counts':{'train_news':len(train_news),'all_news':len(all_news),'train_impressions':len(train_behavior),
        'validation_impressions':len(val),'test_impressions':len(test)},'metrics':{},'costs':{},'slices':{},'comparisons':{},'cases':{},
        'runtime_environment':{'python':platform.python_version(),'platform':platform.platform(),
            'numpy':np.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__},
        'availability_audit':{'status':'NOT verifiable from standard MIND news.tsv: publication and metadata creation timestamps absent',
        'impression_timestamps_present':True,'url_field_present':True,
        'news_precedence':'train first, then first evaluation source containing an unseen ID; conflicting later versions ignored',
        'news_merge_sources':news_merge_audit,
        'claim':'Do not assert article publication-time availability or full absence of temporal leakage.'}}
    test_metric={};val_metric={};models={}; saved_full=None
    budgets=[a.max_features]+[v for v in a.feature_budgets if v!=a.max_features]
    for budget in budgets:
        for v in a.views:
            kind=v if budget==a.max_features else f'{v}_cap{budget}'
            print('Running',kind,flush=True)
            begin=time.perf_counter();vect=TfidfVectorizer(stop_words='english',max_features=budget,ngram_range=(1,2))
            fitdocs=[view_text(train_news[nid],v) for nid in sorted(train_news)]
            vect.fit(fitdocs);build=time.perf_counter()-begin
            begin=time.perf_counter()
            X=vect.transform([view_text(all_news[nid],v) for nid in ids]).tocsr()
            transform=time.perf_counter()-begin
            scoring_begin=time.perf_counter();metrics_by_split={};selected={};all_scores={}
            for split_name,rows in [('validation',val),('test',test)]:
                arr=np.full((len(rows),4),np.nan)
                for i,r in enumerate(rows):
                    hist_ix=[lookup[n] for n in r['history'] if n in lookup]
                    profile=sparse.csr_matrix(X[hist_ix].mean(axis=0)) if hist_ix else sparse.csr_matrix((1,X.shape[1]))
                    nids=[nid for nid,_ in r['candidates']]
                    loc=[lookup.get(nid,-1) for nid in nids]
                    scores=np.zeros(len(loc))
                    valid=[j for j,q in enumerate(loc) if q>=0]
                    if valid and hist_ix:scores[valid]=(X[[loc[j] for j in valid]]@profile.T).toarray().ravel()
                    yy=[y for _,y in r['candidates']]
                    arr[i]=metrics(yy,scores)
                    if split_name=='test':
                        # Case evidence is indexed by (impression_id, clicked ID), not by ID alone.
                        for j,(nid,label) in enumerate(r['candidates']):
                            key=(r['id'],nid)
                            if label and key in actual_cases:
                                d=actual_cases[key];d['impression_id']=r['id'];d['clicked_id']=nid
                                d['clicked_title']=all_news.get(nid,{}).get('title','');d['user_id']=r['user']
                                d['timestamp']=r['time'].isoformat();d['candidate_count']=len(nids)
                                d['history_recent_titles']=[all_news.get(h,{}).get('title','') for h in r['history'][-5:]]
                                d['views']=d.get('views',{});d['views'][kind]={'rank':rank_of(yy,scores,j),
                                 'score':round(float(scores[j]),9),'top_positive_contributions':sparse_explain(vect,profile,X[loc[j]],6) if loc[j]>=0 else []}
                    # Store subcategory-vs-full case shortlist cheaply, no all-candidate scores persisted.
                    if split_name=='test' and budget==a.max_features:
                        for j,(nid,y) in enumerate(r['candidates']):
                            if y:
                                selected[(i,nid)]=rank_of(yy,scores,j)
                metrics_by_split[split_name]=arr
                output['metrics'].setdefault(kind,{})[split_name]={k:round(float(np.nanmean(arr[:,j])),7) for j,k in enumerate(METRICS)}
            score_sec=time.perf_counter()-scoring_begin
            output['costs'][kind]={'fit_seconds':round(build,3),'transform_all_news_seconds':round(transform,3),
                'score_and_metric_both_dev_halves_seconds':round(score_sec,3),'score_and_metric_ms_per_impression':round(1000*score_sec/len(dev),5),
                'vocab_size':len(vect.vocabulary_),'matrix_nonzeros':int(X.nnz),'matrix_megabytes':round((X.data.nbytes+X.indices.nbytes+X.indptr.nbytes)/1e6,3),
                'process_peak_rss_mb_since_start':mem_mb(),
                'note':'RSS is process peak since start, not incremental per-view memory; rerun each view in isolation for peak comparison'}
            test_metric[kind]=metrics_by_split['test'];val_metric[kind]=metrics_by_split['validation']
            if budget==a.max_features:models[kind]=selected
            # Actual value-level example from a known test case, not a fabricated vector.
            if kind=='full':
                for k,d in actual_cases.items():
                    if 'views' in d and 'full' in d['views']:
                        output['processed_example']={'item_id':d['clicked_id'],'raw_title':d['clicked_title'],
                          'fitted_nonzero_terms':d['views']['full']['top_positive_contributions'],
                          'interpretation':'terms are nonzero *score contributions* (candidate TF-IDF weight × mean history TF-IDF weight)'}
                        break
            # Repeated inference-only timing on a fixed deterministic subset (no metrics).
            sample=test[:min(300,len(test))]
            def inference_only(rr):
                hx=[lookup[n] for n in rr['history'] if n in lookup]
                if not hx:return 0
                prof=sparse.csr_matrix(X[hx].mean(axis=0))
                ix=[lookup[n] for n,_ in rr['candidates'] if n in lookup]
                if not ix:return 0
                return X[ix]@prof.T
            for rr in sample[:min(20,len(sample))]:inference_only(rr)  # warmup
            timings=[]
            for rep in range(3):
                tt=time.perf_counter()
                for rr in sample:inference_only(rr)
                timings.append((time.perf_counter()-tt)*1000/max(len(sample),1))
            output['costs'][kind]['inference_only_ms_per_impression_repeated']=[round(float(t),5) for t in timings]
            output['costs'][kind]['inference_only_ms_per_impression_median']=round(float(np.median(timings)),5)
            output['costs'][kind]['inference_timing_sample_impressions']=len(sample)
            X=None;vect=None
    print('Calculating user-cluster paired confidence intervals',flush=True)
    refs=[('full','subcategory_only'),('full','title'),('full','category_only'),('subcategory_only','category_only')]
    for aa,bb in refs:
        if aa in test_metric and bb in test_metric:
            output['comparisons'][f'{aa}_minus_{bb}']=cluster_ci(test_metric[aa],test_metric[bb],users,a.bootstrap,a.seed)
    groups={'history_0':history_len==0,'history_1_5':(history_len>=1)&(history_len<=5),
            'history_6_20':(history_len>=6)&(history_len<=20),'history_21plus':history_len>=21,
            'rare_positive_subcategory':rare,'frequent_positive_subcategory':~rare}
    for group,mask in groups.items():
        ix=np.flatnonzero(mask)
        output['slices'][group]={'n_impressions':len(ix),'definition':'Rare means train positive-count <= train subcategory median' if group.startswith('rare') else '',
                                  'metrics':{m:grouped_metric(arr,ix) for m,arr in test_metric.items()}}
    output['cases']={f'{a0}/{b0}':case for (a0,b0),case in actual_cases.items() if case}
    # R2 data-grounded extra case: largest rank help/hurt difference FULL vs subcategory.
    if 'full' in models and 'subcategory_only' in models:
        common=set(models['full'])&set(models['subcategory_only'])
        if common:
            best=max(sorted(common),key=lambda key:(abs(models['full'][key]-models['subcategory_only'][key]),-key[0],key[1]))
            r=test[best[0]]
            output['r2_candidate']={'test_index':int(best[0]),'impression_id':r['id'],'clicked_id':best[1],
                 'clicked_title':all_news.get(best[1],{}).get('title',''),'timestamp':r['time'].isoformat(),
                 'history_recent_titles':[all_news.get(h,{}).get('title','') for h in r['history'][-5:]],
                 'positive_item_ranks':{name:rank.get(best) for name,rank in models.items()},
                 'note':'R2 candidate selected post hoc by rank difference: exploratory example, not confirmatory causal test'}
    output['runtime_total_seconds']=round(time.perf_counter()-t0,3)
    (out/'followups_results.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    import csv as csvmod
    with open(out/'pairwise_ci.csv','w',newline='') as f:
        w=csvmod.writer(f);w.writerow(['comparison','metric','delta','ci_low','ci_high'])
        for comp,c in output['comparisons'].items():
            for key,m in c['metrics'].items():w.writerow([comp,key,m['delta'],*m['95CI']])
    with open(out/'costs.csv','w',newline='') as f:
        names=list(next(iter(output['costs'].values())).keys());w=csvmod.DictWriter(f,fieldnames=['view']+names);w.writeheader()
        for k,v in output['costs'].items():w.writerow({'view':k,**v})
    (out/'case_evidence.json').write_text(json.dumps({'cases':output['cases'],'r2_candidate':output.get('r2_candidate'),
      'processed_example':output.get('processed_example')},indent=2),encoding='utf-8')
    if a.debug_limit or output['protocol']['synthetic_not_for_paper']:
        (out/'NOT_FOR_PAPER.txt').write_text('DEBUG OR SYNTHETIC INPUT: do not cite numbers as research results\n')
    print('Saved',out/'followups_results.json',flush=True)

if __name__=='__main__':main()
