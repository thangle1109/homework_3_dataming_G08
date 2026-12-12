#!/usr/bin/env python3
"""MIND-small reviewer follow-ups: matched TF-IDF views, paired USER cluster CIs,
slices, reproducible case ranks/feature contributions, cost and evidence audit.
Requires native headerless MIND news.tsv / behaviors.tsv. No held-out label fit.
This is a NEW run; report numbers only after running on full MIND-small.
"""
import argparse, csv, json, math, os, platform, sys, time
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
try:
    import resource
except ImportError:  # Windows has no standard-library peak-RSS API.
    resource = None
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
    if resource is None:return None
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

def popularity_counts(rows):
    """Match the historical train-only MostPop definition, including history clicks."""
    counts=Counter()
    for row in rows:
        counts.update(row['history'])
        counts.update(n for n,label in row['candidates'] if label)
    return counts

def popularity_scores(row,counts):
    return np.asarray([counts[n] for n,_ in row['candidates']],dtype=float)

def sparse_scores(row,candidate_X,lookup,history_X=None):
    """Candidate/history matrices may differ for frozen-vocabulary field masking."""
    history_X=candidate_X if history_X is None else history_X
    hx=[lookup[n] for n in row['history'] if n in lookup]
    profile=sparse.csr_matrix(history_X[hx].mean(axis=0)) if hx else sparse.csr_matrix((1,history_X.shape[1]))
    loc=[lookup.get(n,-1) for n,_ in row['candidates']]
    scores=np.zeros(len(loc)); valid=[j for j,q in enumerate(loc) if q>=0]
    if valid and hx:scores[valid]=(candidate_X[[loc[j] for j in valid]]@profile.T).toarray().ravel()
    return scores

def top_five_quality(row,scores,news):
    """Descriptive taxonomy diversity and novelty, not satisfaction/explanation quality."""
    order=np.argsort(-np.asarray(scores),kind='stable')[:5]
    cats=[news.get(row['candidates'][int(j)][0],{}).get('category','') for j in order]
    known=[c for c in cats if c]
    hist={news.get(n,{}).get('category','') for n in row['history']}-{''}
    # Unknown categories are omitted rather than counted as novel categories.
    diversity=len(set(known))/len(known) if known else np.nan
    novelty=sum(c not in hist for c in known)/len(known) if known and hist else np.nan
    return np.asarray([diversity,novelty],dtype=float)

def evaluate_ranker(rows,score_fn,news):
    arr=np.empty((len(rows),len(METRICS)));quality=np.empty((len(rows),2))
    for i,row in enumerate(rows):
        scores=np.asarray(score_fn(row),dtype=float)
        if scores.shape!=(len(row['candidates']),) or not np.isfinite(scores).all():
            raise ValueError('Ranker must return one finite score per candidate in original order')
        arr[i]=metrics([y for _,y in row['candidates']],scores)
        quality[i]=top_five_quality(row,scores,news)
    return arr,quality

def user_bootstrap_models(arrays,users,bootstrap,seed):
    """One shared user resample supplies means and every paired contrast cheaply."""
    if bootstrap<1:raise ValueError('bootstrap must be positive')
    names=list(arrays)
    cube=np.stack([arrays[n] for n in names],axis=1)
    good=np.isfinite(cube).all(axis=(1,2))
    if not good.any():raise ValueError('No common finite impressions for bootstrap')
    cube=cube[good];u=np.asarray(users)[good]
    unique,inv=np.unique(u,return_inverse=True)
    flat=cube.reshape(len(cube),-1)
    sums=np.zeros((len(unique),flat.shape[1]));np.add.at(sums,inv,flat)
    counts=np.bincount(inv,minlength=len(unique)).astype(float)
    rng=np.random.default_rng(seed);boot=np.empty((bootstrap,len(names),len(METRICS)))
    for j in range(bootstrap):
        selected=rng.integers(len(unique),size=len(unique))
        weights=np.bincount(selected,minlength=len(unique))
        boot[j]=(weights@sums/(weights@counts)).reshape(len(names),len(METRICS))
    return names,cube.mean(axis=0),boot,{'users':len(unique),'paired_impressions':int(good.sum()),
        'omitted_nonfinite_impressions':int((~good).sum())}

def uncertainty_summary(arrays,users,bootstrap,seed,primary_names=None,scope='primary',stability_bootstrap=0):
    total=max(bootstrap,stability_bootstrap)
    names,means,draws,counts=user_bootstrap_models(arrays,users,total,seed)
    intervals={};comparisons={}
    for i,name in enumerate(names):
        ci=np.percentile(draws[:bootstrap,i],[2.5,97.5],axis=0)
        intervals[name]={**counts,'metrics':{m:{'mean':round(float(means[i,z]),8),
            '95CI':[round(float(v),8) for v in ci[:,z]]} for z,m in enumerate(METRICS)}}
    selected=set(names if scope=='all' else (primary_names or names))
    pairs=[(i,j) for i,j in combinations(range(len(names)),2) if names[i] in selected and names[j] in selected]
    # Keep historical comparison orientation so consumers retain their existing keys.
    preferred=[('full','subcategory_only'),('full','title'),('full','category_only'),
               ('subcategory_only','category_only'),('full','MostPop')]
    preferred_set=set(preferred)
    for i,j in pairs:
        if (names[j],names[i]) in preferred_set:i,j=j,i
        ci=np.percentile(draws[:bootstrap,i]-draws[:bootstrap,j],[2.5,97.5],axis=0)
        comparisons[f'{names[i]}_minus_{names[j]}']={**counts,'metrics':{m:{
            'delta':round(float(means[i,z]-means[j,z]),8),
            '95CI':[round(float(v),8) for v in ci[:,z]]} for z,m in enumerate(METRICS)}}
    stability={'status':'not_run' if stability_bootstrap<=bootstrap else 'completed',
        'base_resamples':bootstrap,'larger_resamples':stability_bootstrap or None,
        'scope':'Monte Carlo sensitivity of interval endpoints; not convergence, run variance, or a fresh holdout',
        'nested_prefix':True,'seed':seed,'comparisons':{}}
    if stability_bootstrap>bootstrap:
        for i,j in pairs:
            if (names[j],names[i]) in preferred_set:i,j=j,i
            small=np.percentile(draws[:bootstrap,i]-draws[:bootstrap,j],[2.5,97.5],axis=0)
            large=np.percentile(draws[:,i]-draws[:,j],[2.5,97.5],axis=0)
            stability['comparisons'][f'{names[i]}_minus_{names[j]}']={m:{
                'base_95CI':small[:,z].tolist(),'larger_95CI':large[:,z].tolist(),
                'endpoint_change':(large[:,z]-small[:,z]).tolist(),
                'zero_inclusion_changed':bool((small[0,z]<=0<=small[1,z])!=(large[0,z]<=0<=large[1,z]))}
                for z,m in enumerate(METRICS)}
    return intervals,comparisons,stability

def composition_summary(rows,news,train_news):
    candidate_ids={n for row in rows for n,_ in row['candidates']}
    candidate_count=sum(len(row['candidates']) for row in rows)
    clicked=Counter(news.get(n,{}).get('category','unknown') for row in rows for n,y in row['candidates'] if y)
    hist=np.asarray([len(row['history']) for row in rows])
    return {'impressions':len(rows),'users':len({r['user'] for r in rows}),
        'candidate_exposures':candidate_count,'unique_candidate_items':len(candidate_ids),
        'train_unseen_candidate_exposures':sum(n not in train_news for row in rows for n,_ in row['candidates']),
        'train_unseen_positive_exposures':sum(n not in train_news for row in rows for n,y in row['candidates'] if y),
        'mean_candidates':candidate_count/len(rows),'mean_history_length':float(hist.mean()),
        'zero_history_share':float(np.mean(hist==0)),'history_21plus_share':float(np.mean(hist>=21)),
        'clicked_category_counts':dict(sorted(clicked.items()))}

def topic_overlap_diagnostics(rows,news):
    """Association of history taxonomy overlap with click, without a causal claim."""
    output={}
    for field in ('category','subcategory'):
        auc=[];positive=[];negative=[]
        for row in rows:
            hist={news.get(n,{}).get(field,'') for n in row['history']}-{''}
            if not hist:continue
            yy=[y for _,y in row['candidates']]
            scores=[float(news.get(n,{}).get(field,'') in hist) for n,_ in row['candidates']]
            positive.append(float(np.mean([s for s,y in zip(scores,yy) if y])))
            negative.append(float(np.mean([s for s,y in zip(scores,yy) if not y])))
            # Binary-score AUC: P(pos=1,neg=0) + half the tied pairs.
            auc.append(.5+.5*(positive[-1]-negative[-1]))
        output[field]={'eligible_impressions':len(auc),
            'mean_within_impression_overlap_auc':float(np.mean(auc)) if auc else None,
            'mean_clicked_overlap_share':float(np.mean(positive)) if positive else None,
            'mean_nonclicked_overlap_share':float(np.mean(negative)) if negative else None}
    return {'scope':'Exploratory association; taxonomy overlap is a model signal, not a causal explanation',**output}

def category_history_diagnostics(rows,news,arrays,bootstrap,seed,min_impressions):
    categories=np.asarray([news.get(next(n for n,y in r['candidates'] if y),{}).get('category','unknown') for r in rows])
    high=np.asarray([len(r['history'])>=21 for r in rows]);users=np.asarray([r['user'] for r in rows])
    output={'scope':'Exploratory category stratification; cannot isolate a causal history effect',
        'category_assignment':'category of first clicked candidate in original order, one stratum per impression',
        'high_history_definition':'at least 21 raw history IDs','minimum_high_history_impressions_for_ci':min_impressions,
        'categories':{},'common_category_standardized_point_differences':{}}
    references=[(aa,bb) for aa,bb in [('full','subcategory_only'),('full','title')] if aa in arrays and bb in arrays]
    eligible=[]
    for category in sorted(set(categories)):
        category_mask=categories==category;hi=category_mask&high;lo=category_mask&~high
        entry={'high_history_impressions':int(hi.sum()),'other_history_impressions':int(lo.sum()),
            'high_history_metrics':{m:grouped_metric(arr,np.flatnonzero(hi)) for m,arr in arrays.items()},
            'other_history_metrics':{m:grouped_metric(arr,np.flatnonzero(lo)) for m,arr in arrays.items()},
            'high_history_comparisons':{}}
        if hi.sum()>=min_impressions:
            for aa,bb in references:
                entry['high_history_comparisons'][f'{aa}_minus_{bb}']=cluster_ci(arrays[aa][hi],arrays[bb][hi],users[hi],bootstrap,seed)
        if hi.any() and lo.any():eligible.append((category_mask,hi,lo))
        output['categories'][str(category)]=entry
    # Both groups get the same pooled category weights; point diagnostics only.
    total=sum(int(mask.sum()) for mask,_,_ in eligible)
    if total:
        for aa,bb in references:
            result={}
            for name,z in [('history_21plus',1),('other_history',2)]:
                value=sum(entry[0].sum()/total*np.nanmean(arrays[aa][entry[z]]-arrays[bb][entry[z]],axis=0)
                    for entry in eligible)
                result[name]=dict(zip(METRICS,[float(v) for v in value]))
            output['common_category_standardized_point_differences'][f'{aa}_minus_{bb}']=result
    output['standardization_note']='Descriptive point differences on categories represented in both groups, weighted by their pooled impression counts; no CI or causal interpretation'
    return output

def load_external_scores(paths,split_rows):
    """Require exact split/impression/item coverage for every external model."""
    expected={(split,row['id'],nid) for split,rows in split_rows.items() for row in rows for nid,_ in row['candidates']}
    models={}
    for path in paths:
        with Path(path).open(encoding='utf-8',newline='') as stream:
            reader=csv.DictReader(stream)
            if set(reader.fieldnames or [])!={'split','impression_id','news_id','model','score'}:
                raise ValueError(f'{path}: expected CSV fields split,impression_id,news_id,model,score')
            for line,row in enumerate(reader,2):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f'{path}:{line}: malformed external score field count')
                model=row['model'].strip();key=(row['split'],row['impression_id'],row['news_id'])
                if not model:raise ValueError(f'{path}:{line}: empty model name')
                if key not in expected:raise ValueError(f'{path}:{line}: unexpected external score key {key}')
                target=models.setdefault(model,{})
                if key in target:raise ValueError(f'{path}:{line}: duplicate external score for {model}/{key}')
                try:value=float(row['score'])
                except (TypeError,ValueError):raise ValueError(f'{path}:{line}: invalid external score') from None
                if not math.isfinite(value):raise ValueError(f'{path}:{line}: nonfinite external score')
                target[key]=value
    for model,values in models.items():
        missing=expected-set(values)
        if missing:raise ValueError(f'{model}: missing {len(missing)} external candidate scores')
    if paths and not models:raise ValueError('External score CSVs contained no models')
    return models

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
    p.add_argument('--zero-history-fallback',action='store_true',help='Additional per-view train-only MostPop fallback variants')
    p.add_argument('--metadata-sensitivity',action='store_true',help='Mask candidate/history taxonomy fields under the frozen Full vocabulary')
    p.add_argument('--bootstrap-stability',type=int,default=0,help='Opt-in larger resample count, e.g. 2000, for Monte Carlo interval sensitivity')
    p.add_argument('--pairwise-scope',choices=['primary','all'],default='primary',help='Primary = six base views, MostPop, and optional BPR; all also compares extra variants/caps')
    p.add_argument('--category-min-impressions',type=int,default=30,help='Minimum high-history impressions for category-stratified CIs')
    p.add_argument('--bpr',action='store_true',help='Fit optional train-only BPR-MF baseline')
    p.add_argument('--bpr-factors',type=int,default=32)
    p.add_argument('--bpr-epochs',type=int,default=5)
    p.add_argument('--bpr-learning-rate',type=float,default=.05)
    p.add_argument('--bpr-regularization',type=float,default=.01)
    p.add_argument('--bpr-samples-per-epoch',type=int,default=100000)
    p.add_argument('--synthetic',action='store_true',help='Mark explicitly synthetic inputs; their numbers are never research evidence')
    p.add_argument('--score-csv',action='append',type=Path,default=[],help='External model scores with exact fields split,impression_id,news_id,model,score; require all candidates in both splits')
    a=p.parse_args();root=a.data_root.expanduser().resolve();out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.bootstrap<1:p.error('--bootstrap must be positive')
    if a.bootstrap_stability and a.bootstrap_stability<=a.bootstrap:p.error('--bootstrap-stability must exceed --bootstrap')
    if a.category_min_impressions<2:p.error('--category-min-impressions must be at least 2')
    if bool(a.validation_behaviors)!=bool(a.test_behaviors):p.error('Supply both --validation-behaviors and --test-behaviors')
    if a.metadata_sensitivity and 'full' not in a.views:p.error('--metadata-sensitivity requires full in --views')
    train_dir=root/'MINDsmall_train';dev_dir=root/'MINDsmall_dev'
    required=[train_dir/'news.tsv',train_dir/'behaviors.tsv']
    if a.validation_behaviors:required.extend([a.validation_behaviors,a.test_behaviors])
    else:required.extend([dev_dir/'news.tsv',dev_dir/'behaviors.tsv'])
    for fp in required+a.evaluation_news+a.score_csv:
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
    subpos=Counter();pop=popularity_counts(train_behavior)
    for r in train_behavior:
        for nid,y in r['candidates']:
            if y:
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
        'bootstrap_pairwise_scope':a.pairwise_scope,'bootstrap_stability':a.bootstrap_stability,
        'uncertainty_scope':'conditional on fixed fitted models and observed users; excludes training/rerun variance and multiplicity correction',
        'training_behavior_filter':'all deduplicated valid training rows retained, including single-class/empty candidate sets; histories count toward popularity/BPR',
        'evaluation_behavior_filter':'deduplicated impressions with at least one positive and one negative candidate',
        'seed':a.seed,'ngram_range':[1,2],'max_features':a.max_features,
        'score':'mean-pooled TF-IDF history dot candidate'},
        'counts':{'train_news':len(train_news),'all_news':len(all_news),'train_impressions':len(train_behavior),
        'validation_impressions':len(val),'test_impressions':len(test)},'metrics':{},'costs':{},'slices':{},'comparisons':{},'cases':{},
        'model_definitions':{},'diagnostics':{},
        'runtime_environment':{'python':platform.python_version(),'platform':platform.platform(),
            'numpy':np.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__},
        'availability_audit':{'status':'NOT verifiable from standard MIND news.tsv: publication and metadata creation timestamps absent',
        'impression_timestamps_present':True,'url_field_present':True,
        'news_precedence':'train first, then first evaluation source containing an unseen ID; conflicting later versions ignored',
        'news_merge_sources':news_merge_audit,
        'claim':'Do not assert article publication-time availability or full absence of temporal leakage.'}}
    test_metric={};val_metric={};models={};feed_quality={}
    external_scores=load_external_scores(a.score_csv,{'validation':val,'test':test})
    def register_model(name,split_arrays,split_quality,definition):
        for split,arr in split_arrays.items():
            output['metrics'].setdefault(name,{})[split]={k:round(float(np.nanmean(arr[:,j])),7) for j,k in enumerate(METRICS)}
        test_metric[name]=split_arrays['test'];val_metric[name]=split_arrays['validation']
        feed_quality[name]={split:{key:{'mean':float(np.nanmean(q[:,j])) if np.isfinite(q[:,j]).any() else None,
            'eligible_impressions':int(np.isfinite(q[:,j]).sum())} for j,key in enumerate(('category_diversity_at5','history_category_novelty_at5'))}
            for split,q in split_quality.items()}
        output['model_definitions'][name]=definition
    pop_arrays={};pop_quality={}
    for split,rows in [('validation',val),('test',test)]:
        pop_arrays[split],pop_quality[split]=evaluate_ranker(rows,lambda r:popularity_scores(r,pop),all_news)
    register_model('MostPop',pop_arrays,pop_quality,{'fit':'official train history-click occurrences plus positive candidate exposures only',
        'scoring':'article click count; unseen items get 0; ties retain candidate order'})
    if a.bpr:
        from bpr_baseline import BPRBaseline
        bpr=BPRBaseline(factors=a.bpr_factors,epochs=a.bpr_epochs,learning_rate=a.bpr_learning_rate,
            regularization=a.bpr_regularization,samples_per_epoch=a.bpr_samples_per_epoch,seed=a.seed).fit(train_behavior)
        bpr_arrays={};bpr_quality={}
        for split,rows in [('validation',val),('test',test)]:
            bpr_arrays[split],bpr_quality[split]=evaluate_ranker(rows,bpr.scores,all_news)
        register_model('BPR',bpr_arrays,bpr_quality,bpr.metadata())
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
            scoring_begin=time.perf_counter();metrics_by_split={};quality_by_split={};selected={}
            for split_name,rows in [('validation',val),('test',test)]:
                arr=np.full((len(rows),4),np.nan)
                quality=np.full((len(rows),2),np.nan)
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
                    quality[i]=top_five_quality(r,scores,all_news)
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
                quality_by_split[split_name]=quality
                output['metrics'].setdefault(kind,{})[split_name]={k:round(float(np.nanmean(arr[:,j])),7) for j,k in enumerate(METRICS)}
            score_sec=time.perf_counter()-scoring_begin
            output['costs'][kind]={'fit_seconds':round(build,3),'transform_all_news_seconds':round(transform,3),
                'score_and_metric_both_dev_halves_seconds':round(score_sec,3),'score_and_metric_ms_per_impression':round(1000*score_sec/len(dev),5),
                'vocab_size':len(vect.vocabulary_),'matrix_nonzeros':int(X.nnz),'matrix_megabytes':round((X.data.nbytes+X.indices.nbytes+X.indptr.nbytes)/1e6,3),
                'process_peak_rss_mb_since_start':mem_mb(),
                'note':'RSS is process peak since start, not incremental per-view memory; rerun each view in isolation for peak comparison'}
            register_model(kind,metrics_by_split,quality_by_split,{'fit':'official train news only',
                'view':v,'max_features':budget,'scoring':'mean history TF-IDF dot candidate; empty history gives all-zero scores'})
            if a.zero_history_fallback:
                fallback_arrays={};fallback_quality={}
                for split,rows in [('validation',val),('test',test)]:
                    mask=np.asarray([not r['history'] for r in rows])
                    fallback_arrays[split]=metrics_by_split[split].copy()
                    fallback_arrays[split][mask]=pop_arrays[split][mask]
                    fallback_quality[split]=quality_by_split[split].copy()
                    fallback_quality[split][mask]=pop_quality[split][mask]
                register_model(kind+'_mostpop_fallback',fallback_arrays,fallback_quality,
                    {'base':kind,'fallback':'train-only MostPop for exactly zero raw history IDs; otherwise original sparse scores'})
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
            if kind=='full' and a.metadata_sensitivity:
                # No fit: re-vectorize title text using Full's vocabulary/IDF and normalizer.
                # This removes taxonomy tokens and boundary bigrams rather than training a title model.
                title_X=vect.transform([view_text(all_news[nid],'title') for nid in ids]).tocsr()
                variants=[('full_no_candidate_metadata',title_X,X),('full_no_history_metadata',X,title_X),
                          ('full_no_metadata',title_X,title_X)]
                for name,candidate_X,history_X in variants:
                    split_arrays={};split_quality={}
                    for split,rows in [('validation',val),('test',test)]:
                        split_arrays[split],split_quality[split]=evaluate_ranker(rows,
                            lambda row:sparse_scores(row,candidate_X,lookup,history_X),all_news)
                    register_model(name,split_arrays,split_quality,{'fit':'identical frozen train-fitted Full vocabulary and IDF; no refit',
                        'candidate_metadata_masked':name!='full_no_history_metadata',
                        'history_metadata_masked':name!='full_no_candidate_metadata',
                        'masking':'category/subcategory fields omitted before transform; title vectors re-normalized by frozen vectorizer',
                        'scope':'availability sensitivity, not evidence that titles or metadata were available at impression time'})
                output['metadata_sensitivity']={'status':'completed','frozen_reference':'full',
                    'metadata_fields':['category','subcategory'],'variants':[v[0] for v in variants],
                    'availability':'unverifiable from standard MIND TSV; sensitivity does not resolve temporal provenance'}
            X=None;vect=None
    for name,values in external_scores.items():
        if name in test_metric:raise ValueError(f'External model name {name!r} collides with a built-in model/variant')
        split_arrays={};split_quality={}
        for split,rows in [('validation',val),('test',test)]:
            split_arrays[split],split_quality[split]=evaluate_ranker(rows,
                lambda row:[values[(split,row['id'],nid)] for nid,_ in row['candidates']],all_news)
        register_model(name,split_arrays,split_quality,{'type':'external precomputed scores','sources':[str(fp.resolve()) for fp in a.score_csv],
            'coverage':'exact original candidates in validation and test; duplicate, missing, unexpected and nonfinite scores rejected',
            'provenance_status':'training/validation selection provenance and field-time availability not independently verified; not evidence of a matched train-only fit'})
    print('Calculating user-cluster paired confidence intervals',flush=True)
    primary_names=['MostPop','BPR']+VIEWS+list(external_scores)
    output['metric_cis'],output['comparisons'],output['bootstrap_stability']=uncertainty_summary(
        test_metric,users,a.bootstrap,a.seed,primary_names,a.pairwise_scope,a.bootstrap_stability)
    groups={'history_0':history_len==0,'history_1_5':(history_len>=1)&(history_len<=5),
            'history_6_20':(history_len>=6)&(history_len<=20),'history_21plus':history_len>=21,
            'rare_positive_subcategory':rare,'frequent_positive_subcategory':~rare,
            'any_train_unseen_news_positive':np.asarray([any(n not in train_news and y for n,y in r['candidates']) for r in test]),
            'any_train_unseen_interaction_positive':np.asarray([any(n not in pop and y for n,y in r['candidates']) for r in test]),
            'any_train_unseen_news_candidate':np.asarray([any(n not in train_news for n,_ in r['candidates']) for r in test])}
    definitions={'rare_positive_subcategory':'First clicked subcategory train positive-exposure count <= train subcategory median',
        'frequent_positive_subcategory':'Complement of rare_positive_subcategory',
        'any_train_unseen_news_positive':'At least one clicked candidate ID absent from train news.tsv; not necessarily new in wall-clock time',
        'any_train_unseen_interaction_positive':'At least one clicked candidate ID absent from train history and positive candidate interactions',
        'any_train_unseen_news_candidate':'At least one candidate ID absent from train news.tsv'}
    for group,mask in groups.items():
        ix=np.flatnonzero(mask)
        output['slices'][group]={'n_impressions':len(ix),'definition':definitions.get(group,'Raw history-ID count bin'),
                                  'metrics':{m:grouped_metric(arr,ix) for m,arr in test_metric.items()}}
    zero=groups['history_0']
    output['diagnostics']['zero_history_fallback']={'status':'completed' if a.zero_history_fallback else 'not_requested',
        'zero_history_impressions':int(zero.sum()),'comparisons':{}}
    if a.zero_history_fallback and zero.any():
        for name in list(test_metric):
            if name.endswith('_mostpop_fallback'):
                base=name[:-len('_mostpop_fallback')]
                output['diagnostics']['zero_history_fallback']['comparisons'][name+'_minus_'+base]=cluster_ci(
                    test_metric[name][zero],test_metric[base][zero],users[zero],a.bootstrap,a.seed)
    output.setdefault('metadata_sensitivity',{'status':'not_requested','availability':'unverifiable from standard MIND TSV'})
    if a.metadata_sensitivity:
        output['metadata_sensitivity']['comparisons']={f'{name}_minus_full':cluster_ci(test_metric[name],test_metric['full'],users,a.bootstrap,a.seed)
            for name in output['metadata_sensitivity']['variants']}
    output['diagnostics']['composition']={split:composition_summary(rows,all_news,train_news) for split,rows in [('validation',val),('test',test)]}
    val_ids={n for row in val for n,_ in row['candidates']};test_ids={n for row in test for n,_ in row['candidates']}
    output['diagnostics']['composition']['validation_test_candidate_item_jaccard']=len(val_ids&test_ids)/len(val_ids|test_ids)
    output['diagnostics']['composition']['scope']='Descriptive logged candidate/history/category composition, not an estimate of distribution-shift causality'
    primary_arrays={name:arr for name,arr in test_metric.items() if name in primary_names}
    output['diagnostics']['category_history']=category_history_diagnostics(test,all_news,primary_arrays,
        a.bootstrap,a.seed,a.category_min_impressions)
    output['diagnostics']['topic_overlap']=topic_overlap_diagnostics(test,all_news)
    output['diagnostics']['feed_quality']={'scope':'Descriptive taxonomy proxies; no claim about reader satisfaction, explanation quality or causal benefit',
        'category_diversity_at5':'Distinct known categories divided by known-category items among the first min(5,candidate count) ranked candidates',
        'history_category_novelty_at5':'Share of known top-five categories absent from known history categories; undefined for empty/unknown taxonomy histories',
        'models':feed_quality}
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
    with open(out/'metric_ci.csv','w',newline='') as f:
        w=csvmod.writer(f);w.writerow(['model','metric','mean','ci_low','ci_high','users','impressions'])
        for model,result in output['metric_cis'].items():
            for key,m in result['metrics'].items():w.writerow([model,key,m['mean'],*m['95CI'],result['users'],result['paired_impressions']])
    with open(out/'costs.csv','w',newline='') as f:
        names=list(next(iter(output['costs'].values())).keys());w=csvmod.DictWriter(f,fieldnames=['view']+names);w.writeheader()
        for k,v in output['costs'].items():w.writerow({'view':k,**v})
    (out/'case_evidence.json').write_text(json.dumps({'cases':output['cases'],'r2_candidate':output.get('r2_candidate'),
      'processed_example':output.get('processed_example')},indent=2),encoding='utf-8')
    if a.debug_limit or output['protocol']['synthetic_not_for_paper']:
        (out/'NOT_FOR_PAPER.txt').write_text('DEBUG OR SYNTHETIC INPUT: do not cite numbers as research results\n')
    print('Saved',out/'followups_results.json',flush=True)

if __name__=='__main__':main()
