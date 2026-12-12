#!/usr/bin/env python3
"""Follow-up MIND-small analysis: statistics, subgroup paired CIs and a validation-tuned recency baseline.
Re-evaluates frozen article views from train only. Existing held-out test has been explored;
new findings must be labeled exploratory, not a fresh confirmatory test.
"""
import argparse, json, time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from MIND_Reviewer_Followups.run_followups import (load_news,load_behaviors,view_text,metrics,cluster_ci,
                                                    VIEWS,METRICS)

def score_set(rows, X, lookup, halflife=None):
    out=np.full((len(rows),4),np.nan)
    for i,r in enumerate(rows):
        hist=[lookup[h] for h in r['history'] if h in lookup]
        if hist:
            if halflife is None: prof=sparse.csr_matrix(X[hist].mean(axis=0))
            else:
                age=np.arange(len(hist)-1,-1,-1,dtype=np.float64)
                w=np.exp2(-age/halflife);w/=w.sum()
                prof=sparse.csr_matrix(X[hist].multiply(w[:,None]).sum(axis=0))
        else:prof=sparse.csr_matrix((1,X.shape[1]))
        idx=[lookup[n] for n,_ in r['candidates'] if n in lookup]
        # all scored candidates required; fail loudly if dataset is incomplete
        if len(idx)!=len(r['candidates']):raise ValueError('Unresolved candidate news ID; verify train/dev news union')
        scores=(X[idx]@prof.T).toarray().reshape(-1)
        out[i]=metrics([label for _,label in r['candidates']],scores)
    return out

def sample_group_ci(a,b,users,mask,bootstrap,seed):
    sel=np.asarray(mask,dtype=bool)
    if sel.sum()<2:return None
    return cluster_ci(a[sel],b[sel],np.asarray(users)[sel],bootstrap,seed)

def compute_stats(train,dev,news_train,news_all):
    pos=sum(sum(label for _,label in r['candidates']) for r in train)
    cand=sum(len(r['candidates']) for r in train)
    hist=sum(len(r['history']) for r in train)
    return {'train_unique_users':len({r['user'] for r in train}),
            'dev_unique_users':len({r['user'] for r in dev}),
            'train_unique_articles':len(news_train),'combined_unique_articles':len(news_all),
            'train_impressions':len(train),'dev_impressions':len(dev),
            'train_labeled_candidate_exposures':cand,'train_positive_candidate_exposures':pos,
            'train_history_click_occurrences':hist,
            'observed_train_positive_rate':pos/cand if cand else None,
            'user_article_matrix_density_proxy':pos/(len({r['user'] for r in train})*len(news_train)) if train and news_train else None,
            'density_warning':'Proxy is positive exposures per user*article cells, not unique user-item interaction density; repeat clicks possible.'}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',required=True,type=Path)
    ap.add_argument('--out-dir',type=Path,default=Path('results/extra_review'))
    ap.add_argument('--bootstrap',type=int,default=500)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--max-features',type=int,default=50000)
    ap.add_argument('--halflives',nargs='+',type=float,default=[3,10,30])
    ap.add_argument('--skip-baseline',action='store_true',help='Only compute subgroup intervals and statistics')
    ap.add_argument('--debug-limit',type=int,default=0,help='Smoke tests only; do not cite these results')
    args=ap.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    root=args.data_root
    train_news=load_news(root/'MINDsmall_train/news.tsv')
    news_all={**load_news(root/'MINDsmall_dev/news.tsv'),**train_news}
    train=load_behaviors(root/'MINDsmall_train/behaviors.tsv',require_mixed_labels=False)
    dev=sorted(load_behaviors(root/'MINDsmall_dev/behaviors.tsv'),key=lambda r:(r['time'],r['id']))
    if args.debug_limit:train=train[:args.debug_limit];dev=dev[:args.debug_limit]
    val,test=dev[:len(dev)//2],dev[len(dev)//2:]
    if not val or not test:raise ValueError('Not enough validation/test impressions')
    report={'protocol':{'fitted_on':'train news only','validation':'earlier dev half','heldout':'later dev half (previously examined; exploratory)',
      'seed':args.seed,'user_bootstrap':args.bootstrap,'max_features':args.max_features,'debug':bool(args.debug_limit),
      'news_precedence':'train article fields take precedence over dev duplicates',
      'training_behavior_filter':'all valid deduplicated rows including single-class candidate sets'},
      'statistics':compute_stats(train,dev,train_news,news_all),'subgroup_ci':{},'recency_baseline':{}}
    ids=sorted(news_all);lookup={n:i for i,n in enumerate(ids)}
    users=np.array([r['user'] for r in test]);hist=np.array([len(r['history']) for r in test])
    pos_sub=Counter()
    for r in train:
        for nid,lab in r['candidates']:
            if lab and nid in news_all:pos_sub[news_all[nid]['subcategory']]+=1
    rare_thresh=int(np.median(list(pos_sub.values()))) if pos_sub else 0
    # one group per impression: rarity of first clicked item; avoids misalignment for multi-click impressions
    rare=np.array([pos_sub[news_all[next(n for n,y in r['candidates'] if y)]['subcategory']]<=rare_thresh for r in test])
    masks={'history_0':hist==0,'history_1_5':(hist>=1)&(hist<=5),'history_6_20':(hist>=6)&(hist<=20),
        'history_21plus':hist>=21,'rare_clicked_subcategory':rare,'frequent_clicked_subcategory':~rare}
    arrays={}; full_X=None
    for view in ('title','subcategory_only','full'):
        start=time.perf_counter(); print('Fitting/scoring',view,flush=True)
        vectorizer=TfidfVectorizer(stop_words='english',ngram_range=(1,2),max_features=args.max_features)
        vectorizer.fit([view_text(train_news[n],view) for n in sorted(train_news)])
        X=vectorizer.transform([view_text(news_all[n],view) for n in ids]).tocsr()
        arrays[view]=score_set(test,X,lookup)
        if view=='full':full_X=X;full_v=vectorizer
        print(view,'done',round(time.perf_counter()-start,1),'s',flush=True)
    for name,mask in masks.items():
        report['subgroup_ci'][name]={'n_impressions':int(mask.sum()),'full_minus_subcategory_only':sample_group_ci(arrays['full'],arrays['subcategory_only'],users,mask,args.bootstrap,args.seed),
                                     'full_minus_title':sample_group_ci(arrays['full'],arrays['title'],users,mask,args.bootstrap,args.seed)}
    if not args.skip_baseline:
        # Validation determines hyperparameter, not test. Candidate sets identical across half-lives.
        valid=[]
        for h in args.halflives:
            print('Recency half-life',h,flush=True)
            va=score_set(val,full_X,lookup,halflife=h)
            valid.append({'half_life_clicks':h,'validation':dict(zip(METRICS,np.nanmean(va,axis=0).tolist()))})
        selected=sorted(valid,key=lambda d:(-d['validation']['nDCG@5'],d['half_life_clicks']))[0]
        test_recency=score_set(test,full_X,lookup,halflife=selected['half_life_clicks'])
        report['recency_baseline']={'candidates':valid,'selected_half_life_clicks':selected['half_life_clicks'],
          'heldout_metrics':dict(zip(METRICS,np.nanmean(test_recency,axis=0).tolist())),
          'paired_vs_mean_full':cluster_ci(test_recency,arrays['full'],users,args.bootstrap,args.seed),
          'selection_warning':'Chosen on validation, but heldout had been analyzed in earlier reports. Treat as exploratory; a fresh future holdout is needed for confirmatory analysis.'}
    out=args.out_dir/'extra_results.json';out.write_text(json.dumps(report,indent=2))
    print('Saved',out)
if __name__=='__main__':main()
