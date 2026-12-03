#!/usr/bin/env python3
"""Cross-platform launcher for native MIND-small TSV dataset (standard format).
    python run_mind.py --data-root /path/to/MIND --out-dir results
    python run_mind.py --train-dir /path/to/train --dev-dir /path/to/dev
"""
from pathlib import Path
import argparse, subprocess, sys, zipfile

def resolve_dir(value, role):
    base=Path(value).expanduser().resolve()
    if base.is_dir() and (base/'news.tsv').is_file() and (base/'behaviors.tsv').is_file():return base
    if base.is_dir():
        matches=[p for p in base.rglob('news.tsv') if (p.parent/'behaviors.tsv').is_file()]
        if len(matches)==1:return matches[0].parent
        if len(matches)>1:raise SystemExit(f'Multiple MIND TSV directories found in {base}: '+', '.join(str(m.parent) for m in matches))
    raise SystemExit(f'{role}: expected news.tsv AND behaviors.tsv in {base}. Extract ZIP files first. Could not find them.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,help='Folder containing MINDsmall_train and MINDsmall_dev')
    p.add_argument('--train-dir',type=Path)
    p.add_argument('--dev-dir',type=Path)
    p.add_argument('--out-dir',type=Path,default=Path('results/mind_small'))
    p.add_argument('--bootstrap',type=int,default=200)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--score-csv',action='append',type=Path,default=[])
    p.add_argument('--max-impressions',type=int,default=0,help='Debug only, do not report as experimental results')
    args=p.parse_args()
    if args.data_root:
        root=args.data_root.expanduser().resolve()
        train=args.train_dir or root/'MINDsmall_train'
        dev=args.dev_dir or root/'MINDsmall_dev'
    elif args.train_dir and args.dev_dir:train,dev=args.train_dir,args.dev_dir
    else:p.error('Supply --data-root or both --train-dir and --dev-dir')
    train=resolve_dir(train,'train');dev=resolve_dir(dev,'dev')
    print(f'Train: {train}\nDev:   {dev}\nOutput: {args.out_dir.resolve()}',flush=True)
    cmd=[sys.executable,str(Path(__file__).parent/'evaluation'/'evaluate_mind.py'), '--train-dir',str(train),'--dev-dir',str(dev),'--out-dir',str(args.out_dir),'--bootstrap',str(args.bootstrap),'--seed',str(args.seed)]
    if args.max_impressions:cmd.extend(['--max-impressions',str(args.max_impressions)])
    for fp in args.score_csv:cmd.extend(['--score-csv',str(fp)])
    subprocess.run(cmd,check=True)
    print('\nDone. Review results in:',args.out_dir.resolve())
if __name__=='__main__':main()
