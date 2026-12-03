#!/usr/bin/env python3
import argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--data-root',required=True,type=Path);a=p.parse_args()
for split in ('MINDsmall_train','MINDsmall_dev'):
 for filename in ('news.tsv','behaviors.tsv'):
  path=a.data_root/split/filename
  if not path.is_file():p.error(f'Missing {path}')
  with path.open(encoding='utf-8') as f:
   line=f.readline().strip('\n')
  expected=8 if filename=='news.tsv' else 5
  if len(line.split('\t'))!=expected:p.error(f'Unexpected columns in {path}: expected {expected}')
  if filename=='news.tsv' and line.lower().startswith('news id'):
   p.error(f'Header detected in {path}; expecting MIND native headerless TSV')
  print(f'OK {path}')
