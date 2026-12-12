#!/usr/bin/env python3
"""Select a bounded BPR training budget using train and validation only.

Uses the same eligible chronological dev-half allocation as run_followups.py.
The later half is never passed to a model or scored. Parsing dev labels to
identify eligible impressions is part of that existing split convention; this
does not create a fresh holdout or claim the whole file was unread.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = ROOT / 'experiments' / 'MIND_Reviewer_Followups'
sys.path.insert(0, str(MODEL_DIRECTORY))
from bpr_baseline import BPRBaseline
from run_followups import METRICS, load_behaviors, metrics


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return {'path': str(path), 'bytes': path.stat().st_size,
            'sha256': value.hexdigest()}


def evaluate_validation(model, rows, progress):
    if not rows:
        raise ValueError('Validation must contain eligible impressions')
    values = np.empty((len(rows), len(METRICS)))
    for i, row in enumerate(rows):
        scores = np.asarray(model.scores(row), dtype=float)
        if scores.shape != (len(row['candidates']),) or not np.isfinite(scores).all():
            raise ValueError('BPR must return one finite score per original candidate')
        values[i] = metrics([label for _, label in row['candidates']], scores)
        if (i + 1) % 5000 == 0:
            progress(f'  Scored validation {i + 1}/{len(rows)}')
    if not np.isfinite(values).all():
        raise ValueError('Validation ranking metrics must be finite on every impression')
    return {name: float(values[:, j].mean()) for j, name in enumerate(METRICS)}


def select_budget(train_rows, validation_rows, sample_budgets,
                  samples_per_epoch=100000, seed=42, model_factory=None,
                  progress=print):
    """No heldout rows are accepted by this API or passed to a fitted model."""
    if not train_rows or not validation_rows:
        raise ValueError('Training and validation rows must be nonempty')
    if samples_per_epoch < 1:
        raise ValueError('samples_per_epoch must be positive')
    if not sample_budgets or len(set(sample_budgets)) != len(sample_budgets):
        raise ValueError('Supply at least one unique sample budget')
    if any(budget < 1 or budget % samples_per_epoch for budget in sample_budgets):
        raise ValueError('Every sample budget must be positive and divisible by samples_per_epoch')
    model_factory = BPRBaseline if model_factory is None else model_factory
    candidates = []
    for budget in sorted(sample_budgets):
        config = {'factors': 32, 'epochs': budget // samples_per_epoch,
                  'learning_rate': .05, 'regularization': .01,
                  'samples_per_epoch': samples_per_epoch, 'seed': seed}
        progress(f'Fitting BPR: {budget:,} triples, {config["epochs"]} fixed-budget epochs')
        start = time.perf_counter()
        model = model_factory(**config).fit(train_rows)
        fit_seconds = time.perf_counter() - start
        progress(f'  Fit finished in {fit_seconds:.2f}s; scoring validation only')
        start = time.perf_counter()
        measured = evaluate_validation(model, validation_rows, progress)
        score_seconds = time.perf_counter() - start
        candidates.append({'config': config, 'requested_training_samples': budget,
                           'validation': measured, 'fit_seconds': fit_seconds,
                           'validation_score_seconds': score_seconds,
                           'model_metadata': model.metadata()})
        progress(f'  Validation nDCG@5={measured["nDCG@5"]:.8f}, AUC={measured["AUC"]:.8f}')
    selected_index = max(range(len(candidates)), key=lambda index: (
        candidates[index]['validation']['nDCG@5'],
        candidates[index]['validation']['AUC'],
        -candidates[index]['requested_training_samples']))
    chosen = candidates[selected_index]
    return {'candidates': candidates,
            'selected': {'candidate_index': selected_index, 'config': chosen['config'],
                         'requested_training_samples': chosen['requested_training_samples'],
                         'validation': chosen['validation']},
            'selection_rule': 'highest validation nDCG@5, then highest validation AUC, then smaller training budget'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results/runs/bpr_selection/selection.json'))
    parser.add_argument('--sample-budgets', nargs='+', type=int,
                        default=[500000, 5000000, 20000000])
    parser.add_argument('--samples-per-epoch', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f'Refusing to overwrite an existing selection record: {args.out}')
    root = args.data_root.expanduser().resolve()
    train_path = root / 'MINDsmall_train' / 'behaviors.tsv'
    dev_path = root / 'MINDsmall_dev' / 'behaviors.tsv'
    for path in (train_path, dev_path):
        if not path.is_file():
            parser.error(f'Missing {path}')
    start = time.perf_counter()
    train_rows = load_behaviors(train_path, require_mixed_labels=False)
    # Eligibility and ordering deliberately match the archived evaluator.
    dev_rows = sorted(load_behaviors(dev_path), key=lambda row: (row['time'], row['id']))
    cut = len(dev_rows) // 2
    if not train_rows or cut < 1:
        parser.error('Require training rows and at least two eligible dev impressions')
    validation_rows = dev_rows[:cut]
    if max(row['time'] for row in train_rows) >= validation_rows[0]['time']:
        parser.error('Validation must start strictly after all training impressions')
    if validation_rows[-1]['time'] > dev_rows[cut]['time']:
        parser.error('Chronological dev split is inconsistent')
    later_count = len(dev_rows) - cut
    # Release later rows before fitting and scoring; none reaches select_budget.
    del dev_rows
    try:
        selection = select_budget(train_rows, validation_rows, args.sample_budgets,
                                  args.samples_per_epoch, args.seed,
                                  progress=lambda message: print(message, flush=True))
    except ValueError as error:
        parser.error(str(error))
    versions = {name: importlib.metadata.version(name)
                for name in ('numpy', 'scipy', 'scikit-learn')}
    report = {
        'format_version': 1,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': {
            'scope': 'Exploratory validation selection; no heldout ranking is evaluated here',
            'training': 'all deduplicated official train rows, including single-class impressions',
            'validation': 'chronologically earlier half of mixed-label official dev impressions',
            'dev_parsing': 'Dev labels are parsed only to identify eligible impressions and reproduce the existing half split; later rows are not fitted or scored',
            'heldout_access': 'No later-half rows are passed to any model; no later-half metrics are computed or reported',
            'sampling': 'Epochs are fixed numbers of sampled triples, not full passes over all interactions',
            'refit': 'Refit the selected config deterministically on the same train rows for the final exploratory run',
            'variance': 'Single fixed training seed; ranking intervals do not quantify training-initialization variance'},
        'counts': {'train_impressions': len(train_rows), 'validation_impressions': len(validation_rows),
                   'later_dev_impressions_not_scored': later_count},
        'validation_time_bounds': [validation_rows[0]['time'].isoformat(),
                                   validation_rows[-1]['time'].isoformat()],
        'inputs': {'train_behaviors': fingerprint(train_path), 'dev_behaviors': fingerprint(dev_path)},
        'sources': {str(path.relative_to(ROOT)): fingerprint(path)
                    for path in (Path(__file__).resolve(), MODEL_DIRECTORY / 'bpr_baseline.py',
                                 MODEL_DIRECTORY / 'run_followups.py', ROOT / 'requirements.txt')},
        'environment': {'python': sys.version, 'platform': platform.platform(), 'versions': versions,
                        'versions_sha256': hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()},
        **selection,
        'runtime_total_seconds': time.perf_counter() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'Saved validation-only selection: {args.out}', flush=True)
    return report


if __name__ == '__main__':
    main()
