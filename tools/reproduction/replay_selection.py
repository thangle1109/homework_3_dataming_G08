#!/usr/bin/env python3
"""Replay an externally selected cutoff mask while holding TF-IDF/scoring fixed."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

import probe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--view', required=True)
    parser.add_argument('--indices', type=Path, required=True,
                        help='One-dimensional original feature indices, or full bool mask')
    parser.add_argument('--input-features', type=Path, required=True,
                        help='Pre-pruning indexed features.json exported alongside the TFs')
    parser.add_argument('--fit-only', action='store_true')
    parser.add_argument('--save-scores', action='store_true')
    args = parser.parse_args()
    expected_features = json.loads(args.input_features.read_text())
    selected = np.load(args.indices)
    if selected.dtype == bool:
        assert selected.shape == (len(expected_features),)
        mask = selected.copy()
    else:
        assert selected.ndim == 1 and np.issubdtype(selected.dtype, np.integer)
        assert selected.min() >= 0 and selected.max() < len(expected_features)
        mask = np.zeros(len(expected_features), dtype=bool)
        mask[selected] = True
    assert int(mask.sum()) == 50000

    def forced_limit(self, X, vocabulary, high=None, low=None, limit=None):
        features = [''] * len(vocabulary)
        for term, index in vocabulary.items():
            features[index] = term
        assert features == expected_features, 'Feature order differs from cutoff export'
        indices = np.cumsum(mask) - 1
        for term, old_index in list(vocabulary.items()):
            if mask[old_index]:
                vocabulary[term] = indices[old_index]
            else:
                del vocabulary[term]
        return X[:, np.flatnonzero(mask)]

    CountVectorizer._limit_features = forced_limit
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train = probe.load_news(args.data_root / 'MINDsmall_train/news.tsv')
    news = {**probe.load_news(args.data_root / 'MINDsmall_dev/news.tsv'), **train}
    ids = sorted(news)
    test = None
    if not args.fit_only:
        dev = sorted(probe.load_behaviors(args.data_root / 'MINDsmall_dev/behaviors.tsv'),
                     key=lambda row: (row['time'], row['id']))
        test = dev[len(dev)//2:]
    args.max_features = 50000
    args.baseline_only = True
    args.variants = ['baseline']
    result = probe.run_view(args.view, args, train, news, ids, test)
    result['selection_indices_sha256'] = probe.digest_bytes(args.indices.read_bytes())
    result['input_features_sha256'] = probe.canonical_json_hash(expected_features)
    result['selection_note'] = 'Externally selected cutoff membership; all other fitting/scoring unchanged'
    (args.out_dir / 'replay.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'view': args.view, 'nnz': result['matrix']['nnz'],
                      'metrics': result.get('metrics')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
