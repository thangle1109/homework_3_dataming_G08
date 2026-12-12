#!/usr/bin/env python3
"""Isolated TF-IDF reproduction/tie probe; does not modify reported results."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / 'experiments/MIND_Reviewer_Followups/run_followups.py').is_file())
sys.path.insert(0, str(ROOT / 'experiments/MIND_Reviewer_Followups'))
from run_followups import load_news, load_behaviors, view_text, metrics, METRICS, VIEWS


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def array_hash(value, dtype):
    return digest_bytes(np.asarray(value).astype(dtype, copy=False).tobytes())


def canonical_json_hash(value):
    return digest_bytes(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode())


def matrix_summary(matrix):
    canonical = matrix.copy()
    canonical.sort_indices()
    return {
        'shape': list(matrix.shape), 'nnz': int(matrix.nnz),
        'data_dtype': str(matrix.data.dtype), 'index_dtype': str(matrix.indices.dtype),
        'has_sorted_indices': bool(matrix.has_sorted_indices),
        'raw_data_sha256': array_hash(matrix.data, '<f8'),
        'raw_indices_sha256': array_hash(matrix.indices, '<i8'),
        'indptr_sha256': array_hash(matrix.indptr, '<i8'),
        'sorted_data_sha256': array_hash(canonical.data, '<f8'),
        'sorted_indices_sha256': array_hash(canonical.indices, '<i8'),
    }


def score(row, matrix, lookup, variant):
    hx = [lookup[n] for n in row['history'] if n in lookup]
    if variant == 'reverse_history':
        hx = hx[::-1]
    if not hx:
        return np.zeros(len(row['candidates']))
    if variant == 'sum_then_divide':
        profile = sparse.csr_matrix(matrix[hx].sum(axis=0) / len(hx))
    else:
        profile = sparse.csr_matrix(matrix[hx].mean(axis=0))
    loc = [lookup[n] for n, _ in row['candidates']]
    values = (matrix[loc] @ profile.T).toarray().ravel()
    if variant.startswith('round'):
        values = np.round(values, int(variant[5:]))
    return values


def run_view(view, args, train_news, all_news, ids, test):
    start = time.perf_counter()
    fit_docs = [view_text(train_news[n], view) for n in sorted(train_news)]
    all_docs = [view_text(all_news[n], view) for n in ids]
    vectorizer = TfidfVectorizer(stop_words='english', max_features=args.max_features,
                                 ngram_range=(1, 2))
    vectorizer.fit(fit_docs)
    matrix = vectorizer.transform(all_docs).tocsr()
    features = vectorizer.get_feature_names_out().tolist()
    prefix = args.out_dir / view
    Path(str(prefix) + '_features.json').write_text(json.dumps(features, ensure_ascii=False))
    np.savez_compressed(str(prefix) + '_idf.npz', idf=vectorizer.idf_)
    sparse.save_npz(str(prefix) + '_matrix.npz', matrix)
    report = {
        'view': view, 'max_features': args.max_features,
        'fit_docs_sha256': canonical_json_hash(fit_docs),
        'all_docs_sha256': canonical_json_hash(all_docs),
        'article_id_order_sha256': canonical_json_hash(ids),
        'vocabulary_size': len(features), 'features_sha256': canonical_json_hash(features),
        'idf_sha256': array_hash(vectorizer.idf_, '<f8'),
        'matrix': matrix_summary(matrix),
        'fit_transform_seconds': time.perf_counter() - start,
    }
    if args.fit_only:
        return report
    lookup = {n: i for i, n in enumerate(ids)}
    variants = ['baseline'] if args.baseline_only else args.variants
    if 'baseline' not in variants:
        variants = ['baseline'] + variants
    variants = list(dict.fromkeys(variants))
    arrays = {name: np.empty((len(test), len(METRICS))) for name in variants}
    sorted_matrix = matrix.copy() if 'sorted_csr' in variants else None
    if sorted_matrix is not None:
        sorted_matrix.sort_indices()
    stats = {name: {'changed_order_impressions': 0, 'changed_ndcg5_impressions': 0,
                    'max_abs_score_change': 0.0} for name in variants if name != 'baseline'}
    near = {'distinct_adjacent_positive_gaps_le_1e12': 0,
            'impressions_with_distinct_adjacent_gap_le_1e12': 0,
            'positive_top5_boundary_gap_le_1e12': 0,
            'exact_top5_boundary_tie': 0}
    stored_scores = []
    offsets = [0]
    for index, row in enumerate(test):
        labels = [y for _, y in row['candidates']]
        baseline = score(row, matrix, lookup, 'baseline')
        arrays['baseline'][index] = metrics(labels, baseline)
        base_order = np.argsort(-baseline, kind='stable')
        if args.save_scores:
            stored_scores.append(baseline)
            offsets.append(offsets[-1] + len(baseline))
        gaps = np.diff(np.sort(baseline))
        count = int(np.sum((gaps > 0) & (gaps <= 1e-12)))
        near['distinct_adjacent_positive_gaps_le_1e12'] += count
        near['impressions_with_distinct_adjacent_gap_le_1e12'] += bool(count)
        if len(baseline) > 5:
            boundary = baseline[base_order[4]] - baseline[base_order[5]]
            near['positive_top5_boundary_gap_le_1e12'] += int(0 < boundary <= 1e-12)
            near['exact_top5_boundary_tie'] += int(boundary == 0)
        for name in variants:
            if name == 'baseline':
                continue
            if name.startswith('round'):
                values = np.round(baseline, int(name[5:]))
            else:
                values = score(row, sorted_matrix if name == 'sorted_csr' else matrix,
                               lookup, name)
            arrays[name][index] = metrics(labels, values)
            stats[name]['changed_order_impressions'] += int(not np.array_equal(
                base_order, np.argsort(-values, kind='stable')))
            stats[name]['changed_ndcg5_impressions'] += int(
                arrays[name][index, 2] != arrays['baseline'][index, 2])
            stats[name]['max_abs_score_change'] = max(
                stats[name]['max_abs_score_change'], float(np.max(np.abs(values - baseline))))
        if (index + 1) % 5000 == 0:
            print(view, 'scored', index + 1, '/', len(test), flush=True)
    report['metrics'] = {name: dict(zip(METRICS, values.mean(axis=0).tolist()))
                         for name, values in arrays.items()}
    report['metric_deltas_vs_baseline'] = {
        name: dict(zip(METRICS, (values - arrays['baseline']).mean(axis=0).tolist()))
        for name, values in arrays.items() if name != 'baseline'}
    report['sensitivity_counts'] = stats
    report['near_ties'] = near
    report['test_impressions'] = len(test)
    report['score_and_metric_seconds'] = time.perf_counter() - start - report['fit_transform_seconds']
    np.savez_compressed(str(prefix) + '_metrics.npz', **arrays)
    if args.save_scores:
        np.savez_compressed(str(prefix) + '_scores.npz',
                            scores=np.concatenate(stored_scores), offsets=np.asarray(offsets))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--views', nargs='+', choices=VIEWS, default=['subcategory_only', 'full'])
    parser.add_argument('--variants', nargs='+', default=['baseline', 'round12', 'round10', 'round8',
                        'reverse_history', 'sorted_csr', 'sum_then_divide'],
                        choices=['baseline', 'round12', 'round10', 'round8', 'reverse_history',
                                 'sorted_csr', 'sum_then_divide'])
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--fit-only', action='store_true')
    parser.add_argument('--save-scores', action='store_true')
    parser.add_argument('--max-features', type=int, default=50000)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_news = load_news(args.data_root / 'MINDsmall_train/news.tsv')
    all_news = {**load_news(args.data_root / 'MINDsmall_dev/news.tsv'), **train_news}
    ids = sorted(all_news)
    test = None
    if not args.fit_only:
        dev = sorted(load_behaviors(args.data_root / 'MINDsmall_dev/behaviors.tsv'),
                     key=lambda row: (row['time'], row['id']))
        test = dev[len(dev)//2:]
    results = {'environment': {'python': sys.version, 'platform': platform.platform(),
               'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
               'probe_sha256': digest_bytes(Path(__file__).read_bytes()), 'views': {}}
    for view in args.views:
        print('Fitting', view, flush=True)
        result = run_view(view, args, train_news, all_news, ids, test)
        results['views'][view] = result
        (args.out_dir / 'probe.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
        print(view, result.get('metrics', {}).get('baseline', {}),
              'nnz', result['matrix']['nnz'], flush=True)


if __name__ == '__main__':
    main()
