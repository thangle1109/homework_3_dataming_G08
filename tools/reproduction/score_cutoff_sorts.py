#!/usr/bin/env python3
"""Declared diagnostic comparisons of two cutoff tie policies; no model selection."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import sparse

import probe


def main():
    root = probe.ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, required=True, help='Directory holding current/ and cutoff_sorts/ probe outputs')
    args = parser.parse_args()
    base = args.work_dir
    out = base / 'cutoff_score_effects'
    out.mkdir(exist_ok=True)
    dev = sorted(probe.load_behaviors(root / 'MIND_DATA/MINDsmall_dev/behaviors.tsv'),
                 key=lambda row: (row['time'], row['id']))
    test = dev[len(dev)//2:]
    train_news = probe.load_news(root / 'MIND_DATA/MINDsmall_train/news.tsv')
    all_news = {**probe.load_news(root / 'MIND_DATA/MINDsmall_dev/news.tsv'), **train_news}
    ids = sorted(all_news)
    lookup = {n: i for i, n in enumerate(ids)}
    baseline = np.load(base / 'current/full_metrics.npz')['baseline']
    baseline_scores = np.load(base / 'current/full_scores.npz')
    offsets = baseline_scores['offsets']
    flat_scores = baseline_scores['scores']
    result = {'scope': 'Diagnostic only: same data and scorer, declared cutoff tie policies; no winner selected',
              'baseline_metrics': dict(zip(probe.METRICS, baseline.mean(axis=0).tolist())),
              'archived_ndcg5': .309622,
              'archived_to_current_ndcg5_gap': float(baseline[:, 2].mean() - .309622),
              'sort_variants': {}}
    for kind in ('stable', 'heapsort'):
        start = time.perf_counter()
        X = sparse.load_npz(base / f'cutoff_sorts/{kind}/full_matrix.npz')
        values = np.empty_like(baseline)
        changed_orders = changed_top5 = 0
        for i, row in enumerate(test):
            scores = probe.score(row, X, lookup, 'baseline')
            values[i] = probe.metrics([y for _, y in row['candidates']], scores)
            current = flat_scores[offsets[i]:offsets[i + 1]]
            first = np.argsort(-current, kind='stable')
            second = np.argsort(-scores, kind='stable')
            changed_orders += int(not np.array_equal(first, second))
            changed_top5 += int(not np.array_equal(first[:5], second[:5]))
            if (i + 1) % 5000 == 0:
                print(kind, 'scored', i + 1, '/', len(test), flush=True)
        default_features = set(json.loads((base / 'cutoff_sorts/quicksort/full_features.json').read_text()))
        variant_features = set(json.loads((base / f'cutoff_sorts/{kind}/full_features.json').read_text()))
        record = {'metrics': dict(zip(probe.METRICS, values.mean(axis=0).tolist())),
                  'metric_delta_vs_default': dict(zip(probe.METRICS,
                                              (values - baseline).mean(axis=0).tolist())),
                  'changed_ndcg5_impressions': int(np.count_nonzero(values[:, 2] != baseline[:, 2])),
                  'changed_order_impressions': changed_orders,
                  'changed_top5_impressions': changed_top5,
                  'matrix_nnz': int(X.nnz),
                  'vocabulary_difference_vs_default': {
                      'shared': len(default_features & variant_features),
                      'dropped': len(default_features - variant_features),
                      'added': len(variant_features - default_features),
                      'symmetric_difference': len(default_features ^ variant_features)},
                  'score_seconds': time.perf_counter() - start}
        result['sort_variants'][kind] = record
        np.savez_compressed(out / f'{kind}_metrics.npz', metrics=values)
        (out / 'effects.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(kind, record, flush=True)

    cutoff = json.loads((base / 'cutoff_sorts/cutoff_sorts.json').read_text())
    current_case = cutoff['views']['full']['quicksort']['case_N34130']['all_nonzero_terms']
    removed = ['clip category_tv', 'face backlash', 'food fight']
    denominator = math.sqrt(1 - sum(current_case[term] ** 2 for term in removed))
    archive = json.loads((root / 'results/reference/case_evidence.json').read_text())
    old = archive['cases']['62851/N34130']['views']['full']['top_positive_contributions']
    comparisons = {}
    for entry in old:
        term, archived_weight = entry['term'], entry['item_weight']
        if term not in current_case or term in removed:
            continue
        reconstructed = current_case[term] / denominator
        comparisons[term] = {'current_weight': current_case[term],
                             'archived_item_weight_rounded7': archived_weight,
                             'current_div_archived': current_case[term] / archived_weight,
                             'counterfactual_weight': reconstructed,
                             'absolute_error_vs_archive': abs(reconstructed - archived_weight),
                             'counterfactual_round7_matches_archive': round(reconstructed, 7) == archived_weight}
    feature_names = json.loads((base / 'cutoff_sorts/cutoff_inputs/full_features.json').read_text())
    feature_indices = {term: i for i, term in enumerate(feature_names)}
    tfs = np.load(base / 'cutoff_sorts/cutoff_inputs/full_tfs.npy')
    result['case_N34130_normalization_counterfactual'] = {
        'scope': 'Counterfactual reproduction of available archived candidate weights only; not proof of original vocabulary membership',
        'removed_current_terms': {term: {'current_normalized_weight': current_case[term],
                                       'train_term_frequency': float(tfs[feature_indices[term]])} for term in removed},
        'normalization_ratio_current_to_counterfactual': denominator,
        'current_nnz': len(current_case), 'counterfactual_remaining_nnz': len(current_case) - len(removed),
        'shared_term_weight_comparisons': comparisons,
        'all_available_shared_weights_match_archived_rounding': all(
            item['counterfactual_round7_matches_archive'] for item in comparisons.values()),
        'limits': 'Archived complete fitted vocabulary and full candidate vector are unavailable; other deleted/added coordinates or run differences cannot be ruled out.'}
    (out / 'effects.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('Normalization counterfactual', result['case_N34130_normalization_counterfactual'], flush=True)


if __name__ == '__main__':
    main()
