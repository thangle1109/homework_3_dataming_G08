#!/usr/bin/env python3
"""Export exact TF cutoff inputs and compare isolated argsort tie policies."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import textwrap
import time

import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction import text as text_module
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

import probe


ORIGINAL_LIMIT = CountVectorizer._limit_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--views', nargs='+', default=['full', 'title_category', 'title_subcategory',
                                                    'title', 'subcategory_only', 'category_only'])
    parser.add_argument('--sorts', nargs='+', default=['quicksort', 'stable', 'heapsort'])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inputs = args.out_dir / 'cutoff_inputs'
    inputs.mkdir(exist_ok=True)
    train = probe.load_news(args.data_root / 'MINDsmall_train/news.tsv')
    news = {**probe.load_news(args.data_root / 'MINDsmall_dev/news.tsv'), **train}
    ids = sorted(news)
    result = {'environment': {'numpy': np.__version__, 'scipy': scipy.__version__,
                              'sklearn': sklearn.__version__}, 'views': {}}
    for view in args.views:
        fit_docs = [probe.view_text(train[n], view) for n in sorted(train)]
        all_docs = [probe.view_text(news[n], view) for n in ids]
        result['views'][view] = {}
        for kind in args.sorts:
            start = time.perf_counter()
            print('Fitting', view, kind, flush=True)
            # Change just the tie policy of the same installed limit function.
            source = textwrap.dedent(inspect.getsource(ORIGINAL_LIMIT))
            assert '(-tfs[mask]).argsort()' in source
            source = source.replace('(-tfs[mask]).argsort()',
                                    f'(-tfs[mask]).argsort(kind={kind!r})')
            namespace = dict(text_module.__dict__)
            exec(source, namespace)
            selected_limit = namespace['_limit_features']
            capture = {}

            def limit(self, X, vocabulary, high=None, low=None, limit=None):
                # Export only once, under ordinary quicksort. Vocabulary maps
                # indices AFTER sklearn's lexicographic _sort_features stage.
                if kind == args.sorts[0]:
                    features = [''] * len(vocabulary)
                    for term, index in vocabulary.items():
                        features[index] = term
                    tfs = np.asarray(X.sum(axis=0)).ravel()
                    train_df = np.asarray(X.getnnz(axis=0)).ravel()
                    mask = np.ones(len(features), dtype=bool)
                    if high is not None:
                        mask &= train_df <= high
                    if low is not None:
                        mask &= train_df >= low
                    defaults = CountVectorizer().get_params(deep=False)
                    params = {key: value for key, value in self.get_params(deep=False).items()
                              if key in defaults and key != 'vocabulary'}
                    counter = CountVectorizer(vocabulary=dict(vocabulary), **params)
                    all_counts = counter.transform(all_docs).tocsr()
                    all_df = np.asarray(all_counts.getnnz(axis=0)).ravel()
                    np.save(inputs / f'{view}_tfs.npy', tfs)
                    np.save(inputs / f'{view}_all_news_df.npy', all_df)
                    np.save(inputs / f'{view}_eligible_mask.npy', mask)
                    np.save(inputs / f'{view}_train_df.npy', train_df)
                    (inputs / f'{view}_features.json').write_text(json.dumps(features, ensure_ascii=False))
                    eligible_tfs = tfs[mask]
                    threshold = float(np.partition(eligible_tfs, -50000)[-50000]) if len(eligible_tfs) > 50000 else None
                    capture.update({'prepruning_features': len(features), 'tfs_dtype': str(tfs.dtype),
                                    'all_news_df_dtype': str(all_df.dtype), 'cutoff_frequency': threshold,
                                    'features_at_cutoff': int(np.sum(eligible_tfs == threshold)) if threshold is not None else 0,
                                    'features_above_cutoff': int(np.sum(eligible_tfs > threshold)) if threshold is not None else 0})
                    print('EXPORTED', view, capture, flush=True)
                return selected_limit(self, X, vocabulary, high, low, limit)

            CountVectorizer._limit_features = limit
            vectorizer = TfidfVectorizer(stop_words='english', max_features=50000,
                                         ngram_range=(1, 2))
            vectorizer.fit(fit_docs)
            X = vectorizer.transform(all_docs).tocsr()
            features = vectorizer.get_feature_names_out().tolist()
            folder = args.out_dir / kind
            folder.mkdir(exist_ok=True)
            (folder / f'{view}_features.json').write_text(json.dumps(features, ensure_ascii=False))
            np.savez_compressed(folder / f'{view}_idf.npz', idf=vectorizer.idf_)
            sparse.save_npz(folder / f'{view}_matrix.npz', X)
            case = X[ids.index('N34130')]
            case_values = {features[index]: float(value) for index, value in zip(case.indices, case.data)}
            record = {'matrix': probe.matrix_summary(X),
                      'features_sha256': probe.canonical_json_hash(features),
                      'idf_sha256': probe.array_hash(vectorizer.idf_, '<f8'),
                      'case_N34130': {'nonzeros': int(case.nnz),
                                     'shared_weights': {term: case_values.get(term) for term in
                                                        ['fight', 'celebrity', 'subcategory_tv',
                                                         'category_entertainment']},
                                     'all_nonzero_terms': case_values},
                      'seconds': time.perf_counter() - start, **capture}
            result['views'][view][kind] = record
            (args.out_dir / 'cutoff_sorts.json').write_text(json.dumps(result, indent=2) + '\n')
            print('DONE', view, kind, 'nnz', X.nnz,
                  'fight', case_values.get('fight'), flush=True)
    CountVectorizer._limit_features = ORIGINAL_LIMIT


if __name__ == '__main__':
    main()
