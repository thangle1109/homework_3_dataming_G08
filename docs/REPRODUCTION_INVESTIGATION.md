# Why the real-data rerun differs from the archive

The recent runner edits do **not** explain Full's nDCG@5 change from **0.3096220** to **0.3110659**. The original packaged script produces the current value when executed on the downloaded data in the current environment. Three numerical stacks reproduce that same Full result. The exact origin of the archived representation remains unproven because its fitted vectorizer, exact execution environment, source-run snapshot and raw-file hashes are unavailable.

The discrepancy is already visible in the TF-IDF representation, before confidence intervals: archived Full has **857,577** sparse entries; the current fit has **857,629**, and some normalized article weights differ materially. This is not merely rounding the final reported metric. These findings do not invalidate the audited current run, establish a model improvement, or turn the inspected holdout into a fresh test.

All investigation outputs are separate from the submitted report, archived reference files, and real-data result packet. No production scoring code, installed project packages or reported results were changed for these controls.

## End-to-end code control

I recovered `experiments/MIND_Reviewer_Followups/run_followups.py` from commit `c854587d03bfad9be64b596cc783a368e7486f1a` and ran its Full arm on the complete downloaded MIND-small train/dev data. Its train-only fitting and chronological dev-half split match the current run. Bootstrap replicates were reduced to two because this control compares point estimates, not new intervals.

| Full measurement | Original packaged code, current environment | Current runner | Archived artifact |
|---|---:|---:|---:|
| Assessment nDCG@5 | 0.3110659 | 0.3110659 | 0.3096220 |
| Assessment AUC | 0.6155661 | 0.6155661 | 0.6142723 |
| Validation nDCG@5 | 0.3322617 | 0.3322617 | 0.3296175 |
| Sparse matrix entries | 857,629 | 857,629 | 857,577 |

Core parsing/view/metric functions, vectorizer settings and the per-impression scoring loop are AST-equivalent, apart from a non-mutating quality diagnostic. On the downloaded inputs, the old and new training filters retain identical rows; explicit assessment rows match the original half-split convention, and overlapping article metadata has zero conflicts. The end-to-end execution is stronger evidence than the source comparison alone.

This rules out the packaged-to-current runner edits for the observed Full gap on these inputs. It does not prove that the packaged commit was the exact source executed to create the archive.

## Environment controls

Older packages were installed into isolated temporary environments. The project's `.venv` was preserved. Every Full row below uses the original packaged runner and the same downloaded inputs.

| Python / architecture | NumPy | SciPy | scikit-learn | Full assessment nDCG@5 | Subcategory assessment nDCG@5 |
|---|---|---|---|---:|---:|
| 3.12.14 / ARM64, current | 2.3.5 | 1.18.1 | 1.10.0 | 0.3110659 | 0.3066544 |
| 3.12.14 / ARM64, older | 1.26.4 | 1.11.4 | 1.3.2 | 0.3110659 | 0.3067617 |
| 3.9.6 / ARM64, requirement-era | 1.24.4 | 1.10.1 | 1.3.2 | 0.3110659 | 0.3067617 |
| Unknown archived execution | Unknown | Unknown | Unknown | 0.3096220 | 0.3068447 |

All six views have identical training-text, article-order, selected-feature and IDF fingerprints across the three tested stacks. Small normalized-matrix value differences remain: at most `2.22e-16`, with identical canonical sparse structure. They do not change Full's reported ranking metrics.

An additional Intel/Rosetta NumPy 2.0.2 **sorting-only** control selects the same vocabulary as ARM. It does not run a complete Intel model evaluation and exposes no AVX/AVX2/AVX-512 backend, so it cannot rule out an untested hardware-specific sorting path.

The archive has broad package requirements rather than an environment export. The repository's CI Python version, timing and RSS values do not establish the archived run's versions or platform. The tested stacks are controls, not a reconstructed original environment.

## Floating-point and tie tests

For current Full, rounding candidate scores to 12, 10 or 8 decimals, reversing history order, sorting CSR indices, and replacing scale-then-sum mean pooling with sum-then-divide all leave nDCG@5 unchanged at **0.3110658931**. The arithmetic perturbations tested are at most `2.22e-16`. There are no distinct positive score gaps at or below `1e-12` in this fit. Thus those last-bit and tie mechanisms do not explain Full's archived gap in the current representation.

Subcategory is different. Its 354-feature representation contains numerical near-ties: rounding at 12 decimals changes nDCG@5 from **0.3066544059** to **0.3073249675**, affecting 446 impressions. Reordering the mean operation changes it by approximately **0.00006868**. The older stacks also change its score despite identical feature and IDF hashes. This demonstrates genuine numerical sensitivity for that arm, but none of these tests exactly reproduces its archived value.

## The vocabulary cutoff is a reproducibility weakness

The installed scikit-learn cutoff calls `(-tfs[mask]).argsort()` without a stable secondary key. NumPy's default quicksort does not promise a stable order among equal keys. See the [NumPy sorting documentation](https://numpy.org/doc/stable/reference/generated/numpy.sort.html) and [scikit-learn implementation](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/feature_extraction/text.py).

Full has **295,313** pre-pruning features. There are **32,862** features with training frequency above two and **27,905** tied at frequency two, competing for the remaining **17,138** places in the 50,000-feature vocabulary. The policy does not specify which tied terms should survive.

I changed only this cutoff tie policy in standalone diagnostics, leaving the data, TF-IDF recipe and scorer fixed:

| Full cutoff policy | nDCG@5 | Change from current default | Sparse entries |
|---|---:|---:|---:|
| Default quicksort | 0.3110658931 | — | 857,629 |
| Stable sort | 0.3113467947 | +0.0002809016 | 857,625 |
| Heapsort | 0.3112798738 | +0.0002139807 | 857,650 |
| Archived | 0.3096220000 | −0.0014438931 | 857,577 |

Stable sort replaces 6,718 vocabulary entries; heapsort replaces 7,172. Their top-five orders change on 19,517 and 18,982 impressions. A small *net* sparse-entry difference can therefore hide many different selected features.

This proves that the cutoff can alter representation and ranking. It does **not** reproduce the archived aggregate result: both tested changes move nDCG@5 in the opposite direction from the archive and by a smaller amount. No alternative policy was selected as a replacement model.

There is also a useful case-level counterfactual. Removing three frequency-two bigrams from one current article and renormalizing its vector gives a scale ratio of **0.8303922652**, reproducing all six available archived shared candidate weights to their saved seven-decimal precision. This supports a representation/normalization mechanism for that case. It is not proof that the original vocabulary omitted exactly those three features; the complete archived vector is missing.

## What can and cannot be concluded

- Recent runner edits, BPR's addition, bootstrap randomness and the tested score-arithmetic perturbations do not explain the Full gap on the verified current inputs.
- Merely downgrading to the tested older stacks does not reproduce archived Full. Environment effects are demonstrated for Subcategory, so they cannot be dismissed generally.
- Archived Full differs at or before feature construction. An under-specified vocabulary cutoff is a credible mechanism, but its role in the exact archived aggregate result is not established.
- Original fitted vocabulary/IDF, raw-file fingerprints and exact executed source/environment are needed to distinguish vocabulary selection, input-snapshot and unrecorded execution differences conclusively. These were not available from the repository or the user.

For future runs, pin the tested dependency versions and record Python/platform details; save vocabulary, IDF, sparse-matrix and input hashes. Define a deterministic frequency-tie rule, such as frequency followed by lexical term order, **before** a new experiment. If numerical near-ties are to be treated as ties, specify that policy prospectively too. Changing either policy defines a new experimental configuration and must not silently rewrite existing results.

## Evidence and reproduction

Aggregate evidence is in [`results/reproduction_investigation/`](../results/reproduction_investigation/): `findings.json`, `code_control.json`, `environment_controls.json`, `score_sensitivity.json` and `cutoff_controls.json`. Detailed logs, fitted matrices and local diagnostic arrays remain under ignored `results/runs/reproduction_investigation/`.

The standalone tools in [`tools/reproduction/`](../tools/reproduction/) do not modify the production runner. For example:

```bash
.venv/bin/python tools/reproduction/probe.py \
  --data-root MIND_DATA --out-dir results/runs/another_probe \
  --views subcategory_only full --save-scores
```

Use `--fit-only` to compare fingerprints without scoring, or `--baseline-only` for the unchanged scorer. Repeat the same command under an isolated interpreter to compare environments. See the tools' README for the cutoff controls. The downloaded dataset remains local and ignored; no raw behavior rows, fitted vocabularies or matrices are included in the aggregate evidence packet.
