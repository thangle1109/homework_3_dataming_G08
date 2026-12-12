# Real MIND-small evaluation — December 12, 2026

This is a real-data, exploratory rerun on the previously inspected internal MIND-small development holdout. It is not a fresh or single-blind test. Both downloaded archives match the public Recommenders mirror's published SHA-256 hashes. The original submission and `results/reference/` remain unchanged.

## Same-run ranking results

All methods use the same 36,576 assessment impressions and 28,445 users. Reported 95% intervals resample users, preserving all of a sampled user's impressions. The primary run uses 500 shared resamples, seed 42. They condition on one fitted model and do not measure training-seed variability.

| Method | AUC | MRR | nDCG@5 | nDCG@5 95% CI | nDCG@10 |
|---|---:|---:|---:|---|---:|
| Popularity | 0.5002 | 0.2035 | 0.20570 | [0.20213, 0.20895] | 0.2707 |
| BPR-MF | 0.5033 | 0.2054 | 0.20753 | [0.20412, 0.21081] | 0.2727 |
| Title | 0.5542 | 0.2557 | 0.27023 | [0.26660, 0.27373] | 0.3313 |
| Category | 0.5970 | 0.2608 | 0.27841 | [0.27450, 0.28201] | 0.3416 |
| Subcategory | 0.6029 | 0.2844 | 0.30665 | [0.30265, 0.31022] | 0.3663 |
| Title + category | 0.5940 | 0.2736 | 0.29215 | [0.28849, 0.29569] | 0.3543 |
| Title + subcategory | 0.5974 | 0.2764 | 0.29761 | [0.29356, 0.30119] | 0.3579 |
| Full | 0.6156 | 0.2880 | 0.31107 | [0.30731, 0.31471] | 0.3713 |

## Paired differences

| Contrast | nDCG@5 difference | Paired 95% CI |
|---|---:|---|
| Full − popularity | +0.10536 | [0.10143, 0.10941] |
| Full − subcategory | +0.00441 | [0.00191, 0.00706] |
| Full − title | +0.04083 | [0.03800, 0.04364] |
| Full − BPR | +0.10353 | [0.09968, 0.10745] |
| BPR − popularity | +0.00183 | [0.00109, 0.00257] |

`metric_ci.csv` contains all four ranking metrics and their per-method intervals for 17 original/sensitivity models. `pairwise_ci.csv` contains all 28 primary method pairs × four metrics. Zero assessment impressions were omitted for nonfinite metrics. Pairwise intervals are descriptive and not adjusted for multiple comparisons.

The nested 2,000-resample check changed no zero-inclusion decision across the 28 × four primary contrasts. For Full − subcategory nDCG@5, its interval is [0.00160, 0.00723], compared with [0.00191, 0.00706] at 500 resamples. This is Monte Carlo sensitivity evidence, not a convergence or temporal-generalization claim.

## BPR selection and coverage

BPR learns unique user–item positives from official training histories and clicked candidates, sampling unobserved training-catalogue negatives. The limited validation grid fixes 32 factors, learning rate 0.05, regularization 0.01 and seed 42; only the training budget varies.

| Sampled training triples | Validation nDCG@5 | Validation AUC |
|---:|---:|---:|
| 500,000 | 0.24609 | 0.53903 |
| 5,000,000 | 0.24751 | 0.54478 |
| 20,000,000 | 0.24809 | 0.54593 |

Validation selected 20 million sampled triples, then the same configuration was deterministically refitted on training data before assessment. Its 200 fixed-budget epochs contain 100,000 sampled triples each; they are not 200 complete interaction passes. This is the best tested budget, without a convergence or globally optimal tuning claim.

Coverage limits are substantial: 32,081 of 36,576 assessment impressions (87.71%) have user IDs absent from training and use train-only popularity for the whole impression. About 29.97% of candidate exposures and 38.64% of clicked exposures lack training-catalogue item embeddings; for known users, those items receive zero latent scores. Sparse models instead construct a profile from the supplied impression history, so the comparison includes different signal access mechanisms. BPR's overall result cannot establish general CF inferiority.

## Other measured checks

- On 1,134 empty-history impressions, popularity fallback changes nDCG@5 by −0.00524, CI [−0.02312, 0.01242]. It avoids structural zero-profile ties but shows no top-five benefit on this slice.
- Removing metadata from Full's candidates under the frozen vocabulary changes nDCG@5 by −0.04062; masking histories gives −0.03867 and masking both gives −0.04048. All three paired intervals exclude zero. This measures sensitivity to missing fields, not historical field availability.
- Composition, per-category/high-history, topic-overlap, and taxonomy diversity/history-novelty diagnostics are included in `metrics.json`. These are descriptive; they do not measure reader satisfaction or causality.

## Taxonomy quality proxies

| Method | Category diversity at 5 | History-category novelty at 5 |
|---|---:|---:|
| Popularity | 0.7890 | 0.3729 |
| BPR | 0.7894 | 0.3726 |
| Title | 0.7398 | 0.2567 |
| Subcategory | 0.5686 | 0.1185 |
| Full | 0.6101 | 0.0933 |

Diversity is distinct known categories divided by known-category items among the first five ranked candidates (36,576 impressions). Novelty is the share of top-five known categories absent from known history categories (35,442 eligible impressions). These are category-level proxies, without uncertainty estimates here; they are not item freshness or human judgments. Full's ranking gain does not imply more category discovery.

## Replication differences

The current verified run differs slightly from the archived sparse-view numbers: Full nDCG@5 is 0.31107 versus 0.30962; title+category is 0.29215 versus 0.28981. Category matches exactly and popularity matches the earlier baseline to reported precision. The audit found matching scoring-function ASTs/settings, split rows, train-row inclusion and current metadata; text-view matrix nonzero counts differ from the archive. The exact cause is unresolved because the archive lacks raw-input/fitted-vectorizer/software hashes. New intervals belong with these new point estimates, and the differences are not treated as algorithmic improvements. See `archive_comparison.json` and `output_audit.json`.

## Reproduction and files

The full local run, frozen command, manifest, logs and receipt are in `results/runs/real_mind_small_2026-12-12/`. The data are in ignored `MIND_DATA/`; this public aggregate packet contains no raw behavior rows, article text or sampled case/user identifiers. `provenance.json` records sources, hashes and the exact evaluation command.

To repeat validation selection, use a new output path:

```bash
.venv/bin/python scripts/select_bpr.py \
  --data-root MIND_DATA \
  --out results/runs/another_run/bpr_selection.json
```

Use that selected configuration with the main runner and fresh output directory. The archived study remains exploratory; changing filenames or rerunning the same development impressions cannot supply an untouched holdout.
