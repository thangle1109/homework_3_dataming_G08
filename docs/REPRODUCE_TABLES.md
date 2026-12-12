# Reproduce and locate the paper tables

## Current real-data tables

The revised manuscript uses the verified December 12, 2026 exploratory rerun in [`results/real_data_2026-12-12/`](../results/real_data_2026-12-12/):

- Eight primary method point estimates: `metrics.json`, under `metrics[method].test`.
- Per-method intervals for all four ranking metrics: `metric_ci.csv` (17 original/sensitivity models).
- All 28 primary method pairs × four metrics: `pairwise_ci.csv`.
- Validation-only BPR budget choice and exact configuration: `bpr_selection.json`.
- Sparse storage and inference timing: `costs.csv`.
- Fallback, masking, composition/category and taxonomy-quality diagnostics: `metrics.json`.
- Counts, strict time boundaries, unknown-user/item rates: `input_audit.json`.
- Exact frozen evaluation command, input/code hashes and completed receipt: `provenance.json`.
- Output integrity and unresolved differences from the archive: `output_audit.json`, `archive_comparison.json`.

For a reversed paired contrast, negate the delta and reverse/negate the bounds: `[low, high]` becomes `[-high, -low]`. In particular, the stored `MostPop_minus_BPR` and `BPR_minus_full` rows supply BPR–MostPop and Full–BPR when reversed. Never combine new CIs with old point estimates.

The missing Full–MostPop nDCG@5 interval is now available. The primary run uses 500 shared user-cluster resamples, plus a nested 2,000-resample sensitivity check. These are conditional on one fitted model, not multiple training seeds.

## Repeat the current procedure

After accepting the Microsoft Research License Terms, obtain the train/dev archives as described in the [README](../README.md), verify/extract them under ignored `MIND_DATA/`, and activate the project Python environment. Use a new output path for every run.

```bash
python scripts/select_bpr.py --data-root MIND_DATA \
  --out results/runs/another_run/bpr_selection.json
```

The completed selection compares 0.5M/5M/20M sampled triples on the earlier chronological dev half, fixing 32 factors, learning rate 0.05, regularization 0.01 and seed 42. It chooses maximum validation nDCG@5, then AUC, then smaller budget. The selected 20M budget means 200 × 100,000 sampled triples, not 200 full passes over all interactions.

Use the selected settings with `run_followups.py`; the completed command is recorded verbatim in `provenance.json`. It uses explicit validation/assessment files matching the original dev-half allocation, six primary views with a 50,000-feature cap, BPR, MostPop, fallback and metadata masking. The current run does not repeat 1k/5k feature caps. The general `run_ta_followups.sh` wrapper includes those cap repeats and uses an untuned five-epoch BPR starting default, so it is not the exact selected rerun command.

For an audited evaluation, follow [FRESH_HOLDOUT.md](FRESH_HOLDOUT.md). The completed MIND-small rerun correctly records an exploratory holdout, without an unseen declaration. Existing inspected data cannot become fresh through a new manifest.

## Archived diagnostics

The original report and `results/reference/` remain unchanged. Retained archived history/rarity intervals, cases, cap sensitivity and recency findings must be labeled separately from the current same-run table:

- Historical main estimates: `results/reference/metrics.json`, `followups_results.json`.
- Historical paired intervals: `results/reference/pairwise_ci.csv`.
- Historical subgroup intervals and recency: `results/reference/extra_results.json`.
- Historical cost and attribution evidence: `results/reference/costs.csv`, `case_evidence.json`.
- Training EDA/audit: `results/reference/feature_ablation/`.

Not every historical figure has a complete standalone regeneration script. The drawings under `paper/` are archived artifacts unless their revised caption states otherwise. The separately compiled revision is `output/pdf/HW3_G08_revised_report.pdf`; `paper/submitted_report.pdf` remains immutable.

The new loader retains single-class training rows and prefers training article fields over conflicting later catalogs. On this downloaded release, old/new training row sets match and metadata conflicts are zero, so those changes do not explain the observed archive differences. The exact remaining cause is unresolved; forcing agreement with old transcribed values would conceal that limitation.
