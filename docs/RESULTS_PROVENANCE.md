# Results provenance and paper correspondence

## Verified December 12, 2026 rerun

The current headline results come from the completed frozen exploratory run in `results/runs/real_mind_small_2026-12-12/`. Its aggregate packet is [`results/real_data_2026-12-12/`](../results/real_data_2026-12-12/). The raw MIND archives and TSVs stay in ignored `MIND_DATA/`; aggregate exports omit row-level cases, article text and sampled user/article identifiers.

Both downloaded archives match their published SHA-256 hashes. Input audit confirms 156,965 training impressions, 73,152 eligible dev impressions, strict chronological boundaries, 36,576 validation and 36,576 assessment impressions, 28,445 assessment users, zero unresolved article IDs and zero train/dev metadata conflicts. The heldout half was already inspected, so a frozen rerun does not make it fresh or single-blind.

| Current component | Aggregate evidence | Regeneration path |
| --- | --- | --- |
| Eight primary methods and 17 total original/sensitivity models | `results/real_data_2026-12-12/metrics.json` | `experiments/MIND_Reviewer_Followups/run_followups.py` |
| Per-method CIs for all four metrics | `metric_ci.csv` in that packet | Shared user bootstrap in the main runner |
| All 28 primary pairs × four metrics | `pairwise_ci.csv` | Same fitted models, impressions and shared resamples |
| BPR train/validation-only budget selection | `bpr_selection.json` | `scripts/select_bpr.py`; 0.5M/5M/20M triples, 20M selected |
| User/item cold-start coverage, counts and split boundaries | `input_audit.json` | Aggregate input audit; no raw identifiers exported |
| Fallback, frozen-vocabulary metadata masking, composition/category and feed diagnostics | `metrics.json` | Main runner, with `--zero-history-fallback --metadata-sensitivity` |
| Source/data/config hashes and completed evaluation receipt | `provenance.json` | `scripts/freeze_protocol.py freeze/check/evaluate` |
| Integrity and archival difference audit | `output_audit.json`, `archive_comparison.json` | Output hash, count, CI and source/split comparisons |
| Sparse storage and machine-specific timing | `costs.csv` | Main runner's separate fit/transform/inference measurements |

The missing Full–MostPop nDCG@5 difference is now **+0.10536313 [0.10142515, 0.10941079]**. Full–Subcategory is **+0.00441149 [0.00190974, 0.00706340]**. BPR nDCG@5 is **0.2075321**; validation selected 20M triples with 32 factors, learning rate 0.05, regularization 0.01 and seed 42. Its unknown-user popularity fallback applies to 87.71% of assessment impressions, so the overall result includes a substantial coverage limitation.

Primary CIs use 500 user-cluster resamples. No zero-inclusion decision changed for the 28 × four primary contrasts under the nested 2,000-resample check. This measures Monte Carlo sensitivity conditional on one fitted model; it does not establish convergence, training-seed stability or future-day validity.

## Immutable submitted evidence

`paper/submitted_report.pdf` and `results/reference/` are unchanged historical artifacts. `paper/main.tex` and `output/pdf/HW3_G08_revised_report.pdf` are the revision. Current same-run headline estimates/CIs must not be attached to archived point estimates or mixed with archived subgroup, cap, case or recency results.

| Archived component | Source output | Original regeneration code | Status |
| --- | --- | --- | --- |
| Dataset statistics | `results/reference/extra_results.json` | `experiments/extend_analysis.py` | Earlier lab MIND-small run |
| MostPop/title baseline | `results/reference/metrics.json` | `historical_evaluation/evaluation/evaluate_mind.py` | Earlier evaluator |
| Six-view/capped-view estimates and paired CIs | `results/reference/followups_results.json`, `pairwise_ci.csv` | `experiments/MIND_Reviewer_Followups/run_followups.py` | Archived lab output |
| History/rare-topic subgroup CIs and recency | `results/reference/extra_results.json` | `experiments/extend_analysis.py` | Archived exploratory follow-ups |
| Sparse timing/storage and attribution cases | `results/reference/costs.csv`, `case_evidence.json` | `run_followups.py` | Machine-specific/post-hoc evidence |
| Train-only EDA and protocol audit | `results/reference/feature_ablation/` | `historical_evaluation/evaluation/feature_eda.py`, `audit_protocol.py` | Archived evidence; no publication timestamps |
| Historical NAML/NRMS/DKN figures | Earlier student report outside the controlled study | Neural training/checkpoints excluded | Not reproduced or matched |

## Replication differences and remaining limits

The new run is not an exact numerical reproduction of every archived view. Full nDCG@5 is 0.31107 versus archived 0.30962; title+category is 0.29215 versus 0.28981. Category matches exactly and MostPop matches the earlier evaluator to reporting precision. The audit found matching inspected function ASTs/vectorizer settings, training rows, split rows and current metadata; archived text-view matrix nonzero counts differ. The archive lacks exact raw-input, fitted vocabulary/IDF, source-run and software hashes, so the cause is unresolved. Do not present these differences as an algorithmic improvement or attribute them to a specific library without evidence.

The subsequent [controlled investigation](REPRODUCTION_INVESTIGATION.md) provides end-to-end original-source and isolated-environment tests. Original packaged HEAD and the current runner agree exactly on saved Full points; tested NumPy/SciPy/scikit-learn stacks 2.3.5/1.18.1/1.10.0, 1.26.4/1.11.4/1.3.2 and 1.24.4/1.10.1/1.3.2 all give Full nDCG@5 0.3110659. Score-rounding/arithmetic controls do not change Full rankings. Subcategory is numerically tie-sensitive, while Full's under-specified vocabulary cutoff changes representations and rankings under alternative tie policies; neither tested cutoff alternative reproduces the archived Full aggregate. This narrows the cause without claiming an unverified original environment. Evidence and current fitted-view fingerprints are in [`results/reproduction_investigation/`](../results/reproduction_investigation/); production results remain unchanged.

MIND raw data, large per-candidate score exports and checkpoints are not distributed here. Timing depends on hardware and load. A feature cap does not guarantee identical actual vocabulary sizes. Impression timestamps do not establish publication or metadata-creation times. A genuinely untouched chronological holdout, controlled neural training and user-facing satisfaction/explanation measurements remain additional work. See [the feedback action map](TA_FEEDBACK_ACTIONS.md) and [future frozen-evaluation workflow](FRESH_HOLDOUT.md).
