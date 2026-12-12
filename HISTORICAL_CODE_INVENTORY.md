# Historical code consolidated (no new experiment code)

This package contains the existing public HW03 repository and **unchanged copies** of earlier scripts recovered from the archived conversation artifact `MIND_Reviewer_Complete_Code.zip`. The historical pipeline-drawing script is from `News_Recommendation_ACL_Evaluation_Package.zip`. All Python scripts under `historical_evaluation/` are copied byte-for-byte; this consolidation does not implement or alter their algorithms.

## Historical scripts and purpose

- `run_mind.py` and `evaluation/evaluate_mind.py`: original MostPop and Title TF-IDF metrics, score export, history slices, and evaluation.
- `evaluation/feature_eda.py`: train-only exploratory statistics and two CTR figures.
- `evaluation/audit_protocol.py`: impression split and leakage boundary audit.
- `evaluation/feature_ablation.py`: earlier four-view TF-IDF score export. The later six-view experiment remains in `experiments/MIND_Reviewer_Followups/run_followups.py`.
- `evaluation/user_bootstrap.py`: earlier user-cluster bootstrap from long-form score files.
- `evaluation/cases_from_scores.py`: example-case extraction from held-out ranking scores.
- `evaluation/aggregate_seeds.py`: optional multi-seed results summarization.
- `evaluation/smoke_test.py`: historical synthetic smoke test.
- `pipeline_draw.py`: historical figure-drawing code. Its output may differ from the final submitted figure.

## Reproduction note

Run the Python commands below from the repository root, replacing `MIND_DATA` with the extracted Microsoft MIND-small directory. Bash wrappers elsewhere in the package require Bash (for example, macOS/Linux or Windows with an appropriate Bash environment). Historical scripts have not all been tested on Windows; use the listed Python commands without assuming cross-platform validation.

```bash
python historical_evaluation/run_mind.py --data-root MIND_DATA --out-dir results/rerun_baselines
python historical_evaluation/evaluation/feature_eda.py --train-dir MIND_DATA/MINDsmall_train --out-dir results/rerun_eda
python historical_evaluation/evaluation/audit_protocol.py --train-dir MIND_DATA/MINDsmall_train --dev-dir MIND_DATA/MINDsmall_dev --out results/rerun_audit.json
python historical_evaluation/evaluation/smoke_test.py
```

Main follow-up code already present in the repository: `experiments/MIND_Reviewer_Followups/run_followups.py` and `experiments/extend_analysis.py`. Its saved reference outputs are under `results/reference/`.

**Limitations:** Historical scripts may have different metric conventions or preprocessing defaults than later follow-up scripts. A real MIND-small follow-up rerun was completed on the current inputs; it differs from the archived sparse-view estimates, so exact agreement with the submitted report has not been established. The historical scripts remain unchanged; TA-feedback improvements are in the main follow-up runner, not these recovered files. `original_source/` third-party model code and neural architecture training scripts are intentionally excluded from the public package.
