# Freeze and audit a future chronological evaluation

`scripts/freeze_protocol.py` uses the standard library and provides an audit trail around a chosen experiment. It records file hashes, row/user counts, chronological bounds, a configuration and code/dependency-file fingerprints. It refuses an existing manifest and claims a one-use evaluation receipt **before** launching the frozen command. A failed or interrupted evaluation consumes that receipt as well, because the holdout may already have been exposed.

This utility cannot prove a dataset was unseen, prevent evaluations outside it, validate a human declaration, or certify metadata availability. Copying/deleting audit files can bypass its local checks. Preserve and review the manifest and receipt with the run outputs.

## Prepare genuinely separate inputs

Use explicit headerless MIND files for train, validation and the unused holdout. Require `max(train time) < min(validation time)` and `max(validation time) < min(holdout time)`; split at timestamp boundaries so tied timestamps do not span validation and holdout. The runner's explicit-input mode preserves those split files rather than splitting a dev file again.

Do not call MIND-large automatically fresh: it can overlap MIND-small. Supply previously inspected behavior files to `--previously-inspected-behaviors`; the utility rejects overlapping holdout impression signatures when `--holdout-unseen` is declared. Signatures use user, time, history and candidate IDs, ignoring row IDs, candidate ordering and labels. This detects direct copies/reordering but does not establish that no transformed copy or other source was inspected.

MIND-small native train files must be at `MIND_DATA/MINDsmall_train/`. In explicit mode, the runner accepts `--validation-behaviors`, `--test-behaviors`, and repeatable `--evaluation-news` paths; all news mappings remain train-fitted. For larger data, arrange the chosen training files under that expected directory name, documenting their true origin in the configuration. Do not describe a changed directory name as a changed dataset.

## Write and review the chosen configuration

Create an experiment-specific JSON file, for example `results/runs/frozen/config.json`, **after validation selection**. Use actual paths and the selected settings; the following is a template, not a claim that these defaults are optimal:

```json
{
  "purpose": "Replace with the primary hypothesis, target population and selection history",
  "primary_metric": "nDCG@5",
  "primary_contrast": "full minus subcategory_only",
  "secondary_analysis": "All other contrasts and sensitivity diagnostics are descriptive",
  "metadata_availability": "Unverified offline MIND catalog; no historical availability claim",
  "evaluation_command": [
    ".venv/bin/python", "experiments/MIND_Reviewer_Followups/run_followups.py",
    "--data-root", "MIND_DATA",
    "--validation-behaviors", "/path/to/validation/behaviors.tsv",
    "--test-behaviors", "/path/to/unused_holdout/behaviors.tsv",
    "--evaluation-news", "/path/to/validation/news.tsv",
    "--evaluation-news", "/path/to/unused_holdout/news.tsv",
    "--out-dir", "results/runs/frozen/evaluation",
    "--bootstrap", "500", "--bootstrap-stability", "2000",
    "--seed", "42", "--max-features", "50000",
    "--zero-history-fallback", "--metadata-sensitivity",
    "--pairwise-scope", "all"
  ],
  "expected_outputs": [
    "results/runs/frozen/evaluation/followups_results.json",
    "results/runs/frozen/evaluation/pairwise_ci.csv",
    "results/runs/frozen/evaluation/costs.csv"
  ]
}
```

Add the validation-selected BPR CLI settings if that baseline is included: `--bpr`, `--bpr-factors`, `--bpr-epochs`, `--bpr-learning-rate`, `--bpr-regularization`, and `--bpr-samples-per-epoch`. Freeze the multiple-seed policy and any aggregation before final evaluation rather than reporting the best seed. The frozen JSON should also state a practical effect threshold, planned subgroup categories/minimum sizes, handling of multiple comparisons, target dates and machine details. The utility records the Python/platform and installed NumPy, SciPy, scikit-learn and Matplotlib versions and rejects a changed environment. It does not interpret whether the methodological choices are sensible.

For direct commands using the repository's `run_followups.py`, the utility binds the command's actual input paths to the declared frozen roles: training news/behaviors under `--data-root`, explicit `--validation-behaviors`/`--test-behaviors`, and the exact additional catalogs in repeatable `--evaluation-news`. It also fingerprints repeatable `--score-csv` external-score files. Input options may use `--flag=value` or separate values; duplicate singular options, duplicate input paths and abbreviated input option names are rejected. The correspondence is recomputed before evaluation and included in the receipt. Use the same Python environment for the utility and frozen command. A separate wrapper, `python -c`, or other custom command is allowed only as exploratory with `input_correspondence.status = "unverified"`; `--holdout-unseen` is rejected for such commands.

The runner labels explicit-data experiments exploratory by default. A confirmatory interpretation requires independent evidence that this complete procedure was frozen before access to the holdout; a CLI option or manifest alone cannot supply that evidence.

## Freeze, check and run

From the repository root, replace the example paths with your actual files:

```bash
python scripts/freeze_protocol.py freeze \
  --manifest results/runs/frozen/manifest.json \
  --config results/runs/frozen/config.json \
  --train-behaviors MIND_DATA/MINDsmall_train/behaviors.tsv \
  --train-news MIND_DATA/MINDsmall_train/news.tsv \
  --validation-behaviors /path/to/validation/behaviors.tsv \
  --validation-news /path/to/validation/news.tsv \
  --holdout-behaviors /path/to/unused_holdout/behaviors.tsv \
  --holdout-news /path/to/unused_holdout/news.tsv \
  --previously-inspected-behaviors /path/to/examined_MINDsmall_dev/behaviors.tsv \
  --holdout-unseen \
  --prior-inspection-note "Replace with custodian, access history, overlap exclusions and freeze date"

python scripts/freeze_protocol.py check --manifest results/runs/frozen/manifest.json
python scripts/freeze_protocol.py evaluate --manifest results/runs/frozen/manifest.json
```

Omit `--holdout-unseen` if prior noninspection cannot be established; the manifest then records `exploratory`. Supply `--metadata-evidence FILE` only if external evidence exists; the file is hashed but its content is not certified. By default all experiment/script Python files, Bash wrappers and `requirements.txt` are fingerprinted. `--code FILE` is an advanced repeatable override: include every executed source and dependency specification when using it. Freeze, check and evaluate using the same activated Python environment.

The receipt is `manifest.json.evaluation.json` and contains start/end times, command exit status and output hashes. Existing expected output files are refused to avoid mixing an earlier run with this evaluation. If validation work changes code or the chosen config, create a new manifest before any fresh holdout access; do not overwrite an earlier frozen record.

## Interpret the result

Resampling users quantifies uncertainty conditional on one dataset and fitted model; it does not cover model initialization, unseen dates, logging-policy changes or unavailable article fields. A larger bootstrap helps assess Monte Carlo endpoint sensitivity, not temporal generalization. Report repeated BPR seeds and multiple untouched days only when actually run. Metadata masking and offline taxonomy diversity are sensitivity/proxy measurements; neither establishes satisfaction, causality or deployment readiness.
