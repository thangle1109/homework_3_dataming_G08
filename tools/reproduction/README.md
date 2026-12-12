# Standalone reproduction diagnostics

These tools investigate the archived-versus-current TF-IDF differences. They run separately from the production evaluator and do not rewrite its results or installed package files. Use licensed local MIND-small data and a new ignored output directory.

`probe.py` fits the existing views and saves vocabulary, IDF, CSR and input fingerprints, with optional baseline scores and arithmetic/tie sensitivities:

```bash
.venv/bin/python tools/reproduction/probe.py \
  --data-root MIND_DATA --out-dir results/runs/my_probe/current \
  --views subcategory_only full --save-scores
```

Use `--fit-only` for fingerprint comparison, `--baseline-only` for ordinary scoring, and `--variants` to choose declared diagnostic variants. Run the same script under another isolated Python environment for a controlled comparison. Arrays and vocabularies stay in the ignored output directory.

`cutoff_sorts.py` temporarily changes the installed class's cutoff method **inside that standalone process**, testing the same term-frequency cap with default/stable/heapsort tie policies. It exports pre-pruning TF/DF arrays for sorting-only cross-platform controls:

```bash
.venv/bin/python tools/reproduction/cutoff_sorts.py \
  --data-root MIND_DATA --out-dir results/runs/my_probe/cutoff_sorts \
  --views full

.venv/bin/python tools/reproduction/score_cutoff_sorts.py \
  --work-dir results/runs/my_probe
```

The scoring command expects `current/full_metrics.npz`, `current/full_scores.npz` and the corresponding `cutoff_sorts/` files from the first two commands. Its case normalization check uses the existing archived case evidence. These are diagnostic policies; the tools do not select a better model from their assessment results.

`replay_selection.py` can apply an externally chosen 50,000-feature index mask while preserving the other fitting and scoring steps. It verifies the entire pre-pruning feature order before applying the mask. See `--help` for its explicit input paths.

The methods use private scikit-learn internals for inspection and controlled monkey-patching, so they should be run as standalone diagnostics with recorded versions. Current production behavior and both historical result packets remain unchanged. Read [the investigation](../../docs/REPRODUCTION_INVESTIGATION.md) before attributing differences to any one mechanism.
