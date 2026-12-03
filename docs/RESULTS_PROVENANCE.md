# Results provenance and paper correspondence

| Paper component | Source output | Code to regenerate | Status |
| --- | --- | --- | --- |
| Data statistics (50k users, 156965 train, 73152 dev, candidate exposures) | `results/reference/extra_results.json` | `experiments/extend_analysis.py` | Lab MIND-small run |
| MostPop & title baseline AUC/MRR/nDCG | `results/reference/metrics.json` | `experiments/neural_optional/evaluation/evaluate_mind.py` | Lab MIND-small run (earlier evaluator) |
| Six-view TF-IDF and capped-view metrics | `results/reference/followups_results.json` | `experiments/MIND_Reviewer_Followups/run_followups.py` | Lab MIND-small run |
| User-cluster paired confidence intervals | `results/reference/pairwise_ci.csv`, `results/reference/followups_results.json` | `run_followups.py` | Lab MIND-small run, 500 user bootstrap |
| Category/history slices + subgroup CI | `results/reference/extra_results.json` | `experiments/extend_analysis.py` | Exploratory (previously inspected dev holdout) |
| Recency baseline selected on validation | `results/reference/extra_results.json` | `experiments/extend_analysis.py` | Exploratory: half-life 30 selected among 3,10,30 |
| Cost: fit, transform, scoring, sparse matrix | `results/reference/costs.csv` | `run_followups.py` | Machine-specific measurement; recorded machine metadata may be limited |
| Rank / feature attribution cases | `results/reference/case_evidence.json` | `run_followups.py` | Real heldout examples; post-hoc selection |
| Train-only feature EDA | `results/reference/feature_ablation/eda/train_eda.json` | `experiments/neural_optional/evaluation/feature_eda.py` | Lab run |
| Protocol audit | `results/reference/feature_ablation/audit.json` | `experiments/neural_optional/evaluation/audit_protocol.py` | Lab run; no publication-time metadata |
| Historical NAML / NRMS / DKN | Earlier student report (outside new experiments) | NAML/NRMS optional code exists; DKN not bundled | **Not reproduced; not matched** |

## Known reproducibility limits

1. Original train/dev TSVs are intentionally excluded for licensing and size.
2. The originally uploaded massive candidate-score CSV files are excluded.
3. Re-running timing will differ across machines; log CPU, RAM, versions and load.
4. The already inspected held-out half is not an untouched prospective test for followups.
5. Vectorizer `max_features` is a cap rather than a guarantee of equal actual vocabulary size.
6. Article availability is verified only as appearance in logged impressions, not historical metadata creation time.
7. Reference outputs include independent experiments; do not assume every archived
   run shares every minor implementation detail without checking the corresponding script.
