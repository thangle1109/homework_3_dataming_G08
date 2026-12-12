# Pre-push checklist

- [ ] Verify all group members approve publishing their original code.
- [ ] Verify the scope of the existing MIT `LICENSE`, original/upstream terms and group-member permissions; retain third-party notices.
- [ ] Update verified author/maintainer names in `CITATION.cff`.
- [ ] Review contents for credentials, personal data, access tokens, and absolute paths.
- [ ] Confirm the source dataset's licensing rules; do not publish MIND TSVs.
- [ ] Keep huge candidate scores and model checkpoints outside the Git repo.
- [ ] Run `bash scripts/smoke_test.sh`.
- [ ] If claiming reproduction on your lab machine, run both scripts against real MIND-small.
- [ ] Compare regenerated metrics against archived `results/reference/` outputs.
- [ ] Do not conflate test-selected cap sensitivity with preregistered validation selection.
- [ ] Optionally supply machine info and package versions to aid timing comparisons.
- [ ] Freeze chosen settings and code/data fingerprints before a genuinely unused holdout; retain the evaluation receipt.
- [ ] If using MIND-large, exclude overlaps with inspected MIND-small impressions and verify chronological boundaries; the larger name alone does not establish freshness.
- [ ] Keep the submitted PDF and archived real outputs separate from revised source and newly generated outputs.
- [ ] Report same-run Full–MostPop nDCG@5 uncertainty and BPR/fallback/masking results only after actual data evaluation.
