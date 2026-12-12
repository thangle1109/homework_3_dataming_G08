# Do Editorial Topic Views Improve Personalized News Ranking?
### A Controlled MIND-small Feature Study — Data Mining HW03, Group G08

This repository is the **reproducibility package for our Data Mining HW03 report**, formatted as an ACL review paper. We study how news article preprocessing and representation affect **personalized top-five news ranking** on the [Microsoft News Dataset (MIND-small)](https://msnews.github.io/). The focus is a **controlled, interpretable comparison of editorial topic features**, not a newly trained neural recommender.

**[Read the revised report](output/pdf/HW3_G08_revised_report.pdf)** · [Original submitted report](paper/submitted_report.pdf) · [TA feedback actions](docs/TA_FEEDBACK_ACTIONS.md) · [Experimental provenance](docs/RESULTS_PROVENANCE.md)

**Real-data evaluation completed December 12, 2026:** licensed MIND-small archives were downloaded and verified against published SHA-256 hashes. The frozen exploratory rerun includes six sparse views, MostPop, validation-budget-selected BPR, same-run confidence intervals, and measured fallback/metadata diagnostics. Read the [result summary](results/real_data_2026-12-12/SUMMARY.md) and [aggregate results](results/real_data_2026-12-12/). The original submission and `results/reference/` remain unchanged.

## 1. HW03 overview

**Task and decision.** Given a reader's previously clicked news articles and the candidate news shown in a MIND impression, rank those candidates so observed clicks appear near the top of the **five-slot news feed**. A `newsID-1` is an observed click; a `newsID-0` is an exposed but unclicked item, not necessarily irrelevant.

**Research question.** *Do category and subcategory views improve history-based sparse ranking beyond title matching, and what are the observable trade-offs?*

**Our Data Mining workflow** follows the report:

1. **Data understanding and preprocessing:** parse MIND's headerless `news.tsv` and `behaviors.tsv`, examine training-only topic/click associations, and construct title, category and subcategory article views.
2. **Feature extraction:** fit train-only TF–IDF (unigrams/bigrams; common 50,000-feature cap), transform articles with a frozen mapping, and average vectors of a user's previously clicked news.
3. **Methods and baselines:** compare **MostPop**, a **BPR matrix-factorization baseline** whose training budget is selected on validation, and **six sparse feature views**: Title (T), Category (C), Subcategory (S), T+C, T+S, T+C+S (**Full**). Only the six view arms share the same history-profile dot-product scorer.
4. **Evaluation:** use the same original impression candidate lists for every method; report per-impression AUC, MRR, nDCG@5 and nDCG@10, with paired **user-cluster bootstrap** uncertainty.
5. **Analysis:** examine history length, rare topics, feature-budget sensitivity, explanatory token contributions, errors, runtime, sparse storage, and a recency-weighted alternative.

The six-view ablation **holds the scorer fixed and changes the available input views**. BPR tests a different collaborative signal mechanism. Neither comparison establishes causal effects of news exposure or measures user satisfaction.

## 2. Latest real-data results

The December 12 rerun evaluates all eight methods on the **same 36,576 later-development impressions and 28,445 users**. It remains **exploratory** because that holdout was previously inspected; the official hidden MIND test is not used. Intervals use 500 paired user-cluster resamples, seed 42.

| Method | AUC ↑ | MRR ↑ | nDCG@5 ↑ | nDCG@5 95% CI | nDCG@10 ↑ |
|---|---:|---:|---:|---|---:|
| MostPop | 0.5002 | 0.2035 | 0.20570 | [0.20213, 0.20895] | 0.2707 |
| BPR-MF | 0.5033 | 0.2054 | 0.20753 | [0.20412, 0.21081] | 0.2727 |
| Title (T) | 0.5542 | 0.2557 | 0.27023 | [0.26660, 0.27373] | 0.3313 |
| Category (C) | 0.5970 | 0.2608 | 0.27841 | [0.27450, 0.28201] | 0.3416 |
| Subcategory (S) | 0.6029 | 0.2844 | 0.30665 | [0.30265, 0.31022] | 0.3663 |
| T+C | 0.5940 | 0.2736 | 0.29215 | [0.28849, 0.29569] | 0.3543 |
| T+S | 0.5974 | 0.2764 | 0.29761 | [0.29356, 0.30119] | 0.3579 |
| Full (T+C+S) | 0.6156 | 0.2880 | 0.31107 | [0.30731, 0.31471] | 0.3713 |

- The missing **Full − MostPop nDCG@5 interval** is now measured: **+0.10536 [0.10143, 0.10941]**. Full − Subcategory is **+0.00441 [0.00191, 0.00706]**, a small average top-five gain.
- BPR − MostPop is **+0.00183 [0.00109, 0.00257]**. Validation selected **20 million sampled triples** from 0.5M/5M/20M, with 32 factors, learning rate 0.05, regularization 0.01 and seed 42. This is a limited budget selection, not a convergence or optimal-tuning claim.
- **87.71%** of assessment impressions have user IDs absent from training and use BPR's train-only popularity fallback. **29.97%** of candidate exposures lack training-catalogue embeddings. Sparse profiles use the supplied impression histories, so overall scores do not establish general CF inferiority.
- All **28 primary paired contrasts × four metrics**, and per-method intervals for **17 original/sensitivity models**, are saved in [pairwise_ci.csv](results/real_data_2026-12-12/pairwise_ci.csv) and [metric_ci.csv](results/real_data_2026-12-12/metric_ci.csv). No CI zero-inclusion decision changed in the nested 2,000-resample check; this does not quantify training-seed variance.
- Empty-history popularity fallback showed no demonstrated top-five benefit: ΔnDCG@5 **−0.00524 [−0.02312, 0.01242]** on 1,134 impressions. Removing metadata under Full's frozen mapping reduced nDCG@5; it does not prove when fields were historically available.

**Replication distinction:** current Full nDCG@5 is **0.31107**, versus archived **0.30962**; several sparse-view estimates differ modestly. The audit matched inspected scoring/settings, split rows and current metadata, but archived text-view matrix nonzero counts differ. The exact cause is unresolved because fitted-vectorizer/raw-input/software hashes were not archived. New CIs belong to the new point estimates. See [the output audit](results/real_data_2026-12-12/output_audit.json); the [original reference results](results/reference/) are preserved.

The [follow-up reproduction investigation](docs/REPRODUCTION_INVESTIGATION.md) ran the original packaged script and three numerical stacks. All produce Full nDCG@5 **0.3110659** on the current inputs, ruling out the recent runner edits and the tested version downgrades as explanations. Vocabulary-cutoff and floating-point controls identify reproducibility weaknesses, but none recovers the archived Full result; the exact archived execution remains unknown.

Archived recency, feature-cap, case and subgroup findings remain separately identified in the revised report. Historical NAML/NRMS/DKN numbers are not controlled comparisons.

## 3. Dataset: download official MIND-small

**Source:** [MIND — Microsoft News Dataset](https://msnews.github.io/). At the page's **Download** section, read and accept the **Microsoft Research License Terms**, then use the **MIND-small Training Set** and **MIND-small Validation Set** links. Download `MINDsmall_train.zip` and `MINDsmall_dev.zip`; MIND-large and the leaderboard test archive are not needed.

The homepage download button may lead to a restricted mirror. After accepting the license, the public mirror used by the [Recommenders download code](https://raw.githubusercontent.com/recommenders-team/recommenders/main/recommenders/datasets/mind.py) provides the same archive names:

```bash
curl --fail --location --output MINDsmall_train.zip https://huggingface.co/datasets/Recommenders/MIND/resolve/main/MINDsmall_train.zip
curl --fail --location --output MINDsmall_dev.zip https://huggingface.co/datasets/Recommenders/MIND/resolve/main/MINDsmall_dev.zip
```

The completed run records archive and extracted-file hashes in [provenance.json](results/real_data_2026-12-12/provenance.json). From the repository root, with the two ZIPs downloaded locally:

```bash
mkdir -p MIND_DATA/MINDsmall_train MIND_DATA/MINDsmall_dev
unzip -q MINDsmall_train.zip -d MIND_DATA/MINDsmall_train
unzip -q MINDsmall_dev.zip -d MIND_DATA/MINDsmall_dev
python scripts/check_data_layout.py --data-root "$PWD/MIND_DATA"
```

Expected layout (other files in the archives may remain in place):

```text
MIND_DATA/
├── MINDsmall_train/
│   ├── news.tsv
│   └── behaviors.tsv
└── MINDsmall_dev/
    ├── news.tsv
    └── behaviors.tsv
```

Both TSV files have **no header**. This code uses news fields (article ID, title, category, subcategory) and behaviors fields (impression ID, user ID, timestamp, history and labeled candidates). Entity embedding files are **not required** for the sparse experiments. If extraction creates a nested directory, adjust it to match the tree above. **Do not commit or redistribute the Microsoft dataset.** The `.gitignore` excludes `MIND_DATA/`.

### Dataset scale and split

| Quantity | Value |
|---|---:|
| Train users (unique IDs) | 50,000 |
| Train news rows | 51,282 |
| Combined unique news IDs | 65,238 |
| Official train impressions | 156,965 |
| Official dev impressions | 73,152 |
| Internal validation / held-out impressions | 36,576 / 36,576 |
| Train positive candidate exposures | 236,344 |
| Train labeled candidate exposures | 5,843,444 |

The **official train** is used for fitting vocabularies/IDF and popularity statistics. Official **dev** is ordered by impression time, with the earlier half used for internal validation and the later half for held-out assessment. This is **not** an official MIND test result, and the time split is within the logged dev period. All methods evaluate the same candidates in each impression.

## 4. Installation and reproduction

Python 3.10+ is recommended for the packaged scripts. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/smoke_test.sh
```

For the completed run, the exact selected command, frozen inputs and output hashes are recorded in [provenance.json](results/real_data_2026-12-12/provenance.json). Validation selected `--bpr-epochs 200 --bpr-samples-per-epoch 100000` (20M sampled triples), rather than the reviewer wrapper's untuned five-epoch starting default. See [the current procedure](docs/REPRODUCE_TABLES.md) before repeating the assessment.

Run the feature-view ablation, paired CI, feature-budget checks, interpretation and runtime measurements:

```bash
bash scripts/run_followups.sh "$PWD/MIND_DATA" results/runs/followups
```

Run the dataset statistics, user-cluster subgroup CIs and recency-weighted baseline:

```bash
bash scripts/run_extended.sh "$PWD/MIND_DATA" results/runs/extended
```

The first command creates `followups_results.json`, `pairwise_ci.csv`, `costs.csv`, and `case_evidence.json`. The second creates `extra_results.json`. These commands may take substantially longer than smoke tests on the full dataset. Run from the repo root, or replace `$PWD/MIND_DATA` with your dataset's absolute path.

For explicit chronological files, supply both `--validation-behaviors PATH` and `--test-behaviors PATH`, plus repeatable `--evaluation-news PATH` for any articles absent from training. Explicit files require strict train < validation < test boundaries; training metadata takes precedence over later versions, and unresolved candidates fail. Input/runtime metadata is exported for auditing. These checks do not establish that an assessment set was previously uninspected or that article fields existed at impression time. Mark synthetic inputs with `--synthetic`; fixture/debug outputs are not research results.

The evaluator now computes train-only MostPop in the same run as every sparse view. It exports per-model intervals in `metric_ci.csv` and paired intervals in `pairwise_ci.csv`, using shared user-cluster resamples. `--pairwise-scope primary` compares base views and MostPop; `all` includes capped variants. Use `--bootstrap-stability 2000` with `--bootstrap 500` for a nested endpoint sensitivity check. The JSON includes `metric_cis`, `comparisons`, `bootstrap_stability` and `model_definitions`. These conditional intervals do not measure training-seed variance, adjust for multiple comparisons, or establish convergence.

Check the archived outputs without rerunning MIND-small:

```bash
python scripts/check_reference_results.py
python scripts/make_summary.py
```

**Reproduction scope:** smoke tests include unit checks, protocol-manifest checks, an end-to-end synthetic follow-up run and historical evaluator integration. They do **not** reproduce the research metrics. Synthetic runs use `--synthetic` to label their output. The [`results/reference/`](results/reference/) directory contains archived output from actual MIND-small runs, while large per-candidate score CSVs and MIND data are excluded. Run the experiments locally to regenerate research outputs. Details of which artifact supports each claim are in [`docs/RESULTS_PROVENANCE.md`](docs/RESULTS_PROVENANCE.md).

### Train-only BPR baseline

Enable `--bpr` in the follow-up runner to fit a seeded CPU BPR matrix-factorization baseline on training histories and clicked training candidates. Its factors, epochs, learning rate, regularization and sampled triples per epoch are configurable. Defaults are untuned starting settings. Users without a fitted embedding use train-only MostPop; unknown items receive zero latent scores for fitted users. Sparse profiles instead use the supplied impression histories, so compare their signal access and coverage carefully.

### Validation-only BPR selection

Choose a BPR training budget using training data and the earlier development half only:

```bash
python scripts/select_bpr.py --data-root "$PWD/MIND_DATA" --out results/runs/another_run/bpr_selection.json
```

The fixed grid compares 0.5M/5M/20M sampled triples and selects validation nDCG@5, then AUC, then the smaller budget. It never fits or scores on later-half impressions. Labels determine mixed-label eligibility before the chronological halves are formed. Use the selected configuration for assessment and a new output path; this limited search does not demonstrate convergence.

### Empty-history fallback

Use `--zero-history-fallback` to add separately named `<view>_mostpop_fallback` variants, including capped views. Exactly empty raw histories use training-only popularity; nonempty histories retain the original view's scores. The original sparse arms remain separately reported. Empty-history paired intervals measure whether this fallback helps; enabling it alone is not evidence of better ranking.

### Frozen-vocabulary metadata sensitivity

Use `--metadata-sensitivity` with the Full view to omit category/subcategory text for candidates, histories or both under Full's already-fitted vocabulary and IDF. Transforms are renormalized without refitting. Three named variants and Full-relative paired intervals measure field sensitivity; they cannot certify when article fields became available historically.

### Descriptive evaluation diagnostics

The JSON includes logged validation/test composition, train-unseen candidate slices, category/history strata, standardized point comparisons and aggregate taxonomy overlap. `--category-min-impressions` controls the minimum high-history impressions per category for paired CIs, not whether category summaries are emitted. Top-five category diversity is distinct known categories divided by known-category items; novelty is the share of known top-five categories absent from known history categories. Missing categories and empty taxonomy histories have explicit eligible counts. These descriptive proxies do not measure causal effects, reader satisfaction, item freshness or human explanation quality.

### External baseline scores

Repeat `--score-csv PATH` for independently trained baselines with CSV columns exactly `split,impression_id,news_id,model,score`. Every imported model must cover all original candidates in both `validation` and `test`. Missing, duplicate, unexpected and nonfinite scores and built-in name collisions are rejected. Accepted models enter the same metrics, diagnostics and paired intervals. The importer cannot verify their training/tuning provenance and supplies no neural training or neural performance by itself.

### Frozen evaluation execution

For an unused chronological assessment, use paired `--validation-behaviors PATH --test-behaviors PATH` and repeatable `--evaluation-news PATH`, then follow [the freeze/check/evaluate workflow](docs/FRESH_HOLDOUT.md). It binds the command's data roles, code/configuration/dependency hashes and environment to a one-use execution receipt. A receipt is consumed even when a run fails. These records cannot prove blindness or prevent out-of-band reruns. MIND-large may overlap inspected MIND-small impressions; changing the dataset name or seed does not establish freshness.

### Complete reviewer workflow

With licensed data and a new output directory, run:

```bash
bash scripts/run_ta_followups.sh "$PWD/MIND_DATA" results/runs/ta_followups
```

The wrapper enables BPR, empty-history fallback, metadata sensitivity, feature caps and a larger-bootstrap endpoint diagnostic. Its five-epoch BPR setting is an untuned starting default; use validation selection and freeze chosen settings before assessment. Set `PYTHON` to choose the interpreter, for example `PYTHON=.venv/bin/python bash scripts/smoke_test.sh`. Bash wrappers require Bash; underlying Python commands are available on systems without it. CI uses Python 3.11; activate an environment supported by the scientific packages before running numeric tests.

## 5. Repository structure

```text
paper/                         Original submitted PDF, revised ACL source, references, figures
output/pdf/                    Separately compiled revised report
experiments/
  MIND_Reviewer_Followups/     Main sparse ablation and evaluation runner
  extend_analysis.py          Dataset stats, subgroup CIs, recency experiment
results/reference/             Archived real aggregate results and case evidence
results/real_data_2026-12-12/   Verified rerun aggregates, CIs, BPR selection and audits
scripts/                       Reproduction, summary and data-layout checks
tests/fixtures/                Synthetic input for software tests
docs/                          Feedback action map, protocol, provenance and licensing
.github/workflows/             CI smoke checks
```

## 6. Experimental protocol and limitations

- **Evaluation unit:** candidate ranking **within an impression**, preserving all displayed candidates; MRR implementation averages reciprocal ranks of all clicked candidates within an impression.
- **Uncertainty:** the current run uses 500 shared **user-cluster bootstrap** resamples, with a nested 2,000-resample sensitivity check. These quantify conditional resampling uncertainty, not random-initialization or retraining variance. BPR has one training seed; all 28 × four paired intervals are descriptive and not multiplicity-adjusted.
- **Selection and post-hoc analysis:** results from feature caps (1k/5k/50k), history/rare-topic slices and recency are exploratory where they revisit an already-inspected heldout set. They should not be described as independently preregistered confirmation.
- **Cold start:** original sparse arms return zero vectors for empty histories. The measured popularity fallback did not demonstrate better nDCG@5 on that slice. Train-unseen BPR user IDs are a separate coverage issue, even when an impression supplies nonempty reading history.
- **Timing / storage:** inference figures depend on hardware and measurement scope. `ru_maxrss` reflects process peak since start; do not call it per-method incremental memory.
- **Article availability:** displayed candidates are observed in impression logs, but standard MIND `news.tsv` does not expose separate article-publication or metadata-creation timestamps. Historical metadata availability cannot be proven independently.
- **Outcome interpretation:** click-ranked metrics do not demonstrate causal effects, editorial diversity, freshness, or user satisfaction.
- **Neural comparisons:** Historical NAML/NRMS/DKN figures are not controlled evidence in this study. Upstream/third-party neural implementation files are intentionally excluded from this public repository pending license verification.

## 7. Paper and citation

The immutable submitted snapshot is [`paper/submitted_report.pdf`](paper/submitted_report.pdf). The revised manuscript is `paper/main.tex`, built separately as [`output/pdf/HW3_G08_revised_report.pdf`](output/pdf/HW3_G08_revised_report.pdf). To compile the revision locally with a TeX installation while preserving the original PDF:

```bash
mkdir -p output/pdf
cd paper
pdflatex -interaction=nonstopmode -jobname=HW3_G08_revised_report main.tex
bibtex HW3_G08_revised_report
pdflatex -interaction=nonstopmode -jobname=HW3_G08_revised_report main.tex
pdflatex -interaction=nonstopmode -jobname=HW3_G08_revised_report main.tex
mv HW3_G08_revised_report.pdf ../output/pdf/HW3_G08_revised_report.pdf
```

`CITATION.cff` provides citation metadata with author names awaiting verification. The existing MIT [`LICENSE`](LICENSE) is retained; see [`docs/LICENSING.md`](docs/LICENSING.md) for contributor and third-party scope that still needs verification. This is a **Data Mining HW03 coursework project**, not a peer-reviewed published paper. The work uses the official MIND dataset, which remains governed by Microsoft's terms.

## 8. Acknowledgments

This project uses Microsoft's MIND dataset and builds on the news recommendation literature cited in the report. ChatGPT assisted with code auditing, evaluation utilities, visualization, and editing; real experimental results are distinguished from synthetic software tests.
