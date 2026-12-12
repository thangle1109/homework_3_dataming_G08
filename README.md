# Do Editorial Topic Views Improve Personalized News Ranking?
### A Controlled MIND-small Feature Study — Data Mining HW03, Group G08

This repository is the **reproducibility package for our Data Mining HW03 report**, formatted as an ACL review paper. We study how news article preprocessing and representation affect **personalized top-five news ranking** on the [Microsoft News Dataset (MIND-small)](https://msnews.github.io/). The focus is a **controlled, interpretable comparison of editorial topic features**, not a newly trained neural recommender.

**[Read the submitted report](paper/submitted_report.pdf)** · [Download MIND-small](https://msnews.github.io/) · [Experimental provenance](docs/RESULTS_PROVENANCE.md) · [Reproduce paper tables](docs/REPRODUCE_TABLES.md)

## 1. HW03 overview

**Task and decision.** Given a reader's previously clicked news articles and the candidate news shown in a MIND impression, rank those candidates so observed clicks appear near the top of the **five-slot news feed**. A `newsID-1` is an observed click; a `newsID-0` is an exposed but unclicked item, not necessarily irrelevant.

**Research question.** *Do category and subcategory views improve history-based sparse ranking beyond title matching, and what are the observable trade-offs?*

**Our Data Mining workflow** follows the report:

1. **Data understanding and preprocessing:** parse MIND's headerless `news.tsv` and `behaviors.tsv`, examine training-only topic/click associations, and construct title, category and subcategory article views.
2. **Feature extraction:** fit train-only TF–IDF (unigrams/bigrams; common 50,000-feature cap), transform articles with a frozen mapping, and average vectors of a user's previously clicked news.
3. **Methods and baselines:** compare a context-free popularity baseline (**MostPop**) against **six sparse feature views** using the same user-profile dot-product scorer: Title (T), Category (C), Subcategory (S), T+C, T+S, T+C+S (**Full**).
4. **Evaluation:** use the same original impression candidate lists for every method; report per-impression AUC, MRR, nDCG@5 and nDCG@10, with paired **user-cluster bootstrap** uncertainty.
5. **Analysis:** examine history length, rare topics, feature-budget sensitivity, explanatory token contributions, errors, runtime, sparse storage, and a recency-weighted alternative.

The experiment **holds the scorer fixed and changes the available input views**. It does not establish causal effects of news exposure or measure user satisfaction.

## 2. Main results

**Internal held-out split of MIND-small development data: 36,576 impressions** (the official hidden MIND test set is **not** used). The table below summarizes archived real runs in [`results/reference/`](results/reference/).

| Method | AUC ↑ | MRR ↑ | nDCG@5 ↑ | nDCG@10 ↑ |
|---|---:|---:|---:|---:|
| MostPop | 0.5002 | 0.2035 | 0.2057 | 0.2707 |
| Title (T) | 0.5541 | 0.2555 | 0.2701 | 0.3311 |
| Category (C) | 0.5970 | 0.2608 | 0.2784 | 0.3416 |
| Subcategory (S) | 0.6030 | 0.2845 | 0.3068 | 0.3665 |
| Title + Category (T+C) | 0.5899 | 0.2715 | 0.2898 | 0.3523 |
| Title + Subcategory (T+S) | 0.5971 | 0.2765 | 0.2975 | 0.3578 |
| **Title + Category + Subcategory (Full)** | **0.6143** | **0.2869** | **0.3096** | **0.3700** |

**Findings:**

- Full improves AUC over MostPop by approximately **0.1141** (paired user-cluster bootstrap 95% CI **[0.1103, 0.1184]**).
- Full exceeds Subcategory-only by approximately **0.0028 nDCG@5** (paired 95% CI **[0.00015, 0.00546]**). This is a small **practical** top-five improvement despite a positive paired estimate.
- Subcategory-only uses **354 TF–IDF features** and roughly **1.18 MB** for the article sparse matrix, versus **50,000 features** and **10.55 MB** for Full. Measured median inference-only latency on the sampled benchmark is **0.191 vs 0.443 ms/impression**. These timings are hardware/runtime-dependent; reported process-wide peak RSS is *not* incremental memory per view.
- In an **exploratory follow-up**, recency-weighted Full with a validation-selected 30-click half-life achieved **0.3088 nDCG@5** versus **0.3096** for mean-pooled Full on the previously examined holdout; there is no demonstrated top-five improvement.

See the [paper](paper/submitted_report.pdf) for the statistical qualifications, subgroup behavior, error cases and limitations. **Do not compare** these scores directly with historical NAML/NRMS/DKN results that used undocumented or unmatched protocols.

## 3. Dataset: download official MIND-small

**Source:** [MIND — Microsoft News Dataset](https://msnews.github.io/). At the page's **Download** section, read and accept the **Microsoft Research License Terms**, then use the **MIND-small Training Set** and **MIND-small Validation Set** links. Download `MINDsmall_train.zip` and `MINDsmall_dev.zip`; MIND-large and the leaderboard test archive are not needed.

From the repository root, with the two ZIPs downloaded locally:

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
paper/                         Submitted PDF, ACL LaTeX, references, figures
experiments/
  MIND_Reviewer_Followups/     Main sparse ablation and evaluation runner
  extend_analysis.py          Dataset stats, subgroup CIs, recency experiment
results/reference/             Archived real aggregate results and case evidence
scripts/                       Reproduction, summary and data-layout checks
tests/fixtures/                Synthetic input for software tests
docs/                          Provenance, reproduction notes and licensing
.github/workflows/             CI smoke checks
```

## 6. Experimental protocol and limitations

- **Evaluation unit:** candidate ranking **within an impression**, preserving all displayed candidates; MRR implementation averages reciprocal ranks of all clicked candidates within an impression.
- **Uncertainty:** 500 paired **user-cluster bootstrap** replicates for reported key contrasts. These quantify resampling uncertainty, not random-initialization or retraining variance; sparse TF–IDF fitting is essentially deterministic for a fixed corpus/configuration.
- **Selection and post-hoc analysis:** results from feature caps (1k/5k/50k), history/rare-topic slices and recency are exploratory where they revisit an already-inspected heldout set. They should not be described as independently preregistered confirmation.
- **Cold start:** with no clicked history, sparse user profiles are zero vectors, so the representations cannot personalize ranking; deterministic tie ordering matters.
- **Timing / storage:** inference figures depend on hardware and measurement scope. `ru_maxrss` reflects process peak since start; do not call it per-method incremental memory.
- **Article availability:** displayed candidates are observed in impression logs, but standard MIND `news.tsv` does not expose separate article-publication or metadata-creation timestamps. Historical metadata availability cannot be proven independently.
- **Outcome interpretation:** click-ranked metrics do not demonstrate causal effects, editorial diversity, freshness, or user satisfaction.
- **Neural comparisons:** Historical NAML/NRMS/DKN figures are not controlled evidence in this study. Upstream/third-party neural implementation files are intentionally excluded from this public repository pending license verification.

## 7. Paper and citation

The submitted snapshot corresponding to this project is [`paper/submitted_report.pdf`](paper/submitted_report.pdf). To compile its ACL-format LaTeX source locally (with a TeX installation):

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

`CITATION.cff` provides citation metadata. See [`docs/LICENSING.md`](docs/LICENSING.md) for attribution and rights notes; no blanket code license is asserted. This is a **Data Mining HW03 coursework project**, not a peer-reviewed published paper. The work uses the official MIND dataset, which remains governed by Microsoft's terms.

## 8. Acknowledgments

This project uses Microsoft's MIND dataset and builds on the news recommendation literature cited in the report. ChatGPT assisted with code auditing, evaluation utilities, visualization, and editing; real experimental results are distinguished from synthetic software tests.
