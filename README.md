# PODS II Capstone: Petty Theft Bicycle VI

> **Team project (three people).** This repository holds the baseline code and early report drafts. The team's final report builds on them, and not all teammates' work was committed here. In particular, the final Question 5 analysis (k-means segmentation plus a separate cheating flag) is not in this code; `src/q5_segmentation.py` is the earlier Gaussian-mixture baseline.

Reproducible baseline solution for all five capstone questions (regression, feature ranking, churn, monetization,
segmentation + decisions), written so a team of three can fork it, extend it and turn the drafts in `reports/`
into the 10-page report (2 pages per question, **D / Y / F / A** headings) and the 5-minute video.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put the 4 CSVs in data/  (see data/README.md; they are not committed)
bash scripts/run_all.sh                                   # ~10 min; or run one question at a time (below)
```
All randomness is seeded through `SEED = 42` in `src/config.py`; splits are fixed, so reruns give the same numbers.

Plain-language walkthrough of Q1 and Q2 (data, log transform, ratios, leakage, results): [docs/q1_q2_explainer.md](docs/q1_q2_explainer.md).

## Layout
| Path | What |
|---|---|
| `src/data.py`, `src/features.py` | loading, leakage-safe weekly aggregation, stateless feature engineering |
| `src/q1_regression.py`, `q1_improve.py` | Q1 model table (same 5 folds for all models) + 3 improvement experiments |
| `src/q2_importance.py` | Q2 permutation importance, stability, Racing vs Finance |
| `src/q34_classification.py churn\|monetization` | Q3 / Q4 four-model comparison, cutoff, final scores |
| `src/q34_improve.py` | Q3 / Q4 improvement experiments |
| `src/q5_features.py`, `q5_segmentation.py` | Q5 features, PCA/t-SNE/UMAP, K-means/GMM/DBSCAN, labels, cost decisions |
| `src/plots_q1_q2.py` | Q1/Q2 figures (predicted vs actual, residuals, RMSE with error bars, Lasso path, importance with bootstrap ranges) |
| `results/` | metrics (CSV/JSON), figures, predictions (`results/figures/`) |
| `reports/` | one draft write-up per question in D/Y/F/A form + `00_summary.md` |

## Run one question
`python -m src.q1_regression` · `python -m src.q2_importance` · `python -m src.q34_classification churn` ·
`python -m src.q34_classification monetization` · `python -m src.q5_segmentation` (run from the repo root).

## Headline results
Questions 1-4 match the final report and this code. Question 5 shows the final report's figures, which this code does not reproduce (see `reports/00_summary.md`).
| Q | Metric | Baseline | Best model | Result |
|---|---|---|---|---|
| 1 | RMSE (5-fold CV, points) | 150.2 (mean) | Lasso on engineered features | **80.6** CV, 81.7 on untouched check set |
| 2 | ranking | | permutation importance | tutorial score, play volume, failed challenges; spend adds ~0 |
| 3 | ROC AUC (validation) | 0.5 | Logistic (L2) | **0.863** |
| 4 | Average precision (validation) | 0.120 (prevalence) | Gradient boosting | **0.755** |
| 5 | expected mean cost (no true labels) | 1.610 (encourage everyone) | k-means, 4 types, plus cheating flag | **0.030** (final report) |

## Integrity notes for the team
* Preprocessing that learns from data (scaling, alpha, thresholds) is fitted inside training folds only.
* Weekly rows are collapsed to one row per player *before* splitting, so a player never straddles train and validation.
* `grand_depart`, `churn`, `monetization`, `player_id` are never predictors. League data is used only in Q5.
* Q5 numbers are proxies (stability, expected cost under our own posteriors); there are no true labels.
* The spec encourages AI use but says you must be able to defend your decisions: read the code, rerun it, change it.
