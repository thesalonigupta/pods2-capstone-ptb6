# Contributing (team of 3)

## Workflow
1. **Fork** the repo (each teammate), clone your fork, add the team repo as `upstream`.
2. Branch per task: `git switch -c q3-feature-ideas` (names: `q<N>-<topic>`). Never commit to `main` directly.
3. Small commits, clear messages. Before a PR run the question's script and commit refreshed `results/` files for it.
4. Open a PR to the team `main`; **one teammate who did not write it reviews** (check: no leakage, seed fixed, numbers in the report match `results/`).
5. `git fetch upstream && git rebase upstream/main` before pushing to keep history clean.

## Rules
* Never commit data CSVs (`.gitignore` enforces it).
* Any new random step must use `SEED` from `src/config.py`.
* Fit everything that learns from data inside the training fold. Use the *same* folds/validation split for all models in a question.
* Report numbers must come from files in `results/`, not from memory.

## Suggested task split
| Person | Owns | First tasks |
|---|---|---|
| A | Q1 + Q2 (regression, importance) | try target-specific ideas (outlier handling, tutorial_score interactions), stability plots, causal-vs-predictive paragraph |
| B | Q3 + Q4 (classification) | add RBF SVM, calibrate scores, cost-based cutoff, check test-set score files are finite |
| C | Q5 + video | validate type mapping, UMAP/t-SNE settings sweep, cost-matrix sensitivity, lead the video script |
| All | report | each person drafts their questions' D/Y/F/A from `reports/`, then cross-review; page-count check (exactly 2 pages per question) |

Shared milestones: (1) reproduce `results/` on each laptop, (2) improvements merged, (3) report draft, (4) cross-review, (5) video.
