# Q3: Churn (ROC AUC)

**D.** Weekly rows collapsed to one row per player (totals, first/last four weeks, last two weeks, week 8, trend, inactive-week counts, weeks since active) plus the 40 launch measures and eligibility; outcomes excluded. Churned = 27.7% of labelled players. Stratified 75/25 split fixed once; hyperparameters tuned by 4-fold CV on the 75% only; same validation players for logistic, linear SVM, random forest, boosting. Final refit on all 9,600; test scores in `results/churn_test_scores.csv` (git-ignored; regenerate).

**Y.** Churn is about recent behaviour, so recency and trend features were added. Logistic and linear SVM need scaling and log transforms; trees do not. Choosing by AUC matches the ranking use.

**F.** Validation AUC (0.5 = chance): **Logistic 0.863**, SVM 0.863, boosting 0.860, random forest 0.856, bootstrap CI for logistic 0.848-0.878; AP 0.733 vs prevalence 0.277. Models are statistically indistinguishable. Launch measures alone give only 0.60: the weekly data carries the signal.

**A.** Rank players by logistic score. Recommended cutoff (F1-maximising on training out-of-fold scores) contacts 35% of players: validation precision 0.59, recall 0.75. Contacting only the top 10% gives precision 0.88 but reaches 32% of churners; the top 20% gives 0.75 / 0.54. Pick by budget: cheap perks, use 35%; costly contact, use top 10-20%. Tradeoff table: `results/churn_topk_tradeoff.csv`.

## Improvements (validation AUC; reference 0.863)
| Idea | AUC | Pros | Cons |
|---|---|---|---|
| A. Feature sets: launch only 0.603; weekly totals only 0.859; + recency/trend 0.863 | +0.005 | recency is cheap and intuitive | small gain |
| B. Rank-blend logistic + boosting | 0.864 | robust | no real gain |
| C. Larger boosting search (lr 0.02, 800 trees) | 0.860 | may find better trees | slow, no gain |
