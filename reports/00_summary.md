# Summary of results (all numbers reproducible from `results/`)

| Q | Answer in one line | Metric | Three improvement ideas (tried) |
|---|---|---|---|
| 1 | Predict within about 81 points (score SD 150) | CV RMSE 80.6 (untouched check set 81.7) vs 150.2 mean baseline, OLS raw 86.8 | log/ratio features (-6 RMSE, big win); interactions (0.0, no gain); boosting / blends (no gain) |
| 2 | Ranked by held-out damage when shuffled: tutorial_score, challenges_failed, hours_played, activities_completed, active_days. usd_spent adds nothing | permutation importance, bootstrap top-5 frequency | see Q2 draft |
| 3 | Rank churn risk with logistic regression | val AUC 0.863 (95% CI 0.848-0.878) vs 0.5 | recency features (+0.005), blend (+0.001), bigger boosting search (0) |
| 4 | Rank spenders with gradient boosting | val AP 0.755 (CI 0.71-0.81) vs prevalence 0.120 | linear loses 0.12 AP: nonlinearity matters; blend hurts; bigger search +0.002 |
| 5 | About 80% normies, 9% pros, 8% cheaters, 3% griefers | expected mean cost 0.32 | consensus fits, posterior tempering, outlier guard |

Honest limits: Q1 has an apparent noise floor near 80 points (boosting and interactions do not beat Lasso); Q5 has no ground truth.
