# Summary of results (all numbers reproducible from `results/`)

| Q | Answer in one line | Metric | Three improvement ideas (tried) |
|---|---|---|---|
| 1 | Predict within about 82 points (score SD 150) | CV RMSE 80.6 (untouched check set 81.7) vs 150.2 mean baseline, OLS raw 86.8 | logs (-5.8, big win); ratios (-0.4, mostly fail rate and competitive share); PCA, clipping, interactions (no gain); dropping columns (same accuracy with 11 to 18 columns) |
| 2 | Play volume and regularity matter most as a group, tutorial_score is the most reliable single predictor (only one nothing else replaces); the money group adds nothing, so Racing is closer to right than Finance | group shuffle importance (RMSE points added), drop test, 30-resample stability | see Q2 report: group ranking, size-matched control, why ratios cannot be used |
| 3 | Rank churn risk with logistic regression | val AUC 0.863 (95% CI 0.848-0.878) vs 0.5 | recency features (+0.005), blend (+0.001), bigger boosting search (0) |
| 4 | Rank spenders with gradient boosting | val AP 0.755 (CI 0.71-0.81) vs prevalence 0.120 | linear loses 0.12 AP: nonlinearity matters; blend hurts; bigger search +0.002 |
| 5 | About 80% normies, 9% pros, 8% cheaters, 3% griefers | expected mean cost 0.32 | consensus fits, posterior tempering, outlier guard |

Honest limits: Q1 has an apparent noise floor near 80 points (boosting and interactions do not beat Lasso); Q5 has no ground truth.
