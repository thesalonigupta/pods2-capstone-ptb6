# Q2: Which variables best predict performance?

**D.** Ridge on log-transformed original measures (no ratios, so permutation is clean). "Best" = increase in held-out RMSE when the variable is shuffled (3 repeats x 5 folds), plus how often it lands in the top 5 across 30 bootstrap resamples. `distance_km` and `odometer_miles` (same quantity twice) are shuffled together. Cross-checks: standardized Lasso coefficients (`results/q2_lasso_coefs.csv`, engineered names trace to originals), univariate R^2, refit-without comparisons.

**Y.** Shuffling measures predictive value in the presence of the others, which is what a studio ranking needs; univariate R^2 alone would reward redundant variables equally. Bootstrap stability tells us which ranks to trust.

**F.** Top by held-out damage (RMSE points): tutorial_score 26.3 (top-5 in 100% of bootstraps), challenges_failed 13.6 (90%), hours_played 12.6 (83%), activities_completed 10.4 (77%), active_days 9.4 (97%), then competitive_hours 5.7, practice_drills 5.0. Group effect: shuffling the whole "play volume" cluster costs 91 RMSE points while individual members cost about 1 to 13, because they are substitutes. Racing vs Finance: dropping `usd_spent` changes RMSE 81.29 to 81.28 (nothing); `usd_spent` alone gives 147.5 (baseline is 150.5); `hours_played` alone 105.5; the volume cluster alone 94.7; dropping hours/riding/sessions/active_days costs +0.4 only, since other volume measures substitute. The full ranking is in Figure 1.

**A.** Racing is closer to right: how much and how widely someone plays predicts score; Finance's receipts do not.

![Figure 1: Permutation importance of the top 15 original measures (RMSE increase on held-out folds when each measure is shuffled; distance_km and odometer_miles are shuffled together).](../results/figures/q2_importance.png)

*Figure 1. Held-out RMSE increase when each original measure is shuffled (higher = more predictive). Source: `src/q2_importance.py`, `results/q2_ranking.csv`.* The surprise is `tutorial_score` (skill before free play), the strongest single unique predictor. Among volume measures we cannot say which one individually matters (they carry the same story); report the cluster. For a player: practice and variety go with higher scores. This is prediction, not cause: skilled people may play more because they enjoy it, and reverse causation or hidden traits (talent, motivation) are untested.
