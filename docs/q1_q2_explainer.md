# Q1 and Q2 explainer (plain language, for the final report)

All numbers come from `results/`. Code: `src/q1_regression.py`, `src/q1_improve.py`, `src/q2_importance.py`, `src/features.py`. Figures: `results/figures/`.

## 1. The data
- File: `PTB_VI_Players.csv`, 12,000 players, one row each. Columns: `player_id`, 40 launch measures covering days 1-75, and `grand_depart` (the score).
- The 40 measures group into themes:
  - **Practice and play volume:** `days_since_signup`, `active_days`, `sessions`, `hours_played`, session-length measures, `mean_gap_days`, `longest_streak`, `weekend_hours`, `night_hours`, `riding_hours`, `distance_km`, `odometer_miles`, `competitive_hours`, `coop_hours`.
  - **Challenges and variety:** `challenges_attempted`, `challenges_failed`, `activities_completed`, `races_entered`, `activity_types`, `districts_visited`, `practice_drills`, `route_replays`, `crashes`.
  - **Social:** `interactions`, `unique_contacts`, `group_rides`.
  - **Money and items:** `spokes_earned`, `spokes_spent`, `usd_spent`, `bikes_owned`, `upgrades_bought`, `cosmetics_bought`.
  - **Fluff:** `bell_rings`, `photos_taken`, `radio_minutes`, `outfit_changes`, `pigeons_startled`.
  - **Starting skill:** `tutorial_score`.
- Target: `grand_depart`, the mean of six skill tests (0-1000). 9,600 players have it; 2,400 are blank and are the players we predict.
- Rules from the spec for Q1/Q2: drop `player_id` (an ID, not information); use only these 40 measures (no weekly, outcome or league data).
- Scores average 508 with SD 150 (min 5, max 973). That 150 is the yardstick: a model that always guesses the average misses by about 150.

## 2. Q1 asks
"How accurately can you predict each rider's score?" Estimate out-of-sample accuracy with RMSE (the typical size of a miss, in points; squaring makes big misses count more). Start from a train-mean baseline, compare OLS and at least one regularized regression with tuned strength, show a table of RMSEs on the same splits for every model, fit all preprocessing on training players only, and refit the chosen model on all 9,600.

Terms: **out-of-sample** = scored on players the model did not learn from. **Regularization** = a penalty that discourages big coefficients so the model does not chase noise (Ridge shrinks them; Lasso can shrink some to exactly zero; the penalty strength is alpha). **Leakage** = information from the answers sneaking into training, which makes scores look better than they are.

## 3. Why we log-transform
Most measures are heavily right-skewed: for example `hours_played` runs from 0.15 to 505 hours, `distance_km` to 8,081, `interactions` to 4,804. A straight line fits badly when a few giant values dominate. `log1p(x)` = log(1 + x) squeezes big values and stays defined at 0 (plain log of 0 is undefined). It uses no information learned from the data (no fitted mean, no cut-offs), so it cannot leak. Effect: RMSE falls from 86.9 (raw) to about 81 (log only 81.1 on the development set). **This is the single biggest improvement we found.** We leave `tutorial_score` and `days_since_signup` untransformed (bounded, not skewed).

## 4. The ratios, and the honest verdict
Ratios in `LaunchFeatures` (mode "fe"), each meant to separate *how much* someone plays from *how* they play:
| Feature | Meant to capture |
|---|---|
| hours per active day, sessions per active day | long sessions vs frequent short ones |
| active share (active days / days since signup) | consistency of play |
| fail rate (failed / attempted challenges) | struggling vs succeeding |
| riding share, competitive share (of hours) | what kind of play dominates |
| spokes spend rate (spent / earned) | hoarder vs spender |
| attempts per hour, crash rate per hour | intensity and recklessness |
| paid-anything flag | any real-money spend |

**Honest finding:** we chose these from domain reasoning, not from testing each one. The only test is the ablation: log only 81.1 vs log plus ratios 80.6, a gain of about 0.5 points. Fold-to-fold noise is about 0.6, and the mean baseline varies by 2.3, so the ratios are **unproven**. Say that in the report; do not claim the ratios as a discovery. (Fail rate does get a visible negative Lasso coefficient, which is suggestive but not a test.) A suggested team task: add them one at a time and measure each.

## 5. Splits and leakage
- **Cross-validation (CV):** shuffle players into 5 groups (seed 42, no stratification because the target is continuous). Train on 4, score on the 5th, rotate. Every model uses exactly the same groups, so the table is a fair comparison.
- **Inside each training portion only:** scaling, and picking alpha (Ridge/Lasso use a second, inner CV). Log and ratios are stateless.
- **The flaw we found and fixed:** choosing the best of 9 models on the same CV scores we report makes the winner's score slightly optimistic. So 20% of players (1,920, seed 42) are locked away first and touched once. Models are compared on the other 7,680.
  - Development CV RMSE of the winner: **80.6**.
  - Locked-away check: **81.7**. The roughly 1-point gap is the optimism. Report 81.7 as the honest estimate.
  - Then the final model is refit on all 9,600 (`results/q1_test_predictions.csv`).
- Not fully clean: the 10 "leading" features used in the interaction experiment were picked by looking at all the data. That experiment showed no gain anyway.

## 6. Q1 steps and results
1. Load the 9,600 labelled players (`data.q1_frame`). 2. Baseline: predict the training mean. 3. OLS, Ridge, Lasso on raw features. 4. Same on engineered features, plus ElasticNet (a Ridge/Lasso mix). 5. Gradient boosting (many small decision trees; can bend to curves). 6. Pick the lowest CV RMSE, check once on the locked-away set, refit on all.

| Model (development CV, 5 folds) | RMSE | Fold SD |
|---|---|---|
| Mean baseline | 150.2 | 2.3 |
| OLS raw | 86.8 | 0.5 |
| Ridge raw | 86.8 | 0.5 |
| Lasso raw | 86.8 | 0.5 |
| OLS engineered | 80.8 | 0.6 |
| Ridge engineered | 80.8 | 0.6 |
| **Lasso engineered (chosen)** | **80.6** | 0.6 |
| ElasticNet engineered | 80.7 | 0.6 |
| Gradient boosting engineered | 81.8 | 0.6 |

Reading it: going from 150 to 87 is real learning; 87 to 81 is the transform; the linear models tie because 7,680 players and 40 predictors leave little noise for regularization to remove. Three improvement tries (interactions 80.7, boosting 81.8, blends 80.6-81.1) all end at about 81, which suggests a noise floor near 80 points. Errors are larger for low scorers (SD about 90) than high scorers (about 70).

**Answer to Q1:** we can predict a rider's score to within about 81 points, about half the natural spread.

## 7. Q2 method
Q2 asks which variables best predict performance, how stable that is, what to tell players and Racing vs Finance.
- **Definition of "best":** how much the model's *held-out* error rises when one variable's values are shuffled among players (permutation importance). A variable that truly helps predictions hurts when scrambled. Model: Ridge on log-transformed measures (no ratios, so scrambling a variable stays coherent). 5 folds x 3 repeats.
- **Twin variables:** `distance_km` and `odometer_miles` are the same distance measured twice, so they are scrambled together.
- **Stability:** 30 bootstrap resamples (draw players with replacement, score on players left out), counting how often each variable is in the top 5.
- **Cross-checks:** Lasso coefficients, one-variable R^2, and refits with variables removed.
- **Results:** tutorial_score 26.3 points (top 5 in 100% of resamples), challenges_failed 13.6 (90%), hours_played 12.6 (83%, but a very wide bootstrap range), activities_completed 10.4 (77%), active_days 9.4 (97%), then competitive_hours and practice_drills.
- **Substitutes:** scrambling the whole play-volume cluster costs 91 points, while single members cost 1-13. They tell the same story, so we cannot say which one individually matters; report the cluster.
- **Racing vs Finance:** dropping `usd_spent` changes RMSE 81.29 to 81.28; `usd_spent` alone scores 147.5 (baseline 150.5); `hours_played` alone 105.5; volume cluster alone 94.7. Racing is closer to right; Finance is not supported. The surprise is `tutorial_score`.
- **Causal caution:** this is prediction. Talented or motivated players may play more; nothing here shows that practising causes higher scores.
- Figures: `q2_importance_bootstrap.png`, `q2_top5_stability.png`.
