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

## 7. Reading the Q1 figures
See the "Reading the figures" list in `reports/q1_report.md`. Extra point on `q1_lasso_path_coefs.png`: the left plot starts on the left at tiny alpha (almost no penalty, like plain regression) and moves right as the penalty grows; each line is one feature's coefficient. Lines drop to exactly zero one after another, which is how Lasso "selects" features. The dashed line is the alpha picked by cross-validation (0.42 on the development set). The right plot lists the survivors at that alpha. A few lines briefly rise before falling (for example near alpha 10-40): that happens when correlated features compete and one inherits the other's weight as it is removed.

## 8. Q2 in detail

### 8.1 What Q2 asks
"Which variables best predict performance?" Give the studio a ranked shortlist, **define "best"** and show numbers for the ranking, explain each leading predictor in plain English (tracing engineered features back to original measures), check stability across samples, explain what you can say when several variables tell the same story, settle the Racing (hours of practice) vs Finance (receipts) dispute, say what a player can learn, and say where a causal claim goes too far. Only the 40 launch measures are allowed.

### 8.2 Step by step, and why
1. **Pick a model to explain.** Ridge regression on log1p-transformed originals (`LaunchFeatures("log")`, no ratios). Why no ratios: a ratio like fail rate depends on two columns, so shuffling one column creates impossible combinations (more failures than attempts) and exaggerates importance. We hit exactly this in an early run, where `distance_km` appeared worth 3,000 points. Using only logs keeps each shuffle realistic. This model predicts almost as well as the chosen Q1 model (81.3 vs 80.6).
2. **Define "best" = permutation importance on held-out players.** Train on 4/5 of the players. On the remaining 1/5, record the error. Then shuffle one variable's values among those players, breaking its link to the score while leaving everything else alone, and record the error again. The rise in RMSE is that variable's importance, in score points. Repeat for 5 folds x 3 repeats and average. Why this definition: it asks "how much worse would our prediction get without this information", measured on players the model never saw, and it works for any model. Why not just coefficients: they depend on units and on which overlapping variables are present.
3. **Twin variables.** `distance_km` and `odometer_miles` are the same distance measured twice (calibration error aside), so they are shuffled together and reported as one item (importance only 0.6).
4. **Stability.** Draw 30 bootstrap samples (players picked with replacement), refit on each, and measure importance on the players not drawn. Record how often each variable is in the top 5 and its 5th-95th percentile range of importance.
5. **Group importance.** Shuffle a whole cluster together: play volume (11 measures such as active_days, sessions, hours, distance, challenges), finance (`usd_spent`), spokes and purchases (5 measures).
6. **Refit-without checks (Racing vs Finance).** Retrain with variables removed (held at a constant) and compare RMSE: all 40; without `usd_spent`; without hours, riding hours, sessions and active days; `usd_spent` only; `hours_played` only; volume cluster only.
7. **Cross-checks.** Lasso coefficients (`results/q2_lasso_coefs.csv`) and one-variable R^2.

### 8.3 Results
| Variable | Held-out importance (RMSE pts) | In top 5 across bootstraps | Direction (Ridge, other variables held fixed) |
|---|---|---|---|
| tutorial_score | 26.3 (bootstrap 5-95%: 24-28) | 100% | higher tutorial score, higher Grand Départ |
| challenges_failed | 13.6 (12-20) | 90% | negative: for the same amount of activity, more failures means a lower score |
| hours_played | 12.6 (4-87) | 83% | positive |
| activities_completed | 10.4 (6-18) | 77% | positive |
| active_days | 9.4 (7-18) | 97% | positive |
| competitive_hours | 5.7 | 13% | positive |
| practice_drills | 5.0 | 3% | positive |
| usd_spent | -0.0 | 0% | none |

- Everything below the top 7 is under 3 points.
- **Why `challenges_failed` ranks high even though its one-variable R^2 is only 0.25:** attempts, completions and failures move together, so the model uses completed vs failed as a skill signal. In plain words: given how much someone plays, a higher share of failures marks a weaker rider.
- **Why `hours_played`'s range is so wide (4 to 87):** hours, active days, sessions, riding hours, distance and activities all overlap. In some resamples the model leans on hours, in others on its substitutes, so no single member of the cluster has a trustworthy individual rank.
- **Group result:** shuffling the whole play-volume cluster costs 91 points, versus 1 to 13 for single members. As a group, volume of play is the dominant signal. Finance group: 0.0. Spokes and purchases: 0.8.
- **Racing vs Finance (RMSE):** all 40 = 81.29; without `usd_spent` = 81.28 (no change); without the four practice-volume measures = 81.65 (+0.4 only, since other volume measures cover for them); `usd_spent` alone = 147.5 (almost the 150 baseline); `hours_played` alone = 105.5; volume cluster alone = 94.7.

### 8.4 Figures
- `q2_importance_bootstrap.png`: blue bars = held-out importance; orange dot and whisker = bootstrap median and 5-95% range. Look for: `tutorial_score` has a tight whisker (reliable), `hours_played` and `sessions` have huge whiskers (unreliable individually).
- `q2_top5_stability.png`: share of 30 resamples in which each variable is top 5. Look for the drop from about 0.8-1.0 (top five) to near zero after.
- `q2_importance.png`: the same ranking as a plain bar chart.

### 8.5 Answer to Q2
1. Shortlist: tutorial_score (starting skill), play volume (active_days, hours_played, activities_completed, as one story), failure share (challenges_failed relative to activity), and, smaller, competitive_hours and practice_drills.
2. Racing is closer to right: how much and how widely someone plays predicts score. Finance is not supported: `usd_spent` adds nothing once play is known and alone barely beats guessing the average.
3. Surprise: the tutorial score, taken before free play, is the strongest unique predictor. Skill shows up early.
4. For a player: more regular practice and fewer failed attempts relative to activity go with higher scores.
5. Limits: this is prediction, not cause. Talented players may play more because they enjoy it (reverse causation) and a hidden trait such as talent or motivation could drive both. Only an experiment (for example randomly assigning practice) could support "practising causes higher scores". Among correlated volume variables we cannot split credit individually.
