# Q1 and Q2 explainer (plain language, for the final report)

All numbers come from `results/`. Code: `src/q1_regression.py`, `src/q1_improve.py`, `src/q2_importance.py`, `src/features.py`. Figures: `results/figures/`.

## 1. The data
- File: `PTB_VI_Players.csv`, 12,000 players, one row each. Columns: `player_id`, 40 launch measures covering days 1-75, and `grand_depart` (the score).
- The 40 measures are defined one by one in the **data dictionary** (Appendix A at the end of this document); the spec's field guide (PDF pages 8-9) defines every one of them.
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

### 8.2b Shuffling explained with a 4-player toy example
(Numbers invented for illustration.) Suppose the model predicts score ~ 300 + 3.3 x tutorial_score and the held-out players are:

| Player | tutorial_score | Actual score | Prediction | Miss |
|---|---|---|---|---|
| A | 90 | 600 | 597 | 3 |
| B | 80 | 540 | 564 | 24 |
| C | 20 | 360 | 366 | 6 |
| D | 10 | 330 | 333 | 3 |

Typical miss (RMSE) is about 12 points. Now shuffle only the tutorial_score column among these four players (A gets D's 10, B gets C's 20, C gets B's 80, D gets A's 90). Everything else about each player stays the same. Predictions become A 333, B 366, C 564, D 597. Misses: 267, 174, 204, 267, a typical miss of about 230 points. The error jumped from about 12 to about 230, so tutorial_score is clearly important. If shuffling had changed nothing (as for `usd_spent`, where the miss stays at the same value before and after), the model was not using it.

**Why shuffle instead of deleting the column?** Deleting a column requires retraining a new model, and a model retrained without it can pick up the slack from correlated columns, so a useful variable can look useless. Shuffling keeps the same trained model and the same column, but destroys only that column's link to the outcome, so it answers "how much does *this model* rely on it". (We also ran refit-without checks for the Racing vs Finance question, and they say the same thing for `usd_spent`.)

**The `usd_spent` case:** shuffling it changed held-out RMSE by -0.006 points (zero). Spend is nonzero for only a few players and, once play is known, tells the model nothing new.

### 8.2c Why permutation importance (and not the alternatives)
- It is a standard method: Breiman (2001) introduced it for random forests, and scikit-learn provides `permutation_importance`. We wrote our own loop only because we shuffle twin columns together and recompute features after each shuffle.
- It is measured on held-out players, so it reflects usefulness for predicting new players, not just fitting the training data.
- **Versus coefficients:** coefficients depend on units and on which overlapping variables are in the model, so a big coefficient can be a quirk of how credit was split. They are not points of predictive value.
- **Versus Lasso zeroing:** which variable survives among near-duplicates is close to arbitrary and changes by sample (we saw credit move between hours, sessions and active days).
- **Versus raw correlation:** it ignores overlap. `activities_completed` has the highest one-variable R^2 (0.56) but a modest unique contribution, and `tutorial_score` has a modest R^2 (0.17) but the largest unique contribution. Correlation answers "tells the same story as the score", importance answers "adds information beyond the others".
- **Weakness:** with overlapping columns, shuffling one of them leaves its twins in place, so the model can lean on those and the shuffled one looks less important than it is (and its ranking becomes unstable, as with `hours_played`). The fix we used: group shuffle. Shuffle the whole cluster together (play volume, 11 measures: 91 points) and shuffle the exact twins together (`distance_km` with `odometer_miles`). Conclusion: report overlapping variables as a group, not individually.

### 8.2d The 30 bootstraps, simply
1. Take the 9,600 players. Draw 9,600 players **with replacement** (a player can be picked twice or more). About 63% of distinct players appear; about 37% (1 in e) are never drawn.
2. Train the model on the drawn players. Use the never-drawn players as an honest test group.
3. On that test group, compute each variable's importance (shuffle test), and note the top 5.
4. Repeat 30 times.
5. Summaries: **top-5 share** = in what percent of the 30 repeats a variable was in the top 5. **5th to 95th percentile bar** = the range of its importance across the 30 repeats, dropping the most extreme 5% at each end.

**Two different numbers, do not mix them up:** *importance* is in **score points** (how much the error rises when shuffled) and makes the ranking. *Top-5 share* is a **percentage of resamples** and checks whether the ranking can be trusted: 100% means it landed in the top 5 every time, 0% never. A variable can have a decent importance but a low top-5 share if it keeps swapping places with its substitutes (`competitive_hours`: importance 5.7 but top-5 share 13%).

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

### Money-variable check (all six money-related measures)
Earlier, the Racing-vs-Finance refit tests used only `usd_spent`; the other five money columns were covered only by the all-column shuffle and the "spokes/purchases" group shuffle (0.8 points). A fuller test was added (`money_tests()` in `src/q2_importance.py`, results in `results/q2_money_tests.json`; Ridge on log features, same 5 folds, dropped columns held at the training median):

| Money column | Importance (RMSE pts) | Rank of 39 | Top-5 share |
|---|---|---|---|
| usd_spent | -0.006 | 37 | 0% |
| spokes_earned | 0.79 | 12 | 0% |
| spokes_spent | 0.013 | 30 | 0% |
| bikes_owned | 0.027 | 23 | 0% |
| upgrades_bought | 0.156 | 18 | 0% |
| cosmetics_bought | 0.020 | 24 | 0% |

| Refit test | CV RMSE |
|---|---|
| all 40 measures | 81.29 |
| drop `usd_spent` only | 81.28 |
| **drop all 6 money columns** | **81.25** (no loss; slightly better) |
| drop the 5 Spokes/items columns, keep `usd_spent` | 81.26 |
| drop each of the six alone | 81.27 to 81.31 |
| `usd_spent` only | 147.5 (baseline 150.2) |
| the 6 money columns only | 102.8 |
| `spokes_earned` + `spokes_spent` only | 102.9 |

Reading: removing every money column costs nothing, so Finance's receipts add no predictive information once play is known. The 102.8 for "money only" is not a spending effect: `spokes_earned` and `spokes_spent` mostly track how much someone plays (Spokes are earned through play), so they are play volume in disguise (they alone give 102.9). Real-money spend (`usd_spent`) alone barely beats guessing the average. `spokes_earned` is the only money column with any importance (0.8 points, rank 12), and it is a play-volume proxy. Q1 ratio caveat: the Q1 engineered model also contains `r_spokes_spend_rate` and a `paid_any` flag; the Q2 model deliberately uses no ratios, and the Q1 Lasso gives them tiny coefficients (spend rate about +1 point per SD).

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

## Appendix A: Data dictionary (PTB_VI_Players.csv, 40 launch measures, days 1-75)
Definitions follow the spec's field guide (PTB_VI_Capstone_Specs.pdf, pages 8-9). Day 1 was a Monday. Every player was active on at least two days. The tutorial happened before the first session; session totals exclude it. The spec defines all 40 columns; where it is silent we say so below.

**Identity and target**
| Column | What it measures |
|---|---|
| player_id | Unique ID. Used only to match rows; never a predictor. |
| grand_depart | Outcome: mean of six skill tests (handling, speed, navigation, evasion, precision, strategy), 0 to 1,000, one decimal. Blank for the 2,400 test players. |

**Starting skill and tenure**
| Column | What it measures |
|---|---|
| tutorial_score | First tutorial ride, scored 0 to 100, before free play (a pre-play skill reading). |
| days_since_signup | Calendar days from signup through day 75, inclusive (how long they have been around). |

**How often and how long they play**
| Column | What it measures |
|---|---|
| active_days | Distinct calendar days with at least one session. |
| sessions | Number of play sessions (each belongs to its start date). |
| hours_played | Total hours across all sessions, including time off the bike. |
| mean_session_min | Mean session length, minutes. |
| longest_session_min | Longest single session, minutes. |
| sd_session_min | Population standard deviation of session length, minutes (how variable sessions are). |
| mean_gap_days | Mean calendar gap between successive active dates; consecutive dates are 1 day apart (low = plays often). |
| longest_streak | Most consecutive active days. |
| weekend_hours | Hours in sessions that started on Saturday or Sunday. |
| night_hours | Hours in sessions that started between midnight and 6 a.m. local time. |

**Riding and modes**
| Column | What it measures |
|---|---|
| riding_hours | Hours spent moving on a bicycle. |
| distance_km | Total distance cycled, kilometers. |
| odometer_miles | An independent bike-computer reading of distance, in miles, with small calibration errors (so it is essentially distance_km again, in miles). |
| competitive_hours | Hours in competitive modes. |
| coop_hours | Hours in cooperative modes (separate from competitive play). |

**Challenges and variety**
| Column | What it measures |
|---|---|
| challenges_attempted | Scored challenges attempted, including repeats and races. |
| challenges_failed | Attempts that ended in failure. |
| activities_completed | Successful challenges plus completed unscored errands. |
| races_entered | Attempts in the race category. |
| activity_types | Distinct challenge categories attempted, out of 12. |
| districts_visited | City districts visited, out of 24. |
| practice_drills | Unscored handling drills completed outside challenges. |
| route_replays | Challenge attempts on a route the player had already tried. |
| crashes | Recorded bicycle crashes across all modes. |

**Social**
| Column | What it measures |
|---|---|
| interactions | Direct exchanges with other players, including messages and trades. |
| unique_contacts | Distinct other players involved in those exchanges. |
| group_rides | Organized rides joined in cooperative mode. |

**Money and items** (Spokes are the in-game currency, earned by play or bought with US dollars)
| Column | What it measures |
|---|---|
| spokes_earned | Spokes earned through play. |
| spokes_spent | Spokes spent on all in-game purchases. |
| usd_spent | US dollars spent buying Spokes (real money). |
| bikes_owned | Bicycles in the garage at the end of day 75, including the starter bike. |
| upgrades_bought | Performance upgrades purchased with Spokes. |
| cosmetics_bought | Cosmetic items purchased with Spokes. |

**Fun extras** (the spec gives no further meaning; treat them as light-hearted engagement counts, and do not read more into them)
| Column | What it measures |
|---|---|
| bell_rings | Times the player rang a bicycle bell. |
| photos_taken | Photos saved with the in-game camera. |
| radio_minutes | Minutes with the in-game radio on, across all sessions. |
| outfit_changes | Number of outfit changes. |
| pigeons_startled | Virtual pigeons disturbed while cycling. |

Notes for the report: `distance_km` and `odometer_miles` are the same quantity measured twice. `hours_played` includes time off the bike, so `riding_hours` is the moving part. The spec does not say how the score depends on any of these columns; any explanation of "why" (for example failures marking weaker riders) is our interpretation, not something the spec states.

## 9. Feature engineering step 1: PCA (`src/q1_pca.py`)
Results: `results/q1_pca_*.csv/json`; figures `results/figures/q1_pca_*.png`. Same locked 20% and same 5 folds as Q1.

**What PCA does.** Many of the 40 measures say the same thing (43 pairs correlate above 0.9). PCA invents new columns ("components", PCs) that are mixtures of the old ones: PC1 is the single direction along which players differ most, PC2 the next most different direction that is unrelated to PC1, and so on. The components are uncorrelated, and the first few can hold most of the information. Steps: log1p the measures, standardize (mean 0, SD 1, so big-number columns do not dominate), then PCA. Scaler and PCA are fitted only on the training part of each fold. The target is never used.

**What the components mean** (loadings = how much each original measure contributes; see `q1_pca_loadings.png`):
| PC | Share of variance | Plain name | Correlation with score |
|---|---|---|---|
| 1 | 62% | Overall play volume (hours, distance, challenges, activities, spokes earned; slightly negative on gap between play days) | 0.72 |
| 2 | 5% | Few long sessions vs many short ones (session length vs active days/sessions) | -0.10 |
| 3 | 4% | Spender/collector (usd, cosmetics, upgrades, bikes) vs social (contacts, interactions) | 0.16 |
| 4 | 3.5% | Social/co-op vs competitive | -0.01 |
| 5 | 3% | Tenure and long gaps vs tutorial and streaks | -0.15 |
| 6 | 2.6% | Tutorial score | 0.34 |
Five components keep 77% of the variation, ten keep 87%.

**Results (CV RMSE, development set; locked check in the CSV).**
| Model | Components | CV RMSE | Locked check |
|---|---|---|---|
| Mean baseline | - | 150.2 | |
| Current Q1: Lasso (engineered, no PCA) | - | 80.6 | 81.7 |
| PCA of logged 40, OLS/Ridge/Lasso | 36 | 81.1 | 82.1 |
| PCA of logged 40, OLS/Ridge/Lasso | 25 (smaller, nearly as good) | 81.4 | 82.4 |
| PCA of logged + ratios, Ridge | 31 | 80.7 | 81.8 |
| PCA of logged + ratios, OLS | 22 | 81.1 | 82.0 |
| PCA + gradient boosting | 22-36 | 83.3-83.5 | 84.5-85.0 |

**Findings.**
1. PCA does not beat the current model. At best it ties (80.7 vs 80.6, well inside fold noise of 0.6). That is expected: OLS on all components is mathematically the same model as OLS on all the original columns, just rotated. Regularized models already handle correlated columns, so PCA's main benefit (fewer, uncorrelated inputs) is not needed for accuracy.
2. Variance is not relevance. PC1 (62%) predicts the score best, but one component alone gives RMSE about 105. Accuracy jumps only when PC6 enters (RMSE 98 to 84 for the logged version): it is mostly `tutorial_score`, which explains little variance (so PCA ranks it 6th) but a lot of score. Keeping only the top few components would throw away the most useful signal. This is why the number of components is chosen by CV (the score), not by the scree plot.
3. About 25 of 40 components are needed to get within 0.3 of the best, so the data are not very compressible for prediction even though PC1 alone holds 62% of the variation. The rest is many small, independent bits of signal.
4. Boosting does worse on components (83.4 vs 81.8 on original columns): rotating mixes columns that trees would split on separately.
5. Caveat: choosing k on the same folds is slightly optimistic; the locked check (about 1 point higher for every model, as in Q1) is the honest number.

**What this means for Q2.** Q2 needs a ranked list of named variables and a plain-English explanation. Components are mixtures of up to 40 columns, so "PC3 matters" is much harder to explain and cannot answer the Racing vs Finance question directly. Better uses: (a) PC1 shows play volume is one dominant theme, supporting the group-importance result; (b) the PC loadings explain why single-variable importances are unstable (they share the same signal); (c) the PC6/`tutorial_score` finding agrees with Q2's ranking. Recommendation: keep Q2 on original (logged) variables with grouped importance; use PCA as a supporting explanation, not as the ranking.

## 10. Feature engineering step 2: PCA to make synthetic features (`src/q1_pca_synthetic.py`)
Results: `results/q1_pca_synthetic_results.csv`, `results/q1_pca_group_loadings.csv`; figures `q1_pca_group_loadings.png`, `q1_pca_synthetic_compare.png`. Same locked 20% and 5 folds; scaler and PCA fitted on training folds only.

**Idea.** Instead of replacing all 40 columns (section 9), compress only each cluster of near-duplicate columns into one synthetic "summary" column and keep everything else as is.
| Synthetic feature | Built from | Variance kept by PC1 |
|---|---|---|
| play_volume_pc1 | hours, riding hours, distance km, odometer miles, spokes earned, activities, challenges attempted, weekend hours | 96% |
| play_frequency_pc1 | active days, sessions | 99% |
| session_length_pc1 | mean, SD, longest session | 97% |
| purchases_pc1 | spokes spent, upgrades, cosmetics, bikes owned | 85% |
| social_pc1 | interactions, contacts, group rides, co-op hours | 90% |
Loadings are all the same sign and similar size, so each synthetic feature is roughly "the average of its group". Variants: A = one component per group (replacing the group), B = two per group, C = keep all original columns and add the top 3 or 6 global PCs. Each was also tried together with the ratio features.

**Results (CV RMSE, locked check in parentheses; Lasso, the best learner everywhere).**
| Features | CV | Locked |
|---|---|---|
| Logged only | 81.0 | 82.1 |
| Current Q1: logged + ratios | **80.6** | **81.7** |
| A: group PCA | 81.3 | 82.4 |
| A + ratios | 80.7 | 81.7 |
| B: 2 comps per group | 81.2 | 82.3 |
| B + ratios | 80.7 | 81.7 |
| C1/C2: originals + global PCs | 81.0 | 82.1 |
| C + ratios | 80.6 | 81.7 |

**What it means.**
1. Synthetic PCA features do not improve accuracy. Every variant lands within 0.1 to 0.3 of the current model, far inside the fold noise of 0.6. Group PCA is slightly worse alone (81.3 vs 81.0): collapsing a group throws away its small differences, and those differences (for example distance vs hours) carry a little signal.
2. Variant C is identical to the baseline, which is expected and a useful thing to explain: components are weighted sums of columns already in the model, so a linear regression cannot gain anything from them. Adding them creates no new information. PCA features can only help a model that cannot already form sums itself (e.g. a tree model, or a heavy penalty), not OLS/Ridge/Lasso.
3. Compression is nearly free: replacing 8 columns by 1 for play volume costs only about 0.2 RMSE. That is the real value of PCA here: a simpler model (about 27 inputs rather than 40) with the same accuracy, and cleaner explanations, since "play volume" is one named quantity.
4. The accuracy floor of roughly 80 to 81 stays put across logs, ratios, PCA, interactions and boosting, which supports the noise-floor reading from Q1: the remaining error is mostly not in the measures we have.
5. For Q2: group PCA gives named, explainable units that match the "group importance" idea (play volume vs purchases vs social) while avoiding the problem that duplicated columns split credit. It is a reasonable way to define the groups for Q2's group importance, and the group results can be reported as importance of "play_volume" etc. Individual-variable ranking stays on the original logged columns.

### 10b. Full comparison: every model under every feature set
Cells are CV RMSE (locked 20% check in brackets), same folds and split for every cell, from `results/q1_pca_synthetic_results.csv`. Gradient boosting was dropped from this table as not relevant to the feature-engineering question (its numbers remain in the CSV).

| Feature set | OLS | Ridge | Lasso | ElasticNet |
|---|---|---|---|---|
| raw (no logs, no PCA) | 86.8 (87.2) | 86.8 (87.2) | 86.8 (87.2) | 86.8 (87.2) |
| log only (no PCA) | 81.2 (82.1) | 81.1 (82.1) | 81.0 (82.1) | 81.1 (82.1) |
| ratios (Q1 engineered, no PCA) | 80.8 (81.7) | 80.8 (81.7) | 80.6 (81.7) | 80.7 (81.7) |
| A: group PCA, 1 comp/group | 81.3 (82.3) | 81.3 (82.3) | 81.3 (82.3) | 81.3 (82.3) |
| A: group PCA, 1 comp/group + ratios | 80.8 (81.7) | 80.8 (81.7) | 80.7 (81.7) | 80.8 (81.7) |
| B: group PCA, 2 comps/group | 81.3 (82.2) | 81.3 (82.2) | 81.2 (82.3) | 81.3 (82.3) |
| B: group PCA, 2 comps/group + ratios | 80.8 (81.8) | 80.8 (81.7) | 80.7 (81.7) | 80.8 (81.7) |
| C1: originals + top 3 global PCs | 81.2 (82.1) | 81.1 (82.1) | 81.0 (82.1) | 81.1 (82.1) |
| C1: originals + top 3 global PCs + ratios | 80.8 (81.7) | 80.8 (81.7) | 80.6 (81.7) | 80.8 (81.7) |
| C2: originals + top 6 global PCs | 81.2 (82.1) | 81.1 (82.1) | 81.0 (82.1) | 81.1 (82.1) |
| C2: originals + top 6 global PCs + ratios | 80.8 (81.7) | 80.8 (81.7) | 80.6 (81.7) | 80.7 (81.7) |

How to read it: compare across a row to see the models, down a column to see what the features do.
* Linear models (OLS, Ridge, Lasso, ElasticNet) barely differ within a row (they differ by 0.1 to 0.2). Differences between feature sets are what matter, and PCA never gives a lower number than the same row without PCA: group PCA is 0.0 to 0.3 worse, and originals plus global PCs is identical to the baseline (a weighted sum of columns the model already has).
* Logs are the big step (86.8 to 81.2); ratios add about 0.4; PCA adds nothing.
* Best cell remains Lasso on logs + ratios, no PCA: 80.6 CV, 81.7 locked.

## 11. Feature engineering step 3: dropping columns that do not help (`src/q2_feature_selection.py`)
Results: `results/q2_selection_*.csv`, `results/q2_pigeons_check.json`; figures `q2_selection_simple.png` (main) and `q2_selection_kept.png` (detail). Start set: the 50 current columns (40 logged originals + 10 ratio columns). Every selection rule is fitted on the training part of each fold only, then the models are refit on the kept columns. Same folds and locked 20% as Q1.

**Methods.** (1) Lasso: drop columns whose coefficient is exactly 0 (PODS8: Lasso can be used for feature selection). (2) Lasso with the 1-SE rule: choose the strongest penalty still within one standard error of the best, which is sparser. (3) p-values: drop columns with p > 0.05 in an OLS fit. (4) Random forest importance: drop columns with below-average importance (PODS13).

**Is `pigeons_startled` irrelevant? Not quite.**
* Alone it is strongly related to the score (correlation 0.66, similar to hours played). So it is not useless.
* But given the other columns it adds almost nothing: p = 0.64, effect about +1 point per SD. Removing it changes CV RMSE from 80.84 to 80.82 (no change). It is *redundant* (it moves with overall play volume), not *irrelevant*. Lasso keeps it in some folds and drops it in others, and the stricter methods drop it.
* Careful wording for the report: "pigeons does not add predictive value once play volume is known", not "pigeons does not predict anything".

**Results (CV RMSE; locked check in `q2_selection_results.csv`).**
| Selection rule | Columns kept | OLS | Ridge | Lasso | ElasticNet |
|---|---|---|---|---|---|
| Keep all (current Q1) | 50 | 80.84 | 80.78 | 80.64 | 80.74 |
| Lasso: drop zero coefficients | about 18 | 80.69 | 80.71 | 80.67 | 80.71 |
| Lasso 1-SE rule | about 11 | 80.78 | 80.78 | 80.77 | 80.78 |
| p-value > 0.05 | about 7 | 85.01 | 85.01 | 85.08 | 85.02 |
| Random forest importance | about 8 | 84.46 | 84.45 | 84.45 | 84.45 |

**What it means.**
1. Most of the 50 columns are not needed. Lasso selection drops about 30 of them and accuracy is unchanged (80.7 vs 80.6-80.8); the 1-SE rule keeps about 11 columns at 80.8. Locked check: 81.6-81.7, equal to or slightly better than the full set (81.7). Same accuracy with a much simpler model is the real gain, and it is what Q2 asks for (a short list).
2. Columns kept by Lasso in every fold: tutorial_score, active_days, sessions, hours_played, activities_completed, activity_types, practice_drills, fail rate, competitive share. These are the stable core.
3. Dropped by all four methods: for example mean_session_min, longest_session_min, mean_gap_days, night_hours, coop_hours, races_entered, districts_visited, interactions, group_rides, spokes_spent, cosmetics_bought, photos_taken, outfit_changes. Caution: several (like mean_gap_days, r = -0.52 alone) are strongly related to the score by themselves; they are dropped because their information is already carried by other columns.
4. p-value and forest rules fail here, and the reason is the correlated columns (same lesson as the EDA). With many near-duplicates, each looks "not significant" because the others cover for it (p-values), so the p-value rule threw away whole families like play volume and kept only 7 columns. The forest does the opposite: it keeps 5 near-identical volume columns (hours, riding hours, distance, odometer, spokes) and drops useful but different ones like practice_drills and activity_types. Both lose about 4 RMSE. So: use Lasso for dropping columns when predictors overlap; do not use single-column p-values.
5. For Q2: the Lasso survivors plus the group-importance result give a defensible short list. Say "dropped" means "adds nothing once the kept columns are present", not "has no relationship with the score".

## 12. More Q1 feature experiments: ratio ablation, clipping, interactions (`src/q1_more_features.py`)
Results: `results/q1_more_features_*.csv`; figure `q1_ratio_ablation.png`. Models unchanged (OLS, Ridge, Lasso, ElasticNet), same locked 20% and 5 folds as Q1.

**1. Ratio ablation** (Lasso; each ratio added alone to log-only 81.0, or removed from the full set 80.6).
* Only two ratios matter: **fail rate** (failed ÷ attempted) and **competitive share** (competitive hours ÷ hours played). Removing competitive share costs 0.28 RMSE (paired fold-to-fold SE 0.03), removing fail rate costs 0.15.
* The other eight ratios change the error by 0.00 to 0.01. Reason for six of them: `hours per active day`, `sessions per active day`, `attempts per hour` and `crash rate` are *differences of logs* (log hours - log active days), which a linear model can already form from the logged columns, so they carry no new information by construction.
* All ratios together improve on log-only by 0.37 (SE 0.11): real but small. Almost all of it comes from the two ratios above.

**3. Clipping extremes** (cut at the training fold's percentiles): no help, at best a tiny loss. 1%/99%: 80.73 vs baseline 80.64 (+0.09, well inside fold noise of about 0.6, though it was slightly worse in the folds, paired SE 0.015); 2.5%/97.5%: 81.08 (+0.44, a clearer but still small loss). Honest reading: clipping does not improve accuracy, and mild clipping is practically the same as not clipping. A possible reason is that extreme players are genuine heavy players whose scores are also high (the log already tames them), but we did not test that explanation. Decision: skip clipping, since it adds a step with no benefit.

**5. Interactions** (products and squares of the columns Lasso selects inside each fold):
| Columns | OLS | Ridge | Lasso | ElasticNet |
|---|---|---|---|---|
| Baseline (50 columns) | 80.84 | 80.78 | 80.64 | 80.74 |
| Lasso-selected (about 18), no interactions | 80.69 | 80.71 | 80.67 | 80.71 |
| + interactions and squares (about 170 terms) | **83.96** | 81.03 | 80.74 | 81.01 |
| Lasso 1-SE selected (about 11), no interactions | 80.78 | 80.78 | 80.77 | 80.78 |
| + interactions and squares (about 77 terms) | 80.93 | 80.67 | 80.62 | 80.65 |
Interactions give no real gain (best 80.62 vs 80.64 baseline, far inside noise 0.1 to 0.6). The OLS jump to 83.96 is a textbook overfitting example: with about 170 terms, OLS fits noise in the training folds and does worse on new players, while Lasso, which shrinks unneeded terms to 0, is unaffected. Locked-check numbers are in `q1_more_features_table_locked.csv` (baseline 81.66, all other cells 81.6 to 82.3, OLS with interactions 83.6).

**Conclusion for Q1:** nothing beats the current Lasso on log + ratios (80.6 / 81.7). A smaller model with the same accuracy exists (11 to 18 columns), and only two ratios carry the benefit.

## 13. How we avoid leakage and overfitting (plain language)
**Leakage** = anything about the held-out players influencing how the model is built, so the score looks better than it will be on new players. **Overfitting** = a model memorizing noise in the players it learned from.

What we do, step by step:
1. **Three groups of players.** 20% (1,920) locked away; the other 80% used for 5-fold cross-validation (train on 4 parts, score on the 5th, rotate). The 2,400 players with blank scores are never used to fit anything.
2. **Everything that learns from data is fitted inside the training part of each fold**: standardizing (means/SDs), PCA, clipping limits, Lasso/p-value/forest column selection, the penalty strength (chosen by a second CV inside the training part). Then the already-fitted rule is applied to the held-out part. This is why each step is a scikit-learn *pipeline*: the whole recipe is refitted per fold.
3. **Stateless steps are safe**: log and ratios use no fitted numbers, so they cannot leak.
4. **No target in features**: only the 40 launch measures; no outcomes, weekly or league data; `player_id` dropped.
5. **Penalties and selection fight overfitting**: Ridge/Lasso shrink coefficients; Lasso removes unneeded columns; fewer columns means fewer chances to fit noise. Same folds for every model, so comparisons are fair.
6. **Honest reporting**: the final number is from the locked 20%, and we report fold-to-fold noise (about 0.6) so tiny differences are not over-read.

Known imperfections (say these in the report):
* Choosing among many experiments on the same CV folds makes the best one slightly optimistic. The locked set shows this: about 1 point higher than CV for every model.
* We have looked at the locked-check numbers while running many experiments. Decisions were made on CV, and no result depended on the locked number, but if we kept tuning against it the check would stop being independent. For the report, quote the locked number for the final chosen model only.
* The number of PCA components was chosen on the same folds (section 9); the ratio features were chosen by reasoning, not by testing each one; and the earlier interaction test in `q1_improve.py` picked its 10 leading columns by looking at all development data. The new interaction test (section 12) fixes that by selecting columns inside each fold.
* Column lists shown for explanation (which columns Lasso keeps) were fitted on the 80% development players only, never on the locked 20% or the blank-score players.

## 14. Q2 revisited: importance of named groups (`src/q2_group_importance.py`)
Results: `results/q2_group_importance_v2.csv`; figure `results/figures/q2_group_importance_v2.png`. Model: Ridge on log-transformed originals (as in section 8). All 40 measures are placed in 10 plain-language groups, because overlapping columns make single-column rankings unstable (section 8 and the EDA).

**Three questions per group.**
* *Shuffle test* (held-out players, 5 folds x 2-3 repeats): scramble the whole group together; how many RMSE points does the error rise? = how much the model **relies** on the group.
* *Drop test*: retrain without the group; how much worse does CV RMSE get? = how much **unique** information the group holds that no other group supplies. (Shuffle high but drop near 0 means the other groups can cover for it.)
* *Stability*: repeat the shuffle test on 30 bootstrap resamples (train on drawn players, test on never-drawn); report the 5-95% range and how often the group is in the top 3.

| Group (columns) | Shuffle (pts) | Bootstrap range | In top 3 | Drop (pts) | Alone (RMSE) |
|---|---|---|---|---|---|
| Play volume (8: hours, riding hours, distance, odometer, spokes earned, activities, attempts, weekend hours) | 35.1 | 18 to 84 | 97% | 0.2 | 95.6 |
| Tutorial score (1) | 26.1 | 24 to 28 | 100% | **7.4** | 134.1 |
| Failures and crashes (2) | 13.7 | 10 to 19 | 57% | 0.5 | 126.4 |
| Play regularity (4: active days, sessions, streak, gap) | 13.2 | 1 to 23 | 40% | 0.1 | 113.0 |
| Variety and practice (4: activity types, districts, replays, drills) | 11.5 | 9 to 15 | 7% | **1.35** | 104.9 |
| Competitive and social (6) | 6.3 | 3 to 8 | 0% | 0.9 | 108.1 |
| Session length (3) | 1.4 | 0 to 6 | 0% | -0.03 | 118.9 |
| Money: receipts, spokes spent, items, bikes (5) | 0.07 | -0.05 to 0.2 | 0% | 0.01 | 118.8 |
| Tenure: days since signup (1) | 0.02 | 0 to 0.5 | 0% | -0.02 | 143.7 |
| Quirky extras: pigeons, bells, photos, radio, outfits, night hours (6) | -0.01 | -0.1 to 0.2 | 0% | -0.07 | 110.8 |
(Model using all 40: 81.13. "Alone" = a model with only that group; guessing the average is 150.)

**Reading it.**
1. **Play volume dominates the shuffle test** but its range is enormous (18 to 84): which member the model leans on changes by sample. Dropping the whole group costs only 0.2, because regularity and variety groups carry much of the same story. So: "how much someone plays" is the strongest theme, but we cannot say that the *volume group specifically* is irreplaceable.
2. **Tutorial score is the most trustworthy single signal**: tight range (24 to 28), top-3 every time, and the only group where dropping it hurts a lot (7.4), meaning no other group tells the model what it tells. It is early skill measured before free play.
3. **Variety and practice** (activity types, districts, route replays, practice drills) is the second-largest source of unique information (drop 1.35), then competitive/social (0.9) and failures (0.5). These are smaller than the headline numbers suggest.
4. **Racing vs Finance, in groups:** "hours of practice" is the volume (and regularity) groups: heavily used by the model. "Receipts" is the money group: shuffle 0.07, drop 0.01, so it adds nothing once play is known. Alone it scores 118.8, better than guessing, but that is because spokes earned/spent track how much someone plays.
5. **Pigeons** sits in the quirky-extras group, which contributes nothing (-0.01 shuffle, -0.07 drop; dropping it makes the retrained model very slightly better). Consistent with the earlier check: individually correlated with score, but nothing beyond play volume.
6. **Tenure** (days since signup) has correlation 0.29 alone but adds nothing here: it is largely a cap effect (38% of players at 75), and what it says is carried by regularity measures.

**Caveat on drop vs shuffle:** both are for this Ridge model; a groups' drop value is a lower bound on its usefulness whenever another group overlaps with it. Causal reading: none of these are causes; talented players may simply play and practise more (section 8.5).

## 15. Controls for the group importance test (`src/q2_group_controls.py`)
Results: `results/q2_control_single_vs_joint.csv`, `results/q2_control_random_groups.csv`, `results/q2_control_random_groups_nonvolume.csv`. Same Ridge model, folds and seed as section 14.

**A. Why shuffle the group together instead of averaging single-column importances?** We also shuffled every column alone and combined them per group:
| Group | Joint group shuffle | Sum of single shuffles | Mean of single shuffles |
|---|---|---|---|
| Play volume (8) | 35.6 | 25.7 | 3.2 |
| Tutorial score (1) | 25.9 | 25.7 | 25.7 |
| Failures and crashes (2) | 13.4 | 13.3 | 6.6 |
| Play regularity (4) | 13.2 | 10.3 | 2.6 |
| Variety and practice (4) | 11.6 | 7.7 | 1.9 |
| Competitive and social (6) | 6.3 | 6.0 | 1.0 |
| Money (5) | 0.07 | 0.37 | 0.07 |
The *mean* shrinks big groups toward zero (the volume group looks tiny because each member is covered by its twins). The *sum* undercounts overlapping groups (volume 25.7 vs 35.6) because when one column is scrambled its twins still carry the signal. Only the joint shuffle removes the group's information from the model, so it is the fair measure for comparing sides of the Racing vs Finance debate.

**B. Size control: is Finance low only because its group is small?** We scrambled 300 random groups of 5 columns (the size of the money group) and measured each one's importance.
* Random 5-column groups: median 8.0 points (10th to 90th percentile 0.6 to 31). Only 1% of random 5-column groups are as low as the money group (0.07).
* Restricting the random draws to columns outside play volume and the tutorial (so no group can win just by containing the strongest signals): median 3.5, and still only 3% are as low as money.
* For play volume's size (8 columns): random 8-column groups have median 12.8; volume at 35.6 is higher than 84% of random groups.
Conclusion: a group of 5 columns has no built-in reason to score near 0. Money scores near 0 because its columns carry no extra information about the score, not because the group is small. More columns on the Racing side do not explain the result.

## 16. Why the Q2 ranking cannot use the ratio features (`src/q2_group_with_ratios.py`)
Results: `results/q2_group_importance_with_ratios.csv`. Ridge on logs + the 10 ratios (CV RMSE 80.78). To shuffle a group we scramble its original columns among held-out players, then recompute logs and ratios from the scrambled data.

| Group | Shuffle, logs only (section 14) | Shuffle, with ratios |
|---|---|---|
| Competitive and social | 6.3 | **390** |
| Failures and crashes | 13.7 | **357** |
| Play volume | 35.1 | **241** |
| Tutorial score | 26.1 | 24.5 |
| Play regularity | 13.2 | 14.7 |
| Money | 0.07 | **12.3** |
| Variety and practice | 11.5 | 11.3 |
| Tenure / Session length / Quirky | 0.0 to 1.4 | 0.0 to 0.5 |

**Why it breaks.** Ratios are built from columns in different groups (fail rate = failed (Failures group) ÷ attempted (Play volume group); competitive share = competitive hours (Competitive group) ÷ hours played (Volume group); spend rate = spokes spent (Money) ÷ spokes earned (Volume); paid_any comes from usd_spent (Money)). Scrambling one group while the others stay in place produces impossible players. For example, after shuffling only the failures group, **26% of players have more failures than attempts**. The model then sees ratios far outside anything real and its error explodes. The 390 / 357 / 241 points measure that breakage, not real importance. Money jumps from 0.07 to 12.3 for the same reason (its spend-rate ratio is wrecked).

**What survives.** Groups whose columns do not feed a ratio (Tutorial, Play regularity, Variety and practice, Tenure, Quirky) hardly change (differences under 2 points). So the findings that do not depend on ratios are stable, and the ratio version simply is not a valid way to rank groups.

**Decision.** Keep the Q2 ranking on logs only (RMSE 81.1, about 0.3 worse than with ratios). The ratio information is still represented through its ingredient columns. For the report: "Ratios help prediction slightly (80.6 vs 81.1) but make permutation importance meaningless, because shuffling creates impossible players, so we ranked on the original measures."
