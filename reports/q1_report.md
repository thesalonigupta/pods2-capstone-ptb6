# Q1: How accurately can you predict each rider's score?

_Plain-language walkthrough of every step: [docs/q1_q2_explainer.md](../docs/q1_q2_explainer.md) (sections 1-16). Variable definitions: [data dictionary](../docs/q1_q2_explainer.md#appendix-a-data-dictionary-ptb_vi_playerscsv-40-launch-measures-days-1-75). Every number below comes from a file in `results/`._

**D. What did we do?**
- **Data.** The 9,600 players who have a Grand Depart score and only the 40 launch measures (nothing from the weekly, outcome or league files; `player_id` dropped).
- **Splits.** Before modelling, we locked away a random 20% (1,920 players) as a final check that no model ever trains on or is chosen with. On the other 7,680 we used the same 5 cross-validation folds for every model (train on four parts, score on the fifth, rotate), so the comparison is fair.
- **Baseline and models.** Predict the training average for everyone; then ordinary least squares (OLS), Ridge, Lasso and ElasticNet (the last three are regression with a penalty that stops the model from chasing noise), plus gradient boosting (many small decision trees) as a non-linear check. The penalty strength was tuned by a second, inner cross-validation inside each training part.
- **Feature engineering.** (1) log(1 + x) on skewed counts; (2) ten ratio columns (for example failed ÷ attempted challenges); then four further ideas, each tested on the same folds: PCA, dropping unhelpful columns, clipping extreme values, and interactions.
- **No leakage.** Everything that learns from data (scaling, PCA, which columns to keep, clipping limits, the penalty) is fitted on the training part of each fold only and then applied to the held-out part. The 2,400 players with blank scores are never used. The chosen model is refit on all 9,600 players for the final predictions (`results/q1_test_predictions.csv`).

**Y. Why did we do it that way?**
- **Logs:** most measures have a long tail (hours played runs from 0.15 to 505), so a few giant players dominate a straight-line fit. The log squeezes them, handles zeros, and uses no fitted numbers, so it cannot leak.
- **Penalised regression, not just OLS:** many columns say the same thing (43 pairs correlate above 0.9, for example distance in km and in miles), which makes plain OLS unstable. Penalties handle this, and Lasso can also set unneeded columns to zero.
- **Same folds, locked check:** picking the best of many models on the same scores we report makes the winner look slightly better than it is. The locked 20% measures that optimism.
- **Why we tried PCA, dropping columns, clipping and interactions:** PCA targets the overlapping columns, column dropping targets model complexity, clipping targets outliers, and interactions let a straight-line model bend. Alternatives we skipped: heavier models, because boosting did not beat the linear model.

**F. What did we find?**

| Model (7,680 development players, 5-fold CV) | RMSE | Fold SD |
|---|---|---|
| Predict the average | 150.2 | 2.3 |
| OLS / Ridge / Lasso on raw columns | 86.8 | 0.5 |
| OLS on logs + ratios | 80.8 | 0.6 |
| Ridge on logs + ratios | 80.8 | 0.6 |
| **Lasso on logs + ratios (chosen)** | **80.6** | 0.6 |
| ElasticNet on logs + ratios | 80.7 | 0.6 |
| Gradient boosting | 81.8 | 0.6 |

RMSE is the typical size of a miss in score points. On the locked 1,920 players the chosen Lasso scores **81.7** (average-guess: 151.6), so the honest estimate is about 82 points. Scores have a standard deviation of 150, so we miss by about half of the natural spread. Figures: `results/figures/q1_rmse_by_model.png`, `q1_pred_vs_actual_residuals.png`, `q1_lasso_path_coefs.png`, `model_by_model_map.png`.

Where the gain comes from (Lasso, same folds):

| Feature idea | CV RMSE | Verdict |
|---|---|---|
| Raw columns | 86.8 | starting point |
| Logs only | 81.0 | **the big win (-5.8)** |
| Logs + ratios | 80.6 | small gain (-0.4), almost all from two ratios: fail rate and competitive share |
| PCA on all 40 (36 components) | 81.1 | no gain: it is the same model, rotated |
| Group PCA (8 play-volume columns become 1, etc.) | 81.3 (80.7 with ratios) | no gain; model is simpler |
| Originals + global PCs added | 81.0 | identical to without: a PC is a sum of columns the model already has |
| Drop columns with Lasso (18 kept) | 80.7 | **same accuracy, 32 fewer columns** |
| Lasso 1-SE rule (11 kept) | 80.8 | same accuracy with 11 columns |
| Drop by p-value (7 kept) / by forest importance (8 kept) | 85.1 / 84.5 | worse: they discard whole families of overlapping columns |
| Clip extremes at 1% / 2.5% | 80.7 / 81.1 | no help |
| Interactions of selected columns | 80.6 to 80.7 | no gain (OLS with about 170 interaction terms jumps to 84.0: overfitting) |

**A. How do we answer the question?**
We can predict a rider's score to within about 82 points on players the model has not seen (80.6 in cross-validation, 81.7 on the locked check), about half of the 150-point spread, and far better than guessing the average. The single biggest improvement is the log transform; ratios help a little, and PCA, clipping and interactions do not help. Every approach we tried lands between 80 and 82, which suggests the remaining error is mostly not explained by these 40 launch measures. **Recommendation:** use Lasso on logs + ratios. If the studio prefers fewer inputs, the Lasso 1-SE version (11 columns) is just as accurate. **Limits:** differences under about 0.6 RMSE are within fold-to-fold noise; the locked check was looked at while comparing ideas, but no decision depended on it; and this is a prediction of scores, not a statement about what causes them.

## Team notes (beyond the 2-page report; trim when writing the final; full detail in `docs/q1_q2_explainer.md`, sections 1-16)
- **Raw vs engineered:** "raw" = the 40 columns as given. "Engineered" = same models on transformed columns (`LaunchFeatures`): log1p of skewed counts plus ratio columns. So "OLS (engineered)" is ordinary regression on those transformed columns.
- **Why log1p:** counts like `hours_played` (0.15 to 505) are heavily skewed, so a few giants dominate a straight-line fit. log(1+x) squeezes them, handles zeros, and learns nothing from the data, so it cannot leak. It is the main gain (86.8 to about 81.1).
- **Why the ratios, and the honest status:** added from reasoning (fail rate = struggling, spend rate = hoarder vs spender, and so on). A one-at-a-time test (`results/q1_more_features_*.csv`, explainer section 12) shows only two matter: fail rate (removing it costs 0.15 RMSE) and competitive share (costs 0.28). The rest change the error by about 0.00; four of them are differences of logs, which a linear model can already form. Say: "ratios help a little, mostly through two of them".
- **Splits and leakage:** 5-fold CV, seed 42, identical folds for all models; scaling and alpha fit inside training folds; 20% (1,920 players) locked away before modelling. Dev CV 80.6 vs locked-away 81.7, so about 1 point of selection optimism. Report 81.7 as the honest estimate.
- **Reading the figures** (`results/figures/`):
  - `q1_rmse_by_model.png`: shorter bar = better; the baseline is far right, and the three engineered linear models are indistinguishable (bars overlap).
  - `q1_pred_vs_actual_all_models.png`: points hugging the dashed diagonal = good; the baseline is a vertical line because it predicts one value for everyone.
  - `q1_residuals_all_models.png` and `q1_pred_vs_actual_residuals.png`: misses are centred on zero (no bias) but fan out at low predictions (SD about 90 vs 70 at high).
  - `q1_cv_curve_alpha.png`: error is flat across small alphas and only rises when the penalty gets too strong, so tuning barely matters here.
  - `q1_lasso_path_coefs.png`: left = coefficients as the penalty grows; they shrink to zero one by one, and the dashed line (alpha 0.42) is the chosen strength, where most coefficients are still alive. Right = the final coefficients: tutorial_score (+48), hours_played (+48), active_days (+24), practice_drills (+21) raise the predicted score per 1 SD; fail rate (-18) lowers it. Coefficients are not importance when variables overlap; Q2 handles that.
  - `q1_improvements.png`: all three ideas end near 81.
