# Q1: How accurately can you predict each rider's score?

_Background and plain-language detail: [docs/q1_q2_explainer.md](../docs/q1_q2_explainer.md)._

**D (what we did).** 9,600 labelled players, 40 launch measures only. We first lock away a random 20% (1,920 players, seed 42) as an untouched check set. On the other 7,680 we use the same 5 shuffled folds (seed 42) for every model; scaling, log transforms of skewed counts, alpha (RidgeCV / LassoCV inner CV) are fit inside training folds. Models: mean baseline, OLS, Ridge, Lasso, ElasticNet, each on raw and engineered features, plus gradient boosting. Final model refit on all 9,600 players after the check (`results/q1_test_predictions.csv`).

**Y (why).** Counts such as `hours_played` (0.15 to 505) and `distance_km` are heavy-tailed, so a straight line fits poorly; log1p fixes that and ratios (fail rate, hours per active day) encode behaviour. Regularization handles the near-duplicates (`distance_km` vs `odometer_miles`, `hours_played` vs `riding_hours`). We considered boosting for nonlinearity.

**F (findings).** CV RMSE on the 7,680 development players: mean 150.2, OLS raw 86.8, Ridge raw 86.8, Lasso raw 86.8, OLS engineered 80.8, Ridge 80.8, **Lasso 80.6**, ElasticNet 80.7, HistGB 81.8; fold SD about 0.6. On the untouched 1,920-player check set the chosen Lasso gets **81.7** (mean-baseline 151.6), so choosing the model on CV cost about 1 point of optimism. Log transform alone gets 81.1, so most of the gain is the log. Residual SD is larger for low predicted scores (90 vs 70). Figures: `results/figures/q1_rmse_by_model.png`, `q1_pred_vs_actual_residuals.png`, `q1_residual_hist.png`, `q1_lasso_path_coefs.png`, `q1_improvements.png`.

**A (answer).** We can predict a player's score to within about 81 points (typical error), about half of the 150-point spread. Regularization barely helps because n=9,600 is large relative to 40 predictors; the feature transform is what helps.

## Three ways to improve (tried)
| Idea | Result (RMSE) | Pros | Cons |
|---|---|---|---|
| 1. Interactions/squares of 10 leading features | 80.69 (no change) | keeps model linear, explainable | more features, no gain, overfit risk |
| 2. Gradient boosting | 81.84 (worse) | captures nonlinearity automatically | slower, harder to explain, noisier here |
| 3. Blend Lasso + boosting (0.7/0.3) | 80.59 (no change) | usually reduces variance | two models to maintain, no real gain |

Takeaway for students: when three different model families land at about 81, you are probably near the noise floor, so spend remaining time on interpretation.
