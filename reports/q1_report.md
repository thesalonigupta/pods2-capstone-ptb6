# Q1: How accurately can you predict each rider's score?

**D (what we did).** 9,600 labelled players, 40 launch measures only. Same 5 shuffled folds (seed 42) for every model; scaling, log transforms of skewed counts, alpha (RidgeCV / LassoCV inner CV) are fit inside training folds. Models: mean baseline, OLS, Ridge, Lasso, ElasticNet, each on raw and engineered features, plus gradient boosting. Final model refit on all 9,600 players (`results/q1_test_predictions.csv`).

**Y (why).** Counts such as `hours_played` (0.15 to 505) and `distance_km` are heavy-tailed, so a straight line fits poorly; log1p fixes that and ratios (fail rate, hours per active day) encode behaviour. Regularization handles the near-duplicates (`distance_km` vs `odometer_miles`, `hours_played` vs `riding_hours`). We considered boosting for nonlinearity.

**F (findings).** CV RMSE: mean 150.5, OLS raw 86.9, Ridge raw 86.9, Lasso raw 86.8, OLS engineered 81.0, Ridge 80.9, **Lasso 80.9**, ElasticNet 81.0, HistGB 82.2. Fold SD about 1.2. Log transform alone gets 81.3, so most of the gain is the log. Residual SD is larger for low predicted scores (90 vs 70).

**A (answer).** We can predict a player's score to within about 81 points (typical error), about half of the 150-point spread. Regularization barely helps because n=9,600 is large relative to 40 predictors; the feature transform is what helps.

## Three ways to improve (tried)
| Idea | Result (RMSE) | Pros | Cons |
|---|---|---|---|
| 1. Interactions/squares of 10 leading features | 80.88 (no change) | keeps model linear, explainable | more features, no gain, overfit risk |
| 2. Gradient boosting | 82.19 (worse) | captures nonlinearity automatically | slower, harder to explain, noisier here |
| 3. Blend Lasso + boosting (0.7/0.3) | 80.91 (no change) | usually reduces variance | two models to maintain, no real gain |

Takeaway for students: when three different model families land at about 81, you are probably near the noise floor, so spend remaining time on interpretation.
