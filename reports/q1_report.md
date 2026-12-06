# Q1: How accurately can you predict each rider's score?

**D (what we did).** 9,600 labelled players, 40 launch measures only. We split off a **20% holdout (1,920 players) before any modelling** (seed 42). All CV, tuning, alpha search and model selection use the **80% dev set (7,680 players)** only, with 5 shuffled folds shared by every model. Scaling, log transforms of skewed counts, and alpha (RidgeCV / LassoCV inner CV) are fit inside training folds. Models: mean baseline, OLS, Ridge, Lasso, ElasticNet, each on raw and engineered features, plus gradient boosting. The best model by dev CV is fit on the full dev set and scored **once** on the holdout. The final predictions refit on all 9,600 players (`results/q1_test_predictions.csv`).

**Y (why).** Counts such as `hours_played` (0.15 to 505) and `distance_km` are heavy-tailed, so a straight line fits poorly; log1p fixes that, and ratios (fail rate, hours per active day) are a guess at useful behaviour. Regularization handles the near-duplicates (`distance_km` vs `odometer_miles`, `hours_played` vs `riding_hours`). We considered boosting for nonlinearity.

**F (findings).** Dev CV RMSE: mean 150.2, OLS raw 86.8, Ridge raw 86.8, Lasso raw 86.8, OLS engineered 80.8, Ridge 80.8, **Lasso 80.6**, ElasticNet 80.7, HistGB 81.8. Fold SD about 0.6. **Holdout (scored once): Lasso 81.7 vs mean baseline 151.6.** Log transform alone gets 81.1, so most of the gain is the log. **The ratio features are unproven:** on the same Ridge model, log only scores 81.1 and log plus ratios 80.8, a gap of about 0.35 that is within fold noise (SD about 0.6), so we cannot say the ratios help. Residual SD is larger for low predicted scores (85 vs 70).

**A (answer).** On players the model has never seen, we predict a score to within about 82 points (holdout RMSE 81.7), about half of the 150-point spread. Regularization barely helps because n=9,600 is large relative to 40 predictors; the log transform is what helps; the ratio features are not shown to help.

## Three ways to improve (tried on dev CV, holdout not used)
| Idea | Result (dev CV RMSE) | Pros | Cons |
|---|---|---|---|
| 1. Interactions/squares of 10 leading features | 80.69 (no change) | keeps model linear, explainable | more features, no gain, overfit risk |
| 2. Gradient boosting | 81.84 (worse) | captures nonlinearity automatically | slower, harder to explain, noisier here |
| 3. Blend Lasso + boosting (0.7/0.3) | 80.59 (no change) | usually reduces variance | two models to maintain, no real gain |

Takeaway for students: when three different model families land at about 81, you are probably near the noise floor, so spend remaining time on interpretation. None of these ideas was adopted, so the holdout score above is for the untuned Lasso.
