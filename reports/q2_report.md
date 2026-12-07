# Q2: Which variables best predict performance?

_Background and plain-language detail: [docs/q1_q2_explainer.md](../docs/q1_q2_explainer.md). Variable definitions: [data dictionary](../docs/q1_q2_explainer.md#appendix-a-data-dictionary-ptb_vi_playerscsv-40-launch-measures-days-1-75)._

**D.** Ridge on log-transformed original measures (no ratios, so permutation is clean). "Best" = increase in held-out RMSE when the variable is shuffled (3 repeats x 5 folds), plus how often it lands in the top 5 across 30 bootstrap resamples. `distance_km` and `odometer_miles` (same quantity twice) are shuffled together. Cross-checks: standardized Lasso coefficients (`results/q2_lasso_coefs.csv`, engineered names trace to originals), univariate R^2, refit-without comparisons.

**Y.** Shuffling measures predictive value in the presence of the others, which is what a studio ranking needs; univariate R^2 alone would reward redundant variables equally. Bootstrap stability tells us which ranks to trust.

**F.** Top by held-out damage (RMSE points): tutorial_score 26.3 (top-5 in 100% of bootstraps), challenges_failed 13.6 (90%), hours_played 12.6 (83%), activities_completed 10.4 (77%), active_days 9.4 (97%), then competitive_hours 5.7, practice_drills 5.0. Group effect: shuffling the whole "play volume" cluster costs 91 RMSE points while individual members cost about 1 to 13, because they are substitutes. Racing vs Finance: dropping `usd_spent` changes RMSE 81.29 to 81.28 (nothing); `usd_spent` alone gives 147.5 (baseline is 150.5); `hours_played` alone 105.5; the volume cluster alone 94.7; dropping hours/riding/sessions/active_days costs +0.4 only, since other volume measures substitute.

**Money check (fuller test).** All six money-related measures (`usd_spent`, `spokes_earned`, `spokes_spent`, `bikes_owned`, `upgrades_bought`, `cosmetics_bought`) were tested: dropping all six together gives RMSE 81.25 vs 81.29 for all 40 (no loss); each ranks 12th or lower (importance at most 0.8 points) and none is ever top-5. `usd_spent` alone: 147.5. The six alone give 102.8, but that is play volume in disguise (Spokes are earned by playing).

**A.** Racing is closer to right: how much and how widely someone plays predicts score; Finance's receipts do not. The surprise is `tutorial_score` (skill before free play), the strongest single unique predictor. Among volume measures we cannot say which one individually matters (they carry the same story); report the cluster. For a player: practice and variety go with higher scores. This is prediction, not cause: skilled people may play more because they enjoy it, and reverse causation or hidden traits (talent, motivation) are untested.

Figures: `results/figures/q2_importance_bootstrap.png` (bars = held-out importance, dots/whiskers = bootstrap median and 5-95% range) and `q2_top5_stability.png`. Note the wide range for `hours_played` and `sessions`: they swap places with the other volume measures from sample to sample, which is the redundancy point.

## Team notes (beyond the 2-page report; full detail in `docs/q1_q2_explainer.md`, section 8)
- Why no ratios in the Q2 model: shuffling one column of a ratio creates impossible combinations and inflates importance (an early run showed `distance_km` at about 3,000 points). Logs only keeps shuffles realistic.
- Directions (Ridge, others fixed): tutorial_score, hours, active days, activities completed, competitive hours, practice drills positive; challenges_failed negative (for the same activity, more failures marks a weaker rider).
- `usd_spent`: importance 0.0; alone RMSE 147.5 vs 150.2 baseline.
- Bootstrap 5-95% ranges: tutorial_score 24-28, challenges_failed 12-20, hours_played 4-87 (unstable because of overlap).
