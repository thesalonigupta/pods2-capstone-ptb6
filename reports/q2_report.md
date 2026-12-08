# Q2: Which variables best predict performance?

_Plain-language walkthrough: [docs/q1_q2_explainer.md](../docs/q1_q2_explainer.md) (sections 8 and 14-16). Variable definitions: [data dictionary](../docs/q1_q2_explainer.md#appendix-a-data-dictionary-ptb_vi_playerscsv-40-launch-measures-days-1-75). Every number comes from a file in `results/`._

**D. What did we do?**
- **Data and model.** The same 9,600 scored players, the same 80% development set and 5 folds as Q1, and only the 40 launch measures. We used Ridge regression on the log-transformed original columns, with no ratio columns (see Y).
- **What "best" means.** A variable (or group) is "best" if the model gets much worse at predicting held-out players when that variable's information is taken away. Two ways of taking it away: **shuffle** (scramble the column among held-out players, so it no longer matches the right player, and see how many RMSE points the error rises) and **drop** (retrain without it and see how much worse the cross-validated error is).
- **Groups.** Many measures say the same thing, so we sorted all 40 into 10 plain groups: tutorial score; tenure; play volume (hours, riding hours, distance, odometer, spokes earned, activities, attempts, weekend hours); play regularity (active days, sessions, streak, gap); session length; failures and crashes; competitive and social; variety and practice; money (usd spent, spokes spent, upgrades, cosmetics, bikes); and quirky extras (pigeons, bells, photos, radio, outfits, night hours). A group is scrambled together, with all its columns moved as one.
- **Checks.** Stability across 30 bootstrap resamples (train on players drawn with replacement, test on the never-drawn players); the same ranking for single columns; refit-without tests for Racing vs Finance; a control with random groups of the same size as the money group. All shuffling and refitting uses held-out players or training-only fits, so nothing leaks.

**Y. Why did we do it that way?**
- **Shuffle on held-out players** measures usefulness for new players, works for any model, and shows each variable's contribution beyond the others. Raw correlation would reward duplicates equally, and regression coefficients depend on units and on how credit is split among look-alikes.
- **Groups** because 43 pairs of columns correlate above 0.9. Shuffle one column and its twins still carry the signal, so single-column ranks swap from sample to sample (hours played ranged from 4 to 87 points across resamples). Scrambling the whole group removes the information. Averaging or summing single-column scores does not work: the mean made play volume look tiny (3 points) and the sum undercounted it (26 vs 36).
- **No ratio columns:** a ratio mixes columns from different groups. Shuffling one group creates impossible players (26% have more failures than attempts) and inflated "importance" of 240 to 390 points, which is breakage, not signal.
- **Drop test as a second opinion:** shuffle shows how much the model leans on a group; drop shows whether anything else can replace it.

**F. What did we find?**

| Group (columns) | Shuffle: RMSE points added | Range over 30 resamples | In top 3 | Drop: RMSE points added |
|---|---|---|---|---|
| Play volume (8) | 35.1 | 18 to 84 | 97% | 0.2 |
| Tutorial score (1) | 26.1 | 24 to 28 | 100% | **7.4** |
| Failures and crashes (2) | 13.7 | 10 to 19 | 57% | 0.5 |
| Play regularity (4) | 13.2 | 1 to 23 | 40% | 0.1 |
| Variety and practice (4) | 11.5 | 9 to 15 | 7% | 1.35 |
| Competitive and social (6) | 6.3 | 3 to 8 | 0% | 0.9 |
| Session length (3) | 1.4 | 0 to 6 | 0% | 0.0 |
| **Money (5)** | **0.07** | -0.05 to 0.2 | 0% | **0.01** |
| Tenure (1) | 0.02 | 0 to 0.5 | 0% | 0.0 |
| Quirky extras (6) | -0.01 | -0.1 to 0.2 | 0% | -0.07 |

(Model with all 40 measures: 81.1 RMSE; guessing the average: 150.) Figure: `results/figures/q2_group_importance_v2.png` (blue bars = shuffle, orange = resample range, right panel = drop).
- **Individual columns** (`results/q2_ranking.csv`): tutorial_score 26.3 points, challenges_failed 13.6, hours_played 12.6, activities_completed 10.4, active_days 9.4, competitive_hours 5.7, practice_drills 5.0; everything else under 3.
- **Racing vs Finance.** Dropping all six money-related columns (usd spent, spokes earned and spent, bikes, upgrades, cosmetics) leaves RMSE at 81.25 versus 81.29 for all 40. `usd_spent` alone gives 147.5, barely better than guessing the average (150.2); hours played alone gives 105.5. The money columns alone give 102.8, but that is play volume in disguise, since spokes are earned by playing.
- **Size control:** random groups of 5 columns score a median of 8.0 shuffle points, and only 1% are as low as the money group (3% when drawn only from columns outside play volume and the tutorial), so money is low because its columns add no information, not because it is a small group.
- **Pigeons** correlate 0.66 with score alone but add nothing once play volume is known (p = 0.64; removing it changes RMSE by 0.01).

**A. How do we answer the question?**
Racing is closer to right, with a twist for both. How much and how regularly someone plays is the strongest theme in the data, but the model cannot say which single measure of it (hours, sessions, distance) matters, so the studio should treat them as one signal. Finance is not supported: receipts and spending add nothing once play is known. The surprise is the **tutorial score**: it is the most reliable single predictor (always top 3, tight range) and the only one whose information nothing else replaces (dropping it costs 7.4 points). Variety and practice (activity types, practice drills) is the next most useful source of unique information, followed by competitive play and failures relative to activity.

**What a player can take from it:** play regularly, try a variety of activities, do practice drills, and expect that failing a lot for the same amount of play goes with lower scores. **Where a causal claim would go too far:** these are patterns across players, not causes. Talented players may simply play and practise more, and a hidden trait such as motivation could drive both. Only an experiment, for example randomly assigning practice, could show that more practice raises scores. **Limits:** importances are for this Ridge model and these 40 measures; groups were chosen by us from what the columns mean (another split could shift credit between close groups); and overlapping measures mean individual ranks inside a group are not trustworthy.

## Team notes (beyond the 2-page report)
- Full method, toy shuffle example and bootstrap explanation: explainer section 8; group version: section 14; controls: section 15; why ratios cannot be used: section 16.
- Q2 ran on logs only (CV RMSE 81.1) while Q1's best model with ratios gets 80.6; the report states this gap and why.
- Keep the wording "adds nothing once play is known", never "unrelated to score".
- Figures to use: `q2_group_importance_v2.png` (main), `q2_importance_bootstrap.png`, `q2_top5_stability.png`.
