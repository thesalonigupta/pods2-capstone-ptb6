# Exploring PTB_VI_Players.csv (plain-language notes)

**Shape:** 12,000 rows (one per player) x 42 columns: `player_id`, 40 launch measures, and `grand_depart` (the score). No duplicate players. The 40 measures have zero missing values. The only blanks are 2,400 `grand_depart` scores (20%) -- those are the players Q1 must predict. All 41 non-ID columns are numbers (ints/decimals).

**Blank scores:** known and blank players look alike (largest difference in any measure is under 0.05 standard deviations), so the blanks look random, and training on the 9,600 known players is fair.

**The score:** bell-shaped, mean ~508, SD ~150, range 5-973, almost no skew (-0.1). Easy target; no transform needed.

**Skew:** most measures are heavily right-skewed (31 of 40 have skew > 2; median skew 4.6; extreme: photos_taken 31, bell_rings 15, usd_spent 15). A few big spenders/grinders stretch the tail. After log(1+x) the median skew is about 0 and only 2 columns stay above 2. Meaning for modelling: log-transform the counts/hours, leave tutorial_score and days_since_signup alone.

**Odd values (checked, none are errors):**
- usd_spent: 84% are exactly 0; only 15.6% ever paid. Those who paid average 579 vs 495 for others.
- days_since_signup: 38% sit exactly at 75 (the window is capped at 75 days, min 12). 
- longest_session_min: 2% sit exactly at 600 (a cap).
- tutorial_score: 0-100, a few 0s and 100s only.
- Logic checks all pass: failed <= attempted, active days <= days since signup, streak <= active days, riding/night/weekend/competitive+coop hours <= hours played.
- One surprise: 1,706 players (14%) spent more spokes than they earned. Probably a starting balance or other source; not a bug, just don't build a ratio assuming spent <= earned.
- Big outliers exist (e.g. a player with 505 hours, 8,081 km) but they are real heavy users, and the log tames them. Don't delete them.

**Overlapping columns (the big finding):** 43 pairs of measures correlate above 0.9 (log scale). Extreme: distance_km and odometer_miles are the same number in different units (km/miles = 1.609 for everyone, r=1.00). hours_played, riding_hours, distance, challenges_attempted, activities_completed, spokes_earned all form one "how much do you play" block (r 0.95-0.99). active_days~sessions is 0.98. Meaning: coefficients and "importance" of any single member of the block are unreliable and shared; regularization (Ridge/Lasso) helps; explain importance by groups.

**Relation to score (correlation, log scale):** strongest: activities_completed 0.75, spokes_earned 0.73, odometer/distance 0.72, hours_played 0.71, challenges_attempted 0.70. Medium: tutorial_score 0.45, days_since_signup 0.29. Weak: usd_spent 0.20, radio_minutes 0.26. Only negative: mean_gap_days -0.52 (longer breaks between play days = lower score). Tutorial score is the best "early" signal: average score rises from 376 (tutorial <= 25) to 627 (> 75). Mostly it's total play volume that goes with higher score; money spent is a weak signal. Careful: correlation is not cause (good players may simply play more).

**Modelling implications:** (1) log-transform; (2) standardize before Ridge/Lasso; (3) expect redundancy -> use regularization and group-level explanations; (4) keep outliers; (5) a linear model should do well since the relationship to score is mostly straight on the log scale.

Figures: 01_target, 02_skew_before_after_log, 03_outliers, 04_correlation_heatmap, 05_corr_with_score, 06_scatter_vs_score. Script: /tmp/eda/eda.py (not saved in repo).
