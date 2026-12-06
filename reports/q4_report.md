# Q4: Monetization among eligible players (average precision)

**D.** Eligible players only (never paid by day 146); 7,619 labelled, 12.0% convert. Same features as Q3 except `lifetime_usd` (constant 0 for eligible players). Fixed stratified 75/25 split, CV tuning on training only, four models, average_precision_score on validation.

**Y.** Positives are rare, so AP (precision-recall) is more informative than AUC. Shop behaviour (`shop_visits`, `limited_views`, premium peers) may show intent, so weekly features were kept.

**F.** Validation AP (prevalence 0.120): **boosting 0.755** (CI 0.71-0.81), random forest 0.695, logistic 0.637, linear SVM 0.630. AUC: 0.941 / 0.923 / 0.908 / 0.902. Launch measures only: AP 0.31. Different winner from Q3: spending depends on interactions among shop and activity measures that a linear score misses.

**A.** Rank eligible test players by the boosting score. Recommended cutoff contacts 12.4% of eligible players: precision 0.66, recall 0.68. Top 5%: precision 0.87, recall 0.36. Top 10%: 0.73 / 0.60. Top 20%: 0.50 / 0.84. If offers cost real money (discounts), use top 5-10%; if cheap nudges, top 20%.

## Improvements (validation AP; reference 0.755)
| Idea | AP | Pros | Cons |
|---|---|---|---|
| A. Feature sets: launch only 0.30, weekly w/o recency 0.751 | recency +0.004 | cheap | negligible |
| B. Blend with logistic | 0.69-0.73 (worse) | stable | drags in weaker linear model |
| C. Larger boosting search | 0.756 | slightly better | slow, within noise |
Variance caution: validation has about 230 positives, so CIs are wide; differences under 0.02 are noise.
