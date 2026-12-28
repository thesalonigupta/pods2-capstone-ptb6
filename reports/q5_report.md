# Q5: Segmentation and decisions (league data only)

> Earlier baseline draft. The team's final Question 5 analysis uses a different method and reports different figures; see `00_summary.md`.

**D.** 25 features from the 40 league measures: skill levels, win/podium rates, and per-encounter conduct rates (reports, commendations, early exits, collisions), so size of play does not drive the clusters. Yeo-Johnson + standardization, PCA to 10 components (79% variance). Compared PCA vs t-SNE vs UMAP (plots), K-means vs Gaussian mixture vs DBSCAN. Final: GMM with 6 components (BIC plateaus at 6, K-means silhouette is flat), mapped to 4 types by auditable centroid rules in `map_components`.

**Y.** GMM gives soft membership probabilities, needed for cost-aware decisions; K-means forces hard spherical groups; DBSCAN found 1 cluster with 0.8% noise (the data is a continuum with dense sub-groups, density methods do not split it). Four descriptions needn't give four clusters: three components are all normie-like, differing mainly in play volume.

**F.** Types (hard label): normie 79.9%, pro 8.9%, cheater 7.9%, griefer 3.3%. Profiles (`results/q5_type_profiles.csv`): pros are elite and consistent (slalom 89, braking error 12 cm, sprint IQR 3.5 s); cheaters have elite results (win rate 0.34, fastest best sprint 61 s) but only middling handling (slalom 67, braking 29 cm, IQR 6.8 s), meaning inconsistent skill; griefers have early-exit rate 0.48, collisions 2.6 per lobby, report rate 0.14, commendations 0.02. Stability: 10 bootstrap refits agree with the main labels at macro F1 0.96 (min 0.96), component ARI 0.82. 6.8% of players have max posterior below 0.7 (mostly pro/cheater/normie borders). Examples in `results/q5_examples.csv`.

**A.** Decision: minimise expected cost = posterior-weighted cost table. Result: expected mean cost **0.32** vs 1.66 if everyone is just encouraged and 0.34 if each best label gets its zero-cost action. Actions: encourage 79.6%, retain 9.6%, warn 7.7%, terminate 3.2%. Only 1.8% of players get an action different from their label's default: ambiguous pros are encouraged rather than retained, ambiguous griefers warned rather than terminated. Worst mistakes: terminating a pro (100) or normie (30); we terminate only when griefer posterior is very high. Caveats: no truth labels, the cheater mapping is our interpretation (reports alone do not prove cheating), GMM posteriors are overconfident.

## Improvements (proxy results)
| Idea | Result | Pros | Cons |
|---|---|---|---|
| A. Consensus of 8 bootstrap GMM fits (average posteriors) | agrees with single fit macro F1 0.988; low-confidence share 7.4% | more stable | slower; posteriors blur |
| B. Temper posteriors (T=2, 3) | 1.3% / 2.6% of actions change; terminations 3.2% to 2.7% | guards against overconfidence | raises expected cost under our own model (0.317 to 0.335 / 0.372) |
| C. Never terminate low-density outliers (1% of players) | 6 terminations downgraded to warn; cost 0.317 to 0.320 | protects against odd, unexplained profiles | costs a little if they truly are griefers |
