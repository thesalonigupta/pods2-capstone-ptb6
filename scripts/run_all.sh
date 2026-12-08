#!/usr/bin/env bash
# Reproduce every number in results/. Run from the repo root. ~10 minutes on a laptop.
set -euo pipefail
python -m src.q1_regression
python -m src.q1_improve
python -m src.q2_importance
python -m src.q34_classification churn
python -m src.q34_classification monetization
python -m src.q34_improve churn
python -m src.q34_improve monetization
python -m src.q5_segmentation
python -m src.plots_q1_q2
python -m src.q1_pca
python -m src.q1_pca_synthetic
python -m src.q2_feature_selection
python -m src.q1_more_features
python -m src.q2_group_importance
python -m src.q2_group_controls
python -m src.q2_group_with_ratios
