"""Stateless feature engineering (safe to apply before splitting because it uses no fitted statistics)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class LaunchFeatures(BaseEstimator, TransformerMixin):
    """log1p of heavy-tailed measures + ratio features. Every new column traces to original measures.

    mode='raw'  -> originals only (used for the 'plain' linear baselines)
    mode='fe'   -> log1p(originals) + ratios
    """

    def __init__(self, mode="fe"):
        self.mode = mode

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if self.mode == "raw":
            return X
        skew = X.drop(columns=["tutorial_score", "days_since_signup"]).columns
        out = X.copy()
        out[skew] = np.log1p(X[skew])
        if self.mode == "log":  # log only, no ratios: easiest to interpret
            return out
        d = lambda a, b: np.log1p(X[a]) - np.log1p(X[b])  # log-ratio, avoids division by zero
        out["r_hours_per_active_day"] = d("hours_played", "active_days")
        out["r_sessions_per_active_day"] = d("sessions", "active_days")
        out["r_active_share"] = X["active_days"] / X["days_since_signup"]
        out["r_fail_rate"] = X["challenges_failed"] / (X["challenges_attempted"] + 1)
        out["r_riding_share"] = X["riding_hours"] / X["hours_played"]
        out["r_competitive_share"] = X["competitive_hours"] / X["hours_played"]
        out["r_spokes_spend_rate"] = X["spokes_spent"] / (X["spokes_earned"] + 1)
        out["r_attempts_per_hour"] = d("challenges_attempted", "hours_played")
        out["r_crash_rate"] = d("crashes", "hours_played")
        out["paid_any"] = (X["usd_spent"] > 0).astype(int)
        return out
