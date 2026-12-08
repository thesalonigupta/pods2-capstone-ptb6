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
        # Ratios help only a little: log-only 81.0 vs log + ratios 80.6 (Lasso CV RMSE). One-at-a-time tests show almost all of it comes from
        # r_fail_rate and r_competitive_share (see docs/q1_q2_explainer.md section 12). Four of the ratios are differences of logs, which a
        # linear model can already form from the logged columns.
        # d(a, b) = log(a) - log(b) = log of the ratio a/b. The log1p form avoids dividing by zero.
        d = lambda a, b: np.log1p(X[a]) - np.log1p(X[b])
        # How long a player rides on each day they show up (hours per active day, on a log scale).
        out["r_hours_per_active_day"] = d("hours_played", "active_days")
        # How many play sessions a player fits into each active day (log scale).
        out["r_sessions_per_active_day"] = d("sessions", "active_days")
        # Share of days since sign-up on which the player was active (0 = never, 1 = every day).
        out["r_active_share"] = X["active_days"] / X["days_since_signup"]
        # Share of attempted challenges that were failed (+1 in the denominator avoids divide-by-zero).
        out["r_fail_rate"] = X["challenges_failed"] / (X["challenges_attempted"] + 1)
        # Fraction of total play time spent riding (as opposed to other modes).
        out["r_riding_share"] = X["riding_hours"] / X["hours_played"]
        # Fraction of total play time spent in competitive modes.
        out["r_competitive_share"] = X["competitive_hours"] / X["hours_played"]
        # Share of earned spokes (in-game currency) that the player has spent (+1 avoids divide-by-zero).
        out["r_spokes_spend_rate"] = X["spokes_spent"] / (X["spokes_earned"] + 1)
        # Challenges attempted per hour of play (log scale): how much goal-work fits into each hour.
        out["r_attempts_per_hour"] = d("challenges_attempted", "hours_played")
        # Crashes per hour of play (log scale): a rough signal of how hard or sloppy the riding is.
        out["r_crash_rate"] = d("crashes", "hours_played")
        # 1 if the player has ever spent real money, 0 otherwise (a yes/no flag, not a ratio).
        out["paid_any"] = (X["usd_spent"] > 0).astype(int)
        return out
