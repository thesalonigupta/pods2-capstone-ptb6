"""Q1: three tuning/improvement experiments, evaluated on the SAME 5 folds of the 80% dev set. Holdout not used."""
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer, PolynomialFeatures
from . import data
from .config import SEED, RESULTS, N_SPLITS
from .features import LaunchFeatures
from .q1_regression import models, rmse, dev_holdout


def cv_eval(m, X, y, folds):
    p = np.zeros(len(y))
    for tr, va in folds:
        p[va] = clone(m).fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
    return p


def main():
    X, y, _, _ = data.q1_frame()
    from sklearn.model_selection import train_test_split  # same 80% development set as q1_regression
    X, _, y, _ = train_test_split(X, y, test_size=0.2, random_state=SEED); X = X.reset_index(drop=True)
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(X))
    M = models()
    cv = KFold(5, shuffle=True, random_state=SEED)
    base = cv_eval(M["Lasso (engineered)"], X, y, folds)
    out = [("Reference: Lasso (engineered)", rmse(y, base))]
    # Decomposition: how much of the engineered gain is just the log transform?
    from sklearn.linear_model import RidgeCV
    plog = cv_eval(make_pipeline(LaunchFeatures("log"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))), X, y, folds)
    out.append(("Idea 0 (already in table): log1p transform only, Ridge", rmse(y, plog)))
    # Idea 1: pairwise interactions among a compact set of leading features (lets the linear model bend)
    lead = ["active_days", "sessions", "hours_played", "mean_gap_days", "districts_visited", "weekend_hours",
            "tutorial_score", "challenges_attempted", "activity_types", "usd_spent"]
    class Inter(LaunchFeatures):
        def transform(self, X):
            o = super().transform(X)
            P = PolynomialFeatures(2, interaction_only=False, include_bias=False).fit_transform(o[lead].values)
            return pd.concat([o, pd.DataFrame(P[:, len(lead):], index=o.index).add_prefix("ix")], axis=1)
    m1 = make_pipeline(Inter("fe"), StandardScaler(), LassoCV(alphas=np.logspace(-2, 1, 25), cv=cv, random_state=SEED, max_iter=5000))
    p1 = cv_eval(m1, X, y, folds); out.append(("Idea 1: + interactions/squares of leading features", rmse(y, p1)))
    # Idea 2: nonlinear model (boosting) alone
    p2 = cv_eval(M["HistGB (engineered)"], X, y, folds); out.append(("Idea 2: gradient boosting", rmse(y, p2)))
    # Idea 3: blend linear + boosting
    for w in (0.3, 0.5, 0.7):
        out.append((f"Idea 3: blend {w:.1f}*Lasso + {1-w:.1f}*GB", rmse(y, w * base + (1 - w) * p2)))
    # residual diagnostics: where do errors come from?
    res = y - base
    diag = pd.DataFrame({"y": y, "res": res, "pred": base})
    diag["bin"] = pd.qcut(diag.pred, 5)
    print(diag.groupby("bin").res.agg(["mean", "std"]).round(1))
    df = pd.DataFrame(out, columns=["experiment", "cv_rmse"]); df.to_csv(RESULTS / "q1_improvements.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
