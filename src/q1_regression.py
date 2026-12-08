"""Q1: predict grand_depart. 20% holdout split off first; 5-fold CV on the 80% dev set for every model; holdout scored once."""
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from .config import SEED, RESULTS, N_SPLITS
from .features import LaunchFeatures

ALPHAS = np.logspace(-3, 3, 40)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def models():
    fe = lambda: LaunchFeatures("fe")
    raw = lambda: LaunchFeatures("raw")
    sc = StandardScaler
    cv = KFold(5, shuffle=True, random_state=SEED)  # inner CV for tuning, on training fold only
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "OLS (raw)": make_pipeline(raw(), sc(), LinearRegression()),
        "Ridge (raw)": make_pipeline(raw(), sc(), RidgeCV(alphas=ALPHAS)),
        "Lasso (raw)": make_pipeline(raw(), sc(), LassoCV(alphas=np.logspace(-3, 1, 30), cv=cv, random_state=SEED, max_iter=20000)),
        "OLS (engineered)": make_pipeline(fe(), sc(), LinearRegression()),
        "Ridge (engineered)": make_pipeline(fe(), sc(), RidgeCV(alphas=ALPHAS)),
        "Lasso (engineered)": make_pipeline(fe(), sc(), LassoCV(alphas=np.logspace(-3, 1, 30), cv=cv, random_state=SEED, max_iter=20000)),
        "ElasticNet (engineered)": make_pipeline(fe(), sc(), ElasticNetCV(l1_ratio=[.2, .5, .8], alphas=np.logspace(-3, 1, 25), cv=cv, random_state=SEED, max_iter=20000)),
        "HistGB (engineered)": make_pipeline(fe(), GridSearchCV(
            HistGradientBoostingRegressor(random_state=SEED, early_stopping=False),
            {"learning_rate": [0.03, 0.06], "max_iter": [200, 400], "max_leaf_nodes": [8, 16], "l2_regularization": [1.0]},
            cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1)),
    }


HOLDOUT_FRAC = 0.2


def dev_holdout(X, y):
    """Split off a 20% holdout BEFORE any modelling. All CV, tuning and model selection use the 80% dev set only."""
    idx_dev, idx_hold = train_test_split(np.arange(len(y)), test_size=HOLDOUT_FRAC, random_state=SEED, shuffle=True)
    return (X.iloc[idx_dev].reset_index(drop=True), y[idx_dev],
            X.iloc[idx_hold].reset_index(drop=True), y[idx_hold])


def run():
    X, y, Xt, ids = data.q1_frame()
    # Untouched 20% check set: model selection below only ever sees the other 80%, so the check number is unbiased.
    from sklearn.model_selection import train_test_split
    Xdev, Xchk, ydev, ychk = train_test_split(X, y, test_size=0.2, random_state=SEED)
    X, y = Xdev.reset_index(drop=True), ydev
    kf = KFold(N_SPLITS, shuffle=True, random_state=SEED)
    folds = list(kf.split(X))
    rows = []
    oof = {}
    for name, m in models().items():
        pred = np.zeros(len(y)); fr = []
        for tr, va in folds:
            mm = clone(m).fit(X.iloc[tr], y[tr])
            pred[va] = mm.predict(X.iloc[va]); fr.append(rmse(y[va], pred[va]))
        rows.append({"model": name, "cv_rmse": rmse(y, pred), "fold_sd": float(np.std(fr)), "folds": [round(f, 2) for f in fr]})
        oof[name] = pred
        print(f"{name:26s} RMSE={rows[-1]['cv_rmse']:.2f} (+/-{rows[-1]['fold_sd']:.2f})", flush=True)
    np.savez(RESULTS / "q1_oof_predictions.npz", y=y, folds=np.concatenate([np.full(len(va), i) for i, (_, va) in enumerate(folds)]),
             idx=np.concatenate([va for _, va in folds]), **{k.replace(" ", "_"): v for k, v in oof.items()})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "q1_rmse_table.csv", index=False)
    best = res.loc[res.cv_rmse.idxmin(), "model"]
    chk = clone(models()[best]).fit(X, y)
    json.dump({"best_model": best, "dev_cv_rmse": float(res.cv_rmse.min()), "n_dev": len(y), "n_check": len(ychk),
               "check_rmse_untouched": rmse(ychk, chk.predict(Xchk)),
               "check_rmse_baseline_mean": rmse(ychk, np.full(len(ychk), y.mean()))}, open(RESULTS / "q1_holdout_check.json", "w"), indent=2)
    print("untouched check RMSE:", rmse(ychk, chk.predict(Xchk)))
    X, y = pd.concat([X, Xchk]).reset_index(drop=True), np.concatenate([y, ychk])
    final = clone(models()[best]).fit(X, y)  # refit on all 9,600 labelled players
    pd.DataFrame({"player_id": ids, "grand_depart_pred": final.predict(Xt)}).to_csv(RESULTS / "q1_test_predictions.csv", index=False)
    json.dump({"best_model": best, "best_cv_rmse": float(res.cv_rmse.min()),
               "baseline_rmse": float(res.cv_rmse.iloc[0]),
               "dev_n": int(len(y)), "holdout_n": int(len(yh)),
               "holdout_rmse": hold_rmse, "holdout_baseline_rmse": hold_base},
              open(RESULTS / "q1_summary.json", "w"), indent=2)
    print("best:", best)
    return res


if __name__ == "__main__":
    run()
