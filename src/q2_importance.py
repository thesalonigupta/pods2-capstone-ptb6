"""Q2: which variables best predict performance? 'Best' = mean held-out RMSE increase when the ORIGINAL
measure is permuted (permutation importance, recomputing engineered features), averaged over folds and repeats,
with stability measured across bootstrap resamples. Cross-checked with Lasso selection frequency."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV
from . import data
from .config import SEED, RESULTS, FIGS, N_SPLITS
from .features import LaunchFeatures
from .q1_regression import rmse

GROUPS = {  # correlated "volume of play" cluster, for the grouped analysis
    "volume": ["active_days", "sessions", "hours_played", "riding_hours", "distance_km", "odometer_miles",
               "activities_completed", "challenges_attempted", "weekend_hours", "districts_visited", "activity_types"],
    "finance": ["usd_spent"],
    "spokes/purchases": ["spokes_earned", "spokes_spent", "bikes_owned", "upgrades_bought", "cosmetics_bought"],
}


# distance_km and odometer_miles are the same physical quantity measured twice, so they are shuffled together
TWINS = ("distance_km", "odometer_miles")
TWIN_NAME = "distance_km+odometer_miles"


def perm_imp(model, Xv, yv, cols, rng, reps=3):
    base = rmse(yv, model.predict(Xv)); out = {}
    units = [[c] for c in cols if c not in TWINS] + [list(TWINS)]
    for u in units:
        d = []
        for _ in range(reps):
            Xp = Xv.copy(); idx = rng.permutation(len(Xp))
            for c in u: Xp[c] = Xv[c].values[idx]
            d.append(rmse(yv, model.predict(Xp)) - base)
        out[u[0] if len(u) == 1 else TWIN_NAME] = np.mean(d)
    return out


def group_imp(model, Xv, yv, cols, rng, reps=3):
    base = rmse(yv, model.predict(Xv)); d = []
    for _ in range(reps):
        Xp = Xv.copy(); idx = rng.permutation(len(Xp))
        for c in cols: Xp[c] = Xp[c].values[idx]  # permute jointly: preserves within-group correlation
        d.append(rmse(yv, model.predict(Xp)) - base)
    return float(np.mean(d))


MONEY = ["usd_spent", "spokes_earned", "spokes_spent", "bikes_owned", "upgrades_bought", "cosmetics_bought"]


def money_tests():
    """Fuller Finance test: all six money-related measures dropped together / used alone (same 5 folds, median-fill)."""
    X, y, _, _ = data.q1_frame(); cols = list(X.columns)
    make = lambda: make_pipeline(LaunchFeatures("log"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(X))
    def cv(keep):
        p = np.zeros(len(y))
        for tr, va in folds:
            Xtr, Xva = X.iloc[tr].copy(), X.iloc[va].copy()
            for c in cols:
                if c not in keep: Xtr[c] = Xtr[c].median(); Xva[c] = Xtr[c].iloc[0]
            p[va] = make().fit(Xtr, y[tr]).predict(Xva)
        return rmse(y, p)
    non = [c for c in cols if c not in MONEY]
    out = {"all 40": cv(cols), "drop usd_spent only": cv([c for c in cols if c != "usd_spent"]),
           "drop all 6 money columns": cv(non), "6 money columns only": cv(MONEY),
           "usd_spent only": cv(["usd_spent"]), "spokes_earned+spokes_spent only": cv(["spokes_earned", "spokes_spent"]),
           "drop 5 spokes/items columns (keep usd_spent)": cv([c for c in cols if c not in MONEY[1:]])}
    for m in MONEY: out[f"drop {m} alone"] = cv([c for c in cols if c != m])
    json.dump(out, open(RESULTS / "q2_money_tests.json", "w"), indent=2); print(json.dumps(out, indent=1)); return out


def main():
    X, y, _, _ = data.q1_frame()
    rng = np.random.default_rng(SEED)
    make = lambda: make_pipeline(LaunchFeatures("log"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    cols = list(X.columns)
    # 1) permutation importance on held-out folds, 3 repeats of 5-fold
    rows, grp = [], []
    for rep in range(3):
        for k, (tr, va) in enumerate(KFold(N_SPLITS, shuffle=True, random_state=SEED + rep).split(X)):
            m = make().fit(X.iloc[tr], y[tr])
            imp = perm_imp(m, X.iloc[va].reset_index(drop=True), y[va], cols, rng)
            rows.append(imp)
            grp.append({g: group_imp(m, X.iloc[va].reset_index(drop=True), y[va], c, rng) for g, c in GROUPS.items()})
    P = pd.DataFrame(rows)
    rank = P.mean().sort_values(ascending=False)
    # 2) stability across bootstrap samples: how often is each variable in the top 5 / 10?
    uni = [c for c in cols if c not in TWINS] + [TWIN_NAME]; top5 = pd.Series(0, index=uni); top10 = pd.Series(0, index=uni)
    B = 30; boot = []
    for b in range(B):
        idx = rng.integers(0, len(X), len(X)); oob = np.setdiff1d(np.arange(len(X)), idx)
        m = make().fit(X.iloc[idx], y[idx])
        imp = pd.Series(perm_imp(m, X.iloc[oob].reset_index(drop=True), y[oob], cols, rng, reps=1)).sort_values(ascending=False)
        boot.append(imp); top5[imp.index[:5]] += 1; top10[imp.index[:10]] += 1
    # 3) Lasso on engineered features, coefficient size + selection frequency (traced back via name)
    Xe = StandardScaler().fit_transform(LaunchFeatures("fe").transform(X)); names = LaunchFeatures("fe").transform(X).columns
    full = LassoCV(alphas=np.logspace(-1, 1, 20), cv=5, random_state=SEED, max_iter=10000).fit(Xe, y)
    coefs = pd.Series(full.coef_, index=names).sort_values(key=abs, ascending=False)
    univ = pd.Series({c: np.corrcoef(np.log1p(X[c]) if X[c].min() >= 0 else X[c], y)[0, 1] ** 2 for c in cols}); univ[TWIN_NAME] = univ["distance_km"]
    out = pd.DataFrame({"perm_importance_rmse_pts": rank, "top5_freq": top5 / B, "top10_freq": top10 / B,
                        "univariate_r2": univ}).loc[rank.index]
    out.to_csv(RESULTS / "q2_ranking.csv"); pd.DataFrame(boot).to_csv(RESULTS / "q2_bootstrap_importance.csv", index=False)
    coefs.head(25).to_csv(RESULTS / "q2_lasso_coefs.csv")
    G = pd.DataFrame(grp).mean(); G.to_csv(RESULTS / "q2_group_importance.csv")
    # Racing vs Finance: drop-variable refit comparisons
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(X))
    def cv(cols_keep):
        """Refit with only `cols_keep`; removed columns are held at the TRAINING median (no information)."""
        p = np.zeros(len(y))
        for tr, va in folds:
            Xtr, Xva = X.iloc[tr].copy(), X.iloc[va].copy()
            for c in cols:
                if c not in cols_keep:
                    Xtr[c] = Xtr[c].median(); Xva[c] = Xtr[c].iloc[0]
            p[va] = make().fit(Xtr, y[tr]).predict(Xva)
        return rmse(y, p)
    rf = {"all 40": cv(cols),
          "without usd_spent (Finance)": cv([c for c in cols if c != "usd_spent"]),
          "without hours_played+riding_hours+sessions+active_days (Racing 'practice')": cv([c for c in cols if c not in ("hours_played", "riding_hours", "sessions", "active_days")]),
          "usd_spent only": cv(["usd_spent"]),
          "hours_played only": cv(["hours_played"]),
          "volume cluster only": cv(GROUPS["volume"])}
    json.dump({k: v for k, v in rf.items() if v}, open(RESULTS / "q2_racing_vs_finance.json", "w"), indent=2)
    money_tests(); print(out.head(15).round(3)); print(G.round(2)); print(json.dumps({k: v for k, v in rf.items() if v}, indent=1))
    print(coefs.head(12).round(1))
    fig, ax = plt.subplots(figsize=(7, 5)); t = out.head(15)[::-1]
    ax.barh(t.index, t.perm_importance_rmse_pts, color="#2a6f97"); ax.set_xlabel("RMSE increase when shuffled (points, held-out)")
    ax.set_title("Q2: permutation importance (top 15 original measures)"); fig.tight_layout(); fig.savefig(FIGS / "q2_importance.png", dpi=130)


if __name__ == "__main__":
    main()
