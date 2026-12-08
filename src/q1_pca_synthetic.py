"""Q1 feature engineering step 2: PCA used to MAKE synthetic features that go into regression.

Variant A/B: group-wise PCA. Each cluster of near-duplicate columns (r > 0.9 in the EDA) is compressed to 1 (A) or 2 (B)
             synthetic components; the cluster's original columns are dropped, all other columns stay.
Variant C:   all original (logged) columns kept, plus the top-k global PCA components added alongside.
Each variant is also tried on top of the ratio features. Scaler + PCA are fitted on the training fold only.
Run:  python -m src.q1_pca_synthetic
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from .config import SEED, RESULTS, FIGS, N_SPLITS
from .features import LaunchFeatures
from .q1_regression import rmse, ALPHAS

GROUPS = {
    "play_volume": ["hours_played", "riding_hours", "distance_km", "odometer_miles", "spokes_earned",
                    "activities_completed", "challenges_attempted", "weekend_hours"],
    "play_frequency": ["active_days", "sessions"],
    "session_length": ["mean_session_min", "sd_session_min", "longest_session_min"],
    "purchases": ["spokes_spent", "upgrades_bought", "cosmetics_bought", "bikes_owned"],
    "social": ["interactions", "unique_contacts", "group_rides", "coop_hours"],
}


class GroupPCA(BaseEstimator, TransformerMixin):
    """Replace each group of columns by its first n_comp principal components (fitted on training data only)."""

    def __init__(self, n_comp=1, groups=None, keep_originals=False, global_k=0):
        self.n_comp, self.groups, self.keep_originals, self.global_k = n_comp, groups, keep_originals, global_k

    def fit(self, X, y=None):
        self.fits_ = {}
        if self.groups:
            for g, cols in self.groups.items():
                sc = StandardScaler().fit(X[cols]); p = PCA(self.n_comp, random_state=SEED).fit(sc.transform(X[cols]))
                self.fits_[g] = (cols, sc, p)
        if self.global_k:
            self.gsc_ = StandardScaler().fit(X); self.gp_ = PCA(self.global_k, random_state=SEED).fit(self.gsc_.transform(X))
        return self

    def transform(self, X):
        out = X.copy(); new = {}
        for g, (cols, sc, p) in self.fits_.items():
            Z = p.transform(sc.transform(X[cols]))
            for i in range(Z.shape[1]):
                new[f"{g}_pc{i+1}"] = Z[:, i]
        if not self.keep_originals:
            out = out.drop(columns=[c for cols, _, _ in self.fits_.values() for c in cols])
        if self.global_k:
            G = self.gp_.transform(self.gsc_.transform(X))
            for i in range(self.global_k): new[f"global_pc{i+1}"] = G[:, i]
        return pd.concat([out.reset_index(drop=True), pd.DataFrame(new)], axis=1) if new else out


def variants():
    return {
        "A: group PCA, 1 comp/group": lambda m: GroupPCA(1, GROUPS),
        "B: group PCA, 2 comps/group": lambda m: GroupPCA(2, GROUPS),
        "C1: originals + top 3 global PCs": lambda m: GroupPCA(1, None, global_k=3),
        "C2: originals + top 6 global PCs": lambda m: GroupPCA(1, None, global_k=6),
    }


def learners():
    cv = KFold(5, shuffle=True, random_state=SEED)
    return {"OLS": LinearRegression(), "Ridge": RidgeCV(alphas=ALPHAS),
            "Lasso": LassoCV(alphas=np.logspace(-3, 1, 30), cv=cv, random_state=SEED, max_iter=20000),
            "ElasticNet": ElasticNetCV(l1_ratio=[.2, .5, .8], alphas=np.logspace(-3, 1, 25), cv=cv, random_state=SEED, max_iter=20000),
            "HistGB": GridSearchCV(HistGradientBoostingRegressor(random_state=SEED, early_stopping=False),
                                   {"learning_rate": [0.03, 0.06], "max_iter": [200, 400], "max_leaf_nodes": [8, 16], "l2_regularization": [1.0]},
                                   cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1)}


def main():
    X, y, _, _ = data.q1_frame()
    Xd, Xc, yd, yc = train_test_split(X, y, test_size=0.2, random_state=SEED)  # same locked split as Q1
    Xd = Xd.reset_index(drop=True)
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(Xd))
    rows = []
    specs = [("raw (no logs, no PCA)", "raw", None), ("log only (no PCA)", "log", None), ("ratios (Q1 engineered, no PCA)", "fe", None)]
    for vn, mk in variants().items():
        specs += [(vn, "log", mk), (vn + " + ratios", "fe", mk)]
    for name, mode, mk in specs:
        for ln, lm in learners().items():
            pipe = make_pipeline(LaunchFeatures(mode), *( [mk(None)] if mk else [] ), StandardScaler(), lm)
            p = np.zeros(len(yd)); fr = []
            for tr, va in folds:
                p[va] = clone(pipe).fit(Xd.iloc[tr], yd[tr]).predict(Xd.iloc[va]); fr.append(rmse(yd[va], p[va]))
            chk = rmse(yc, clone(pipe).fit(Xd, yd).predict(Xc))
            rows.append({"features": name, "model": ln, "cv_rmse": rmse(yd, p), "fold_sd": float(np.std(fr)), "locked_check_rmse": chk})
            print(f"{name:42s} {ln:6s} CV={rows[-1]['cv_rmse']:.2f} (+/-{np.std(fr):.2f}) locked={chk:.2f}", flush=True)
    res = pd.DataFrame(rows); res.to_csv(RESULTS / "q1_pca_synthetic_results.csv", index=False)

    # loadings per group (descriptive, fitted on the development set; 1st component)
    L = LaunchFeatures("log").transform(Xd); g = GroupPCA(2, GROUPS).fit(L)
    rows = []
    for gn, (cols, sc, p) in g.fits_.items():
        for i in range(2):
            for c, v in zip(cols, p.components_[i]): rows.append({"group": gn, "pc": i + 1, "variance_share": p.explained_variance_ratio_[i], "column": c, "loading": v})
    ld = pd.DataFrame(rows); ld.to_csv(RESULTS / "q1_pca_group_loadings.csv", index=False)
    print(ld.groupby(["group", "pc"]).variance_share.first().round(3).to_string())
    f, ax = plt.subplots(1, 5, figsize=(18, 4.2))
    for a, (gn, cols) in zip(ax, GROUPS.items()):
        s = ld[(ld.group == gn) & (ld.pc == 1)].set_index("column").loading
        a.barh(s.index, s.values, color="#4C78A8"); a.set_title(f"{gn}_pc1\n({ld[(ld.group==gn)&(ld.pc==1)].variance_share.iloc[0]*100:.0f}% of group variance)", fontsize=10); a.tick_params(labelsize=8)
    plt.tight_layout(); plt.savefig(FIGS / "q1_pca_group_loadings.png", dpi=120); plt.close()

    piv = res.pivot_table(index="features", columns="model", values=["cv_rmse", "locked_check_rmse"], sort=False).round(2)
    piv.to_csv(RESULTS / "q1_pca_synthetic_table.csv")
    best = res.sort_values("cv_rmse").groupby("features").head(1).sort_values("cv_rmse")
    f, ax = plt.subplots(figsize=(9, 6)); ax.barh(best.features[::-1], best.cv_rmse[::-1], color="#4C78A8"); ax.axvline(80.6, c="r", ls="--", label="current Q1 Lasso 80.6")
    ax.set_xlim(79, 83.5); ax.set_xlabel("CV RMSE (best of OLS/Ridge/Lasso)"); ax.legend(); ax.set_title("Synthetic PCA features vs current model"); plt.tight_layout(); plt.savefig(FIGS / "q1_pca_synthetic_compare.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
