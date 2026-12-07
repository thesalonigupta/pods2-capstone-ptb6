"""Q1 feature engineering step 1: PCA on the 40 launch measures.

Same protocol as q1_regression.py: same 80/20 locked split, same 5 CV folds (SEED 42).
Scaler and PCA are fitted inside each training fold only (no leakage).
Run:  python -m src.q1_pca
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from .config import SEED, RESULTS, FIGS, N_SPLITS
from .features import LaunchFeatures
from .q1_regression import rmse, ALPHAS


def prep(mode):  # stateless transform + standardize + PCA (the last two are fitted on training data only)
    return lambda k: make_pipeline(LaunchFeatures(mode), StandardScaler(), PCA(k, random_state=SEED))


def learners():
    cv = KFold(5, shuffle=True, random_state=SEED)
    return {
        "OLS": LinearRegression(),
        "Ridge": RidgeCV(alphas=ALPHAS),
        "Lasso": LassoCV(alphas=np.logspace(-3, 1, 30), cv=cv, random_state=SEED, max_iter=20000),
        "HistGB": HistGradientBoostingRegressor(random_state=SEED, learning_rate=0.06, max_iter=200, max_leaf_nodes=8, l2_regularization=1.0),
    }


def cv_curve(X, y, folds, mode, ks):
    """OLS CV-RMSE for each number of components k (PCA is fitted once per fold, then truncated)."""
    out = {k: np.zeros(len(y)) for k in ks}
    for tr, va in folds:
        pipe = make_pipeline(LaunchFeatures(mode), StandardScaler(), PCA(max(ks), random_state=SEED)).fit(X.iloc[tr])
        Ztr, Zva = pipe.transform(X.iloc[tr]), pipe.transform(X.iloc[va])
        for k in ks:
            out[k][va] = LinearRegression().fit(Ztr[:, :k], y[tr]).predict(Zva[:, :k])
    return pd.Series({k: rmse(y, p) for k, p in out.items()})


def cv_model(mk, X, y, folds):
    p = np.zeros(len(y)); fr = []
    for tr, va in folds:
        p[va] = clone(mk).fit(X.iloc[tr], y[tr]).predict(X.iloc[va]); fr.append(rmse(y[va], p[va]))
    return rmse(y, p), float(np.std(fr))


def main():
    X, y, _, _ = data.q1_frame()
    Xd, Xc, yd, yc = train_test_split(X, y, test_size=0.2, random_state=SEED)  # identical to q1_regression
    Xd = Xd.reset_index(drop=True)
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(Xd))
    ks = list(range(1, 41))

    # ---- 1. how many components? (OLS on k components, CV)
    curves = {m: cv_curve(Xd, yd, folds, m, ks if m == "log" else list(range(1, 51))) for m in ("log", "fe")}
    pd.DataFrame(curves).to_csv(RESULTS / "q1_pca_k_curve.csv")
    best_k = {m: int(c.idxmin()) for m, c in curves.items()}
    # smallest k within 0.3 RMSE of the best (a simpler model that is just as good)
    simple_k = {m: int(c[c <= c.min() + 0.3].index.min()) for m, c in curves.items()}
    print("best k", best_k, "simple k", simple_k)

    # ---- 2. descriptive PCA on development players (scree, loadings)
    pipe = prep("log")(40).fit(Xd)
    pca = pipe[-1]; names = list(pipe[0].transform(Xd.head(2)).columns)
    ev = pca.explained_variance_ratio_
    L = pd.DataFrame(pca.components_[:6].T, index=names, columns=[f"PC{i+1}" for i in range(6)])
    L.to_csv(RESULTS / "q1_pca_loadings.csv")
    pd.DataFrame({"pc": range(1, 41), "var_ratio": ev, "cum": np.cumsum(ev)}).to_csv(RESULTS / "q1_pca_variance.csv", index=False)
    Z = pipe.transform(Xd)
    corr_y = [float(np.corrcoef(Z[:, i], yd)[0, 1]) for i in range(10)]
    print("explained", ev[:8].round(3), "cum", np.cumsum(ev)[[0, 1, 2, 4, 9]].round(3), "corr with score", np.round(corr_y, 2))

    f, a = plt.subplots(1, 2, figsize=(11, 4))
    a[0].bar(range(1, 16), ev[:15], color="#4C78A8"); a[0].set_title("Scree plot: share of all variation per component"); a[0].set_xlabel("component"); a[0].set_ylabel("share of variance")
    a[1].plot(range(1, 41), np.cumsum(ev), "o-", ms=3); a[1].axhline(.9, ls="--", c="grey"); a[1].axhline(.95, ls=":", c="grey")
    a[1].set_title("Cumulative variance kept"); a[1].set_xlabel("number of components"); a[1].set_ylim(0, 1.02)
    plt.tight_layout(); plt.savefig(FIGS / "q1_pca_scree.png", dpi=120); plt.close()

    f, a = plt.subplots(1, 3, figsize=(16, 7), sharey=False)
    for i, ax in enumerate(a):
        s = L.iloc[:, i].sort_values(); ax.barh(s.index, s.values, color=["#E45756" if v < 0 else "#4C78A8" for v in s]); ax.set_title(f"PC{i+1} loadings ({ev[i]*100:.0f}% of variance)"); ax.tick_params(labelsize=7)
    plt.tight_layout(); plt.savefig(FIGS / "q1_pca_loadings.png", dpi=120); plt.close()

    f, a = plt.subplots(1, 3, figsize=(15, 4.5))
    for i, ax in enumerate(a):
        ax.scatter(Z[:, i], yd, s=2, alpha=.25); ax.set_xlabel(f"PC{i+1}"); ax.set_ylabel("score"); ax.set_title(f"PC{i+1} vs score (r={corr_y[i]:.2f})")
    plt.tight_layout(); plt.savefig(FIGS / "q1_pca_vs_score.png", dpi=120); plt.close()

    f, ax = plt.subplots(figsize=(7, 4.5))
    for m, c in curves.items(): ax.plot(c.index, c.values, label={"log": "PCA on logged 40 measures", "fe": "PCA on logged + ratio features"}[m])
    ax.axhline(80.8, c="grey", ls="--", label="Q1 OLS engineered (80.8)"); ax.set_ylim(78, 100); ax.set_xlabel("number of components kept"); ax.set_ylabel("5-fold CV RMSE"); ax.legend(); ax.set_title("Choosing the number of components")
    plt.tight_layout(); plt.savefig(FIGS / "q1_pca_choose_k.png", dpi=120); plt.close()

    # ---- 3. models on PCA components, same folds, then one look at the locked 20%
    rows = []
    for mode, lab in (("log", "PCA(log 40)"), ("fe", "PCA(log + ratios)")):
        for k in sorted({simple_k[mode], best_k[mode]}):
            for ln, lm in learners().items():
                mk = make_pipeline(LaunchFeatures(mode), StandardScaler(), PCA(k, random_state=SEED), lm)
                r, sd = cv_model(mk, Xd, yd, folds)
                chk = rmse(yc, clone(mk).fit(Xd, yd).predict(Xc))
                rows.append({"features": lab, "k": k, "model": ln, "cv_rmse": r, "fold_sd": sd, "locked_check_rmse": chk})
                print(f"{lab:20s} k={k:2d} {ln:7s} CV={r:.2f} (+/-{sd:.2f}) locked={chk:.2f}", flush=True)
    res = pd.DataFrame(rows); res.to_csv(RESULTS / "q1_pca_results.csv", index=False)
    json.dump({"best_k": best_k, "simple_k": simple_k, "pc_corr_with_score": corr_y, "cum_var": np.cumsum(ev).tolist()}, open(RESULTS / "q1_pca_summary.json", "w"), indent=2)
    b = res.loc[res.cv_rmse.idxmin()]; print("best PCA model:", b.to_dict())

    f, ax = plt.subplots(figsize=(9, 4.5))
    ref = pd.read_csv(RESULTS / "q1_rmse_table.csv")
    lab = ["Mean baseline", "Lasso (engineered)"]; vals = [ref.set_index("model").cv_rmse[l] for l in lab]
    best = res.sort_values("cv_rmse").groupby("features").head(1)
    lab += [f"{r.features}\n{r.model} k={r.k}" for r in best.itertuples()]; vals += list(best.cv_rmse)
    ax.bar(lab, vals, color=["#BBB", "#4C78A8"] + ["#F58518"] * len(best)); ax.set_ylim(70, 155); ax.set_ylabel("CV RMSE")
    for i, v in enumerate(vals): ax.text(i, v + 1, f"{v:.1f}", ha="center")
    ax.set_title("PCA models vs current Q1 model"); plt.tight_layout(); plt.savefig(FIGS / "q1_pca_vs_q1.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
