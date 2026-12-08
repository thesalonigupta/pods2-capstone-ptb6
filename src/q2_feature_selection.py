"""Q2-related feature engineering: drop columns that do not help, using selection methods from class.

Methods (each is FITTED INSIDE the training fold only, then the kept columns are used for validation players):
  1. Lasso: drop columns whose coefficient is exactly 0 at the CV-chosen alpha (PODS8: "LASSO can be used for feature selection").
  2. Lasso, stricter (1-SE rule): the largest alpha within one standard error of the best -> sparser.
  3. p-values: fit OLS, drop columns with p > 0.05 (classic t-test on each coefficient).
  4. Random forest importance: drop columns with below-average importance (PODS13).
Start set = logged + ratio columns (the current Q1 feature set). Then refit OLS/Ridge/Lasso/ElasticNet on the kept columns.
Also a direct test of `pigeons_startled`.
Run:  python -m src.q2_feature_selection
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from .config import SEED, RESULTS, FIGS, N_SPLITS
from .features import LaunchFeatures
from .q1_regression import rmse
from .q1_pca_synthetic import learners as _all_learners


def learners():
    return {k: v for k, v in _all_learners().items() if k != "HistGB"}


class Select(BaseEstimator, TransformerMixin):
    """Fit a selection rule on training data only; transform keeps the chosen columns."""

    def __init__(self, method="lasso", drop=()):
        self.method, self.drop = method, drop

    def fit(self, X, y):
        X = pd.DataFrame(X); cols = list(X.columns); Z = StandardScaler().fit_transform(X)
        if self.method == "none":
            keep = np.ones(len(cols), bool)
        elif self.method == "drop":  # remove a named list of columns
            keep = np.array([c not in self.drop for c in cols])
        elif self.method in ("lasso", "lasso1se"):
            m = LassoCV(alphas=np.logspace(-2, 1, 30), cv=KFold(5, shuffle=True, random_state=SEED), random_state=SEED, max_iter=20000).fit(Z, y)
            a = m.alpha_
            if self.method == "lasso1se":
                mse = m.mse_path_.mean(1); se = m.mse_path_.std(1) / np.sqrt(m.mse_path_.shape[1])
                a = m.alphas_[mse <= mse.min() + se[mse.argmin()]].max()
                from sklearn.linear_model import Lasso
                m = Lasso(alpha=a, max_iter=20000).fit(Z, y)
            keep = np.abs(m.coef_) > 1e-8
        elif self.method == "pvalue":
            n, p = Z.shape; A = np.c_[np.ones(n), Z]
            beta, *_ = np.linalg.lstsq(A, y, rcond=None); res = y - A @ beta
            s2 = res @ res / (n - p - 1); se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * s2)
            pv = 2 * (1 - stats.t.cdf(np.abs(beta / se), n - p - 1)); keep = pv[1:] <= 0.05
        elif self.method == "forest":
            rf = RandomForestRegressor(200, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=SEED).fit(Z, y)
            keep = rf.feature_importances_ >= rf.feature_importances_.mean()
        self.cols_ = [c for c, k in zip(cols, keep) if k]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.cols_]


METHODS = {"none": "Keep all (current Q1 set)", "lasso": "Lasso: drop zero coefficients", "lasso1se": "Lasso 1-SE rule (stricter)",
           "pvalue": "OLS p-value > 0.05", "forest": "Random forest: below-average importance"}


def main():
    X, y, _, _ = data.q1_frame()
    Xd, Xc, yd, yc = train_test_split(X, y, test_size=0.2, random_state=SEED)
    Xd = Xd.reset_index(drop=True)
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(Xd))
    F = LaunchFeatures("fe").transform(Xd); names = list(F.columns); print(len(names), "starting columns")

    # ---- which columns does each method drop? (selection fitted on all development players; plus stability across folds)
    kept, stab = {}, {}
    for m in METHODS:
        kept[m] = Select(m).fit(F, yd).cols_
        cnt = pd.Series(0, index=names)
        for tr, _ in folds:
            cnt[Select(m).fit(F.iloc[tr], yd[tr]).cols_] += 1
        stab[m] = cnt
        print(f"{m:9s} keeps {len(kept[m])}/{len(names)}; dropped: {[c for c in names if c not in kept[m]]}", flush=True)
    st = pd.DataFrame(stab); st["column"] = st.index
    rows = [{"column": c, **{m: int(stab[m][c]) for m in METHODS}} for c in names]
    pd.DataFrame(rows).to_csv(RESULTS / "q2_selection_kept_in_folds.csv", index=False)

    # ---- direct test of pigeons_startled
    Z = StandardScaler().fit_transform(F); j = names.index("pigeons_startled")
    r_alone = float(np.corrcoef(F.pigeons_startled, yd)[0, 1])
    n, p = Z.shape; A = np.c_[np.ones(n), Z]; beta, *_ = np.linalg.lstsq(A, yd, rcond=None); res = yd - A @ beta
    s2 = res @ res / (n - p - 1); se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * s2)
    pv = 2 * (1 - stats.t.cdf(np.abs(beta / se), n - p - 1))
    lasso = LassoCV(alphas=np.logspace(-2, 1, 30), cv=5, random_state=SEED, max_iter=20000).fit(Z, yd)
    base = make_pipeline(Select("none"), StandardScaler(), LinearRegression()); nop = make_pipeline(Select("drop", ("pigeons_startled",)), StandardScaler(), LinearRegression())
    def cv(mk):
        pr = np.zeros(len(yd))
        for tr, va in folds: pr[va] = clone(mk).fit(F.iloc[tr], yd[tr]).predict(F.iloc[va])
        return rmse(yd, pr)
    peek = {"corr_with_score_alone": r_alone, "ols_p_value_given_others": float(pv[j + 1]), "ols_coef_points_per_sd": float(beta[j + 1]),
            "lasso_coef": float(lasso.coef_[j]), "cv_rmse_with": cv(base), "cv_rmse_without": cv(nop)}
    json.dump(peek, open(RESULTS / "q2_pigeons_check.json", "w"), indent=2); print("pigeons:", peek)

    # ---- refit models on kept columns (selection inside each fold), same folds + locked check
    out = []
    for m, lab in METHODS.items():
        for ln, lm in learners().items():
            pipe = make_pipeline(Select(m), StandardScaler(), lm)
            pr = np.zeros(len(yd)); fr = []; nk = []
            for tr, va in folds:
                mm = clone(pipe).fit(F.iloc[tr], yd[tr]); pr[va] = mm.predict(F.iloc[va]); fr.append(rmse(yd[va], pr[va])); nk.append(len(mm[0].cols_))
            Fc = LaunchFeatures("fe").transform(Xc)
            full = clone(pipe).fit(F, yd)
            out.append({"selection": lab, "model": ln, "cv_rmse": rmse(yd, pr), "fold_sd": float(np.std(fr)), "locked_check_rmse": rmse(yc, full.predict(Fc)), "avg_columns_kept": float(np.mean(nk))})
            print(f"{lab:42s} {ln:10s} CV={out[-1]['cv_rmse']:.2f} locked={out[-1]['locked_check_rmse']:.2f} kept~{np.mean(nk):.0f}", flush=True)
    R = pd.DataFrame(out); R.to_csv(RESULTS / "q2_selection_results.csv", index=False)

    # ---- chart: which columns survive each method (how many of 5 folds kept them)
    order = list(pd.DataFrame(stab).sum(1).sort_values().index)
    S = pd.DataFrame(stab).loc[order, list(METHODS)]
    f, ax = plt.subplots(figsize=(8.5, 12)); im = ax.imshow(S.values, cmap="Blues", vmin=0, vmax=5, aspect="auto")
    ax.set_xticks(range(len(METHODS))); ax.set_xticklabels([METHODS[m].replace(": ", ":\n") for m in METHODS], fontsize=8); ax.xaxis.tick_top()
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8)
    for i in range(S.shape[0]):
        for k in range(S.shape[1]): ax.text(k, i, int(S.values[i, k]), ha="center", va="center", fontsize=7, color="white" if S.values[i, k] > 2.5 else "#555")
    ax.set_title("Which columns each method keeps\n(number = folds out of 5 that kept the column; 0 = always dropped)", pad=40, fontsize=11)
    plt.tight_layout(); plt.savefig(FIGS / "q2_selection_kept.png", dpi=120); plt.close()
    P = R.pivot_table(index="selection", columns="model", values="cv_rmse", sort=False); P["columns kept"] = R.groupby("selection", sort=False).avg_columns_kept.first()
    P.round(2).to_csv(RESULTS / "q2_selection_table.csv"); print(P.round(2))


if __name__ == "__main__":
    main()
