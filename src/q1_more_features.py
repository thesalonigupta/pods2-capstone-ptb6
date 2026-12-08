"""Q1 feature-engineering experiments, models unchanged (OLS, Ridge, Lasso, ElasticNet):
  1. Ratio ablation: add each ratio alone to the logged columns, and remove each ratio from the full set.
  3. Clipping: cut each column at its 1st/99th (or 2.5th/97.5th) percentile, computed on the training fold only.
  5. Interactions among columns picked by Lasso (picked inside each training fold) -- pairs and squares.
Same locked 20% and 5 folds as Q1. Run: python -m src.q1_more_features
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from . import data
from .config import SEED, RESULTS, FIGS, N_SPLITS
from .features import LaunchFeatures
from .q1_regression import rmse
from .q2_feature_selection import Select, learners

RATIOS = ["r_hours_per_active_day", "r_sessions_per_active_day", "r_active_share", "r_fail_rate", "r_riding_share",
          "r_competitive_share", "r_spokes_spend_rate", "r_attempts_per_hour", "r_crash_rate", "paid_any"]


class Cols(BaseEstimator, TransformerMixin):
    def __init__(self, drop=()):
        self.drop = drop

    def fit(self, X, y=None): return self

    def transform(self, X): return X.drop(columns=list(self.drop))


class Clip(BaseEstimator, TransformerMixin):
    """Winsorize: limits learned from the training fold only."""

    def __init__(self, q=0.01):
        self.q = q

    def fit(self, X, y=None):
        self.lo_, self.hi_ = X.quantile(self.q), X.quantile(1 - self.q); return self

    def transform(self, X):
        out = X.clip(self.lo_, self.hi_, axis=1)
        if "paid_any" in out: out["paid_any"] = X["paid_any"]
        return out


def evaluate(name, group, make, Xd, yd, folds, Xc, yc, store):
    base_fold = None
    for ln, lm in learners().items():
        pipe = make(lm)
        pr = np.zeros(len(yd)); fr = []
        for tr, va in folds:
            pr[va] = clone(pipe).fit(Xd.iloc[tr], yd[tr]).predict(Xd.iloc[va]); fr.append(rmse(yd[va], pr[va]))
        chk = rmse(yc, clone(pipe).fit(Xd, yd).predict(Xc))
        store.append({"group": group, "experiment": name, "model": ln, "cv_rmse": rmse(yd, pr), "fold_sd": float(np.std(fr)), "locked_check_rmse": chk, "fold_rmse": fr})
        print(f"{name:46s} {ln:10s} CV={store[-1]['cv_rmse']:.2f} locked={chk:.2f}", flush=True)


def main():
    X, y, _, _ = data.q1_frame()
    Xd, Xc, yd, yc = train_test_split(X, y, test_size=0.2, random_state=SEED)
    Xd = Xd.reset_index(drop=True)
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(Xd))
    S = []
    fe = lambda: LaunchFeatures("fe")
    mk = lambda *steps: (lambda lm: make_pipeline(*steps(), StandardScaler(), lm))
    evaluate("Baseline: log + all 10 ratios", "base", lambda lm: make_pipeline(fe(), StandardScaler(), lm), Xd, yd, folds, Xc, yc, S)
    evaluate("Log only (no ratios)", "ratio", lambda lm: make_pipeline(fe(), Cols(RATIOS), StandardScaler(), lm), Xd, yd, folds, Xc, yc, S)
    for r in RATIOS:
        evaluate(f"1a. log + only {r}", "ratio_add", lambda lm, r=r: make_pipeline(fe(), Cols([x for x in RATIOS if x != r]), StandardScaler(), lm), Xd, yd, folds, Xc, yc, S)
    for r in RATIOS:
        evaluate(f"1b. all ratios except {r}", "ratio_drop", lambda lm, r=r: make_pipeline(fe(), Cols([r]), StandardScaler(), lm), Xd, yd, folds, Xc, yc, S)
    for q in (0.01, 0.025):
        evaluate(f"3. clip at {q*100:g}% / {100-q*100:g}%", "clip", lambda lm, q=q: make_pipeline(fe(), Clip(q), StandardScaler(), lm), Xd, yd, folds, Xc, yc, S)
    for m, lab in (("lasso", "Lasso-selected"), ("lasso1se", "Lasso 1-SE selected")):
        evaluate(f"5. interactions + squares of {lab} columns", "inter", lambda lm, m=m: make_pipeline(fe(), Select(m), PolynomialFeatures(2, include_bias=False), StandardScaler(), lm), Xd, yd, folds, Xc, yc, S)
        evaluate(f"5. {lab} columns only (no interactions)", "inter_ref", lambda lm, m=m: make_pipeline(fe(), Select(m), StandardScaler(), lm), Xd, yd, folds, Xc, yc, S)
    R = pd.DataFrame(S); R.drop(columns="fold_rmse").to_csv(RESULTS / "q1_more_features_results.csv", index=False)

    # paired fold-by-fold difference vs baseline (positive = worse than baseline), Lasso model
    b = np.array(R[(R.group == "base") & (R.model == "Lasso")].fold_rmse.iloc[0])
    rows = []
    for _, r in R[R.model == "Lasso"].iterrows():
        d = np.array(r.fold_rmse) - b
        rows.append({"experiment": r.experiment, "group": r.group, "mean_diff_vs_base": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d))})
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "q1_more_features_paired_diff.csv", index=False); print(D.round(3).to_string())

    # chart: ratio ablation (Lasso). change in error when the ratio is ADDED to log-only (left) / REMOVED from the full set (right)
    lg = R[(R.experiment == "Log only (no ratios)") & (R.model == "Lasso")].cv_rmse.iloc[0]
    bs = R[(R.group == "base") & (R.model == "Lasso")].cv_rmse.iloc[0]
    add = [R[(R.experiment == f"1a. log + only {r}") & (R.model == "Lasso")].cv_rmse.iloc[0] - lg for r in RATIOS]
    drp = [R[(R.experiment == f"1b. all ratios except {r}") & (R.model == "Lasso")].cv_rmse.iloc[0] - bs for r in RATIOS]
    f, a = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    a[0].barh(RATIOS, add, color=["#4C78A8" if v < 0 else "#E45756" for v in add]); a[0].set_title(f"Add ONE ratio to log-only ({lg:.2f})\nchange in RMSE (negative = helps)")
    a[1].barh(RATIOS, drp, color=["#E45756" if v < 0 else "#4C78A8" for v in drp]); a[1].set_title(f"Remove ONE ratio from the full set ({bs:.2f})\nchange in RMSE (positive = that ratio was helping)")
    for x in a: x.axvline(0, c="k", lw=.8); x.axvspan(-0.15, 0.15, color="#ddd", alpha=.5, zorder=0)
    a[0].invert_yaxis(); plt.suptitle("Which ratios matter? (grey band = about the size of random noise)", weight="bold"); plt.tight_layout(); plt.savefig(FIGS / "q1_ratio_ablation.png", dpi=120); plt.close()

    # summary table
    keep = ["Baseline: log + all 10 ratios", "3. clip at 1% / 99%", "3. clip at 2.5% / 97.5%", "5. Lasso-selected columns only (no interactions)", "5. interactions + squares of Lasso-selected columns",
            "5. Lasso 1-SE selected columns only (no interactions)", "5. interactions + squares of Lasso 1-SE selected columns"]
    T = R[R.experiment.isin(keep)].pivot_table(index="experiment", columns="model", values="cv_rmse", sort=False).reindex(keep).round(2)
    T2 = R[R.experiment.isin(keep)].pivot_table(index="experiment", columns="model", values="locked_check_rmse", sort=False).reindex(keep).round(2)
    T.to_csv(RESULTS / "q1_more_features_table.csv"); T2.to_csv(RESULTS / "q1_more_features_table_locked.csv"); print(T); print(T2)


if __name__ == "__main__":
    main()
