"""Figures for Q1 and Q2 (run after q1_regression, q1_improve, q2_importance)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import lasso_path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from . import data
from .config import RESULTS, FIGS, SEED
from .features import LaunchFeatures

BLUE, ORG = "#2a6f97", "#e07a1f"


def q1_plots():
    t = pd.read_csv(RESULTS / "q1_rmse_table.csv"); o = np.load(RESULTS / "q1_oof_predictions.npz")
    best = pd.read_csv(RESULTS / "q1_rmse_table.csv").sort_values("cv_rmse").iloc[0].model.replace(" ", "_")
    y = o["y"]; p = o[best]
    # 1. CV RMSE by model with error bars (SD across the 5 folds)
    fig, ax = plt.subplots(figsize=(7, 4.2)); tt = t.iloc[::-1]
    ax.barh(tt.model, tt.cv_rmse, xerr=tt.fold_sd, color=[ORG if m.startswith("Mean") else BLUE for m in tt.model], capsize=3)
    for i, v in enumerate(tt.cv_rmse): ax.text(v + 2, i, f"{v:.1f}", va="center", fontsize=8)
    ax.set(xlabel="CV RMSE (points); bars = SD across 5 folds", title="Q1: out-of-sample RMSE by model"); fig.tight_layout(); fig.savefig(FIGS / "q1_rmse_by_model.png", dpi=130)
    # 2. predicted vs actual
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].scatter(p, y, s=3, alpha=.3, color=BLUE); lim = [0, 1000]; ax[0].plot(lim, lim, "k--"); ax[0].set(xlabel="Predicted (out-of-fold)", ylabel="Actual", title="Predicted vs actual")
    res = y - p; ax[1].scatter(p, res, s=3, alpha=.3, color=BLUE); ax[1].axhline(0, color="k", ls="--"); ax[1].set(xlabel="Predicted", ylabel="Residual (actual - predicted)", title=f"Residuals (SD {res.std():.1f})")
    fig.tight_layout(); fig.savefig(FIGS / "q1_pred_vs_actual_residuals.png", dpi=130)
    # 3. residual histogram
    fig, ax = plt.subplots(figsize=(5, 3.6)); ax.hist(res, bins=50, color=BLUE); ax.set(xlabel="Residual", title="Residual distribution"); fig.tight_layout(); fig.savefig(FIGS / "q1_residual_hist.png", dpi=130)
    # 4. Lasso path and coefficients on the development set
    X, yy, _, _ = data.q1_frame(); Xd, _, yd, _ = train_test_split(X, y if False else yy, test_size=0.2, random_state=SEED)
    F = LaunchFeatures("fe").transform(Xd); Z = StandardScaler().fit_transform(F)
    alphas, coefs, _ = lasso_path(Z, yd - yd.mean(), alphas=np.logspace(-2, 2, 60))
    from sklearn.linear_model import LassoCV
    best_alpha = LassoCV(alphas=np.logspace(-3, 1, 30), cv=5, random_state=SEED, max_iter=20000).fit(Z, yd).alpha_
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for c in coefs: ax[0].plot(alphas, c, lw=.8)
    ax[0].set_xscale("log"); ax[0].axvline(best_alpha, color="k", ls="--"); ax[0].set(xlabel="alpha (penalty strength)", ylabel="coefficient (standardized)", title=f"Lasso path; dashed = chosen alpha {best_alpha:.2f}")
    from sklearn.linear_model import Lasso
    co = pd.Series(Lasso(alpha=best_alpha, max_iter=20000).fit(Z, yd).coef_, index=F.columns); co = co[co != 0].sort_values(key=abs).tail(15)
    ax[1].barh(co.index, co.values, color=[BLUE if v > 0 else ORG for v in co.values]); ax[1].set(xlabel="coefficient (points per 1 SD)", title="Largest non-zero Lasso coefficients")
    fig.tight_layout(); fig.savefig(FIGS / "q1_lasso_path_coefs.png", dpi=130)
    # 5. improvements
    im = pd.read_csv(RESULTS / "q1_improvements.csv"); fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(im.experiment[::-1], im.cv_rmse[::-1], color=BLUE)
    ax.set_xlim(78, im.cv_rmse.max() + 1); ax.set(xlabel="CV RMSE", title="Q1: improvement experiments"); ax.tick_params(axis="y", labelsize=7); fig.tight_layout(); fig.savefig(FIGS / "q1_improvements.png", dpi=130)


def q2_plots():
    r = pd.read_csv(RESULTS / "q2_ranking.csv", index_col=0); b = pd.read_csv(RESULTS / "q2_bootstrap_importance.csv")
    top = r.index[:12]; lo = b[top].quantile(.05); hi = b[top].quantile(.95); med = b[top].median()
    fig, ax = plt.subplots(figsize=(7.5, 5)); y = np.arange(len(top))[::-1]
    ax.barh(y, r.loc[top, "perm_importance_rmse_pts"], color=BLUE, alpha=.8, label="held-out CV importance")
    ax.errorbar(med, y, xerr=[(med - lo).clip(lower=0), (hi - med).clip(lower=0)], fmt="o", color=ORG, capsize=3, label="bootstrap median, 5-95% range")
    ax.set_yticks(y); ax.set_yticklabels(top); ax.set(xlabel="RMSE increase when shuffled (points)", title="Q2: permutation importance with bootstrap range"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIGS / "q2_importance_bootstrap.png", dpi=130)
    fig, ax = plt.subplots(figsize=(6.5, 3.6)); t = r.head(12); ax.barh(t.index[::-1], t.top5_freq[::-1], color=BLUE); ax.set(xlabel="share of 30 bootstrap resamples in top 5", title="Q2: ranking stability"); fig.tight_layout(); fig.savefig(FIGS / "q2_top5_stability.png", dpi=130)


if __name__ == "__main__":
    q1_plots(); q2_plots(); print("figures written to", FIGS)
