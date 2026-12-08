"""Q2 (v2): importance of NAMED GROUPS of overlapping columns, with stability.

Why groups: many of the 40 measures say the same thing (r > 0.9), so single-column importance is unstable (credit swaps between
twins). We put all 40 measures into 10 plain-language groups and ask three questions of each group:
  (a) Shuffle test: shuffle the whole group together on held-out players; how many RMSE points does the error rise?
  (b) Drop test:   retrain WITHOUT the group; how much worse is CV RMSE?
  (c) Alone test:  retrain with ONLY the group; how good is it by itself?
Stability: repeat (a) on 30 bootstrap resamples (train on drawn players, test on never-drawn players).
Model: Ridge on log-transformed originals (no ratios), same as the Q2 ranking. Everything fitted on training players only.
Run: python -m src.q2_group_importance
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from .config import SEED, RESULTS, FIGS, N_SPLITS
from .features import LaunchFeatures
from .q1_regression import rmse, ALPHAS

GROUPS = {
    "Tutorial score": ["tutorial_score"],
    "Tenure (days since signup)": ["days_since_signup"],
    "Play volume": ["hours_played", "riding_hours", "distance_km", "odometer_miles", "spokes_earned", "activities_completed", "challenges_attempted", "weekend_hours"],
    "Play regularity": ["active_days", "sessions", "longest_streak", "mean_gap_days"],
    "Session length": ["mean_session_min", "sd_session_min", "longest_session_min"],
    "Failures and crashes": ["challenges_failed", "crashes"],
    "Competitive and social": ["competitive_hours", "races_entered", "coop_hours", "group_rides", "interactions", "unique_contacts"],
    "Variety and practice": ["activity_types", "districts_visited", "route_replays", "practice_drills"],
    "Money (receipts, spokes, items)": ["usd_spent", "spokes_spent", "upgrades_bought", "cosmetics_bought", "bikes_owned"],
    "Quirky extras (pigeons, bells, photos...)": ["night_hours", "bell_rings", "photos_taken", "radio_minutes", "outfit_changes", "pigeons_startled"],
}
assert sum(len(v) for v in GROUPS.values()) == 40


def model():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))  # input is already log-transformed (stateless step)


def shuffle_importance(m, Lv, yv, rng, reps=3):
    base = rmse(yv, m.predict(Lv)); out = {}
    for g, cols in GROUPS.items():
        d = []
        for _ in range(reps):
            Ls = Lv.copy(); perm = rng.permutation(len(Ls)); Ls[cols] = Lv[cols].values[perm]
            d.append(rmse(yv, m.predict(Ls)) - base)
        out[g] = float(np.mean(d))
    return out


def main():
    X, y, _, _ = data.q1_frame()
    Xd, Xc, yd, yc = train_test_split(X, y, test_size=0.2, random_state=SEED)
    L = LaunchFeatures("log").transform(Xd.reset_index(drop=True))  # log1p has no fitted numbers, so no leakage
    rng = np.random.default_rng(SEED)
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(L))

    # (a) shuffle test across the 5 CV folds (importance measured on the held-out fold)
    imp = {g: [] for g in GROUPS}
    for tr, va in folds:
        m = clone(model()).fit(L.iloc[tr], yd[tr])
        for g, v in shuffle_importance(m, L.iloc[va], yd[va], rng).items(): imp[g].append(v)

    def cv(cols):  # (b)/(c): retrain with only these columns
        p = np.zeros(len(yd))
        for tr, va in folds:
            p[va] = clone(model()).fit(L.iloc[tr][cols], yd[tr]).predict(L.iloc[va][cols])
        return rmse(yd, p)
    allc = list(L.columns); full = cv(allc); rows = []
    for g, cols in GROUPS.items():
        rows.append({"group": g, "n_columns": len(cols), "shuffle_importance": float(np.mean(imp[g])), "shuffle_sd_over_folds": float(np.std(imp[g])),
                     "drop_group_cv_rmse": cv([c for c in allc if c not in cols]), "only_group_cv_rmse": cv(cols), "all_40_cv_rmse": full})
        print(rows[-1], flush=True)
    # stability: 30 bootstraps, shuffle importance on the never-drawn players
    B = []
    for b in range(30):
        idx = rng.integers(0, len(yd), len(yd)); oob = np.setdiff1d(np.arange(len(yd)), idx)
        m = clone(model()).fit(L.iloc[idx], yd[idx]); B.append(shuffle_importance(m, L.iloc[oob], yd[oob], rng, reps=2))
    Bd = pd.DataFrame(B)
    rank = Bd.rank(axis=1, ascending=False)
    R = pd.DataFrame(rows).set_index("group")
    R["boot_median"] = Bd.median(); R["boot_p05"] = Bd.quantile(.05); R["boot_p95"] = Bd.quantile(.95)
    R["top3_share"] = (rank <= 3).mean(); R["median_rank"] = rank.median()
    R["drop_vs_all40"] = R.drop_group_cv_rmse - R.all_40_cv_rmse
    R = R.sort_values("shuffle_importance", ascending=False); R.to_csv(RESULTS / "q2_group_importance_v2.csv"); print(R.round(2).to_string())

    f, a = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.5, 1]})
    Rr = R[::-1]
    a[0].barh(Rr.index, Rr.shuffle_importance, color="#4C78A8"); a[0].errorbar(Rr.boot_median, range(len(Rr)), xerr=[Rr.boot_median - Rr.boot_p05, Rr.boot_p95 - Rr.boot_median], fmt="o", color="#F58518", capsize=3)
    a[0].set_xlabel("RMSE points added when the group is shuffled"); a[0].set_title("How much the model needs each group\n(bar = held-out test; orange = range over 30 resamples)")
    for i, (v, t) in enumerate(zip(Rr.shuffle_importance, Rr.top3_share)): a[0].text(max(v, Rr.boot_p95.iloc[i]) + 1, i - 0.3, f"top-3 in {t*100:.0f}%", fontsize=8, color="#555")
    a[1].barh(Rr.index, Rr.drop_vs_all40, color="#E45756"); a[1].set_yticks([]); a[1].set_xlabel("RMSE points added if group is removed"); a[1].set_title("Is anything lost if we drop the group?")
    plt.tight_layout(); plt.savefig(FIGS / "q2_group_importance_v2.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
