"""Q2 controls for the group importance test.
 A. Single-column shuffle for all 40 columns, then SUM and MEAN per group, compared with the joint group shuffle.
 B. Size-matched control: importance of 300 RANDOM groups of 5 columns (and of 8 columns), vs the money group (5) and play volume (8).
Same model, folds and seed as q2_group_importance. Run: python -m src.q2_group_controls
"""
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, train_test_split
from . import data
from .config import SEED, RESULTS, N_SPLITS
from .features import LaunchFeatures
from .q1_regression import rmse
from .q2_group_importance import GROUPS, model


def main():
    X, y, _, _ = data.q1_frame()
    Xd, _, yd, _ = train_test_split(X, y, test_size=0.2, random_state=SEED)
    L = LaunchFeatures("log").transform(Xd.reset_index(drop=True)); rng = np.random.default_rng(SEED)
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(L)); cols = list(L.columns)
    fitted = [(clone(model()).fit(L.iloc[tr], yd[tr]), L.iloc[va], yd[va]) for tr, va in folds]

    def joint(group, reps=2):
        out = []
        for m, Lv, yv in fitted:
            base = rmse(yv, m.predict(Lv)); d = []
            for _ in range(reps):
                Ls = Lv.copy(); Ls[group] = Lv[group].values[rng.permutation(len(Lv))]; d.append(rmse(yv, m.predict(Ls)) - base)
            out.append(np.mean(d))
        return float(np.mean(out))

    single = {c: joint([c]) for c in cols}
    rows = []
    for g, gc in GROUPS.items():
        s = [single[c] for c in gc]
        rows.append({"group": g, "n": len(gc), "joint_shuffle": joint(gc), "sum_of_single": float(np.sum(s)), "mean_of_single": float(np.mean(s)), "best_single": max(s), "best_single_col": gc[int(np.argmax(s))]})
    A = pd.DataFrame(rows).sort_values("joint_shuffle", ascending=False); A.to_csv(RESULTS / "q2_control_single_vs_joint.csv", index=False); print(A.round(2).to_string())

    out = []
    for k in (5, 8):
        v = [joint(list(rng.choice(cols, k, replace=False)), reps=1) for _ in range(300)]
        out.append({"size": k, "median": np.median(v), "p10": np.percentile(v, 10), "p90": np.percentile(v, 90), "share_below_money_0.07": float(np.mean(np.array(v) <= 0.07)),
                    "share_below_volume_35": float(np.mean(np.array(v) <= 35.1))})
    B = pd.DataFrame(out); B.to_csv(RESULTS / "q2_control_random_groups.csv", index=False); print(B.round(2).to_string())
    # random groups drawn only from columns OUTSIDE tutorial_score and the volume group, size 5
    pool = [c for c in cols if c != "tutorial_score" and c not in GROUPS["Play volume"]]
    v = [joint(list(rng.choice(pool, 5, replace=False)), reps=1) for _ in range(300)]
    print("random 5 from non-volume, non-tutorial:", np.round([np.median(v), np.percentile(v, 10), np.percentile(v, 90)], 2), "share <= money:", np.mean(np.array(v) <= 0.07))
    pd.Series({"median": np.median(v), "p10": np.percentile(v, 10), "p90": np.percentile(v, 90), "share_le_0.07": float(np.mean(np.array(v) <= 0.07))}).to_csv(RESULTS / "q2_control_random_groups_nonvolume.csv")


if __name__ == "__main__":
    main()
