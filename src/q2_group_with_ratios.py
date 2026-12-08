"""Q2 check: does the group ranking change if the ratio features are in the model?
Model = Ridge on logs + 10 ratios (the Q1 feature set). To shuffle a group we scramble its ORIGINAL columns among held-out players
and then RECOMPUTE logs and ratios from the scrambled data, so every ratio matches the (shuffled) columns it is built from.
Compared with the logs-only ranking (q2_group_importance_v2.csv). Run: python -m src.q2_group_with_ratios
"""
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from . import data
from .config import SEED, RESULTS, N_SPLITS
from .features import LaunchFeatures
from .q1_regression import rmse, ALPHAS
from .q2_group_importance import GROUPS


def mdl():
    return make_pipeline(LaunchFeatures("fe"), StandardScaler(), RidgeCV(alphas=ALPHAS))


def imp(m, Xv, yv, rng, reps):
    base = rmse(yv, m.predict(Xv)); out = {}
    for g, cols in GROUPS.items():
        d = []
        for _ in range(reps):
            Xs = Xv.copy(); Xs[cols] = Xv[cols].values[rng.permutation(len(Xv))]; d.append(rmse(yv, m.predict(Xs)) - base)
        out[g] = float(np.mean(d))
    return out


def main():
    X, y, _, _ = data.q1_frame()
    Xd, _, yd, _ = train_test_split(X, y, test_size=0.2, random_state=SEED); Xd = Xd.reset_index(drop=True); rng = np.random.default_rng(SEED)
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(Xd))
    A = {g: [] for g in GROUPS}; cvp = np.zeros(len(yd))
    for tr, va in folds:
        m = clone(mdl()).fit(Xd.iloc[tr], yd[tr]); cvp[va] = m.predict(Xd.iloc[va])
        for g, v in imp(m, Xd.iloc[va], yd[va], rng, 3).items(): A[g].append(v)
    B = []
    for b in range(30):
        idx = rng.integers(0, len(yd), len(yd)); oob = np.setdiff1d(np.arange(len(yd)), idx)
        B.append(imp(clone(mdl()).fit(Xd.iloc[idx], yd[idx]), Xd.iloc[oob], yd[oob], rng, 2))
    Bd = pd.DataFrame(B); rk = Bd.rank(axis=1, ascending=False)
    new = pd.DataFrame({"with_ratios_shuffle": {g: np.mean(v) for g, v in A.items()}, "boot_p05": Bd.quantile(.05), "boot_p95": Bd.quantile(.95), "top3_share": (rk <= 3).mean()})
    old = pd.read_csv(RESULTS / "q2_group_importance_v2.csv").set_index("group")
    new["logs_only_shuffle"] = old.shuffle_importance; new["logs_only_top3"] = old.top3_share
    new = new.sort_values("with_ratios_shuffle", ascending=False); new.to_csv(RESULTS / "q2_group_importance_with_ratios.csv"); print(new.round(2).to_string())
    print("CV RMSE with ratios:", round(rmse(yd, cvp), 2))
    # how many 'impossible' players does shuffling only the failures group create?
    Xs = Xd.copy(); Xs[GROUPS["Failures and crashes"]] = Xd[GROUPS["Failures and crashes"]].values[rng.permutation(len(Xd))]
    print("share of players with failed > attempted after shuffling only the failures group:", float((Xs.challenges_failed > Xs.challenges_attempted).mean()))


if __name__ == "__main__":
    main()
