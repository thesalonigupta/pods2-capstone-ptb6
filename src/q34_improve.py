"""Q3/Q4 improvement experiments on the same train/validation split as q34_classification."""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from . import data
from .config import SEED, RESULTS
from .q34_classification import SignedLog


def main(task):
    lab, _, feats = data.class_frame(task)
    y = lab[task].astype(int).values
    metric = roc_auc_score if task == "churn" else average_precision_score
    scoring = "roc_auc" if task == "churn" else "average_precision"
    idx_tr, idx_va = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=SEED)
    cv = StratifiedKFold(4, shuffle=True, random_state=SEED)
    launch = [c for c in data.players().columns if c in feats]
    wk_all = [c for c in feats if c not in launch]
    recency = [c for c in wk_all if any(s in c for s in ("_wk8", "_last2", "_trend", "inactive", "zero_wk8", "weeks_since", "_std"))]
    sets = {"launch measures only": launch,
            "weekly totals/halves (no recency/trend)": launch + [c for c in wk_all if c not in recency],
            "all features (reference)": feats}

    def fit_hgb(cols, big=False):
        grid = {"learning_rate": [0.03, 0.06], "max_leaf_nodes": [4, 8], "max_iter": [150, 300], "l2_regularization": [1.0]}
        if big: grid = {"learning_rate": [0.02], "max_leaf_nodes": [4, 6], "max_iter": [400, 800], "l2_regularization": [1.0, 10.0], "min_samples_leaf": [20, 60]}
        g = GridSearchCV(HistGradientBoostingClassifier(random_state=SEED), grid, cv=cv, scoring=scoring, n_jobs=-1)
        g.fit(lab.iloc[idx_tr][cols], y[idx_tr]); return g, g.predict_proba(lab.iloc[idx_va][cols])[:, 1]

    def fit_lr(cols):
        g = GridSearchCV(make_pipeline(SignedLog(), StandardScaler(), LogisticRegression(max_iter=3000)),
                         {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 1]}, cv=cv, scoring=scoring, n_jobs=-1)
        g.fit(lab.iloc[idx_tr][cols], y[idx_tr]); return g, g.predict_proba(lab.iloc[idx_va][cols])[:, 1]

    rows = []
    for nm, cols in sets.items():
        for mn, f in (("Logistic", fit_lr), ("Boosting", fit_hgb)):
            _, s = f(cols); rows.append((f"Idea A feature set: {nm} | {mn}", metric(y[idx_va], s)))
            print(rows[-1], flush=True)
    _, s_lr = fit_lr(feats); _, s_gb = fit_hgb(feats)
    rk = lambda s: rankdata(s) / len(s)
    for w in (0.3, 0.5, 0.7):
        rows.append((f"Idea B rank-blend {w:.1f}*Logistic + {1-w:.1f}*Boosting", metric(y[idx_va], w * rk(s_lr) + (1 - w) * rk(s_gb))))
    _, s_big = fit_hgb(feats, big=True); rows.append(("Idea C: larger/slower boosting search (lr .02, up to 800 trees)", metric(y[idx_va], s_big)))
    df = pd.DataFrame(rows, columns=["experiment", "val_" + ("roc_auc" if task == "churn" else "ap")])
    df.to_csv(RESULTS / f"{task}_improvements.csv", index=False); print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
