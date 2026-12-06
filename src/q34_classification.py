"""Q3 (churn, ROC AUC) and Q4 (monetization among eligible players, average precision).

Fixed stratified validation split (same players for every model). Tuning uses CV INSIDE the training players only.
Weekly rows are collapsed to one row per player first, so a player's weeks can never straddle train/validation.
Usage:  python -m src.q34_classification churn|monetization
"""
import json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from . import data
from .config import SEED, RESULTS, FIGS


class SignedLog(BaseEstimator, TransformerMixin):
    """sign(x)*log1p(|x|): tames heavy right tails; no fitted state, so leakage-free."""
    def fit(self, X, y=None): return self
    def transform(self, X): X = np.asarray(X, float); return np.sign(X) * np.log1p(np.abs(X))


def candidates(task):
    cv = StratifiedKFold(4, shuffle=True, random_state=SEED)
    scoring = "roc_auc" if task == "churn" else "average_precision"
    gs = lambda est, grid: GridSearchCV(est, grid, cv=cv, scoring=scoring, n_jobs=-1)
    return {
        "Logistic (L2)": gs(make_pipeline(SignedLog(), StandardScaler(), LogisticRegression(max_iter=3000)),
                            {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 1]}),
        "Linear SVM": gs(make_pipeline(SignedLog(), StandardScaler(), LinearSVC(max_iter=20000, random_state=SEED)),
                         {"linearsvc__C": [0.0003, 0.001, 0.003, 0.01, 0.1]}),
        "Random forest": gs(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
                            {"max_features": ["sqrt", 0.3], "min_samples_leaf": [5, 20]}),
        "Boosting (HistGB)": gs(HistGradientBoostingClassifier(random_state=SEED),
                                {"learning_rate": [0.03, 0.06], "max_leaf_nodes": [4, 8], "max_iter": [150, 300],
                                 "l2_regularization": [1.0]}),
    }


def score(m, X):
    return m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]


def run(task):
    lab, test, feats = data.class_frame(task)
    y = lab[task].astype(int).values; X = lab[feats]
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    prev = yva.mean(); rows = []; fitted = {}; sc = {}
    rng = np.random.default_rng(SEED)
    for name, m in candidates(task).items():
        m.fit(Xtr, ytr); s = score(m, Xva); fitted[name] = m; sc[name] = s
        # bootstrap 95% CI on the validation metric
        boots = []
        for _ in range(200):
            i = rng.integers(0, len(yva), len(yva))
            boots.append((roc_auc_score if task == "churn" else average_precision_score)(yva[i], s[i]))
        rows.append({"model": name, "val_roc_auc": roc_auc_score(yva, s), "val_ap": average_precision_score(yva, s),
                     "primary_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                     "best_params": {k.split("__")[-1]: v for k, v in m.best_params_.items()}, "cv_best": m.best_score_})
        print(f"{task:12s}{name:20s} AUC={rows[-1]['val_roc_auc']:.4f} AP={rows[-1]['val_ap']:.4f}", flush=True)
    res = pd.DataFrame(rows); res["val_prevalence"] = prev; res["n_train"] = len(ytr); res["n_val"] = len(yva)
    res.to_csv(RESULTS / f"{task}_model_comparison.csv", index=False)
    primary = "val_roc_auc" if task == "churn" else "val_ap"
    best = res.loc[res[primary].idxmax(), "model"]
    # --- recommended contact cutoff: chosen on TRAINING out-of-fold scores (maximise F1), reported on validation
    bm = fitted[best].best_estimator_
    oof = cross_val_predict(bm, Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                            method="decision_function" if hasattr(bm, "decision_function") else "predict_proba")
    if oof.ndim == 2: oof = oof[:, 1]
    p, r, t = precision_recall_curve(ytr, oof); f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    cut = float(t[f1.argmax()]); sv = sc[best]; flag = sv >= cut
    tp = (flag & (yva == 1)).sum()
    cutoff = {"task": task, "best_model": best, "cutoff_score": cut, "contact_share": float(flag.mean()),
              "val_precision": float(tp / max(flag.sum(), 1)), "val_recall": float(tp / yva.sum()), "val_prevalence": float(prev)}
    # top-k table on validation to show the tradeoff
    order = np.argsort(-sv); tk = []
    for k in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
        n = int(k * len(sv)); top = yva[order[:n]]
        tk.append({"contact_top_share": k, "precision": float(top.mean()), "recall": float(top.sum() / yva.sum()),
                   "lift": float(top.mean() / prev)})
    pd.DataFrame(tk).to_csv(RESULTS / f"{task}_topk_tradeoff.csv", index=False)
    json.dump(cutoff, open(RESULTS / f"{task}_cutoff.json", "w"), indent=2)
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for n, s in sc.items():
        f, t_, _ = roc_curve(yva, s); ax[0].plot(f, t_, label=n)
        pp, rr, _ = precision_recall_curve(yva, s); ax[1].plot(rr, pp, label=n)
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set(xlabel="FPR", ylabel="TPR", title=f"{task}: ROC (validation)")
    ax[1].axhline(prev, color="k", ls="--"); ax[1].set(xlabel="Recall", ylabel="Precision", title=f"{task}: PR (validation)")
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(FIGS / f"{task}_curves.png", dpi=130)
    # --- refit best on ALL labelled players, score the unlabeled test players
    final = candidates(task)[best].fit(X, y)
    pd.DataFrame({"player_id": test["player_id"], "score": score(final, test[feats])}).to_csv(
        RESULTS / f"{task}_test_scores.csv", index=False)
    print(res[["model", "val_roc_auc", "val_ap"]].round(4).to_string(index=False)); print(cutoff); print(pd.DataFrame(tk).round(3))
    return res, sc, yva, Xtr, ytr, Xva, fitted, feats


if __name__ == "__main__":
    run(sys.argv[1])
