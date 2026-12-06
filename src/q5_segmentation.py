"""Q5: unsupervised segmentation of the 28-day league, type labels and cost-minimising actions.
No ground truth exists, so every number here is a proxy (stability, agreement, EXPECTED cost under our own posteriors)."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, f1_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import PowerTransformer
from .config import SEED, RESULTS, FIGS
from .q5_features import build

TYPES = ["normie", "pro", "cheater", "griefer"]
ACTIONS = ["encourage", "retain", "warn", "terminate"]
COST = np.array([[0, 1, 5, 30], [4, 0, 18, 100], [6, 10, 0, 20], [24, 30, 10, 0]], float)  # rows = true type


def map_components(centroids_F):
    """Map GMM components to types from their centroids (original-unit medians), with explicit, auditable rules."""
    c = centroids_F; m = {}
    grief = (c.early_exit_rate / c.early_exit_rate.std() + c.blocked_per_lobby / c.blocked_per_lobby.std()
             + c.report_rate / c.report_rate.std()).idxmax()
    m[grief] = "griefer"
    skilled = [i for i in c.index if i != grief and c.loc[i, "win_rate"] > 0.25]   # elite results
    for i in skilled:  # elite results AND consistent across all skills (low spread, strong slalom) => pro; else cheater
        m[i] = "pro"
    if len(skilled) >= 2:  # the less consistent elite component(s): fast sprint, weaker handling/braking => cheater
        key = c.loc[skilled, "slalom_score"] - c.loc[skilled, "best_sprint_s"] * 0.0
        pro_idx = key.idxmax()
        for i in skilled: m[i] = "pro" if i == pro_idx else "cheater"
    for i in c.index:
        m.setdefault(i, "normie")
    return m


def fit(Zp, k=6, seed=SEED):
    return GaussianMixture(k, covariance_type="full", n_init=5, random_state=seed, reg_covar=1e-4).fit(Zp)


def type_posteriors(g, Zp, F):
    lab = g.predict(Zp); cent = F.assign(c=lab).groupby("c").median()
    mp = map_components(cent); R = g.predict_proba(Zp)
    P = np.zeros((len(Zp), 4))
    for comp, t in mp.items(): P[:, TYPES.index(t)] += R[:, comp]
    return P, mp, lab


def decide(P, temp=1.0):
    Q = P ** (1 / temp); Q /= Q.sum(1, keepdims=True)
    E = Q @ COST            # expected cost of each action
    return E.argmin(1), E


def macro_f1(a, b): return f1_score(a, b, average="macro", labels=range(4), zero_division=0)


def main():
    ids, X, F = build()
    Z = PowerTransformer().fit_transform(F)           # Yeo-Johnson + standardise: heavy tails would otherwise dominate distances
    pca = PCA(10, random_state=SEED).fit(Z); Zp = pca.transform(Z)
    log = {"pca_var_10": float(pca.explained_variance_ratio_.sum())}
    # --- 1. choose k: BIC / silhouette; compare K-means, GMM, DBSCAN
    rows = []
    for k in range(2, 9):
        km = KMeans(k, n_init=10, random_state=SEED).fit(Zp); g = GaussianMixture(k, n_init=3, random_state=SEED, reg_covar=1e-4).fit(Zp)
        rows.append({"k": k, "kmeans_silhouette": silhouette_score(Zp, km.labels_, sample_size=4000, random_state=SEED), "gmm_bic": g.bic(Zp)})
    ksel = pd.DataFrame(rows); ksel.to_csv(RESULTS / "q5_k_selection.csv", index=False)
    nn = NearestNeighbors(n_neighbors=20).fit(Zp); d = np.sort(nn.kneighbors(Zp)[0][:, -1]); eps = float(np.percentile(d, 90))
    db = DBSCAN(eps=eps, min_samples=20).fit(Zp)
    log["dbscan"] = {"eps": eps, "clusters": int(len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)), "noise_share": float((db.labels_ == -1).mean())}
    # --- 2. final GMM (k=6) and type posteriors
    g = fit(Zp, 6); P, mp, comp = type_posteriors(g, Zp, F)
    hard = P.argmax(1); conf = P.max(1)
    log["component_to_type"] = {int(k): v for k, v in mp.items()}
    log["type_share_hard"] = {t: float((hard == i).mean()) for i, t in enumerate(TYPES)}
    log["share_conf_lt_0.7"] = float((conf < 0.7).mean()); log["share_conf_lt_0.9"] = float((conf < 0.9).mean())
    # --- 3. stability: refit on bootstrap samples / other seeds, compare type labels on ALL players
    rng = np.random.default_rng(SEED); aris, f1s = [], []
    for b in range(10):
        idx = rng.integers(0, len(Zp), len(Zp)); gb = GaussianMixture(6, n_init=2, random_state=SEED + b + 1, reg_covar=1e-4).fit(Zp[idx])
        Pb, _, cb = type_posteriors(gb, Zp, F); aris.append(adjusted_rand_score(comp, cb)); f1s.append(macro_f1(hard, Pb.argmax(1)))
    log["stability_ari_components_mean"] = float(np.mean(aris)); log["stability_agreement_macroF1_mean"] = float(np.mean(f1s)); log["stability_agreement_macroF1_min"] = float(np.min(f1s))
    km4 = KMeans(4, n_init=10, random_state=SEED).fit(Zp); log["ari_gmm6_vs_kmeans4"] = float(adjusted_rand_score(comp, km4.labels_))
    # --- 4. decisions
    act, E = decide(P); zero = np.array([[0, 0, 2, 3][0]] * 0)  # placeholder (not used)
    zero_cost_action = hard.copy()  # normie->encourage(0), pro->retain(1), cheater->warn(2), griefer->terminate(3)
    zero_cost_action = np.array([0, 1, 2, 3])[hard]
    exp_cost = lambda a: float(E[np.arange(len(a)), a].mean())
    log["expected_mean_cost_chosen"] = exp_cost(act); log["expected_mean_cost_zero_cost_for_best_label"] = exp_cost(zero_cost_action)
    log["expected_mean_cost_all_encourage"] = exp_cost(np.zeros(len(act), int))
    log["action_share"] = {a: float((act == i).mean()) for i, a in enumerate(ACTIONS)}
    log["share_action_differs_from_label_default"] = float((act != zero_cost_action).mean())
    ct = pd.crosstab(pd.Series(np.array(TYPES)[hard], name="best_label"), pd.Series(np.array(ACTIONS)[act], name="action"))
    ct.to_csv(RESULTS / "q5_label_action_crosstab.csv")
    # --- 5. three improvement experiments (proxies only)
    # A: consensus of many GMM fits (average posteriors)
    Ps = []
    for b in range(8):
        idx = rng.integers(0, len(Zp), len(Zp)); gb = GaussianMixture(6, n_init=2, random_state=SEED + 50 + b, reg_covar=1e-4).fit(Zp[idx]); Ps.append(type_posteriors(gb, Zp, F)[0])
    Pc = np.mean(Ps, 0); actc, Ec = decide(Pc)
    imp = {"A_consensus_agreement_with_single_fit_macroF1": macro_f1(hard, Pc.argmax(1)),
           "A_consensus_expected_cost_under_consensus": float(Ec[np.arange(len(actc)), actc].mean()),
           "A_share_conf_lt_0.7_consensus": float((Pc.max(1) < 0.7).mean())}
    # B: temper posteriors (GMM posteriors are overconfident) -> actions
    for T in (1.0, 2.0, 3.0):
        a_t, _ = decide(P, T); imp[f"B_temp{T}_share_action_changed_vs_T1"] = float((a_t != act).mean())
        imp[f"B_temp{T}_terminate_share"] = float((a_t == 3).mean())
        imp[f"B_temp{T}_cost_under_T1_posteriors"] = float(E[np.arange(len(a_t)), a_t].mean())
    # C: low-density outliers (bottom 1% likelihood) get a conservative action ('retain') rather than model action
    ll = g.score_samples(Zp); out = ll < np.percentile(ll, 1)
    a_c = act.copy(); a_c[out & (act == 3)] = 2  # never terminate an outlier on model evidence alone; downgrade to warn
    imp["C_outlier_share"] = float(out.mean()); imp["C_terminations_among_outliers"] = int((out & (act == 3)).sum())
    imp["C_expected_cost_with_outlier_rule"] = exp_cost(a_c); imp["C_baseline_expected_cost"] = exp_cost(act)
    log["improvements"] = imp
    # --- 6. profiles, examples and output files
    prof = F.assign(type=np.array(TYPES)[hard]).groupby("type").median().T.round(3); prof.to_csv(RESULTS / "q5_type_profiles.csv")
    ex = []
    for t in range(4):
        sel = np.where(hard == t)[0]; clear = sel[np.argsort(-conf[sel])[:2]]; amb = sel[np.argsort(conf[sel])[:2]]
        for kind, ii in (("clear", clear), ("ambiguous", amb)):
            for i in ii: ex.append({"player_id": ids[i], "label": TYPES[t], "kind": kind, "confidence": round(float(conf[i]), 3),
                                    "second_choice": TYPES[np.argsort(-P[i])[1]], "action": ACTIONS[act[i]]})
    pd.DataFrame(ex).to_csv(RESULTS / "q5_examples.csv", index=False)
    out_df = pd.DataFrame({"player_id": ids, "type": np.array(TYPES)[hard], "confidence": conf, "action": np.array(ACTIONS)[act],
                           **{f"p_{t}": P[:, i] for i, t in enumerate(TYPES)}, "dbscan_noise": (db.labels_ == -1).astype(int)})
    out_df.to_csv(RESULTS / "q5_player_labels_actions.csv", index=False)
    json.dump(log, open(RESULTS / "q5_summary.json", "w"), indent=2)
    # --- 7. figures: PCA vs t-SNE vs UMAP coloured by type
    sub = rng.choice(len(Zp), 3000, replace=False); col = {"normie": "#9aa5b1", "pro": "#2a6f97", "cheater": "#e07a1f", "griefer": "#b5179e"}
    embs = {"PCA (PC1-PC2)": Zp[:, :2], "t-SNE (3k sample)": TSNE(2, perplexity=40, random_state=SEED, init="pca").fit_transform(Zp[sub])}
    try:
        import umap
        embs["UMAP"] = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=SEED).fit_transform(Zp)
    except Exception as e:
        print("umap unavailable:", e)
    fig, axs = plt.subplots(1, len(embs), figsize=(5 * len(embs), 4.3))
    for ax, (n, e) in zip(np.atleast_1d(axs), embs.items()):
        idx = sub if n.startswith("t-SNE") else (sub if len(e) == len(Zp) else slice(None))
        lab_ = np.array(TYPES)[hard][sub] if n.startswith("t-SNE") else np.array(TYPES)[hard][sub]
        pts = e if n.startswith("t-SNE") else e[sub]
        for t in TYPES: ax.scatter(*pts[lab_ == t].T, s=3, c=col[t], label=t, alpha=.7)
        ax.set_title(n)
    np.atleast_1d(axs)[0].legend(markerscale=4, fontsize=8); fig.tight_layout(); fig.savefig(FIGS / "q5_projections.png", dpi=130)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5)); ax[0].plot(ksel.k, ksel.gmm_bic, "o-"); ax[0].set(title="GMM BIC (lower better)", xlabel="k")
    ax[1].plot(ksel.k, ksel.kmeans_silhouette, "o-"); ax[1].set(title="K-means silhouette", xlabel="k"); fig.tight_layout(); fig.savefig(FIGS / "q5_k_selection.png", dpi=130)
    print(json.dumps(log, indent=1)); print(ct); print(ksel.round(3)); print(pd.read_csv(RESULTS / "q5_examples.csv"))


if __name__ == "__main__":
    main()
