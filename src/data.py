"""Loading helpers. CSVs live in data/ (not committed; see data/README.md)."""
import numpy as np
import pandas as pd
from .config import DATA

ID = "player_id"


def _read(name):
    path = DATA / f"PTB_VI_{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. See data/README.md")
    return pd.read_csv(path)


def players():
    return _read("Players")


def weekly():
    return _read("Weekly")


def outcomes():
    return _read("Outcomes")


def league():
    return _read("League")


def q1_frame():
    """Returns (X_labeled, y, X_test, test_ids). Only the 40 launch measures are used."""
    df = players()
    feats = [c for c in df.columns if c not in (ID, "grand_depart")]
    lab = df[df.grand_depart.notna()].reset_index(drop=True)
    test = df[df.grand_depart.isna()].reset_index(drop=True)
    return lab[feats], lab.grand_depart.values, test[feats], test[ID].values


def weekly_features(w):
    """One row per player from the 8 weekly rows (all info is as of day 146)."""
    w = w.sort_values([ID, "week"])
    flow = ["active_days", "minutes_played", "sessions", "challenges_attempted",
            "challenges_failed", "activity_types", "new_routes", "interactions",
            "crew_minutes", "premium_peers", "shop_visits", "limited_views",
            "outfit_changes", "photos_taken", "wait_minutes", "usd_spent"]
    g = w.groupby(ID)
    out = pd.DataFrame(index=g.size().index)
    last4 = w[w.week >= 5].groupby(ID)[flow].sum().add_suffix("_last4")
    first4 = w[w.week <= 4].groupby(ID)[flow].sum().add_suffix("_first4")
    last1 = w[w.week == 8].set_index(ID)[flow].add_suffix("_wk8")
    last2 = w[w.week >= 7].groupby(ID)[flow].sum().add_suffix("_last2")
    tot = g[flow].sum().add_suffix("_tot")
    out = out.join([tot, first4, last4, last2, last1])
    for c in ["active_days", "minutes_played", "sessions", "challenges_attempted", "interactions"]:
        out[f"{c}_trend"] = (out[f"{c}_last4"] - out[f"{c}_first4"]) / (out[f"{c}_first4"] + 1)
    # inactivity features
    act = w.pivot(index=ID, columns="week", values="active_days")
    out["inactive_weeks"] = (act == 0).sum(axis=1)
    out["inactive_last3"] = (act[[6, 7, 8]] == 0).sum(axis=1)
    out["zero_wk8"] = (act[8] == 0).astype(int)
    # weeks since last active week (0 = active in week 8)
    out["weeks_since_active"] = (act.iloc[:, ::-1] == 0).cumprod(axis=1).sum(axis=1)
    out["active_days_std"] = act.std(axis=1)
    # carried-forward state (week 8 snapshot)
    wk8 = w[w.week == 8].set_index(ID)[["spokes_balance", "bikes_owned", "lifetime_usd"]]
    out = out.join(wk8)
    out["fail_rate_last4"] = out["challenges_failed_last4"] / (out["challenges_attempted_last4"] + 1)
    out["limited_per_shop_last4"] = out["limited_views_last4"] / (out["shop_visits_last4"] + 1)
    return out.reset_index()


def class_frame(task):
    """Merged launch measures + weekly features + outcomes for Q3 ('churn') / Q4 ('monetization').

    grand_depart is deliberately excluded (spec: keep all three outcomes out of predictors).
    Q4 restricts to eligible players. Returns dict with train (labeled) and test (unlabeled) frames.
    """
    p = players().drop(columns=["grand_depart"])
    o = outcomes()
    df = p.merge(weekly_features(weekly()), on=ID).merge(o, on=ID)
    if task == "monetization":
        df = df[df.eligible == 1]
    else:
        pass
    df = df if task == "churn" else df.drop(columns=["eligible", "lifetime_usd"])
    feats = [c for c in df.columns if c not in (ID, "churn", "monetization")]
    lab = df[df[task].notna()].reset_index(drop=True)
    test = df[df[task].isna()].reset_index(drop=True)
    return lab, test, feats
