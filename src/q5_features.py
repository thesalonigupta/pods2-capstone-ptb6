"""Q5 feature construction from the 40 league measures (rates remove the 'how much did they play' effect)."""
import numpy as np, pandas as pd
from . import data


def build():
    L = data.league(); ids = L.player_id; X = L.drop(columns="player_id")
    r = lambda a, b: X[a] / (X[b] + 1)
    F = pd.DataFrame(index=X.index)
    # skill (levels)
    for c in ["best_sprint_s", "median_sprint_s", "sprint_iqr_s", "slalom_score", "navigation_score", "braking_error_cm", "clean_laps"]:
        F[c] = X[c]
    F["sprint_gap"] = X.median_sprint_s - X.best_sprint_s  # best vs typical: huge gap = one-off outlier performance
    F["win_rate"] = X.wins / X.races_finished; F["podium_rate"] = X.podiums / X.races_finished
    F["points_per_race"] = np.log1p(X.league_points / X.races_finished)
    # social conduct, per encounter
    F["report_rate"] = r("reports_received", "peer_encounters"); F["commend_rate"] = r("commendations", "peer_encounters")
    F["invite_rate"] = r("repeat_invites", "peer_encounters"); F["early_exit_rate"] = r("peer_early_exits", "peer_encounters")
    F["disconnect_share"] = X.peer_disconnects / (X.peer_early_exits + 1)
    F["contact_per_lobby"] = r("contact_events", "shared_lobbies"); F["blocked_per_lobby"] = r("blocked_deliveries", "shared_lobbies")
    F["assist_per_team_hr"] = X.assists / (X.team_minutes / 60 + 1); F["team_share"] = X.team_minutes / (X.hours_played * 60)
    # engagement / noise-like measures
    F["log_hours"] = np.log1p(X.hours_played); F["idle_share"] = X.idle_minutes / (X.hours_played * 60)
    F["latency_log"] = np.log(X.latency_ms); F["practice_share"] = X.practice_minutes / (X.hours_played * 60)
    F["log_active_days"] = np.log1p(X.active_days)
    return ids, X, F
