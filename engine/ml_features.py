"""Pre-game features for the NBA win-probability model (engine/ml_model.py).

ONE definition shared by training (scripts/train_ml.py, from historical box scores) and the live app (from
ESPN team season averages + the team's ESPN schedule), so training and serving can't drift apart.

Per team: season-to-date per-game averages of the basic box score (everything ESPN's team statistics endpoint
reports), points allowed, win %, last-10 margin and days of rest; derived shooting / turnover / free-throw
rates, possessions and ratings (formulas as in Basketball-Reference and nbastatR's advanced_metrics.R).
A game's vector is home features, away features and their differences, in FEATURE_NAMES order.
Missing values are NaN (the model has a learned default branch for them).
"""
from __future__ import annotations

import math

BOX = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "tov", "stl", "blk", "pf"]
SCHED = ["gp", "win_pct", "opp_pts", "margin_l10", "rest_days"]
DERIVED = ["efg", "fg3_rate", "ft_rate", "ft_pct", "tov_rate", "ast_ratio", "poss", "ortg", "drtg", "net_rtg"]
TEAM_FEATURES = BOX + SCHED + DERIVED
FEATURE_NAMES = [f"home_{f}" for f in TEAM_FEATURES] + [f"away_{f}" for f in TEAM_FEATURES] + \
                [f"diff_{f}" for f in TEAM_FEATURES]
NAN = float("nan")
# ESPN's team turnovers are player turnovers only; NBA.com and Basketball-Reference (the training data) also count
# team turnovers (shot-clock, 5-second...). Measured on all 30 teams, 2026-27 through Dec 9: ESPN is 0.79/game
# lower (sd 0.19), so live values get this added.
ESPN_TEAM_TOV = 0.79
MAX_REST = 4
# ESPN team statistics keys (lower-cased by espn._team_stat_map) -> BOX names
ESPN_KEYS = {"pts": "avgpoints", "fgm": "avgfieldgoalsmade", "fga": "avgfieldgoalsattempted",
             "fg3m": "avgthreepointfieldgoalsmade", "fg3a": "avgthreepointfieldgoalsattempted",
             "ftm": "avgfreethrowsmade", "fta": "avgfreethrowsattempted", "oreb": "avgoffensiverebounds",
             "dreb": "avgdefensiverebounds", "ast": "avgassists", "tov": "avgturnovers", "stl": "avgsteals",
             "blk": "avgblocks", "pf": "avgfouls"}


def _div(a: float, b: float) -> float:
    return a / b if b and not (math.isnan(a) or math.isnan(b)) else NAN


def team_features(box: dict, gp: float, win_pct: float, opp_pts: float, margin_l10: float, rest_days: float) -> dict:
    """box: season-to-date per-game averages (BOX keys). Returns every TEAM_FEATURES value."""
    f = {k: float(box.get(k, NAN)) if box.get(k) is not None else NAN for k in BOX}
    f.update(gp=float(gp), win_pct=float(win_pct), opp_pts=float(opp_pts), margin_l10=float(margin_l10),
             rest_days=float(min(rest_days, MAX_REST)) if rest_days is not None and not math.isnan(rest_days) else NAN)
    poss = f["fga"] + 0.44 * f["fta"] - f["oreb"] + f["tov"]
    f.update(efg=_div(f["fgm"] + 0.5 * f["fg3m"], f["fga"]), fg3_rate=_div(f["fg3a"], f["fga"]),
             ft_rate=_div(f["fta"], f["fga"]), ft_pct=_div(f["ftm"], f["fta"]),
             tov_rate=_div(f["tov"], f["fga"] + 0.44 * f["fta"] + f["tov"]), ast_ratio=_div(f["ast"], f["fgm"]),
             poss=poss, ortg=_div(100 * f["pts"], poss), drtg=_div(100 * f["opp_pts"], poss))
    f["net_rtg"] = f["ortg"] - f["drtg"]
    if gp <= 0:   # nothing played yet this season: no form to speak of
        f = {k: (0.0 if k in ("gp",) else (f["rest_days"] if k == "rest_days" else NAN)) for k in TEAM_FEATURES}
    return f


def game_vector(home: dict, away: dict) -> list[float]:
    return [home[f] for f in TEAM_FEATURES] + [away[f] for f in TEAM_FEATURES] + \
           [home[f] - away[f] for f in TEAM_FEATURES]


def from_espn(stat_map: dict, profile: dict, slate_day) -> dict:
    """Live: ESPN team statistics (espn._team_stat_map output) + the app's team profile (teams.team_profile)."""
    box = {k: stat_map.get(v) for k, v in ESPN_KEYS.items()}
    if box.get("tov") is not None:
        box["tov"] += ESPN_TEAM_TOV
    gp = profile.get("gp", 0)
    wl = profile.get("w", 0) + profile.get("l", 0)
    log = profile.get("log") or []                       # newest first
    l10 = [g["pf"] - g["pa"] for g in log[:10]]
    rest = (slate_day - profile["last_date"]).days if profile.get("last_date") else MAX_REST
    return team_features(box, gp, _div(profile.get("w", 0), wl), profile.get("pa", NAN),
                         sum(l10) / len(l10) if l10 else NAN, rest)
