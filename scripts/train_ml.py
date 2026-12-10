"""Train and backtest the NBA XGBoost win-probability model, then export it for the app.

    python scripts/train_ml.py              # backtest + export engine/data/ml_model.json
    python scripts/train_ml.py --no-export  # backtest only

Data: 2010-11..2023-24 team box scores (third_party/NBA-Data-2010-2024), 2024-25 onward from Basketball-Reference
(scripts/pull_bref.py -> data/bref). Features: engine/ml_features.py (the same code the app runs on ESPN data).

Protocol: walk-forward by season (train on every earlier season, early-stop on the last 10% of the training rows,
predict the next season). Model settings are chosen on 2013-14..2017-18 only; 2018-19 onward is a clean test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from nba_api.stats.static import teams as static_teams

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from backtest_elo_blend import SIGMA, scoring_margins  # noqa: E402

from engine import elo, ml_features as mf, ml_model  # noqa: E402
from engine.common import norm_cdf  # noqa: E402

CSV = ROOT / "third_party/NBA-Data-2010-2024/regular_season_totals_2010_2024.csv"
BREF = ROOT / "data/bref"
OUT = ROOT / "engine/data/ml_model.json"
CSV_BOX = {"PTS": "pts", "FGM": "fgm", "FGA": "fga", "FG3M": "fg3m", "FG3A": "fg3a", "FTM": "ftm", "FTA": "fta",
           "OREB": "oreb", "DREB": "dreb", "AST": "ast", "TOV": "tov", "STL": "stl", "BLK": "blk", "PF": "pf"}
BREF_BOX = {"points": "pts", "made_field_goals": "fgm", "attempted_field_goals": "fga",
            "made_three_point_field_goals": "fg3m", "attempted_three_point_field_goals": "fg3a",
            "made_free_throws": "ftm", "attempted_free_throws": "fta", "offensive_rebounds": "oreb",
            "defensive_rebounds": "dreb", "assists": "ast", "turnovers": "tov", "steals": "stl", "blocks": "blk",
            "personal_fouls": "pf"}
GRID = [  # small, conservative; chosen on the tuning seasons only
    dict(max_depth=2, eta=0.03, subsample=0.8, colsample_bytree=0.7, min_child_weight=20, reg_lambda=5.0),
    dict(max_depth=3, eta=0.03, subsample=0.8, colsample_bytree=0.7, min_child_weight=20, reg_lambda=5.0),
    dict(max_depth=4, eta=0.03, subsample=0.8, colsample_bytree=0.6, min_child_weight=50, reg_lambda=10.0),
]
TUNE = ("2013-14", "2017-18")
TEST_FROM = "2018-19"


def season_of(d: pd.Timestamp) -> str:
    y = d.year if d.month >= 8 else d.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


def team_games() -> pd.DataFrame:
    """One row per team per regular-season game: date, season, team, opp, is_home, box stats, opp_pts."""
    df = elo.canonical_teams(pd.read_csv(CSV))
    df["date"] = pd.to_datetime(df.GAME_DATE).dt.normalize()
    df = df.rename(columns=CSV_BOX).rename(columns={"TEAM_ABBREVIATION": "team"})
    df["is_home"] = df.MATCHUP.str.contains(" vs. ", regex=False)
    opp = df[["GAME_ID", "team", "pts"]].rename(columns={"team": "opp", "pts": "opp_pts"})
    df = df.merge(opp, on="GAME_ID")
    df = df[df.team != df.opp]
    rows = [df[["date", "team", "opp", "is_home", "opp_pts", *mf.BOX]]]

    abbr = {t["full_name"].upper(): t["abbreviation"] for t in static_teams.get_teams()}
    abbr["LOS ANGELES CLIPPERS"] = "LAC"
    for sched_file in sorted(BREF.glob("schedule_*.json")):
        sched = pd.DataFrame(json.loads(sched_file.read_text())).dropna(subset=["home_pts"])
        for d, games in sched.groupby("date"):
            box_file = BREF / f"box_{d}.json"
            if not box_file.exists():
                continue
            box = {abbr[b["team"]]: b for b in json.loads(box_file.read_text())}
            for g in games.itertuples():
                for team, opp, home, opp_pts in [(g.home, g.away, True, g.away_pts), (g.away, g.home, False, g.home_pts)]:
                    b = box.get(abbr[team])
                    if b:
                        rows.append(pd.DataFrame([{"date": pd.Timestamp(d), "team": abbr[team], "opp": abbr[opp],
                                                   "is_home": home, "opp_pts": opp_pts,
                                                   **{v: b[k] for k, v in BREF_BOX.items()}}]))
    out = pd.concat(rows, ignore_index=True)
    out["season"] = out.date.map(season_of)
    out = out.drop_duplicates(["date", "team"]).sort_values(["date", "team"]).reset_index(drop=True)
    # regular season only (the Basketball-Reference schedule also lists play-in and playoff games)
    return out[out.groupby(["team", "season"]).cumcount() < 82].reset_index(drop=True)


def pregame(tg: pd.DataFrame) -> pd.DataFrame:
    """Season-to-date averages strictly before each game (shifted cumulative means)."""
    tg = tg.copy()
    grp = tg.groupby(["team", "season"], sort=False)
    for c in mf.BOX + ["opp_pts"]:
        tg[f"pre_{c}"] = grp[c].transform(lambda s: s.shift().expanding().mean())
    tg["won"] = (tg.pts > tg.opp_pts).astype(float)
    tg["pre_gp"] = grp.cumcount()
    tg["pre_win_pct"] = grp["won"].transform(lambda s: s.shift().expanding().mean())
    tg["margin"] = tg.pts - tg.opp_pts
    tg["pre_margin_l10"] = grp["margin"].transform(lambda s: s.shift().rolling(10, min_periods=1).mean())
    tg["rest"] = grp["date"].diff().dt.days.fillna(mf.MAX_REST)
    return tg


def features(tg: pd.DataFrame) -> pd.DataFrame:
    """One row per game: FEATURE_NAMES (home, away, diff) + identifiers and the final score."""
    tf = pd.DataFrame([mf.team_features({c: r[f"pre_{c}"] for c in mf.BOX}, r["pre_gp"], r["pre_win_pct"],
                                        r["pre_opp_pts"], r["pre_margin_l10"], r["rest"])
                       for r in tg.to_dict("records")], index=tg.index)
    ids = tg[["date", "season", "team", "opp", "is_home", "pts", "opp_pts"]].rename(
        columns={"pts": "final_pts", "opp_pts": "final_opp_pts"})
    tf = pd.concat([ids, tf], axis=1)
    h = tf[tf.is_home].rename(columns={f: f"home_{f}" for f in mf.TEAM_FEATURES})
    a = tf[~tf.is_home].rename(columns={f: f"away_{f}" for f in mf.TEAM_FEATURES})
    g = h.merge(a[["date", "team", "opp"] + [f"away_{f}" for f in mf.TEAM_FEATURES]],
                left_on=["date", "team", "opp"], right_on=["date", "opp", "team"], suffixes=("", "_x"))
    for f in mf.TEAM_FEATURES:
        g[f"diff_{f}"] = g[f"home_{f}"] - g[f"away_{f}"]
    g = g.rename(columns={"team": "home", "opp": "away"})
    g["final_home"], g["final_away"] = g.final_pts, g.final_opp_pts
    return g[["date", "season", "home", "away", "final_home", "final_away"] + mf.FEATURE_NAMES] \
        .sort_values(["date", "home"]).reset_index(drop=True)


def elo_blend_probs(games: pd.DataFrame) -> np.ndarray:
    """The app's current NBA model (Elo + scoring-model blend) on the same games, for comparison."""
    g = games.rename(columns={"date": "GAME_DATE", "season": "SEASON_YEAR"})[
        ["GAME_DATE", "SEASON_YEAR", "home", "away", "final_home", "final_away"]].rename(
        columns={"final_home": "home_pts", "final_away": "away_pts"}).copy()
    g["GAME_DATE"] = pd.to_datetime(g.GAME_DATE).dt.date.astype(str)
    g.insert(0, "GAME_ID", range(len(g)))
    g, _ = elo.run_elo(g)
    m_model, gp = scoring_margins(g)
    w = np.maximum(0.6, 10 / (np.array(gp) + 10))
    m_elo = np.array([elo.elo_margin(h, a) for h, a in zip(g.elo_home_pre, g.elo_away_pre)])
    p = np.array([norm_cdf(m / SIGMA) for m in w * m_elo + (1 - w) * np.array(m_model)])
    return p, g.elo_home_pre.to_numpy(), g.elo_away_pre.to_numpy()


def fit(X, y, params):
    c = int(len(X) * 0.9)
    p = dict(params, objective="binary:logistic", eval_metric="logloss", tree_method="hist", seed=7)
    return xgb.train(p, xgb.DMatrix(X[:c], label=y[:c]), 3000, evals=[(xgb.DMatrix(X[c:], label=y[c:]), "v")],
                     early_stopping_rounds=100, verbose_eval=False)


def walk_forward(games, X, y, params, seasons):
    p = np.full(len(games), np.nan)
    for s in seasons:
        tr, te = (games.season < s).to_numpy(), (games.season == s).to_numpy()
        b = fit(X[tr], y[tr], params)
        p[te] = b.predict(xgb.DMatrix(X[te]), iteration_range=(0, b.best_iteration + 1))
    return p


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return ((p > .5) == y).mean(), -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(), ((p - y) ** 2).mean()


def show(title, y, cols):
    print(f"\n{title}  (n={len(y)})\n  {'model':<34}{'accuracy':>9}{'log loss':>10}{'Brier':>8}")
    for k, p in cols.items():
        a, ll, b = metrics(y, p)
        print(f"  {k:<34}{a:>9.3f}{ll:>10.4f}{b:>8.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--elo-features", action="store_true", help="also give XGBoost the pre-game Elo ratings")
    args = ap.parse_args()
    tg = pregame(team_games())
    games = features(tg)
    print(f"{len(games)} games, {games.season.min()} .. {games.season.max()}; "
          f"seasons: {games.groupby('season').size().to_dict()}")
    X = games[mf.FEATURE_NAMES].to_numpy(float)
    y = (games.final_home > games.final_away).to_numpy(float)
    blend, eh, ea = elo_blend_probs(games)
    if args.elo_features:
        X = np.column_stack([X, eh, ea, eh - ea])
    seasons = sorted(games.season.unique())

    tune = [s for s in seasons if TUNE[0] <= s <= TUNE[1]]
    tmask = games.season.isin(tune).to_numpy()
    scores = []
    for i, params in enumerate(GRID):
        p = walk_forward(games, X, y, params, tune)
        scores.append(metrics(y[tmask], p[tmask])[1])
        print(f"tuning {i}: {params} -> log loss {scores[-1]:.4f}")
    best = GRID[int(np.argmin(scores))]
    p_tune = walk_forward(games, X, y, best, tune)
    wts = [0.0, 0.25, 0.5, 0.75, 1.0]
    w_ll = [metrics(y[tmask], w * p_tune[tmask] + (1 - w) * blend[tmask])[1] for w in wts]
    w_xgb = wts[int(np.argmin(w_ll))]
    print("tuning: XGBoost weight in the average ->", dict(zip(wts, np.round(w_ll, 4))), "chosen", w_xgb)

    test = [s for s in seasons if s >= TEST_FROM]
    p = walk_forward(games, X, y, best, test)
    k = games.season.isin(test).to_numpy()
    avg = (p + blend) / 2
    tuned = w_xgb * p + (1 - w_xgb) * blend
    show(f"CLEAN TEST {test[0]} .. {test[-1]}", y[k], {"XGBoost (ESPN-compatible features)": p[k],
         "Elo blend (live now)": blend[k], "50/50 average": avg[k], f"average, XGBoost weight {w_xgb}": tuned[k]})
    rows = []
    for s in test:
        m = (games.season == s).to_numpy()
        rows.append((s, m.sum(), metrics(y[m], p[m])[1], metrics(y[m], blend[m])[1], metrics(y[m], avg[m])[1]))
    print("\n  season     n   log loss: XGBoost   Elo blend   average")
    for s, n, a, b, c in rows:
        print(f"  {s}  {n:>5}            {a:.4f}     {b:.4f}     {c:.4f}{'  <- avg best' if c <= min(a, b) else ''}")

    if not args.no_export:
        booster = fit(X, y, best)
        booster = booster[: booster.best_iteration + 1]
        names = mf.FEATURE_NAMES + (["elo_home", "elo_away", "elo_diff"] if args.elo_features else [])
        model = ml_model.compact(json.loads(booster.save_raw("json").decode()))
        model.update(feature_names=names, params=best, xgb_weight=w_xgb, trained_through=str(games.date.max())[:10],
                     backtest={"seasons": f"{test[0]}..{test[-1]}", "games": int(k.sum()),
                               "xgb": dict(zip(["accuracy", "log_loss", "brier"], map(float, metrics(y[k], p[k])))),
                               "elo_blend": dict(zip(["accuracy", "log_loss", "brier"], map(float, metrics(y[k], blend[k])))),
                               "combined": dict(zip(["accuracy", "log_loss", "brier"], map(float, metrics(y[k], tuned[k]))))})
        OUT.write_text(json.dumps(model, separators=(",", ":")))
        # parity fixture: real feature rows (with NaNs) and xgboost's own predictions for them
        rng = np.random.default_rng(0)
        idx = np.concatenate([rng.choice(len(X), 60, replace=False), np.where(np.isnan(X).any(1))[0][:20]])
        fx = [{"x": [None if np.isnan(v) else float(v) for v in X[i]],
               "p": float(booster.predict(xgb.DMatrix(X[i:i + 1]))[0])} for i in idx]
        (ROOT / "tests/fixtures/ml_parity.json").write_text(json.dumps({"tolerance": 1e-5, "rows": fx}))
        print(f"\nexported {OUT} ({OUT.stat().st_size / 1e6:.2f} MB, {booster.num_boosted_rounds()} trees) + parity fixture")


if __name__ == "__main__":
    main()
