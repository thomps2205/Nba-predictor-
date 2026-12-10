"""Head-to-head on the same games: this app's NBA model (Elo, scoring model, Elo blend) vs the XGBoost
moneyline approach in kyleskom/NBA-Machine-Learning-Sports-Betting (third_party/, no licence: we only read
its data and its saved JSON booster; no code is copied and its pickled calibrator is never loaded).

    python scripts/compare_kyleskom.py

Elo/scores: 2010-11..2023-24 from NocturneBear CSVs, later seasons from ESPN (via engine.elo_live's cache).
"""
from __future__ import annotations

import sqlite3
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from backtest_elo_blend import SIGMA, scoring_margins  # noqa: E402
from build_elo import COLS, CSV  # noqa: E402
from nba_api.stats.static import teams as static_teams  # noqa: E402

from engine import elo, elo_live, espn  # noqa: E402
from engine.common import norm_cdf  # noqa: E402

KS = ROOT / "third_party/NBA-Machine-Learning-Sports-Betting"
NON_FEATURES = ["index", "Score", "Home-Team-Win", "TEAM_NAME", "Date", "index.1", "TEAM_NAME.1", "Date.1",
                "OU-Cover", "OU"]
# their best saved hyper-parameters (from the saved model's file name), reused for season-by-season retraining
KS_PARAMS = {"max_depth": 3, "eta": 0.077, "subsample": 0.741, "colsample_bytree": 0.891, "colsample_bylevel": 0.874,
             "colsample_bynode": 0.908, "min_child_weight": 2, "gamma": 4.482, "max_delta_step": 4, "max_bin": 864,
             "lambda": 0.303, "alpha": 0.094, "objective": "binary:logistic", "tree_method": "hist", "seed": 42}
KS_ROUNDS = 699


def train_ks(X, y):
    """Their recipe: class-balanced weights, last 10% of the training rows held out for early stopping (60 rounds)."""
    c = int(len(X) * 0.9)
    cnt = np.bincount(y[:c], minlength=2)
    w = np.array([len(y[:c]) / (2 * cnt[k]) for k in y[:c]])
    return xgb.train(KS_PARAMS, xgb.DMatrix(X[:c], label=y[:c], weight=w), KS_ROUNDS,
                     evals=[(xgb.DMatrix(X[c:], label=y[c:]), "val")], early_stopping_rounds=60, verbose_eval=False)
OLD_NAMES = {"Charlotte Bobcats": "hornets", "New Orleans Hornets": "pelicans", "Los Angeles Clippers": "clippers",
             "New Jersey Nets": "nets"}


def nickname(full: str) -> str:
    if full in OLD_NAMES:
        return OLD_NAMES[full]
    for t in static_teams.get_teams():
        if full.endswith(t["nickname"]):
            return t["nickname"].lower()
    raise KeyError(full)


def all_games() -> pd.DataFrame:
    """Every regular-season game 2010-11 .. now with pre-game Elo and the app-style scoring margin."""
    abbr_nick = {t["abbreviation"]: t["nickname"].lower() for t in static_teams.get_teams()}
    hist, ratings = elo.run_elo(elo.pair_games(pd.read_csv(CSV, usecols=COLS)))
    hist[["home", "away"]] = hist[["home", "away"]].apply(lambda c: c.map(abbr_nick))
    lg = espn.LEAGUES["NBA"]
    seed = elo_live.load_seed()
    today = date.today()
    recent, nick = elo_live.games_since_seed(lg, today, seed)
    years = elo_live._walk_years(seed, today)
    start = {tid: elo.season_reset(seed["ratings"][n]) for tid, n in nick.items()}
    recent, _ = elo.run_elo(recent, start, start_season=str(years[0]))
    recent[["home", "away"]] = recent[["home", "away"]].apply(lambda c: c.map(nick))
    recent["SEASON_YEAR"] = recent.SEASON_YEAR.map(lambda y: f"{int(y) - 1}-{str(y)[2:]}")
    g = pd.concat([hist, recent], ignore_index=True)
    g["m_model"], g["gp"] = scoring_margins(g)
    g["m_elo"] = [elo.elo_margin(h, a) for h, a in zip(g.elo_home_pre, g.elo_away_pre)]
    w = np.maximum(0.6, 10 / (g.gp + 10))
    g["p_elo"] = g.p_home
    g["p_model"] = [norm_cdf(m / SIGMA) for m in g.m_model]
    g["p_blend"] = [norm_cdf(m / SIGMA) for m in w * g.m_elo + (1 - w) * g.m_model]
    return g


def ks_dataset() -> pd.DataFrame:
    with sqlite3.connect(KS / "Data/dataset.sqlite") as con:
        df = pd.read_sql_query('SELECT * FROM "dataset_2012-26"', con)
    df["Date"] = pd.to_datetime(df["Date"]).dt.date.astype(str)
    df["home"] = df["TEAM_NAME"].map(nickname)
    df["away"] = df["TEAM_NAME.1"].map(nickname)
    return df


def metrics(y, p) -> tuple[float, float, float]:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return (float(((p > .5) == y).mean()), float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
            float(((p - y) ** 2).mean()))


def table(title, y, cols: dict):
    print(f"\n{title}  (n={len(y)})")
    print(f"  {'model':<40}{'accuracy':>9}{'log loss':>10}{'Brier':>8}")
    for name, p in cols.items():
        a, ll, b = metrics(y, p)
        print(f"  {name:<40}{a:>9.3f}{ll:>10.4f}{b:>8.4f}")


def main():
    g = all_games()
    ks = ks_dataset()
    feats = [c for c in ks.columns if c not in NON_FEATURES + ["home", "away"]]
    # join on (date, home, away); allow a 1-day date difference (UTC vs ET dates)
    g["d"] = pd.to_datetime(g.GAME_DATE)
    ks["d"] = pd.to_datetime(ks.Date)
    m = pd.merge_asof(ks.sort_values("d"), g.sort_values("d")[["d", "home", "away", "SEASON_YEAR", "elo_home_pre", "elo_away_pre",
                      "p_elo", "p_model", "p_blend", "home_pts", "away_pts"]],
                      on="d", by=["home", "away"], tolerance=pd.Timedelta("1D"), direction="nearest")
    print(f"matched {m.p_elo.notna().sum()} of {len(m)} kyleskom games to our game history")
    m = m[m.p_elo.notna()].sort_values("d").reset_index(drop=True)
    agree = ((m.home_pts > m.away_pts).astype(int) == m["Home-Team-Win"].astype(int)).mean()
    print(f"winner agrees between the two sources on {agree:.4f} of matched games")
    y = m["Home-Team-Win"].astype(int).to_numpy()
    X = m[feats].astype(float).to_numpy()
    m["elo_diff"] = m.elo_home_pre - m.elo_away_pre
    X_elo = np.column_stack([X, m.elo_home_pre, m.elo_away_pre, m.elo_diff])

    # 1) Their saved booster on their own hold-out (last 10% of their dataset, by date)
    path = next((KS / "Models/XGBoost_Models").glob("XGBoost_*_ML_*.json"))
    booster = xgb.Booster()
    booster.load_model(str(path))
    p_saved = booster.predict(xgb.DMatrix(X))
    p_saved = p_saved[:, 1] if p_saved.ndim == 2 else p_saved
    test = np.arange(len(m)) >= int(len(m) * 0.9)
    print(f"\nTheir hold-out: {m.Date[test].iloc[0]} .. {m.Date[test].iloc[-1]}")
    table("Their hold-out games", y[test], {
        "kyleskom saved XGBoost (uncalibrated)": p_saved[test],
        "our Elo alone": m.p_elo[test], "our scoring model alone": m.p_model[test],
        "our Elo blend (live in app)": m.p_blend[test]})

    # 2) Walk-forward by season: train on every earlier season, predict the next one
    seasons = sorted(m.SEASON_YEAR.unique())
    out = {k: np.full(len(m), np.nan) for k in ["ks", "ks_elo", "lr_elo"]}
    for s in seasons[3:]:
        tr, te = (m.SEASON_YEAR < s).to_numpy(), (m.SEASON_YEAR == s).to_numpy()
        for key, XX in [("ks", X), ("ks_elo", X_elo)]:
            out[key][te] = train_ks(XX[tr], y[tr]).predict(xgb.DMatrix(XX[te]))
        lr = LogisticRegression().fit(np.column_stack([m.elo_diff[tr]]), y[tr])
        out["lr_elo"][te] = lr.predict_proba(np.column_stack([m.elo_diff[te]]))[:, 1]
    wf = ~np.isnan(out["ks"])
    table(f"Walk-forward by season, {seasons[3]} .. {seasons[-1]}", y[wf], {
        "kyleskom-style XGBoost (their features)": out["ks"][wf],
        "kyleskom-style XGBoost + our Elo": out["ks_elo"][wf],
        "logistic on Elo diff": out["lr_elo"][wf],
        "our Elo alone": m.p_elo[wf], "our scoring model alone": m.p_model[wf],
        "our Elo blend (live in app)": m.p_blend[wf],
        "average: Elo blend + kyleskom XGBoost": (m.p_blend[wf] + out["ks"][wf]) / 2})
    last = (m.SEASON_YEAR >= "2023-24").to_numpy() & wf
    table("Walk-forward, 2023-24 onward only", y[last], {
        "kyleskom-style XGBoost (their features)": out["ks"][last],
        "kyleskom-style XGBoost + our Elo": out["ks_elo"][last],
        "our Elo blend (live in app)": m.p_blend[last],
        "average: Elo blend + kyleskom XGBoost": (m.p_blend[last] + out["ks"][last]) / 2})
    for s in seasons[-4:]:
        k = ((m.SEASON_YEAR == s).to_numpy()) & wf
        table(f"Season {s}", y[k], {"kyleskom-style XGBoost": out["ks"][k], "XGBoost + our Elo": out["ks_elo"][k],
                                    "our Elo blend (live in app)": m.p_blend[k],
                                    "average of the two": (m.p_blend[k] + out["ks"][k]) / 2})


if __name__ == "__main__":
    main()
