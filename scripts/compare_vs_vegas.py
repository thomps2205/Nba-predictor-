"""2025-26 regular season: this app's NBA model vs Vegas closing lines vs NBA-Betting/NBA_AI's models, same games.

    python scripts/compare_vs_vegas.py

Needs third_party/nba_ai_release/starter.sqlite (NBA_AI's MIT-licensed starter database from its GitHub release:
closing lines from ESPN / Covers and each NBA_AI model's predictions) and the training data for scripts/train_ml.py.
Our predictions are walk-forward: trained only on earlier seasons, using only pre-game information.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_ml as T  # noqa: E402

from engine import ml_features as mf, ml_model  # noqa: E402
from engine.teams import CFG  # noqa: E402

DB = ROOT / "third_party/nba_ai_release/starter.sqlite"
SEASON = "2025-26"
SIGMA = CFG["NBA"]["sigma"]
ND = NormalDist()


def ours() -> pd.DataFrame:
    games = T.features(T.pregame(T.team_games()))
    X = games[mf.FEATURE_NAMES].to_numpy(float)
    y = (games.final_home > games.final_away).to_numpy(float)
    blend, eh, ea = T.elo_blend_probs(games)
    X = np.column_stack([X, eh, ea, eh - ea])
    w = json.loads(ml_model.MODEL_PATH.read_text())["xgb_weight"]
    params = json.loads(ml_model.MODEL_PATH.read_text())["params"]
    p_xgb = T.walk_forward(games, X, y, params, [SEASON])
    k = (games.season == SEASON).to_numpy()
    g = games.loc[k, ["date", "home", "away", "final_home", "final_away"]].copy()
    g["p_blend"], g["p_app"] = blend[k], w * p_xgb[k] + (1 - w) * blend[k]
    for c in ("blend", "app"):
        g[f"m_{c}"] = [SIGMA * ND.inv_cdf(min(max(p, 1e-4), 1 - 1e-4)) for p in g[f"p_{c}"]]
    g["date"] = pd.to_datetime(g.date).dt.date.astype(str)
    return g


def no_vig(ml_home, ml_away):
    def imp(ml):
        return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)
    if ml_home is None or ml_away is None or pd.isna(ml_home) or pd.isna(ml_away):
        return np.nan
    h, a = imp(ml_home), imp(ml_away)
    return h / (h + a)


def theirs() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    g = pd.read_sql("""select g.game_id, g.date_time_utc, g.home_team, g.away_team, b.espn_closing_spread, b.covers_closing_spread,
                              b.espn_closing_ml_home, b.espn_closing_ml_away, b.espn_opening_spread
                       from Games g join Betting b using(game_id)
                       where g.season='2025-2026' and g.season_type='Regular Season'""", con)
    g["date"] = pd.to_datetime(g.date_time_utc, utc=True).dt.tz_convert("America/New_York").dt.date.astype(str)
    g["m_vegas"] = -g.espn_closing_spread.fillna(g.covers_closing_spread)       # closing spread -> expected home margin
    g["p_vegas"] = [no_vig(h, a) for h, a in zip(g.espn_closing_ml_home, g.espn_closing_ml_away)]
    pr = pd.read_sql("select game_id, predictor, prediction_datetime, prediction_set from Predictions", con)
    pr = pr.merge(g[["game_id", "date_time_utc"]], on="game_id")
    ps = pr.prediction_set.map(json.loads)
    pr["type"] = ps.map(lambda d: d.get("prediction_type") or "live")
    pr["p"] = ps.map(lambda d: d.get("pred_home_win_pct"))
    pr["m"] = ps.map(lambda d: d.get("pred_spread") if d.get("pred_spread") is not None else
                     (d["pred_home_score"] - d["pred_away_score"] if d.get("pred_home_score") is not None else None))
    # live predictions must be made before tip-off; backtests replay the season with pre-game data only. (Tree, MLP and
    # Linear rows for most of 2025-26 were written on 2025-12-26 for games already played and aren't marked as
    # backtests, so they can't be shown to be pre-game: excluded.)
    pre = pd.to_datetime(pr.prediction_datetime, utc=True, format="mixed") < pd.to_datetime(pr.date_time_utc, utc=True, format="mixed")
    pr = pr[(pr.type == "backtest") | pre].sort_values("prediction_datetime")
    pr["rank"] = (pr.type == "backtest").astype(int)                       # prefer a genuine live pick when there is one
    pr = pr.sort_values(["rank", "prediction_datetime"]).groupby(["game_id", "predictor"]).first().reset_index()
    for name, sub in pr.groupby("predictor"):
        g = g.merge(sub[["game_id", "p", "m"]].rename(columns={"p": f"p_{name}", "m": f"m_{name}"}), on="game_id", how="left")
    return g


def main():
    a, b = ours(), theirs()
    df = a.merge(b, left_on=["date", "home"], right_on=["date", "home_team"], how="inner")
    print(f"{len(a)} of our {SEASON} games, {len(b)} NBA_AI games, {len(df)} matched")
    df["margin"] = df.final_home - df.final_away
    y = (df.margin > 0).astype(float)
    models = ["vegas", "app", "blend"] + [c[2:] for c in df.columns if c.startswith("p_") and c[2:] not in ("vegas", "app", "blend")]
    label = {"vegas": "Vegas closing line", "app": "THIS APP (live model)", "blend": "this app, Elo blend only"}

    def table(mask, title):
        print(f"\n{title} (n={int(mask.sum())})")
        print(f"  {'model':<28}{'spread MAE':>11}{'win acc':>9}{'log loss':>10}{'Brier':>8}")
        for m in models:
            p, mm = df[f"p_{m}"], df[f"m_{m}"]
            ok = mask & p.notna() & mm.notna()
            if ok.sum() < mask.sum():          # only show a model on the full common set
                continue
            pp = p[ok].clip(1e-4, 1 - 1e-4)
            ll = -(y[ok] * np.log(pp) + (1 - y[ok]) * np.log(1 - pp)).mean()
            print(f"  {label.get(m, 'NBA_AI ' + m):<28}{(df.margin[ok] - mm[ok]).abs().mean():>11.2f}"
                  f"{((pp > .5) == y[ok]).mean():>9.3f}{ll:>10.4f}{((pp - y[ok]) ** 2).mean():>8.4f}")

    base = df.p_vegas.notna() & df.m_vegas.notna()
    table(base, "All games with a closing spread and moneyline")
    for extra in [["Tree", "MLP", "Linear"], ["Phase5"], ["Phase5", "Phase3", "Ensemble"]]:
        cols = [f"p_{x}" for x in extra if f"p_{x}" in df]
        table(base & df[cols].notna().all(axis=1), f"Games where NBA_AI's {', '.join(extra)} all have predictions")

    # against the spread: back the side our spread prefers vs the closing line (no bet when they agree within 1 point)
    for m in ["app", "Tree", "Phase5", "Ensemble"]:
        if f"m_{m}" not in df:
            continue
        edge = df[f"m_{m}"] - df.m_vegas
        cover = df.margin - df.m_vegas
        bet = edge.abs() >= 1.0
        win = (np.sign(edge[bet]) == np.sign(cover[bet])) & (cover[bet] != 0)
        push = cover[bet] == 0
        n = int(bet.sum() - push.sum())
        r = win.sum() / n if n else np.nan
        se = np.sqrt(r * (1 - r) / n) if n else np.nan
        print(f"\nATS vs closing, {label.get(m, 'NBA_AI ' + m)}: {int(win.sum())}-{n - int(win.sum())} ({r:.3f}, 95% range "
              f"{r - 1.96 * se:.3f}-{r + 1.96 * se:.3f}); 0.524 needed to profit at -110")

    # opening lines: does the app's disagreement with the OPENING spread predict the move to the close, and win ATS?
    op = df.espn_opening_spread.notna() & df.m_vegas.notna()
    m_open = -df.espn_opening_spread[op]
    edge = df.m_app[op] - m_open
    move = df.m_vegas[op] - m_open
    print(f"\nOpening lines (n={int(op.sum())}): corr(app edge vs open, line move open->close) = {np.corrcoef(edge, move)[0, 1]:.3f}")
    for thr in (1.0, 2.0, 3.0):
        bet = edge.abs() >= thr
        cover = df.margin[op][bet] - m_open[bet]
        nz = cover != 0
        win = (np.sign(edge[bet][nz]) == np.sign(cover[nz])).sum()
        n = int(nz.sum())
        same = (np.sign(edge[bet]) == np.sign(move[bet])) & (move[bet] != 0)
        r = win / n if n else np.nan
        se = np.sqrt(r * (1 - r) / n) if n else np.nan
        print(f"  edge >= {thr:.0f} pt vs opener: ATS {win}-{n - win} ({r:.3f}, 95% range {r - 1.96 * se:.3f}-{r + 1.96 * se:.3f}); "
              f"line then moved our way in {same.mean():.0%} of these")

    # how much should the app lean on the market? best mix of app and Vegas probability
    ok = base
    for w in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        pp = (w * df.p_app + (1 - w) * df.p_vegas)[ok].clip(1e-4, 1 - 1e-4)
        ll = -(y[ok] * np.log(pp) + (1 - y[ok]) * np.log(1 - pp)).mean()
        print(f"  mix {w:.1f} app + {1 - w:.1f} Vegas -> log loss {ll:.4f}")


if __name__ == "__main__":
    main()
