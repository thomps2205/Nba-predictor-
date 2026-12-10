"""Backtest the NBA Elo blend against a points-for/against scoring model like the app's (no pace, injuries or
back-to-backs), 2011-12 .. 2023-24, and pick the Elo weight schedule max(floor, k / (games + k)).

    python scripts/backtest_elo_blend.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_elo import COLS, CSV  # noqa: E402

from engine import elo  # noqa: E402
from engine.common import norm_cdf  # noqa: E402

SIGMA, HCA, SHRINK = 12.0, 2.2, 4


def scoring_margins(g: pd.DataFrame) -> tuple[list[float], list[int]]:
    """Pre-game home margin from season-to-date points for/against (70/30 season/last-5, shrunk to league avg)."""
    hist: dict[tuple[str, str], list[tuple[float, float]]] = {}
    league: dict[str, list[float]] = {}
    margins, gps = [], []
    for r in g.itertuples(index=False):
        lg_pts = np.mean(league[r.SEASON_YEAR]) if len(league.get(r.SEASON_YEAR, [])) > 50 else 105.0

        def rate(team, i):
            v = [x[i] for x in hist.get((team, r.SEASON_YEAR), [])]
            if not v:
                return lg_pts, 0
            b = 0.7 * np.mean(v) + 0.3 * np.mean(v[-5:]) if len(v) >= 6 else np.mean(v)
            return (len(v) * b + SHRINK * lg_pts) / (len(v) + SHRINK), len(v)

        (oh, n1), (dh, _), (oa, n2), (da, _) = rate(r.home, 0), rate(r.home, 1), rate(r.away, 0), rate(r.away, 1)
        margins.append(oh * da / lg_pts - oa * dh / lg_pts + HCA)
        gps.append(min(n1, n2))
        hist.setdefault((r.home, r.SEASON_YEAR), []).append((r.home_pts, r.away_pts))
        hist.setdefault((r.away, r.SEASON_YEAR), []).append((r.away_pts, r.home_pts))
        league.setdefault(r.SEASON_YEAR, []).extend([r.home_pts, r.away_pts])
    return margins, gps


def report(name, m, y):
    p = np.clip(np.array([norm_cdf(x / SIGMA) for x in m]), 1e-6, 1 - 1e-6)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    print(f"{name:<34} accuracy {((p > .5) == y).mean():.4f}  log loss {ll:.4f}")


def main():
    g, _ = elo.run_elo(elo.pair_games(pd.read_csv(CSV, usecols=COLS)))
    g["m_model"], g["gp"] = scoring_margins(g)
    g["m_elo"] = [elo.elo_margin(h, a) for h, a in zip(g.elo_home_pre, g.elo_away_pre)]
    t = g[g.SEASON_YEAR >= "2011-12"]
    y = (t.home_pts > t.away_pts).astype(float).to_numpy()
    act = (t.home_pts - t.away_pts).to_numpy()
    best = min(((np.sqrt(((act - (w := np.maximum(f, k / (t.gp + k))) * t.m_elo - (1 - w) * t.m_model) ** 2).mean()), k, f)
                for k in [2, 5, 10, 20, 40, 80] for f in [0, .2, .3, .4, .5, .6, .7]))
    _, k, f = best
    w = np.maximum(f, k / (t.gp + k))
    report("scoring model", t.m_model, y)
    report("Elo", t.m_elo, y)
    report(f"blend max({f}, {k}/(gp+{k}))", w * t.m_elo + (1 - w) * t.m_model, y)


if __name__ == "__main__":
    main()
