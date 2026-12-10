"""Build pre-tip-off Elo features into SQLite.

    python scripts/build_elo.py                       # from third_party/NBA-Data-2010-2024 (offline)
    python scripts/build_elo.py --live 2025-26        # append a season pulled from stats.nba.com via nba_api

Writes table `elo_games` (one row per game, pre-game ratings + Elo home win probability) and
`elo_current` (latest rating per team) to data/nba.sqlite.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import elo  # noqa: E402

CSV = ROOT / "third_party/NBA-Data-2010-2024/regular_season_totals_2010_2024.csv"
COLS = ["TEAM_ID", "GAME_ID", "GAME_DATE", "SEASON_YEAR", "TEAM_ABBREVIATION", "MATCHUP", "PTS"]


def live_season(season: str, tries: int = 4) -> pd.DataFrame:
    """One season of team game logs from stats.nba.com, with backoff (the site throttles hard)."""
    from nba_api.stats.endpoints import leaguegamefinder
    for i in range(tries):
        try:
            df = leaguegamefinder.LeagueGameFinder(season_nullable=season, league_id_nullable="00",
                                                   season_type_nullable="Regular Season", timeout=30).get_data_frames()[0]
            df["SEASON_YEAR"] = season
            return df[COLS]
        except Exception as err:  # noqa: BLE001
            print(f"nba_api attempt {i + 1} failed: {err}", file=sys.stderr)
            time.sleep(2 ** i * 3)
    raise SystemExit("stats.nba.com unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", nargs="*", default=[], help="extra seasons to pull via nba_api, e.g. 2024-25 2025-26")
    ap.add_argument("--db", default=str(ROOT / "data/nba.sqlite"))
    args = ap.parse_args()

    frames = [pd.read_csv(CSV, usecols=COLS)] if CSV.exists() else []
    if not frames:
        print(f"{CSV} missing: run scripts/fetch_third_party.sh (or use --live)", file=sys.stderr)
    frames += [live_season(s) for s in args.live]
    if not frames:
        raise SystemExit("no input data")
    games, ratings = elo.run_elo(elo.pair_games(pd.concat(frames, ignore_index=True)))

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.db) as con:
        games.to_sql("elo_games", con, if_exists="replace", index=False)
        pd.DataFrame(sorted(ratings.items()), columns=["team", "elo"]).to_sql("elo_current", con, if_exists="replace", index=False)
    hit = ((games.p_home > 0.5) == (games.home_pts > games.away_pts)).mean()
    print(f"{len(games)} games -> {args.db}  accuracy {hit:.3f}  log loss {elo.log_loss(games):.4f}")


if __name__ == "__main__":
    main()
