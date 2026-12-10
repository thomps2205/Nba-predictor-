"""Write engine/data/elo_seed.json: end-of-season Elo per franchise (keyed by nickname, e.g. "celtics"),
the starting point the app walks forward from with ESPN results. Re-run after adding newer seasons:

    python scripts/make_elo_seed.py                     # 2010-11 .. 2023-24 from third_party CSVs
    python scripts/make_elo_seed.py --live 2024-25      # plus seasons pulled via nba_api
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_elo import COLS, CSV, live_season  # noqa: E402
from nba_api.stats.static import teams as static_teams  # noqa: E402

from engine import elo  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--live", nargs="*", default=[])
args = ap.parse_args()
frames = [pd.read_csv(CSV, usecols=COLS)] + [live_season(s) for s in args.live]
df = pd.concat(frames, ignore_index=True)
games, ratings = elo.run_elo(elo.pair_games(df))
nick = {t["abbreviation"]: t["nickname"].lower() for t in static_teams.get_teams()}
seed = {"season": str(games.SEASON_YEAR.max()), "through": str(games.GAME_DATE.max()),
        "ratings": {nick[a]: round(r, 3) for a, r in sorted(ratings.items())}}
out = ROOT / "engine/data/elo_seed.json"
out.write_text(json.dumps(seed, indent=1) + "\n")
print(f"wrote {out}: {len(seed['ratings'])} teams through {seed['through']}")
