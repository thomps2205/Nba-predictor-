"""Flatten data/bref/players_<date>.json into data/player_box_scores_bref.csv (one row per player per game), then
cross-check it against the ESPN-derived per-quarter data (data/player_quarters_*.csv.gz summed per game):
two independent sources agreeing is the validation."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.common import norm_name  # noqa: E402

BREF = ROOT / "data/bref"
REN = {"made_field_goals": "fgm", "attempted_field_goals": "fga", "made_three_point_field_goals": "fg3m",
       "attempted_three_point_field_goals": "fg3a", "made_free_throws": "ftm", "attempted_free_throws": "fta",
       "offensive_rebounds": "oreb", "defensive_rebounds": "dreb", "assists": "ast", "steals": "stl", "blocks": "blk",
       "turnovers": "tov", "personal_fouls": "pf"}


def season_of(d: str) -> str:
    y, m = int(d[:4]), int(d[5:7])
    s = y if m >= 8 else y - 1
    return f"{s}-{str(s + 1)[2:]}"


rows = []
for f in sorted(BREF.glob("players_*.json")):
    d = f.stem.split("_")[1]
    for r in json.loads(f.read_text()):
        rows.append({"season": season_of(d), "date": d, "slug": r["slug"], "name": r["name"], "team": r["team"].title(),
                     "opponent": r["opponent"].title(), "home": r["location"] == "HOME", "won": r["outcome"] == "WIN",
                     "min": round(r["seconds_played"] / 60, 2), **{v: r[k] for k, v in REN.items()},
                     "plus_minus": r.get("plus_minus"), "game_score": r.get("game_score")})
df = pd.DataFrame(rows)
df["pts"] = 2 * df.fgm + df.fg3m + df.ftm
df["reb"] = df.oreb + df.dreb
team = pd.read_csv(ROOT / "data/team_box_scores_bref.csv")[["date", "team", "game_type"]].drop_duplicates()
df = df.merge(team, on=["date", "team"], how="left")
cols = ["season", "date", "game_type", "team", "opponent", "home", "won", "slug", "name", "min", "pts", "reb", "ast",
        "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "stl", "blk", "tov", "pf", "plus_minus", "game_score"]
out = ROOT / "data/player_box_scores_bref.csv"
df[cols].sort_values(["date", "team", "name"]).to_csv(out, index=False)
print(f"{out.name}: {len(df)} player-games")
print(df.groupby(["season", "game_type"], dropna=False).agg(rows=("slug", "size"), players=("slug", "nunique")).to_string())

# cross-check against ESPN play-by-play quarters (summed per player-game)
q = pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob("data/player_quarters_*.csv.gz"))])
qs = q.groupby(["date", "name"], as_index=False)[["min", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]].sum()
qs["key"] = qs.name.map(norm_name)
df["key"] = df.name.map(norm_name)
played = df[df["min"] > 0]
m = played.merge(qs, on=["date", "key"], suffixes=("", "_espn"))
print(f"\ncross-check: {len(m)} of {len(played)} Basketball-Reference player-games matched to ESPN by date + name")
for c in ["pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]:
    print(f"  {c:<5} identical in {100 * (m[c] == m[c + '_espn']).mean():.2f}%")
print(f"  min   within 1 minute in {100 * ((m['min'] - m['min_espn']).abs() <= 1).mean():.2f}%")
unmatched = played[~played.set_index(["date", "key"]).index.isin(m.set_index(["date", "key"]).index)]
print("  unmatched examples:", unmatched.name.value_counts().head(8).to_dict())
