"""Flatten data/bref (Basketball-Reference downloads) into one team-game CSV per run:
data/team_box_scores_bref.csv: one row per team per game with opponent, home/away, regular season vs postseason,
the full box score and Basketball-Reference's advanced rates. Rebuild after scripts/pull_bref.py."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BREF = ROOT / "data/bref"
rows = []
for sf in sorted(BREF.glob("schedule_*.json")):
    end = int(sf.stem.split("_")[1])
    sched = [g for g in json.loads(sf.read_text()) if g["home_pts"] is not None]
    count: dict[str, int] = {}
    for g in sorted(sched, key=lambda g: g["date"]):
        box_file = BREF / f"box_{g['date']}.json"
        box = {b["team"]: b for b in json.loads(box_file.read_text())} if box_file.exists() else {}
        for team, opp, home, pts, opp_pts in [(g["home"], g["away"], True, g["home_pts"], g["away_pts"]),
                                              (g["away"], g["home"], False, g["away_pts"], g["home_pts"])]:
            count[team] = count.get(team, 0) + 1
            b = box.get(team, {})
            rows.append({"season": f"{end - 1}-{str(end)[2:]}", "date": g["date"], "team": team.title(),
                         "opponent": opp.title(), "home": home, "game_type": None,
                         "points": pts, "opponent_points": opp_pts, "won": pts > opp_pts,
                         **{k: v for k, v in b.items() if k not in ("team", "outcome", "points")}})
df = pd.DataFrame(rows)
# Regular season ends on the date the last team plays its 82nd game (the NBA Cup final doesn't count toward 82,
# so a per-team game count alone would mislabel it). Later games are play-in / playoffs.
nth = df.sort_values("date").groupby(["season", "team"]).cumcount() + 1
reg_end = df[nth == 82].groupby("season").date.max()
df["game_type"] = ["regular" if s not in reg_end or d <= reg_end[s] else "postseason" for s, d in zip(df.season, df.date)]
out = ROOT / "data/team_box_scores_bref.csv"
df.to_csv(out, index=False)
print(f"{out}: {len(df)} team-games; by season/type:\n{df.groupby(['season', 'game_type']).size().to_string()}")
missing = df.made_field_goals.isna().sum()
print(f"rows without a box score: {missing}")
sys.exit(0)
