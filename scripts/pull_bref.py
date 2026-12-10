"""Download NBA team box scores from Basketball-Reference for seasons the 2010-2024 CSVs don't cover.

    python scripts/pull_bref.py 2025 2026 2027            # season END years (2027 = 2026-27, played games so far)
    python scripts/pull_bref.py --players 2025 2026 2027  # player box scores instead of team box scores

Writes data/bref/schedule_<year>.json and data/bref/box_<YYYY-MM-DD>.json (one per game day, skipped if
already present). Basketball-Reference blocks IPs above ~20 requests/minute, so requests are spaced 3.5 s.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from basketball_reference_web_scraper import client

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/bref"
SPACING = 3.5
ET = ZoneInfo("America/New_York")


def _plain(v):
    return v.value if hasattr(v, "value") else v


def call(fn, **kw):
    for i in range(4):
        try:
            r = fn(**kw)
            time.sleep(SPACING)
            return r
        except Exception as e:  # noqa: BLE001
            wait = 60 * (i + 1) if "429" in str(e) else 10 * (i + 1)
            print(f"  retry {fn.__name__} {kw} in {wait}s: {type(e).__name__} {str(e)[:80]}", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gave up: {fn.__name__} {kw}")


def schedule(year: int) -> list[dict]:
    path = OUT / f"schedule_{year}.json"
    rows = [{"date": g["start_time"].astimezone(ET).date().isoformat(), "home": _plain(g["home_team"]),
             "away": _plain(g["away_team"]), "home_pts": g["home_team_score"], "away_pts": g["away_team_score"]}
            for g in call(client.season_schedule, season_end_year=year)]
    path.write_text(json.dumps(rows))
    return rows


def main(years: list[int], players: bool = False) -> None:
    prefix, fn = ("players", client.player_box_scores) if players else ("box", client.team_box_scores)
    OUT.mkdir(parents=True, exist_ok=True)
    today = date.today()
    for y in years:
        days = sorted({g["date"] for g in schedule(y) if g["home_pts"] is not None and g["date"] < today.isoformat()})
        todo = [d for d in days if not (OUT / f"{prefix}_{d}.json").exists()]
        print(f"{y}: {len(days)} game days, {len(todo)} to fetch (~{len(todo) * SPACING / 60:.0f} min)", flush=True)
        for i, d in enumerate(todo, 1):
            dd = datetime.fromisoformat(d)
            rows = call(fn, day=dd.day, month=dd.month, year=dd.year)
            (OUT / f"{prefix}_{d}.json").write_text(json.dumps([{k: _plain(v) for k, v in r.items()} for r in rows]))
            if i % 20 == 0:
                print(f"  {y}: {i}/{len(todo)} ({d})", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--players"]
    main([int(a) for a in args] or [2025, 2026, 2027], players="--players" in sys.argv)
