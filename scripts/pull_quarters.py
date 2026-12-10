"""Per-quarter player box scores for whole NBA seasons, rebuilt from ESPN play-by-play (engine/quarters.py).

    python scripts/pull_quarters.py 2025 2026 2027      # season END years

For every game day in data/bref/schedule_<year>.json: ESPN scoreboard -> game ids -> summary (play-by-play + box).
Slim raw copies go to data/espn_pbp/<year>/<id>.json.gz (git-ignored, lets the parser be re-run offline); output is
data/player_quarters_<season>.csv.gz, plus a validation report: how many players' quarter totals differ from ESPN's
official full-game box score, per stat.
"""
from __future__ import annotations

import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import quarters  # noqa: E402
from engine.common import http_json  # noqa: E402

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
RAW = ROOT / "data/espn_pbp"


def game_ids(day: str) -> list[tuple[str, str]]:
    sb = http_json(f"{BASE}/scoreboard", {"dates": day.replace("-", "")})
    out = []
    for ev in sb.get("events", []):
        st = ev["competitions"][0]["status"]["type"]
        typ = (ev.get("season") or {}).get("type")
        if st.get("completed") and typ in (2, 3, 5):          # regular season, postseason, play-in
            out.append((ev["id"], {2: "regular", 3: "postseason", 5: "play-in"}[typ]))
    return out


def fetch(year: int, gid: str) -> dict:
    path = RAW / str(year) / f"{gid}.json.gz"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    s = http_json(f"{BASE}/summary", {"event": gid})
    slim = {"header": {"id": s["header"]["id"], "competitions": [{"date": s["header"]["competitions"][0]["date"]}]},
            "boxscore": {"players": s["boxscore"].get("players", [])},
            "plays": [{k: p[k] for k in ("type", "text", "period", "clock", "scoringPlay", "scoreValue", "shootingPlay",
                                         "pointsAttempted", "participants", "team") if k in p} for p in s.get("plays", [])]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(slim).encode()))
    return slim


def season(year: int) -> None:
    sched = json.loads((ROOT / f"data/bref/schedule_{year}.json").read_text())
    days = sorted({g["date"] for g in sched if g["home_pts"] is not None})
    with ThreadPoolExecutor(8) as ex:
        ids = [g for day_ids in ex.map(game_ids, days) for g in day_ids]
    print(f"{year}: {len(days)} days, {len(ids)} games", flush=True)
    rows, bad, failed = [], {}, []

    def one(item):
        gid, typ = item
        try:
            s = fetch(year, gid)
            r = quarters.parse_game(s)
            tip = pd.Timestamp(s["header"]["competitions"][0]["date"]).tz_convert("America/New_York")
            return gid, typ, tip.date().isoformat(), r, quarters.validate(s, r)     # NBA game dates are US Eastern
        except Exception as e:  # noqa: BLE001
            return gid, typ, None, None, f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(8) as ex:
        for i, (gid, typ, d, r, v) in enumerate(ex.map(one, ids), 1):
            if r is None:
                failed.append((gid, v))
                continue
            for row in r:
                row.update(date=d, game_type=typ)
            rows += r
            for k, n in v.items():
                bad[k] = bad.get(k, 0) + n
            if i % 200 == 0:
                print(f"  {year}: {i}/{len(ids)}", flush=True)
    df = pd.DataFrame(rows)
    end = year
    out = ROOT / f"data/player_quarters_{end - 1}-{str(end)[2:]}.csv.gz"
    cols = ["date", "game_id", "game_type", "team", "athlete_id", "name", "period"] + quarters.STATS
    df[cols].sort_values(["date", "game_id", "team", "name", "period"]).to_csv(out, index=False)
    players = bad.pop("players", 0)
    print(f"{year}: wrote {out.name}: {len(df)} player-quarters, {df.game_id.nunique()} games; failed {len(failed)} {failed[:3]}")
    print(f"  validation vs ESPN official box ({players} player-games): mismatches per stat "
          + ", ".join(f"{k} {n} ({100 * n / max(players, 1):.2f}%)" for k, n in bad.items()), flush=True)


if __name__ == "__main__":
    for y in [int(a) for a in sys.argv[1:]] or [2025, 2026, 2027]:
        season(y)
