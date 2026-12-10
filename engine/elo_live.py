"""Live NBA Elo for tonight's slate.

Starts from engine/data/elo_seed.json (end-of-season ratings built offline by scripts/make_elo_seed.py) and
walks every completed game since then, using ESPN team schedules (past seasons cached 30 days; the current
season shares the app's 3-hour team-schedule cache). Ratings are strictly pre-game for the slate date.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from . import elo, espn
from .common import NOTES, disk_cached, http_json
from .espn import League

SEED_PATH = Path(__file__).with_name("data") / "elo_seed.json"
TTL_TEAMS = 30 * 86400
TTL_PAST_SEASON = 30 * 86400
MAX_WALK_SEASONS = 3   # seed older than this: skip the gap with one extra regression per missing season


def season_end_year(d: date) -> int:
    """2026-27 season -> 2027 (ESPN's `season` parameter). The NBA season starts in October."""
    return d.year + 1 if d.month >= 9 else d.year


def load_seed() -> dict:
    return json.loads(SEED_PATH.read_text())


def _seed_end_year(seed: dict) -> int:
    return int(seed["season"][:4]) + 1          # "2023-24" -> 2024


def team_list(lg: League) -> list[dict]:
    raw = disk_cached(f"teamlist|{lg.key}", TTL_TEAMS, lambda: http_json(f"{espn._base(lg)}/teams"))
    teams = ((raw.get("sports") or [{}])[0].get("leagues") or [{}])[0].get("teams") or []
    return [t.get("team") or t for t in teams]


def _season_key(lg: League, tid: str, year: int) -> str:
    return f"schedule|{lg.key}|{tid}|{year}"


def season_schedule(lg: League, tid: str, year: int, current: int) -> dict:
    if year == current:
        return espn.team_schedule(lg, tid)
    return disk_cached(_season_key(lg, tid, year), TTL_PAST_SEASON,
                       lambda: http_json(f"{espn._base(lg)}/teams/{tid}/schedule", {"season": str(year), "seasontype": "2"}))


def _walk_years(seed: dict, slate_day: date) -> list[int]:
    cur = season_end_year(slate_day)
    return list(range(max(_seed_end_year(seed) + 1, cur - MAX_WALK_SEASONS + 1), cur + 1))


def needed_requests(lg: League, slate_day: date) -> list[tuple]:
    """(cache-key, ttl, fetcher) for the app's prefetch progress bar."""
    try:
        ids = [str(t["id"]) for t in team_list(lg)]
    except Exception:
        return []
    cur = season_end_year(slate_day)
    out = []
    for y in _walk_years(load_seed(), slate_day):
        for tid in ids:
            key = espn.schedule_key(lg, tid) if y == cur else _season_key(lg, tid, y)
            out.append((key, espn.TTL_SCHEDULE if y == cur else TTL_PAST_SEASON,
                        lambda tid=tid, y=y: season_schedule(lg, tid, y, cur)))
    return out


def games_since_seed(lg: League, slate_day: date, seed: dict) -> tuple[pd.DataFrame, dict[str, str]]:
    """One row per completed game before slate_day (home/away = ESPN team id), and ESPN id -> nickname."""
    nick = {str(t["id"]): str(t.get("name", "")).lower() for t in team_list(lg)}
    nick = {k: v for k, v in nick.items() if v in seed["ratings"]}
    cur = season_end_year(slate_day)
    rows, seen = [], set()
    for y in _walk_years(seed, slate_day):
        for tid in nick:
            try:
                raw = season_schedule(lg, tid, y, cur)
            except Exception:
                continue
            for g in espn.parse_completed_games(raw, tid, slate_day):
                if not g["home"] or g["opp"] not in nick:
                    continue
                k = (g["date"], tid, g["opp"])
                if k not in seen:
                    seen.add(k)
                    rows.append((f"{y}-{tid}-{g['date']}", g["date"].isoformat(), str(y), tid, g["opp"], g["pf"], g["pa"]))
    games = pd.DataFrame(rows, columns=["GAME_ID", "GAME_DATE", "SEASON_YEAR", "home", "away", "home_pts", "away_pts"])
    return games.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True), nick


def current_ratings(lg: League, slate_day: date) -> dict:
    """{"ratings": {espn team id: elo}, "games": n walked, "through": last game date} or {} on failure."""
    if lg.key != "NBA":
        return {}
    try:
        seed = load_seed()
        games, nick = games_since_seed(lg, slate_day, seed)
        years = _walk_years(seed, slate_day)
        start = {}
        for tid, name in nick.items():
            r = seed["ratings"][name]
            for _ in range(years[0] - _seed_end_year(seed)):   # one regression per new season (incl. skipped ones)
                r = elo.season_reset(r)
            start[tid] = r
        if games.empty:
            return {"ratings": start, "games": 0, "through": seed["through"]}
        # run_elo regresses when a team's season changes; the first walked season was regressed above, so
        # mark every team as already "in" that season.
        out, ratings = elo.run_elo(games, start, start_season=str(years[0]))
        return {"ratings": ratings, "games": len(out), "through": str(out.GAME_DATE.iloc[-1])}
    except Exception as e:  # noqa: BLE001
        NOTES["elo"] = f"Elo ratings unavailable ({type(e).__name__}); projections use the scoring model alone."
        return {}
