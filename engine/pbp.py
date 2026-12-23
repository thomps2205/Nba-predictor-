"""Play-by-play splits from ESPN game summaries (free): what a player does by play type, and what tonight's
opponent gives up on the same plays.

NBA: every field-goal attempt is put in a zone (at the rim, paint, mid-range, three) from the play text, so a
player's shot diet and FG% by zone can sit next to the opponent's FG% allowed in each zone and the league mark.
NFL: every run is bucketed by direction (outside / inside / up the middle) and every pass by depth and side
(short / deep, left / middle / right), with yards per carry or per target, against what the defense allows.

Each finished game's summary is fetched once and boiled down to a compact list of plays, cached for 30 days, so a
matchup costs about 16 summary requests the first time (8 recent games per team) and nothing after.
"""

from __future__ import annotations

import re
from datetime import date

from .common import cache_fresh, cache_read, cache_write, http_json, norm_name, num
from .espn import SITE, League, team_schedule

TTL_FINAL = 30 * 24 * 3600
N_GAMES = 8

NBA_ZONES = ["At the rim", "Paint (5-13 ft)", "Mid-range", "Three"]
NFL_RUN = ["Outside (end)", "Inside (tackle/guard)", "Up the middle"]
NFL_PASS = [f"{d} {s}" for d in ("Short", "Deep") for s in ("left", "middle", "right")]


# --------------------------------------------------------------------------
# Fetch + compact
# --------------------------------------------------------------------------
def recent_event_ids(lg: League, team_id: str, before: date, n: int = N_GAMES) -> list[str]:
    """The team's last n completed games before `before` (ESPN team schedule)."""
    from .common import to_et_date

    raw = team_schedule(lg, team_id)
    out = []
    for ev in raw.get("events", []) or []:
        comp = (ev.get("competitions") or [{}])[0]
        st = ((comp.get("status") or ev.get("status") or {}).get("type") or {})
        d = to_et_date(ev.get("date") or comp.get("date"))
        if d is None or d >= before or not (st.get("completed") or st.get("state") == "post"):
            continue
        out.append((d, str(ev.get("id"))))
    out.sort(reverse=True)
    return [e for _, e in out[:n]]


def _nba_zone(text: str, typ: str) -> str | None:
    t = f"{text} {typ}".lower()
    if "free throw" in t:
        return None
    if "three point" in t or "3-pt" in t or "3pt" in t:
        return "Three"
    if any(w in t for w in ("dunk", "layup", "lay up", "tip shot", "tip-in", "putback", "alley oop", "alley-oop")):
        return "At the rim"
    ft = re.search(r"(\d+)-foot", t)
    if ft:
        d = int(ft.group(1))
        return "At the rim" if d <= 4 else ("Paint (5-13 ft)" if d <= 13 else "Mid-range")
    if any(w in t for w in ("hook", "floater", "finger roll")):
        return "Paint (5-13 ft)"
    if "jump" in t or "jumper" in t or "fadeaway" in t or "pullup" in t or "pull-up" in t:
        return "Mid-range"
    return None


def _compact_nba(raw: dict) -> list:
    out = []
    for p in raw.get("plays", []) or []:
        if not p.get("shootingPlay") and "shot" not in str((p.get("type") or {}).get("text", "")).lower():
            continue
        text = str(p.get("text", ""))
        zone = _nba_zone(text, str((p.get("type") or {}).get("text", "")))
        if not zone:
            continue
        parts = p.get("participants") or []
        shooter = str(((parts[0] if parts else {}).get("athlete") or {}).get("id", ""))
        made = bool(p.get("scoringPlay")) or " makes " in f" {text.lower()} "
        out.append([str((p.get("team") or {}).get("id", "")), shooter, zone, int(made)])
    return out


_RUN_DIR = re.compile(r"([A-Z][a-zA-Z]{0,2}\.\s?[A-Z][A-Za-z'\-]+)\s+(left end|right end|left tackle|right tackle|"
                      r"left guard|right guard|up the middle|middle)\b")
_PASS = re.compile(r"([A-Z][a-zA-Z]{0,2}\.\s?[A-Z][A-Za-z'\-]+)\s+pass\s+(?:incomplete\s+)?(short|deep)\s+"
                   r"(left|middle|right)(?:\s+(?:to|intended for)\s+([A-Z][a-zA-Z]{0,2}\.\s?[A-Z][A-Za-z'\-]+))?")


def _yards(p: dict, text: str) -> float:
    if p.get("statYardage") is not None:
        return num(p.get("statYardage"))
    m = re.search(r"for (-?\d+) yards?", text)
    if m:
        return float(m.group(1))
    m = re.search(r"loss of (\d+)", text)
    return -float(m.group(1)) if m else 0.0


def _compact_nfl(raw: dict) -> list:
    out = []
    drives = (raw.get("drives") or {}).get("previous") or []
    for dr in drives:
        off = str((dr.get("team") or {}).get("id", ""))
        for p in dr.get("plays", []) or []:
            text = str(p.get("text", ""))
            if "NO PLAY" in text.upper() or "penalty" in text.lower() and "declined" not in text.lower():
                continue
            team = str(((p.get("start") or {}).get("team") or {}).get("id", "")) or off
            m = _PASS.search(text)
            if m:
                qb, depth, side, rec = m.groups()
                comp = "incomplete" not in text.lower() and "intercepted" not in text.lower()
                out.append([team, "pass", f"{depth.title()} {side}", _key(qb), _key(rec) if rec else "",
                            _yards(p, text) if comp else 0.0, int(comp)])
                continue
            m = _RUN_DIR.search(text)
            if m:
                who, d = m.groups()
                bucket = ("Outside (end)" if "end" in d else "Up the middle" if "middle" in d
                          else "Inside (tackle/guard)")
                out.append([team, "run", bucket, _key(who), "", _yards(p, text), 1])
    return out


def _key(abbr_name: str | None) -> str:
    """'J.Mixon' / 'Joe Mixon' -> 'j mixon' (first initial + last name), how NFL play text names players."""
    if not abbr_name:
        return ""
    parts = re.sub(r"[^a-z ]", " ", norm_name(abbr_name.replace(".", ". "))).split()
    if not parts:
        return ""
    return f"{parts[0][0]} {parts[-1]}"


def name_key(full_name: str) -> str:
    return _key(full_name)


def game_plays(lg: League, event_id: str) -> list:
    """Compact plays for one finished game (cached 30 days)."""
    key = f"pbp|{lg.key}|{event_id}"
    if cache_fresh(key, TTL_FINAL):
        got = cache_read(key)
        if got is not None:
            return got
    raw = http_json(f"{SITE}/{lg.sport}/{lg.league}/summary", {"event": event_id}, retries=1)
    plays = _compact_nba(raw) if lg.kind == "basketball" else _compact_nfl(raw) if lg.kind == "football" else []
    cache_write(key, plays)
    return plays


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------
def nba_shot_splits(team_games: dict, team_id: str, opp_id: str, pid: str) -> dict:
    """team_games: {team id: [compact plays of its recent games]}.
    Returns per zone: player attempts/makes, opponent allowed attempts/makes, league (all fetched games)."""
    zones = {z: {"pa": 0, "pm": 0, "oa": 0, "om": 0, "la": 0, "lm": 0} for z in NBA_ZONES}
    seen = set()
    for tid, games in team_games.items():
        for g in games:
            for team, shooter, zone, made in g:
                if zone not in zones:
                    continue
                if tid == team_id and shooter == str(pid):
                    zones[zone]["pa"] += 1
                    zones[zone]["pm"] += made
                if tid == opp_id and team != opp_id:
                    zones[zone]["oa"] += 1
                    zones[zone]["om"] += made
            gid = id(g)
            if gid not in seen:
                seen.add(gid)
                for team, shooter, zone, made in g:
                    if zone in zones:
                        zones[zone]["la"] += 1
                        zones[zone]["lm"] += made
    return zones


def nfl_splits(team_games: dict, team_id: str, opp_id: str, player_key: str, role: str) -> dict:
    """role: 'run' (rusher), 'rec' (target) or 'pass' (QB). Per bucket: player plays/yards(/catches), defense
    allowed plays/yards in the same bucket, and the league rate across all fetched games."""
    buckets = NFL_RUN if role == "run" else NFL_PASS
    out = {b: {"n": 0, "yds": 0.0, "c": 0, "on": 0, "oyds": 0.0, "ln": 0, "lyds": 0.0} for b in buckets}
    kind = "run" if role == "run" else "pass"
    seen = set()
    for tid, games in team_games.items():
        for g in games:
            for team, typ, bucket, who, rec, yds, comp in g:
                if typ != kind or bucket not in out:
                    continue
                me = (who == player_key) if role in ("run", "pass") else (rec == player_key)
                if tid == team_id and team == team_id and me:
                    out[bucket]["n"] += 1
                    out[bucket]["yds"] += yds
                    out[bucket]["c"] += comp
                if tid == opp_id and team != opp_id:
                    out[bucket]["on"] += 1
                    out[bucket]["oyds"] += yds
            if id(g) not in seen:
                seen.add(id(g))
                for team, typ, bucket, who, rec, yds, comp in g:
                    if typ == kind and bucket in out:
                        out[bucket]["ln"] += 1
                        out[bucket]["lyds"] += yds
    return out
