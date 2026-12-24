"""1st-quarter / 1st-half player stats and projections (NBA), built from ESPN play-by-play, never full game / 4.

Per finished game the summary's play-by-play is boiled down to each player's points, rebounds, assists and
minutes in every quarter: points from scoring plays, assists from the second participant on a made shot,
rebounds from rebound plays, minutes from the starters plus every substitution's game clock. Cached 30 days.

Projection for a period = the player's full-game projection (minutes-capped, team-anchored) x his own share of
that stat in the period over his recent games, shrunk toward the league share for his role (starters play a far
bigger share of the 1st quarter than bench players). Team totals are then held to the period's minutes (60 for a
quarter, 120 for a half) and the players' points to the team's projected 1Q / 1H score.
"""

from __future__ import annotations

from .common import cache_fresh, cache_read, cache_write, http_json, num
from .espn import SITE, League

TTL_FINAL = 30 * 24 * 3600
PERIODS = {"1Q": [1], "1H": [1, 2]}
PERIOD_MIN = {"1Q": 12.0, "1H": 24.0}       # minutes per player-slot in the period
STATS = ("PTS", "REB", "AST")
PRIOR_GAMES = 5
# fallback role shares (share of a full-game stat that lands in the period) when no league sample is loaded
ROLE_PRIOR = {("1Q", True): 0.28, ("1Q", False): 0.17, ("1H", True): 0.52, ("1H", False): 0.45}


def _clock_secs(c) -> float:
    txt = str((c or {}).get("displayValue", "")) if isinstance(c, dict) else str(c or "")
    try:
        if ":" in txt:
            mm, ss = txt.split(":")
            return int(mm) * 60 + float(ss)
        return float(txt or 0)
    except ValueError:
        return 0.0


def _compact(raw: dict) -> dict:
    """{"final": bool, "players": {pid: {"team", "starter", "q": {period: [pts, reb, ast, min]}}}}"""
    players: dict = {}
    starters: dict = {}
    for team in (raw.get("boxscore") or {}).get("players", []) or []:
        tid = str((team.get("team") or {}).get("id", ""))
        for blk in team.get("statistics", []) or []:
            for a in blk.get("athletes", []) or []:
                pid = str((a.get("athlete") or {}).get("id", ""))
                if not pid:
                    continue
                players.setdefault(pid, {"team": tid, "starter": bool(a.get("starter")), "q": {},
                                         "dnp": bool(a.get("didNotPlay"))})
                if a.get("starter"):
                    starters.setdefault(tid, set()).add(pid)

    def row(pid, per):
        p = players.setdefault(pid, {"team": "", "starter": False, "q": {}, "dnp": False})
        return p["q"].setdefault(str(per), [0.0, 0.0, 0.0, 0.0])

    on: dict = {t: set(s) for t, s in starters.items()}   # on-court sets, carried period to period
    since: dict = {}                                      # pid -> elapsed seconds when he last came on
    period_len = 720.0
    cur = 1
    for t, s in on.items():
        for pid in s:
            since[pid] = 0.0

    def close_period(per):
        for t, s in on.items():
            for pid in s:
                row(pid, per)[3] += (period_len - since.get(pid, 0.0)) / 60.0
                since[pid] = 0.0

    for p in raw.get("plays", []) or []:
        per = int(num(((p.get("period") or {}).get("number")), 0) or 0)
        if per <= 0:
            continue
        if per != cur:
            close_period(cur)
            cur = per
            period_len = 720.0 if per <= 4 else 300.0
        elapsed = period_len - _clock_secs(p.get("clock"))
        typ = str((p.get("type") or {}).get("text", "")).lower()
        parts = [str((x.get("athlete") or {}).get("id", "")) for x in (p.get("participants") or [])]
        tid = str((p.get("team") or {}).get("id", ""))
        if "substitution" in typ and len(parts) >= 2:
            inn, out = parts[0], parts[1]
            if out in on.get(tid, set()):
                row(out, per)[3] += max(0.0, elapsed - since.get(out, 0.0)) / 60.0
                on[tid].discard(out)
            on.setdefault(tid, set()).add(inn)
            since[inn] = elapsed
            continue
        if parts and parts[0] and tid and parts[0] not in on.setdefault(tid, set()):
            # acted without a logged sub-in (quarter-start changes are often unlogged): he was on the floor
            on[tid].add(parts[0])
            since.setdefault(parts[0], 0.0)
        if p.get("scoringPlay") and parts and parts[0]:
            row(parts[0], per)[0] += num(p.get("scoreValue"))
            if len(parts) > 1 and parts[1] and "assist" in str(p.get("text", "")).lower():
                row(parts[1], per)[2] += 1
        elif "rebound" in typ and parts and parts[0] and "team" not in typ:
            row(parts[0], per)[1] += 1
    close_period(cur)
    st = ((((raw.get("header") or {}).get("competitions") or [{}])[0].get("status") or {}).get("type") or {})
    return {"final": bool(st.get("completed")) or st.get("state") == "post", "players": players}


def period_box(lg: League, event_id: str) -> dict:
    """Per-player per-quarter stats for one game (finished games cached 30 days, live ones 2 minutes)."""
    key = f"pbox|{lg.key}|{event_id}"
    got = cache_read(key)
    if got is not None and (got.get("final") and cache_fresh(key, TTL_FINAL) or cache_fresh(key, 120)):
        return got
    raw = http_json(f"{SITE}/{lg.sport}/{lg.league}/summary", {"event": event_id}, retries=1)
    out = _compact(raw)
    cache_write(key, out)
    return out


def period_line(box: dict, pid: str, period: str) -> list[float] | None:
    """[pts, reb, ast, min] for the player in the period of one game, None if he didn't play."""
    p = (box.get("players") or {}).get(str(pid))
    if not p or p.get("dnp"):
        return None
    tot = [0.0, 0.0, 0.0, 0.0]
    for q in PERIODS[period]:
        v = p["q"].get(str(q))
        if v:
            tot = [a + b for a, b in zip(tot, v)]
    full = [0.0, 0.0, 0.0, 0.0]
    for v in p["q"].values():
        full = [a + b for a, b in zip(full, v)]
    return tot if full[3] > 0 or any(full[:3]) else None


def full_line(box: dict, pid: str) -> list[float] | None:
    p = (box.get("players") or {}).get(str(pid))
    if not p or p.get("dnp"):
        return None
    full = [0.0, 0.0, 0.0, 0.0]
    for v in p["q"].values():
        full = [a + b for a, b in zip(full, v)]
    return full if full[3] > 0 or any(full[:3]) else None


def league_shares(boxes: list[dict], period: str) -> dict:
    """Share of each stat (and minutes) that lands in the period, by role, over every player in the boxes."""
    acc = {}
    for b in boxes:
        for pid, p in (b.get("players") or {}).items():
            pl, fl = period_line(b, pid, period), full_line(b, pid)
            if not pl or not fl:
                continue
            a = acc.setdefault(bool(p.get("starter")), [[0.0] * 4, [0.0] * 4])
            a[0] = [x + y for x, y in zip(a[0], pl)]
            a[1] = [x + y for x, y in zip(a[1], fl)]
    out = {}
    for role in (True, False):
        if role in acc and acc[role][1][3] > 0:
            num_, den = acc[role]
            out[role] = [num_[i] / den[i] if den[i] > 0 else ROLE_PRIOR[(period, role)] for i in range(4)]
        else:
            out[role] = [ROLE_PRIOR[(period, role)]] * 4
    return out


def player_period(boxes: list[dict], pid: str, period: str) -> dict:
    """His period history (newest first) and full-game totals over the games he played."""
    hist, full, starter = [], [], None
    for b in boxes:
        pl, fl = period_line(b, pid, period), full_line(b, pid)
        if pl is None or fl is None:
            continue
        hist.append(pl)
        full.append(fl)
        if starter is None:
            starter = bool((b["players"].get(str(pid)) or {}).get("starter"))
    return {"hist": hist, "full": full, "starter": bool(starter)}


def project(rows: list[dict], team_boxes: dict, period: str, team_score: dict) -> dict:
    """{player id: {"PTS","REB","AST","PRA","MIN","hist": {m: [...]}, "starter", "n"}} for a game's prop rows.
    rows: full-game prop rows (P_PTS / P_REB / P_AST and DBG proj_min). team_boxes: {team abbr: [boxes]}.
    team_score: {team abbr: projected points in the period}."""
    out = {}
    by_team: dict = {}
    for r in rows:
        boxes = team_boxes.get(r["Team"]) or []
        if not boxes:
            continue
        lg_sh = league_shares(boxes, period)
        pp = player_period(boxes, r["Id"], period)
        role = pp["starter"]
        n = len(pp["hist"])
        proj = {}
        for i, m in enumerate(STATS + ("MIN",)):
            prior = lg_sh[role][i]
            num_ = sum(h[i] for h in pp["hist"])
            den = sum(f[i] for f in pp["full"])
            emp = num_ / den if den > 0 else prior
            w = n / (n + PRIOR_GAMES)
            share = w * emp + (1 - w) * prior
            if m == "MIN":
                base = (r.get("DBG") or {}).get("proj_min")
                proj[m] = share * base if base else None
            else:
                proj[m] = share * float(r.get(f"P_{m}") or 0.0)
        proj["hist"] = {m: [h[i] for h in pp["hist"]][:10] for i, m in enumerate(STATS)}
        proj["hist"]["PRA"] = [h[0] + h[1] + h[2] for h in pp["hist"]][:10]
        proj["starter"], proj["n"] = role, n
        out[r["Id"]] = proj
        by_team.setdefault(r["Team"], []).append(r["Id"])
    # team caps: minutes (5 slots x period length) and points (the team's projected period score)
    for team, ids in by_team.items():
        mins = sum(out[i]["MIN"] or 0.0 for i in ids)
        cap = 5 * PERIOD_MIN[period]
        ms = min(1.0, cap / mins) if mins > 0 else 1.0
        for i in ids:
            for m in STATS + ("MIN",):
                if out[i].get(m) is not None:
                    out[i][m] *= ms
        tp = team_score.get(team)
        pts = sum(out[i]["PTS"] for i in ids)
        ps = min(1.0, tp / pts) if tp and pts > 0 else 1.0
        for i in ids:
            out[i]["PTS"] *= ps
            out[i]["PRA"] = out[i]["PTS"] + out[i]["REB"] + out[i]["AST"]
            out[i]["scales"] = (ms, ps)
    return out


def actual(box: dict, pid: str, period: str, m: str) -> float | None:
    """The player's stat in the period of a finished game (for grading 1Q / 1H picks)."""
    pl = period_line(box, pid, period)
    if pl is None:
        return None
    return {"PTS": pl[0], "REB": pl[1], "AST": pl[2], "PRA": pl[0] + pl[1] + pl[2]}.get(m)
