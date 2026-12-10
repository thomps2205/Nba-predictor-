"""Per-quarter player box scores rebuilt from ESPN play-by-play (site.api.espn.com .../summary?event=<id>).

parse_game(summary) -> rows of {game_id, period, athlete_id, name, team, min, pts, fgm, fga, fg3m, fg3a, ftm, fta,
oreb, dreb, reb, ast, stl, blk, tov, pf}. Periods are 1-4, then 5+ for overtimes.

Rules (ESPN play conventions):
* field goal: shootingPlay, not a free throw, not an end-of-quarter "Heave" (the official box leaves those out); shooter = participants[0]; made -> participants[1] assisted;
  missed with "blocks" in the text -> participants[1] blocked it; 3-point attempt when pointsAttempted == 3.
* free throw: type text starts "Free Throw".
* rebounds: "Offensive Rebound" / "Defensive Rebound" with a player (team rebounds have none).
* turnover: "turnover" in the type or text, or a violation in TOV_TYPES -> participants[0]; "steals" -> participants[1] stole it.
* personal foul: "foul" in the type, not a turnover play, not a technical (box-score PF excludes technicals).
* minutes: on-court tracking. Quarter 1 starts with ESPN's starters; later quarters start with whoever acts in the
  quarter before being subbed in (topped up from the previous quarter's closing five).
box_totals(summary) gives ESPN's official full-game box score, used to validate the rebuild.
"""
from __future__ import annotations

# turnover plays whose type/text may not say "turnover" (older ESPN wording: "X bad pass (Y steals)", "X traveling")
TOV_TYPES = {"Traveling", "Double Dribble", "Discontinued Dribble", "Palming", "Illegal Assist", "Offensive Goaltending"}
STATS = ["min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf"]


def _secs(clock: str) -> float:
    if ":" in clock:
        m, s = clock.split(":")
        return int(m) * 60 + float(s)
    return float(clock or 0)


def _period_len(period: int) -> float:
    return 720.0 if period <= 4 else 300.0


def roster(summary: dict) -> dict[str, dict]:
    out = {}
    for side in summary["boxscore"].get("players", []):
        team = side["team"]["abbreviation"]
        for a in side["statistics"][0]["athletes"]:
            out[a["athlete"]["id"]] = {"name": a["athlete"]["displayName"], "team": team,
                                       "starter": bool(a.get("starter")), "dnp": bool(a.get("didNotPlay"))}
    return out


def box_totals(summary: dict) -> dict[str, dict]:
    """ESPN's full-game box score per athlete id, in STATS units."""
    out = {}
    for side in summary["boxscore"].get("players", []):
        st = side["statistics"][0]
        idx = {k: i for i, k in enumerate(st["labels"])}
        for a in st["athletes"]:
            s = a.get("stats") or []
            if not s or any(v in ("--", "") for v in s):
                continue

            def mk(label, part):
                return int(s[idx[label]].split("-")[part])
            out[a["athlete"]["id"]] = {
                "min": float(s[idx["MIN"]] or 0), "pts": int(s[idx["PTS"]]), "fgm": mk("FG", 0), "fga": mk("FG", 1),
                "fg3m": mk("3PT", 0), "fg3a": mk("3PT", 1), "ftm": mk("FT", 0), "fta": mk("FT", 1),
                "oreb": int(s[idx["OREB"]]), "dreb": int(s[idx["DREB"]]), "reb": int(s[idx["REB"]]),
                "ast": int(s[idx["AST"]]), "stl": int(s[idx["STL"]]), "blk": int(s[idx["BLK"]]),
                "tov": int(s[idx["TO"]]), "pf": int(s[idx["PF"]])}
    return out


def parse_game(summary: dict) -> list[dict]:
    game_id = summary["header"]["id"]
    who = roster(summary)
    stats: dict[tuple[int, str], dict] = {}

    def add(period, pid, key, v=1):
        if pid not in who:
            return
        row = stats.setdefault((period, pid), dict.fromkeys(STATS, 0))
        row[key] += v

    plays = summary.get("plays") or []
    by_period: dict[int, list] = {}
    for p in plays:
        by_period.setdefault(p["period"]["number"], []).append(p)

    off_fouls = {(p["period"]["number"], p.get("clock", {}).get("displayValue"), p["participants"][0]["athlete"]["id"])
                 for p in plays if p["type"]["text"] == "Offensive Foul" and p.get("participants")
                 and "athlete" in p["participants"][0]}
    on_court: set[str] = set()
    for period in sorted(by_period):
        ps = by_period[period]
        # who starts this quarter
        if period == 1:
            start = {pid for pid, r in who.items() if r["starter"]}
        else:
            start, subbed_in = set(), set()
            for p in ps:
                parts = [x["athlete"]["id"] for x in p.get("participants", []) if "athlete" in x]
                if p["type"]["text"] == "Substitution" and len(parts) == 2:
                    if parts[1] not in subbed_in:
                        start.add(parts[1])
                    subbed_in.add(parts[0])
                    continue
                for pid in parts:
                    if pid not in subbed_in:
                        start.add(pid)
            for team in {r["team"] for r in who.values()}:   # top up each team to five from last quarter's five
                mine = {pid for pid in start if who.get(pid, {}).get("team") == team}
                for pid in sorted(on_court - start):
                    if len(mine) >= 5:
                        break
                    if who.get(pid, {}).get("team") == team:
                        mine.add(pid)
                        start.add(pid)
        on_court = {pid for pid in start if pid in who}
        last = _period_len(period)
        for p in ps:
            now = _secs(p.get("clock", {}).get("displayValue", "0"))
            for pid in on_court:
                add(period, pid, "min", (last - now) / 60.0)
            last = now
            t, text = p["type"]["text"], p.get("text", "")
            parts = [x["athlete"]["id"] for x in p.get("participants", []) if "athlete" in x]
            if not parts:
                continue
            low = text.lower()
            if t == "Substitution" and len(parts) == 2:
                on_court.discard(parts[1])
                on_court.add(parts[0])
            elif t.startswith("Free Throw"):
                add(period, parts[0], "fta")
                if p.get("scoringPlay"):
                    add(period, parts[0], "ftm")
                    add(period, parts[0], "pts", p.get("scoreValue", 1))
            elif p.get("shootingPlay") and "Heave" not in t:   # end-of-quarter heaves aren't charged to the player
                three = p.get("pointsAttempted") == 3
                add(period, parts[0], "fga")
                if three:
                    add(period, parts[0], "fg3a")
                if p.get("scoringPlay"):
                    add(period, parts[0], "fgm")
                    add(period, parts[0], "pts", p.get("scoreValue", 0))
                    if three:
                        add(period, parts[0], "fg3m")
                    if len(parts) > 1:
                        add(period, parts[1], "ast")
                elif "blocks" in low and len(parts) > 1:
                    add(period, parts[1], "blk")
            elif t == "Offensive Rebound":
                add(period, parts[0], "oreb")
                add(period, parts[0], "reb")
            elif t == "Defensive Rebound":
                add(period, parts[0], "dreb")
                add(period, parts[0], "reb")
            elif "turnover" in low or "turnover" in t.lower() or t in TOV_TYPES:
                add(period, parts[0], "tov")
                if "steal" in low and len(parts) > 1:
                    add(period, parts[1], "stl")
                # ESPN sometimes logs an offensive foul only as its turnover play: charge the foul here unless a
                # separate "Offensive Foul" play for the same player at the same clock exists
                if t == "Offensive Foul Turnover" and (period, p.get("clock", {}).get("displayValue"), parts[0]) not in off_fouls:
                    add(period, parts[0], "pf")
            elif "foul" in t.lower() and "technical" not in t.lower():
                add(period, parts[0], "pf")
                if t == "Double Personal Foul" and len(parts) > 1:
                    add(period, parts[1], "pf")
        for pid in on_court:                                     # run out the clock to the end of the quarter
            add(period, pid, "min", last / 60.0)
    rows = []
    for (period, pid), s in sorted(stats.items()):
        rows.append({"game_id": game_id, "period": period, "athlete_id": pid, "name": who[pid]["name"],
                     "team": who[pid]["team"], **{k: (round(v, 2) if k == "min" else v) for k, v in s.items()}})
    return rows


def validate(summary: dict, rows: list[dict]) -> dict[str, int]:
    """Per stat: how many players' quarter sums differ from ESPN's official box (minutes: by more than 1)."""
    tot = box_totals(summary)
    sums: dict[str, dict] = {}
    for r in rows:
        s = sums.setdefault(r["athlete_id"], dict.fromkeys(STATS, 0))
        for k in STATS:
            s[k] += r[k]
    bad = dict.fromkeys(STATS, 0)
    for pid, t in tot.items():
        s = sums.get(pid, dict.fromkeys(STATS, 0))
        for k in STATS:
            if (abs(s[k] - t[k]) > 1.0) if k == "min" else (s[k] != t[k]):
                bad[k] += 1
    bad["players"] = len(tot)
    return bad
