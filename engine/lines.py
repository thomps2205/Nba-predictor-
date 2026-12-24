"""Live player prop lines from public pick'em boards: PrizePicks first, Underdog Fantasy as fallback.

Both are public JSON feeds used by their web apps. They sometimes block cloud servers; every call is wrapped,
throttled, cached for 10 minutes, and skipped for 30 minutes after a failure, so props fall back to model lines.
"""

from __future__ import annotations

from .common import BROWSER_UA, NOTES, disk_cached, flag_active, http_json, norm_name, num, set_flag
from .espn import League

PP_LEAGUES = "https://api.prizepicks.com/leagues"
PP_PROJECTIONS = "https://api.prizepicks.com/projections"
UD_LINES = "https://api.underdogfantasy.com/beta/v5/over_under_lines"
TTL_LINES = 10 * 60
DOWN_TTL = 30 * 60

PP_HEADERS = {"User-Agent": BROWSER_UA, "Accept": "application/json", "Referer": "https://app.prizepicks.com/",
              "Origin": "https://app.prizepicks.com"}
UD_HEADERS = {"User-Agent": BROWSER_UA, "Accept": "application/json", "Referer": "https://underdogfantasy.com/",
              "Origin": "https://underdogfantasy.com"}

# PrizePicks board league ids (used directly, so a blocked /leagues call doesn't knock PrizePicks out)
PP_LEAGUE_IDS = {"NBA": ["7"], "NFL": ["9"], "NHL": ["8"], "NCAAB": ["20"]}

# Board league / sport names per app sport
BOARD_NAMES = {"NBA": {"NBA"}, "NCAAB": {"CBB", "NCAAB", "CBK"}, "NFL": {"NFL"}, "NHL": {"NHL"}}

STAT_MAP = {
    "basketball": {"points": "PTS", "rebounds": "REB", "assists": "AST", "pts+rebs+asts": "PRA",
                   "pts + rebs + asts": "PRA", "points + rebounds + assists": "PRA", "pts+reb+ast": "PRA"},
    "football": {"pass yards": "PASS", "passing yards": "PASS", "rush yards": "RUSH", "rushing yards": "RUSH",
                 "receiving yards": "REC", "rec yards": "REC", "receptions": "RECS"},
    "hockey": {"goals": "G", "assists": "A", "shots on goal": "SOG", "shots": "SOG", "points": "PTS"},
}


def _prizepicks(lg: League) -> dict[tuple[str, str], float]:
    if flag_active(f"pp_down_{lg.key}.flag", DOWN_TTL):
        return manual_pp(lg)
    try:
        ids = list(PP_LEAGUE_IDS.get(lg.key, []))
        if lg.key == "NBA":  # 1st-quarter / 1st-half boards: discover their ids (NBA1Q, NBA1H) when /leagues answers
            try:
                lgs = disk_cached("pp_leagues", 24 * 3600, lambda: http_json(PP_LEAGUES, headers=PP_HEADERS, retries=1))
                ids += [str(d.get("id")) for d in lgs.get("data", []) or []
                        if str((d.get("attributes") or {}).get("name", "")).upper() in ("NBA1Q", "NBA1H")]
            except Exception:
                pass
        if not ids:  # other boards: look the league id up
            leagues = disk_cached("pp_leagues", 24 * 3600, lambda: http_json(PP_LEAGUES, headers=PP_HEADERS, retries=1))
            ids = [str(d.get("id")) for d in leagues.get("data", []) or []
                   if str((d.get("attributes") or {}).get("name", "")).upper() in BOARD_NAMES.get(lg.key, set())]
        out: dict[tuple[str, str], float] = {}
        for lid in ids:
            raw = disk_cached(f"pp_proj|{lid}", TTL_LINES, lambda lid=lid: http_json(
                PP_PROJECTIONS, {"league_id": lid, "per_page": "250", "single_stat": "true"},
                headers=PP_HEADERS, retries=1))
            for k, v in parse_pp(raw, lg.kind, BOARD_NAMES.get(lg.key)).items():
                out.setdefault(k, v)
        return out
    except Exception as e:
        set_flag(f"pp_down_{lg.key}.flag")
        manual = manual_pp(lg)
        if manual:
            NOTES["prizepicks"] = f"PrizePicks board loaded by you ({len(manual)} lines)."
            return manual
        NOTES["prizepicks"] = (f"PrizePicks blocks server requests ({type(e).__name__}) — load the board yourself in "
                               "Player Props, or add an ODDS_API_KEY (its DFS region carries PrizePicks).")
        return {}


def _pp_period(league_name: str, stat_type: str) -> tuple[str | None, str]:
    """('' = full game | '1Q' | '1H' | None = a period we don't model), and the stat name without its prefix."""
    ln, st = (league_name or "").upper().replace(" ", ""), (stat_type or "").strip()
    low = st.lower()
    for tag in ("1q", "1h"):
        if low.startswith(tag + " ") or low.startswith(tag + "-"):
            return tag.upper(), st[3:].strip()
    if ln.endswith("1Q"):
        return "1Q", st
    if ln.endswith("1H"):
        return "1H", st
    if ln[-2:] in ("2H", "2Q", "3Q", "4Q") or low[:2] in ("2h", "2q", "3q", "4q"):
        return None, st
    return "", st


def parse_pp(raw: dict, kind: str, boards: set[str] | None = None) -> dict[tuple[str, str], float]:
    """{(normalized name, market): line} from a PrizePicks /projections JSON payload, standard lines only
    (goblins / demons change the payout, so they're dropped). 1st-quarter / 1st-half boards (NBA1Q, NBA1H, or
    a "1Q Points" style stat) come back as market "PTS@1Q" / "PTS@1H". `boards` limits which leagues count
    (e.g. {"NBA"} also accepts NBA1Q / NBA1H); payloads without league info are accepted as they are."""
    inc = raw.get("included", []) or []
    players = {str(i.get("id")): (i.get("attributes") or {}) for i in inc if i.get("type") in ("new_player", "player")}
    leagues = {str(i.get("id")): str((i.get("attributes") or {}).get("name", "")) for i in inc if i.get("type") == "league"}
    out: dict[tuple[str, str], float] = {}
    for d in raw.get("data", []) or []:
        if d.get("type") != "projection":
            continue
        at = d.get("attributes") or {}
        if at.get("odds_type", "standard") not in ("standard", None):  # skip goblin/demon alt lines
            continue
        rels = d.get("relationships") or {}
        rel = (rels.get("new_player") or {}).get("data") or {}
        pl = players.get(str(rel.get("id")), {})
        lid = str(((rels.get("league") or {}).get("data") or {}).get("id", ""))
        lname = leagues.get(lid, "") or str(pl.get("league", ""))
        if boards and lname:
            base = lname.upper().replace(" ", "")
            for tag in ("1Q", "1H", "2H", "2Q", "3Q", "4Q"):
                if base.endswith(tag):
                    base = base[: -len(tag)]
            if base not in boards:
                continue
        period, stat = _pp_period(lname, str(at.get("stat_type", "")))
        if period is None:
            continue
        name = pl.get("display_name") or pl.get("name") or ""
        m = STAT_MAP.get(kind, {}).get(stat.lower().strip())
        line = num(at.get("line_score"), default=float("nan"))
        if name and m and line == line:
            out.setdefault((norm_name(name), f"{m}@{period}" if period else m), line)
    return out


MANUAL_TTL = 12 * 3600


def save_manual_pp(lg: League, text: str) -> int:
    """Store a PrizePicks board the user pasted / uploaded (JSON from the /projections URL). Returns line count."""
    import json as _json

    raw = _json.loads(text)
    lines = parse_pp(raw, lg.kind, BOARD_NAMES.get(lg.key))
    if lines:
        from .common import cache_write
        cache_write(f"pp_manual|{lg.key}", {"lines": [[k[0], k[1], v] for k, v in lines.items()]})
    return len(lines)


def manual_pp(lg: League) -> dict[tuple[str, str], float]:
    from .common import cache_fresh, cache_read

    key = f"pp_manual|{lg.key}"
    if not cache_fresh(key, MANUAL_TTL):
        return {}
    d = cache_read(key) or {}
    return {(n, m): float(v) for n, m, v in d.get("lines", [])}


def _underdog(lg: League) -> dict[tuple[str, str], float]:
    if flag_active("ud_down.flag", DOWN_TTL):
        return {}
    try:
        raw = disk_cached("ud_lines", TTL_LINES, lambda: http_json(UD_LINES, headers=UD_HEADERS, retries=1))
        players = {str(p.get("id")): p for p in raw.get("players", []) or []}
        apps = {str(a.get("id")): a for a in raw.get("appearances", []) or []}
        names = BOARD_NAMES.get(lg.key, set())
        out: dict[tuple[str, str], float] = {}
        for ln in raw.get("over_under_lines", []) or []:
            if ln.get("status", "active") != "active":
                continue
            ast = ((ln.get("over_under") or {}).get("appearance_stat")) or {}
            app = apps.get(str(ast.get("appearance_id")), {})
            pl = players.get(str(app.get("player_id")), {})
            if str(pl.get("sport_id", "")).upper() not in names:
                continue
            name = f'{pl.get("first_name", "")} {pl.get("last_name", "")}'.strip()
            stat = str(ast.get("display_stat") or ast.get("stat") or "").lower().replace("_", " ").strip()
            m = STAT_MAP[lg.kind].get(stat)
            line = num(ln.get("stat_value"), default=float("nan"))
            if name and m and line == line:
                out.setdefault((norm_name(name), m), line)
        return out
    except Exception as e:
        set_flag("ud_down.flag")
        NOTES["underdog"] = f"Underdog lines unavailable ({type(e).__name__})."
        return {}


def book_lines(lg: League) -> dict[tuple[str, str], tuple[float, str]]:
    """{(normalized player name, market): (line, source)}; PrizePicks first, Underdog fills gaps."""
    if lg.kind not in STAT_MAP:
        return {}
    out = {k: (v, "PrizePicks") for k, v in _prizepicks(lg).items()}
    for k, v in _underdog(lg).items():
        out.setdefault(k, (v, "Underdog"))
    return out


# --------------------------------------------------------------------------
# ESPN sportsbook prop bets (core API): real lines AND prices, matched by athlete id
# --------------------------------------------------------------------------
CORE = "https://sports.core.api.espn.com/v2/sports"
ESPN_PROP_MAP = {
    "basketball": {"points": "PTS", "total points": "PTS", "rebounds": "REB", "total rebounds": "REB",
                   "assists": "AST", "total assists": "AST", "points + rebounds + assists": "PRA",
                   "points, rebounds & assists": "PRA", "pts + reb + ast": "PRA", "total points, rebounds & assists": "PRA",
                   "total points, rebounds, and assists": "PRA", "total points, rebounds and assists": "PRA",
                   # 1st-quarter milestones ("5+ points in the 1st quarter"): one-sided, priced on the Yes
                   "points milestones - 1st quarter": "PTS@1Q", "rebounds milestones - 1st quarter": "REB@1Q",
                   "assists milestones - 1st quarter": "AST@1Q",
                   "points + assists + rebounds milestones - 1st quarter": "PRA@1Q"},
    "football": {"passing yards": "PASS", "total passing yards": "PASS", "rushing yards": "RUSH",
                 "total rushing yards": "RUSH", "receiving yards": "REC", "total receiving yards": "REC",
                 "receptions": "RECS", "total receptions": "RECS"},
    "hockey": {"goals": "G", "total goals": "G", "assists": "A", "total assists": "A", "shots on goal": "SOG",
               "total shots on goal": "SOG", "points": "PTS", "total points": "PTS"},
}


def _american(v):
    if isinstance(v, dict):
        v = v.get("american", v.get("value", v.get("displayValue")))
    try:
        f = float(str(v).replace("+", ""))
        return f if abs(f) >= 100 else None
    except (TypeError, ValueError):
        return None


def _espn_prop_fetch(lg: League, event_id: str) -> dict:
    base = f"{CORE}/{lg.sport}/leagues/{lg.league}/events/{event_id}/competitions/{event_id}/odds"
    odds = http_json(base, {"lang": "en", "region": "us", "limit": "50"}, retries=1)
    providers = []
    for it in odds.get("items", []) or []:
        pid = str(((it.get("provider") or {}).get("id")) or "")
        if not pid:
            import re as _re
            m = _re.search(r"/odds/(\d+)", str(it.get("$ref", "")))
            pid = m.group(1) if m else ""
        if pid and pid not in providers:
            providers.append(pid)
    for pid in providers or ["58", "40", "100"]:
        try:
            raw = http_json(f"{base}/{pid}/propBets", {"lang": "en", "region": "us", "limit": "1000"}, retries=1)
        except Exception:
            continue
        if raw.get("items"):
            raw["_provider"] = pid
            return raw
    return {"items": []}


def espn_props(lg: League, event_id: str) -> dict:
    """{("id:<athleteId>", market): (line, "ESPN odds", over_american, under_american)} for one game."""
    import re as _re

    if lg.kind not in ESPN_PROP_MAP or flag_active(f"espnprops_down_{lg.key}.flag", DOWN_TTL):
        return {}
    try:
        raw = disk_cached(f"espnprops|{lg.key}|{event_id}", TTL_LINES, lambda: _espn_prop_fetch(lg, event_id))
    except Exception:
        set_flag(f"espnprops_down_{lg.key}.flag")
        return {}
    out: dict = {}
    for it in raw.get("items", []) or []:
        m = _re.search(r"/athletes/(\d+)", str((it.get("athlete") or {}).get("$ref", "")) or "")
        aid = m.group(1) if m else str((it.get("athlete") or {}).get("id", ""))
        name = str(((it.get("type") or {}).get("name")) or it.get("name") or "").lower().strip()
        mk = ESPN_PROP_MAP[lg.kind].get(name)
        if not aid or not mk:
            continue
        cur = it.get("current") or {}
        odds = it.get("odds") or {}
        line = num((cur.get("target") or {}).get("value", (cur.get("target") or {}).get("displayValue")),
                   default=float("nan"))
        if line != line:
            line = num((odds.get("total") or {}).get("value", it.get("line")), default=float("nan"))
        if line != line:
            continue
        over = _american(cur.get("over") or odds.get("over"))
        under = _american(cur.get("under") or odds.get("under"))
        price = _american(odds.get("american"))  # ESPN lists the over item, then the under item, each with a price
        key = (f"id:{aid}", mk)
        if "@" in mk:  # milestone "N+": over N - 0.5, Yes price only; keep the threshold priced nearest even
            yes = _american(odds.get("american"))
            if yes is None:
                continue
            ln = line - 0.5
            prev = out.get(key)
            dist = abs(100 / (yes + 100) if yes > 0 else -yes / (-yes + 100)) - 0.5 if yes else 1
            if prev is None or abs(dist) < prev[5]:
                out[key] = (ln, "ESPN odds", yes, None, None, abs(dist))
            continue
        prev = out.get(key)
        if prev is None:
            op = num(((it.get("open") or {}).get("target") or {}).get("value"), default=float("nan"))
            out[key] = (line, "ESPN odds", over if over is not None else price, under, op if op == op else None)
        elif prev[0] == line and prev[3] is None and under is None and price is not None:
            out[key] = (prev[0], prev[1], prev[2], price, prev[4])  # 2nd item at the same line = the under price
    return out


DFS_SOURCES = ("PrizePicks", "Underdog")
# PrizePicks per-leg break-even by slip type (payouts: 2-pick Power 3x, 3-pick Power 6x, 4-pick Power 10x,
# 5-pick Power 20x, 6-pick Power 37.5x, 5-pick Flex 10x/2x/0.4x, 6-pick Flex 25x/2x/0.4x)
PP_SLIPS = {"5-pick Flex": 0.543, "6-pick Flex": 0.5421, "2-pick Power": 0.5774, "3-pick Power": 0.5503,
            "4-pick Power": 0.5623, "5-pick Power": 0.5493, "6-pick Power": 0.5466}  # Power: payout^(-1/legs)


def _fuzzy(book: dict, name: str, m: str, sources=None):
    """Same last name + first initial, if exactly one board entry fits (Nic / Nicolas, RayJ / Ray J...)."""
    parts = norm_name(name).split()
    if not parts:
        return None
    last, first = parts[-1], parts[0][:1]
    hits = [v for (k, mm), v in book.items()
            if mm == m and isinstance(k, str) and not k.startswith("id:") and isinstance(v, tuple)
            and (sources is None or v[1] in sources)
            and k.split() and (k.split()[-1] == last or k.replace(" ", "").endswith(last)) and k[:1] == first]
    return hits[0] if len(hits) == 1 else None


def lookup(book: dict, athlete_id: str, name: str, m: str):
    """Line for a player/market: ESPN (by athlete id, with prices) first, then by name (sportsbooks via The Odds
    API, PrizePicks / Underdog), then a unique last-name + first-initial match."""
    return book.get((f"id:{athlete_id}", m)) or book.get((norm_name(name), m)) or _fuzzy(book, name, m)


def dfs_lookup(dfs: dict, name: str, m: str):
    """The PrizePicks / Underdog line for a player (exact normalized name, else unique fuzzy match)."""
    v = dfs.get((norm_name(name), m))
    if v and v[1] in DFS_SOURCES:
        return v
    return _fuzzy(dfs, name, m, DFS_SOURCES)


# --------------------------------------------------------------------------
# The Odds API (optional; free key at the-odds-api.com, set ODDS_API_KEY in Streamlit secrets)
# --------------------------------------------------------------------------
ODDS_API = "https://api.the-odds-api.com/v4/sports"
ODDS_SPORT = {"NBA": "basketball_nba", "NCAAB": "basketball_ncaab", "NFL": "americanfootball_nfl",
              "NHL": "icehockey_nhl"}
ODDS_MARKETS = {
    "basketball": {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
                   "player_points_rebounds_assists": "PRA"},
    "football": {"player_pass_yds": "PASS", "player_rush_yds": "RUSH", "player_reception_yds": "REC",
                 "player_receptions": "RECS"},
    "hockey": {"player_goals": "G", "player_assists": "A", "player_shots_on_goal": "SOG", "player_points": "PTS"},
}
TTL_ODDS_API = 30 * 60  # free tier = 500 requests / month: cache hard


BOOKS_KEY = "__books__"


def odds_api_props(lg: League, home_name: str, away_name: str, game_date, api_key: str) -> dict:
    """{(normalized name, market): (consensus line, "Sportsbooks", over_american, under_american)}."""
    sport = ODDS_SPORT.get(lg.key)
    if not api_key or not sport or flag_active(f"oddsapi_down_{lg.key}.flag", DOWN_TTL):
        return {}
    try:
        events = disk_cached(f"oddsapi_events|{lg.key}", TTL_ODDS_API,
                             lambda: http_json(f"{ODDS_API}/{sport}/events", {"apiKey": api_key}, retries=1))
        hn, an = norm_name(home_name), norm_name(away_name)
        ev = next((e for e in (events if isinstance(events, list) else [])
                   if norm_name(e.get("home_team", "")) == hn and norm_name(e.get("away_team", "")) == an), None)
        if not ev:
            return {}
        markets = ",".join(ODDS_MARKETS[lg.kind])
        raw = disk_cached(f"oddsapi_props|{lg.key}|{ev['id']}", TTL_ODDS_API, lambda: http_json(
            f"{ODDS_API}/{sport}/events/{ev['id']}/odds",
            {"apiKey": api_key, "regions": "us,us_dfs", "markets": markets, "oddsFormat": "american"}, retries=1))
    except Exception as e:
        set_flag(f"oddsapi_down_{lg.key}.flag")
        NOTES["oddsapi"] = f"The Odds API unavailable ({type(e).__name__})."
        return {}
    pts: dict = {}
    books: dict = {}
    for bk in raw.get("bookmakers", []) or []:
        title = bk.get("title") or bk.get("key") or "Book"
        for mk in bk.get("markets", []) or []:
            m = ODDS_MARKETS[lg.kind].get(mk.get("key"))
            if not m:
                continue
            for oc in mk.get("outcomes", []) or []:
                name, side, line = oc.get("description"), str(oc.get("name", "")).lower(), oc.get("point")
                if not name or line is None:
                    continue
                d = pts.setdefault((norm_name(name), m), {})
                d.setdefault(float(line), {}).setdefault(side, oc.get("price"))
                b = books.setdefault((norm_name(name), m), {}).setdefault(title, {"line": float(line)})
                if b["line"] == float(line):
                    b[side] = num(oc.get("price"), default=None)

    out = {}
    for key, by_line in pts.items():
        line = max(by_line, key=lambda ln: len(by_line[ln]))  # most-quoted line = consensus
        prices = by_line[line]
        out[key] = (line, "Sportsbooks", num(prices.get("over"), default=None) if prices.get("over") is not None
                    else None, num(prices.get("under"), default=None) if prices.get("under") is not None else None)
    out[BOOKS_KEY] = books  # per-sportsbook lines (popped off by the caller before lookups)
    return out
