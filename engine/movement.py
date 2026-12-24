"""Line movement: every time a slate loads, the game lines and prop lines it shows are saved with a timestamp,
so the app can show where a line opened, where it is now, when it moved, and which moves were big ("steam").
With an Odds API key the same is kept per sportsbook, so a book that hasn't moved yet (a stale line) stands out.

Only lines this app has seen are tracked: history starts the first time a game is opened, and like the rest of
the cache it can reset when the app redeploys.
"""

from __future__ import annotations

import json
import time

from .common import CACHE_DIR

STORE = CACHE_DIR / "moves"
STORE.mkdir(parents=True, exist_ok=True)
MAX_POINTS = 80
REFRESH_SECS = 3 * 3600   # re-save an unchanged line this often, so the timeline shows it held
STEAM = {"PTS": 1.5, "REB": 1.0, "AST": 1.0, "PRA": 2.0, "PASS": 10, "RUSH": 5, "REC": 5, "RECS": 1.0,
         "G": 0.5, "A": 0.5, "SOG": 1.0, "spread": 1.5, "total": 2.0, "ml": 25}


def _path(lg_key: str, gid: str):
    return STORE / f"{lg_key}_{gid}.json"


def load(lg_key: str, gid: str) -> dict:
    p = _path(lg_key, gid)
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except Exception:
        return {}


def record(lg_key: str, gid: str, entries: dict) -> None:
    """entries: {key: (line, over_price, under_price, source)}. Keys: "PTS|<player key>", "game|spread", or
    "book:<sportsbook>|PTS|<player key>". Saves a point when the line or price changed or the last is stale."""
    if not entries:
        return
    hist = load(lg_key, gid)
    now = int(time.time())
    changed = False
    for key, val in entries.items():
        if not val or val[0] is None:
            continue
        line = float(val[0])
        op = val[1] if len(val) > 1 else None
        up = val[2] if len(val) > 2 else None
        src = val[3] if len(val) > 3 else ""
        pts = hist.setdefault(key, [])
        opened = val[4] if len(val) > 4 else None
        if not pts and opened is not None and float(opened) != line:  # the book's opening line, if it moved since
            pts.append([now - 1, float(opened), None, None, "open"])
        last = pts[-1] if pts else None
        if last and last[1] == line and last[2] == op and last[3] == up and now - last[0] < REFRESH_SECS:
            continue
        pts.append([now, line, op, up, src])
        del pts[:-MAX_POINTS]
        changed = True
    if changed:
        p = _path(lg_key, gid)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(hist))
        tmp.replace(p)


def summary(points: list, market: str) -> dict | None:
    """Open, now, change, when it last moved, and whether the move is big enough to call steam."""
    if not points:
        return None
    first, last = points[0], points[-1]
    delta = last[1] - first[1]
    moved_at = next((points[i][0] for i in range(len(points) - 1, 0, -1) if points[i][1] != points[i - 1][1]), None)
    return {"open": first[1], "now": last[1], "delta": delta, "since": first[0], "moved_at": moved_at,
            "n": len(points), "steam": abs(delta) >= STEAM.get(market, 1.0), "price_now": (last[2], last[3]),
            "price_open": (first[2], first[3])}


def biggest(lg_key: str, gid: str, prefix: str = "") -> list[tuple[str, dict]]:
    """All tracked keys for a game with a summary, biggest moves first (sportsbook-specific keys excluded)."""
    out = []
    for key, pts in load(lg_key, gid).items():
        if key.startswith("book:") or (prefix and not key.startswith(prefix)):
            continue
        market = key.split("|")[0] if not key.startswith("game|") else key.split("|")[1]
        s = summary(pts, market)
        if s and s["delta"]:
            out.append((key, s))
    out.sort(key=lambda kv: -abs(kv[1]["delta"]) / STEAM.get(kv[0].split("|")[0], 1.0))
    return out
