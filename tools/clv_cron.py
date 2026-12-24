"""Scheduled job (GitHub Actions): keep tracked picks honest without opening the app.

* snapshot: for every tracked prop pick whose game tips within the next 25 minutes, save the current ESPN
  sportsbook line and prices as the pick's closing line (overwritten each run until tip-off).
* grade: grade every tracked leg whose game has a final box score.

Data is read from and written to the GitHub data branch (engine.store), so it needs GITHUB_TOKEN (Actions
provides one) and GITHUB_REPO. Usage: python tools/clv_cron.py [--snapshot] [--grade]   (no flag = both)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("NBA_PREDICTOR_CACHE", "/tmp/sharpboard-cache")

from engine import espn, feedback, grade, lines, periods, store  # noqa: E402

WINDOW_BEFORE = 25 * 60   # start saving closes this long before tip-off
WINDOW_AFTER = 2 * 60     # and keep the last pre-tip one


def snapshot(rows: list[dict]) -> int:
    now = time.time()
    n = 0
    books: dict = {}
    for r in rows:
        if r.get("source") != "props" or r.get("result") or not r.get("tip_ts") or r.get("sport") not in espn.LEAGUES:
            continue
        if not (r["tip_ts"] - WINDOW_BEFORE <= now <= r["tip_ts"] + WINDOW_AFTER):
            continue
        key = (r["sport"], r["gid"])
        if key not in books:
            try:
                books[key] = lines.espn_props(espn.LEAGUES[r["sport"]], r["gid"])
            except Exception as e:
                print(f"  props unavailable for {key}: {e}")
                books[key] = {}
        b = books[key].get((f"id:{r['pid']}", r.get("mk") or r["m"]))  # 1Q legs use market "PTS@1Q" etc.
        if not b:
            continue
        r["close"] = {"ts": int(now), "line": b[0], "over": b[2] if len(b) > 2 else None,
                      "under": b[3] if len(b) > 3 else None, "src": "ESPN odds (scheduled)"}
        r["edited"] = now
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--grade", action="store_true")
    a = ap.parse_args()
    both = not (a.snapshot or a.grade)
    print("storage:", store.status())
    if not store.enabled():
        print("No GITHUB_TOKEN — nothing to do (the tracked picks live on the GitHub data branch).")
        return
    if a.snapshot or both:
        rows = feedback.load()
        n = snapshot(rows)
        if n:
            feedback.save(rows)
        print(f"snapshot: saved closing lines for {n} picks")
    if a.grade or both:
        n = feedback.grade_pending(espn.LEAGUES, grade.box_stats, grade.actual_value,
                                   period_box=periods.period_box, period_actual=periods.actual)
        print(f"grade: graded {n} legs")


if __name__ == "__main__":
    main()
