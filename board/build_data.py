import ast, json, sys, textwrap
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from datetime import date
from engine import elo_live, ml_features, ml_model, espn, teams, props as propmod
from engine.common import NOTES
from engine.espn import LEAGUES
src = open(__import__("pathlib").Path(__file__).resolve().parents[1] / "app.py").read()
mod = ast.parse(src)
fn = next(n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == "compute_slate")
fn.decorator_list = []
from engine.common import ET
from datetime import datetime
today_et = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime.now(ET).date()
ns = dict(LEAGUES=LEAGUES, teams=teams, propmod=propmod, elo_live=elo_live, ml_model=ml_model,
          ml_features=ml_features, espn=espn, NOTES=NOTES, today_et=today_et)
exec(compile(ast.Module([fn], []), "app", "exec"), ns)
lg = LEAGUES["NBA"]
games = espn.parse_games(lg, espn.scoreboard(lg, today_et, today_et))
inj = espn.injuries(lg)
s = ns["compute_slate"]("NBA", (), 0.5, (), 0, games, inj)
out = []
for g in games:
    p = s["projections"].get(g["id"])
    if not p: continue
    out.append(dict(id=g["id"],time=g["tip"].strftime("%-I:%M"), hrec=g["home"].get("record"), arec=g["away"].get("record"), home=g["home"]["abbr"], away=g["away"]["abbr"],
        home_name=g["home"].get("name"), away_name=g["away"].get("name"),
        pts_home=round(p["pts_home"],1), pts_away=round(p["pts_away"],1), total=round(p["total"],1),
        p_home=round(p["home_win_prob"],3), elo_prob=round(p.get("elo_prob",0),3), ml_prob=round(p.get("ml_prob",0),3),
        elo_home=round(p.get("elo_home",0)), elo_away=round(p.get("elo_away",0)), adj=round(p.get("adj_margin",0),1),
        line=g.get("odds") or g.get("spread")))
tl={t["id"]:t for t in elo_live.team_list(lg)}
ratings=elo_live.current_ratings(lg,today_et)["ratings"]
elo=[dict(abbr=tl[k]["abbreviation"],name=tl[k]["displayName"],color=tl[k].get("color"),elo=round(v)) for k,v in ratings.items() if k in tl]
print(json.dumps({"date": today_et.strftime("%a %b %-d"), "games": out,"table":sorted(elo,key=lambda e:-e["elo"]), "elo": s["elo"], "notes": dict(NOTES)}, indent=1, default=str))

# ---- player props ----
from concurrent.futures import ThreadPoolExecutor
from engine import lines as linesmod, decide
from engine.props import candidates, build_props
ids = [a["id"] for g in games for side in ("home","away") for a in candidates(lg, g[side]["id"])]
with ThreadPoolExecutor(8) as ex:
    def _f(i):
        try: espn.gamelog_cached(lg, i) or espn.athlete_gamelog(lg, i)
        except Exception: pass
    list(ex.map(_f, ids))
props = {}
for g in games:
    p = s["projections"].get(g["id"])
    if not p: continue
    df = build_props(lg, g, p, s["profiles"], s["base"], s["b2b"], inj, 0.5)
    book = linesmod.espn_props(lg, g["id"])
    rows = []
    for r in df.to_dict("records"):
        mk = {}
        for m in ("PTS","REB","AST","PRA"):
            hist = r.get(f"V10_{m}") or []
            b = linesmod.lookup(book, r["Id"], r["Player"], m)
            line = b[0] if b else decide.implied_prop_line("basketball", m, hist, r.get(f"OF_{m}",1.0))
            if line is None: continue
            po = decide.prop_p_over("basketball", m, r[f"P_{m}"], hist, line)
            hit = sum(x > line for x in hist)
            mk[m] = dict(p=round(r[f"P_{m}"],1), l=line, b=bool(b), po=round(po,3), h=hit, n=len(hist),
                         ov=(b[2] if b and len(b)>2 else None), un=(b[3] if b and len(b)>3 else None))
        if mk: rows.append(dict(n=r["Player"], t=r["Team"], st=r["Status"], i=r.get("Info",""), m=mk))
    rows.sort(key=lambda r: -r["m"].get("PTS",{}).get("p",0))
    props[g["id"]] = rows
json.dump(props, open("board/props.json","w"), separators=(",",":"), default=str)

# ---- opportunity props: players whose role grows because teammates are out ----
import math as _m
from engine.props import _inj_lookup
LADDER = {"PTS": [10, 15, 20, 25, 30, 35], "REB": [4, 6, 8, 10, 12, 14], "AST": [2, 4, 6, 8, 10, 12]}
def _logs(aid, before):
    raw = espn.cached_gamelog(lg, aid)
    try:
        return espn.parse_gamelog(raw, "basketball", before)[:10] if raw else []
    except Exception:
        return []
def _fair(p):
    p = min(max(p, 0.01), 0.99)
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)
opps = []
for g in games:
    p = s["projections"].get(g["id"])
    if not p: continue
    before = g["date"] or today_et
    rows = {r["Id"]: r for r in build_props(lg, g, p, s["profiles"], s["base"], s["b2b"], inj, 0.5).to_dict("records")}
    for side in ("home", "away"):
        team = g[side]; tid = team["id"]
        tdates = set((s["profiles"].get(tid) or {}).get("dates", [])[-10:])
        tinj = espn.team_injuries(inj, team)
        out = []
        for a in candidates(lg, tid):
            st = _inj_lookup(tinj, a["inj_status"], a["id"], a["name"])
            if espn.injury_class(st) not in ("OUT", "Q"): continue
            lg10 = _logs(a["id"], before)
            played = len({r["date"] for r in lg10} & tdates)
            if played < 3 or not lg10: continue   # long-term absences are already in teammates' recent numbers
            avg = {k: round(sum(r[k] for r in lg10) / len(lg10), 1) for k in ("MIN", "PTS", "REB", "AST")}
            out.append(dict(n=a["name"], st=st, played=played, **avg))
        if not out: continue
        for aid, r in rows.items():
            if r["Team"] != team["abbr"] or espn.injury_class(r["Status"]) == "OUT": continue
            lg10 = _logs(aid, before)
            if len(lg10) < 4: continue
            mins = sum(x["MIN"] for x in lg10) / len(lg10)
            pm = float(str(r.get("Info", "0")).split()[0] or 0)
            for m, steps in LADDER.items():
                hist = r.get(f"V10_{m}") or []
                l10 = sum(hist) / len(hist) if hist else 0
                proj = r[f"P_{m}"]
                if l10 < 1 or proj - l10 < max(0.8, 0.10 * l10): continue
                lad = []
                for n in steps:
                    # counts (REB/AST): Poisson, which is thinner-tailed than the engine's floored normal
                    po = (1 - decide._poisson_cdf(n - 1, max(proj, 0.01)) if m in ("REB", "AST")
                          else decide.prop_p_over("basketball", m, proj, hist, n - 0.5))
                    if 0.12 <= po <= 0.92:
                        lad.append(dict(n=n, p=round(po, 3), fair=_fair(po), h=sum(x >= n for x in hist), k=len(hist)))
                if not lad: continue
                opps.append(dict(n=r["Player"], t=team["abbr"], gm=f'{g["away"]["abbr"]} @ {g["home"]["abbr"]}', m=m,
                                 st=r["Status"], proj=round(proj, 1), l10=round(l10, 1), mins=round(mins, 1),
                                 pm=round(pm, 1), lift=round(proj / l10 - 1, 3), lad=lad, out=out))
opps.sort(key=lambda o: -o["lift"])
json.dump(opps, open("board/opps.json", "w"), separators=(",", ":"), default=str)
