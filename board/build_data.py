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
