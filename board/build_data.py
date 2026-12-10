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

# ---- prop research: per-player game logs, lines, matchup ranks, injuries ----
from engine.common import to_et_date, made_att, num as _num
def _full_log(aid, before):
    raw = espn.cached_gamelog(lg, aid)
    if not raw: return []
    names = raw.get("names") or []
    ix = {n: i for i, n in enumerate(names)}
    meta = raw.get("events") or {}
    out = {}
    for stype in raw.get("seasonTypes") or []:
        if "preseason" in str(stype.get("displayName", "")).lower(): continue
        for cat in stype.get("categories") or []:
            if cat.get("type") not in (None, "event"): continue
            for ev in cat.get("events") or []:
                eid = str(ev.get("eventId", "")); m = meta.get(eid) or {}
                d = to_et_date(m.get("gameDate"))
                if not eid or d is None or d >= before: continue
                st = ev.get("stats") or []
                g_ = lambda k: st[ix[k]] if k in ix and ix[k] < len(st) else None
                fg = made_att(g_("fieldGoalsMade-fieldGoalsAttempted") or "0-0")
                tp = made_att(g_("threePointFieldGoalsMade-threePointFieldGoalsAttempted") or "0-0")
                ft = made_att(g_("freeThrowsMade-freeThrowsAttempted") or "0-0")
                mins = espn.to_minutes(g_("minutes"))
                out[eid] = [d.isoformat(), (m.get("opponent") or {}).get("abbreviation", ""),
                            1 if str(m.get("atVs", "")).strip() == "@" else 0, str(m.get("gameResult", ""))[:1],
                            round(mins or 0), *[int(_num(g_(k))) for k in ("points", "totalRebounds", "assists")],
                            int(tp[0]), int(tp[1]), int(fg[0]), int(fg[1]), int(ft[0]), int(ft[1]),
                            *[int(_num(g_(k))) for k in ("steals", "blocks", "turnovers")]]
    return sorted(out.values(), key=lambda r: r[0], reverse=True)

COLS = ["d", "opp", "away", "res", "min", "pts", "reb", "ast", "tpm", "tpa", "fgm", "fga", "ftm", "fta", "stl", "blk", "tov"]
players, teamgames = [], {}
for g in games:
    if g["id"] not in s["projections"]: continue
    before = g["date"] or today_et
    book = linesmod.espn_props(lg, g["id"])
    prow = {r["n"]: r for r in props.get(g["id"], [])}
    for side, oside in (("home", "away"), ("away", "home")):
        team, opp = g[side], g[oside]
        tinj = espn.team_injuries(inj, team)
        for a in candidates(lg, team["id"]):
            log = _full_log(a["id"], before)
            for r in log:  # for opponent allowances: team totals per game, and by position group
                key = (r[1], r[0], team["abbr"])
                pg = (a["pos"] or "F")[-1:].upper()
                pg = "G" if pg == "G" else "C" if pg == "C" else "F"
                tg = teamgames.setdefault(key, {"all": [0, 0, 0, 0], "G": [0, 0, 0, 0], "F": [0, 0, 0, 0], "C": [0, 0, 0, 0], "n": 0})
                tg["n"] += 1
                for k in ("all", pg):
                    for j, v in enumerate((r[5], r[6], r[7], r[8])): tg[k][j] += v
            if len([r for r in log if r[4] > 0]) < 3: continue
            st = _inj_lookup(tinj, a["inj_status"], a["id"], a["name"])
            lines = {}
            for m in ("PTS", "REB", "AST", "PRA"):
                b = linesmod.lookup(book, a["id"], a["name"], m)
                if b: lines[m] = [b[0], b[2] if len(b) > 2 else None, b[3] if len(b) > 3 else None]
            pr = prow.get(a["name"])
            players.append(dict(id=a["id"], n=a["name"], pos=a["pos"], t=team["abbr"], o=opp["abbr"], home=side == "home",
                                gid=g["id"], tip=g["tip"].strftime("%-I:%M"), st=st or "Active",
                                proj={k: v["p"] for k, v in (pr or {}).get("m", {}).items()}, pm=(pr or {}).get("i", ""),
                                lines=lines, log=[r for r in log if r[4] > 0][:30]))
# opponent allowances: average per game, rank 1 = allows the fewest
allow = {}
SEASON0 = date(today_et.year if today_et.month >= 9 else today_et.year - 1, 9, 1).isoformat()
for (oppab, d, tm), tg in teamgames.items():
    if d < SEASON0 or tg.pop("n") < 7: continue   # this season, rotation fully covered
    for k, v in tg.items():
        a_ = allow.setdefault(oppab, {}).setdefault(k, [0, 0, 0, 0, 0])
        for j in range(4): a_[j] += v[j]
        a_[4] += 1
avg = {o: {k: [round(x / v[4], 1) for x in v[:4]] + [v[4]] for k, v in d.items()} for o, d in allow.items()}
ranks = {}
for k in ("all", "G", "F", "C"):
    for j, stat in enumerate(("pts", "reb", "ast", "tpm")):
        teams_ = sorted([o for o in avg if k in avg[o] and avg[o][k][4] >= 4], key=lambda o: avg[o][k][j])
        for i, o in enumerate(teams_):
            ranks.setdefault(o, {}).setdefault(k, {})[stat] = [i + 1, avg[o][k][j], len(teams_)]
injt = {}
for g in games:
    for side in ("home", "away"):
        t = g[side]
        injt[t["abbr"]] = [dict(n=i.get("player", ""), st=i["status"], d=i.get("detail") or "", pos=i.get("pos", ""))
                          for i in espn.team_injuries(inj, t)]
json.dump(dict(cols=COLS, season0=SEASON0, players=players, ranks=ranks, inj=injt), open("board/research.json", "w"), separators=(",", ":"), default=str)
