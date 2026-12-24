"""Slate-wide projection bias vs real ESPN sportsbook lines.

Usage: python tools/bias_check.py [YYYY-MM-DD]
Prints mean / median (projection - line) per market (should sit near 0), the biggest gaps with their inputs
(minutes, rate, pace, defense, usage bump, the minute / points caps), and the simulation spread vs each player's
real L10 spread (ratio near 1.0 = the 10k sims aren't too narrow).
"""
import os, sys, datetime as dt
os.environ["SHARPBOARD_NO_RELOAD"]="1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import engine.espn as E, engine.teams as T, engine.props as P, engine.lines as L, engine.common as C, engine.sim as S
lg=E.LEAGUES["NBA"]; today=(dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.datetime.now(C.ET).date())
games=[g for g in E.parse_games(lg, E.scoreboard(lg, today, today))]
inj=E.injuries(lg)
profiles={}
for g in games:
    for sd in ("home","away"):
        profiles.setdefault(g[sd]["id"], T.team_profile(lg, g[sd]["id"], g["date"]))
base=T.league_baseline("NBA", profiles); b2b=T.back_to_back_teams(profiles, today)
lost={g[s]["id"]: P.lost_points(lg, g[s], inj, 0.5, g["date"]) for g in games for s in ("home","away")}
rows=[]
for g in games:
    p=T.project_game(lg, g, profiles.get(g["home"]["id"]), profiles.get(g["away"]["id"]), base, b2b, lost, None)
    if not p: continue
    for s in ("home","away"):
        for a in P.candidates(lg, g[s]["id"]):
            try: E.athlete_gamelog(lg, a["id"])
            except Exception: pass
    df=P.build_props(lg, g, p, profiles, base, b2b, inj, 0.5)
    book=L.espn_props(lg, g["id"])
    for r in df.to_dict("records"):
        for m in ("PTS","REB","AST"):
            b=book.get((f"id:{r['Id']}", m))
            if not b: continue
            hist=r.get(f"V10_{m}") or []
            rows.append(dict(name=r["Player"], team=r["Team"], m=m, proj=r[f"P_{m}"], line=b[0], gap=r[f"P_{m}"]-b[0],
                             l10=float(np.mean(hist)) if hist else None, sd=float(np.std(hist)) if hist else None,
                             psim=S.p_over("basketball", m, r[f"P_{m}"], hist, b[0]), hist=hist, dbg=r.get("DBG",{}), status=r.get("Status")))
print(f"{len(games)} games, {len(rows)} player-market rows with a real ESPN line\n")
for m in ("PTS","REB","AST"):
    gs=np.array([x["gap"] for x in rows if x["m"]==m]); l10g=np.array([x["l10"]-x["line"] for x in rows if x["m"]==m and x["l10"] is not None])
    if len(gs): print(f"{m}: n={len(gs)}  mean(proj-line)={gs.mean():+.2f}  median={np.median(gs):+.2f}   [L10 avg - line: mean {l10g.mean():+.2f}]  share proj>line {np.mean(gs>0)*100:.0f}%")
pts=[x for x in rows if x["m"]=="PTS"]
def show(xs):
    for x in xs:
        d=x["dbg"]
        print(f"  {x['name'][:20]:20s} {x['team']:4s} proj {x['proj']:5.1f} line {x['line']:5.1f} gap {x['gap']:+5.1f} | L10 {x['l10']:5.1f} sd {x['sd']:4.1f} sim P(over) {x['psim']*100:3.0f}% | "
              f"min {d.get('avg_min',0):4.1f}->{d.get('proj_min',0):4.1f} (team lost {d.get('lost_min',0):4.0f}) rate {d.get('rate_pts',0):.3f}/min "
              f"pace {d.get('pace_f',1):.3f} def {d.get('pts_f',1):.3f} usg x{d.get("usg_pts",1):.3f} minS {d.get("min_scale",1):.2f} ptsS {d.get("pts_scale",1):.2f}{' B2B' if d.get('b2b') else ''}")
print("\nBiggest positive PTS gaps:"); show(sorted(pts, key=lambda x:-x["gap"])[:10])
print("\nBiggest negative PTS gaps:"); show(sorted(pts, key=lambda x:x["gap"])[:5])
# decomposition: which multiplier explains the mean gap?
mins=np.array([x["dbg"]["proj_min"]/x["dbg"]["avg_min"] for x in pts if x["dbg"]]); 
usg=np.array([x["dbg"]["usg_pts"] for x in pts if x["dbg"]]); pace=np.array([x["dbg"]["pace_f"] for x in pts if x["dbg"]]); de=np.array([x["dbg"]["pts_f"] for x in pts if x["dbg"]])
wr=np.array([x["dbg"]["rate_pts"]*x["dbg"]["avg_min"]/max(x["dbg"]["l10_pts"],1e-6) for x in pts if x["dbg"]])
print(f"\nPTS multipliers (mean): minutes x{mins.mean():.3f}  usage x{usg.mean():.3f}  pace x{pace.mean():.3f}  defense x{de.mean():.3f}  recency-weighted rate vs L10 x{wr.mean():.3f}")
print(f"  product ≈ x{(mins*usg*pace*de*wr).mean():.3f}  ->  L10 avg {np.mean([x['l10'] for x in pts]):.2f}  proj {np.mean([x['proj'] for x in pts]):.2f}  line {np.mean([x['line'] for x in pts]):.2f}")
print("\nSim spread vs the player's real L10 spread (ratio of SDs, 1.0 = matched):")
for m in ("PTS","REB","AST"):
    xs=[x for x in rows if x["m"]==m and x["sd"] and len(x["hist"])>=5]
    ratio=[float(np.std(S.samples("basketball", m, x["proj"], x["hist"])))/x["sd"] for x in xs]
    print(f"  {m}: median {np.median(ratio):.2f}  (10th-90th pct {np.percentile(ratio,10):.2f}-{np.percentile(ratio,90):.2f})")
