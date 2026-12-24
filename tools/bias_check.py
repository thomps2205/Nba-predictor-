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
import engine.periods as PR, engine.pbp as PB
lg=E.LEAGUES["NBA"]; today=(dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.datetime.now(C.ET).date())
games=[g for g in E.parse_games(lg, E.scoreboard(lg, today, today))]
inj=E.injuries(lg)
profiles={}
for g in games:
    for sd in ("home","away"):
        profiles.setdefault(g[sd]["id"], T.team_profile(lg, g[sd]["id"], g["date"]))
base=T.league_baseline("NBA", profiles); b2b=T.back_to_back_teams(profiles, today)
lost={g[s]["id"]: P.lost_points(lg, g[s], inj, 0.5, g["date"]) for g in games for s in ("home","away")}
HOLD=1.12  # Yes-only milestone margin (keep in step with app.MILESTONE_HOLD)
rows=[]
prow=[]          # 1Q milestone rows: model vs market
loo={"1Q": [], "1H": []}  # leave-one-out share backtest: (pred, actual, market)
qsd=[]           # 1Q sim spread vs real 1Q spread
seen_boxes={}
for g in games:
    p=T.project_game(lg, g, profiles.get(g["home"]["id"]), profiles.get(g["away"]["id"]), base, b2b, lost, None)
    if not p: continue
    for s in ("home","away"):
        for a in P.candidates(lg, g[s]["id"]):
            try: E.athlete_gamelog(lg, a["id"])
            except Exception: pass
    df=P.build_props(lg, g, p, profiles, base, b2b, inj, 0.5)
    book=L.espn_props(lg, g["id"])
    # ---- 1Q / 1H
    tb={}
    for sd in ("home","away"):
        ids=PB.recent_event_ids(lg, g[sd]["id"], g["date"], n=10)
        bx=[]
        for e in ids:
            try:
                if e not in seen_boxes: seen_boxes[e]=PR.period_box(lg, e)
                bx.append(seen_boxes[e])
            except Exception: pass
        tb[g[sd]["abbr"]]=bx
    for per, idx in (("1Q",[0]),("1H",[0,1])):
        seg=T.period_projection(lg, p, profiles.get(g["home"]["id"]), profiles.get(g["away"]["id"]), idx)
        score={g["home"]["abbr"]: seg["pts_home"], g["away"]["abbr"]: seg["pts_away"]} if seg else {}
        pp=PR.project(df.to_dict("records"), tb, per, score)
        for r in df.to_dict("records"):
            q=pp.get(r["Id"])
            if not q: continue
            if per=="1Q":
                for m in ("PTS","REB","AST"):
                    b=book.get((f"id:{r['Id']}", f"{m}@1Q"))
                    h=q["hist"][m]
                    if len(h)>=5 and np.std(h)>0:
                        qsd.append((m, float(np.std(S.samples("basketball_p", m, q[m], h)))/float(np.std(h))))
                    if not b or b[2] is None: continue
                    dec=1+(b[2]/100 if b[2]>0 else 100/-b[2]); q_mkt=min(0.97,(1/dec)/HOLD)
                    pm=S.p_over("basketball_p", m, q[m], h, b[0])
                    prow.append(dict(name=r["Player"], m=m, proj=q[m], line=b[0], pm=pm, pk=q_mkt, n=q["n"], starter=q["starter"], gid=g["id"], pid=r["Id"], yes=b[2]))
    for r in df.to_dict("records"):
        for m in ("PTS","REB","AST"):
            b=book.get((f"id:{r['Id']}", m))
            if not b: continue
            hist=r.get(f"V10_{m}") or []
            rows.append(dict(name=r["Player"], team=r["Team"], m=m, proj=r[f"P_{m}"], line=b[0], gap=r[f"P_{m}"]-b[0],
                             l10=float(np.mean(hist)) if hist else None, sd=float(np.std(hist)) if hist else None,
                             psim=S.p_over("basketball", m, r[f"P_{m}"], hist, b[0]), hist=hist, dbg=r.get("DBG",{}), status=r.get("Status")))
print(f"{len(games)} games, {len(rows)} player-market rows with a real ESPN line\n")
# leave-one-out backtest of the period-share method over every box loaded (oracle full-game stat)
for per in ("1Q","1H"):
    for e, b in seen_boxes.items():
        pass
boxes_all=list(seen_boxes.values())
for per in ("1Q","1H"):
    sh=PR.league_shares(boxes_all, per)
    by_pid={}
    for b in boxes_all:
        for pid, pl in (b.get("players") or {}).items():
            pr_, fl=PR.period_line(b, pid, per), PR.full_line(b, pid)
            if pr_ and fl: by_pid.setdefault(pid, []).append((pr_, fl, bool(pl.get("starter"))))
    for pid, gl in by_pid.items():
        if len(gl)<3: continue
        for i,(pr_,fl,stt) in enumerate(gl):
            rest=gl[:i]+gl[i+1:]; n=len(rest)
            for k in range(3):
                den=sum(x[1][k] for x in rest); emp=sum(x[0][k] for x in rest)/den if den>0 else sh[stt][k]
                w=n/(n+PR.PRIOR_GAMES); share=w*emp+(1-w)*sh[stt][k]
                loo[per].append((k, share*fl[k], pr_[k], stt))
print("1Q / 1H — leave-one-out share backtest (predicted period stat = his shrunk share x that game's full-game stat):")
for per in ("1Q","1H"):
    for k,mn in enumerate(("PTS","REB","AST")):
        xs=[(a,b) for kk,a,b,_ in loo[per] if kk==k]
        if xs:
            d=np.array([a-b for a,b in xs])
            st=[(a-b) for kk,a,b,s_ in loo[per] if kk==k and s_]; bn=[(a-b) for kk,a,b,s_ in loo[per] if kk==k and not s_]
            print(f"  {per} {mn}: n={len(d)} mean(pred-actual)={d.mean():+.3f}  starters {np.mean(st):+.3f}  bench {np.mean(bn):+.3f}  mean actual {np.mean([b for a,b in xs]):.2f}")
print(f"\n1Q vs ESPN's live 1st-quarter milestones (N+ lines, Yes price only, {(HOLD-1)*100:.0f}% margin stripped):")
for m in ("PTS","REB","AST"):
    xs=[x for x in prow if x["m"]==m]
    if xs:
        print(f"  {m}: n={len(xs)}  mean(model P - market P)={np.mean([x['pm']-x['pk'] for x in xs])*100:+.1f} pts  "
              f"mean(proj - line)={np.mean([x['proj']-x['line'] for x in xs]):+.2f}")
for m in ("PTS","REB","AST"):
    xs=sorted([x for x in prow if x["m"]==m], key=lambda x: -abs(x["proj"]-x["line"]))[:5]
    if xs:
        print(f"  biggest 1Q {m} gaps vs the milestone line:")
        for x in xs:
            print(f"    {x['name'][:22]:22s} proj {x['proj']:4.1f}  line {x['line']:4.1f} ({x['line']+0.5:.0f}+ at {x['yes']:+.0f})  "
                  f"gap {x['proj']-x['line']:+.1f}  model {x['pm']*100:3.0f}% vs market {x['pk']*100:3.0f}%  "
                  f"({'starter' if x['starter'] else 'bench'}, {x['n']} games of 1Q data)")
if qsd:
    for m in ("PTS","REB","AST"):
        rr=[r for mm,r in qsd if mm==m]
        if rr: print(f"  1Q sim spread vs real 1Q spread ({m}): median ratio {np.median(rr):.2f}")
print("  1H: no live 1st-half player lines on ESPN's free feed — load PrizePicks' NBA1H board to test against it.\n")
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

# ---- grade the 1Q milestones whose first quarter is already over (live or final games)
res=[]
for x in prow:
    b=seen_boxes.get(x["gid"]) or PR.period_box(lg, x["gid"])
    if not b or not any("2" in (p.get("q") or {}) for p in b["players"].values()):
        continue
    a=PR.actual(b, x["pid"], "1Q", x["m"])
    if a is None: continue
    dec=1+(x["yes"]/100 if x["yes"]>0 else 100/-x["yes"])
    res.append(dict(m=x["m"], hit=float(a > x["line"]), pm=x["pm"], raw=1/dec, dec=dec))
if res:
    print(f"\n1Q milestones already decided: {len(res)}")
    for m in ("PTS","REB","AST",None):
        xs=[r for r in res if m is None or r["m"]==m]
        if not xs: continue
        hit=np.mean([r["hit"] for r in xs]); raw=np.mean([r["raw"] for r in xs])
        print(f"  {m or 'ALL'}: n={len(xs)} hit {hit*100:.1f}% | model {np.mean([r['pm'] for r in xs])*100:.1f}% | "
              f"price implied {raw*100:.1f}% (margin that fits: {raw/max(hit,1e-9):.2f}) | "
              f"ROI on every Yes {np.mean([(r['dec']-1) if r['hit'] else -1 for r in xs])*100:+.1f}%")
