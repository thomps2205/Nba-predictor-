"""Live Elo walk over ESPN-shaped schedules, and the projection blend. No network: ESPN calls are patched."""
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import elo, elo_live, espn, teams  # noqa: E402

LG = espn.LEAGUES["NBA"]
TEAMS = [{"id": "2", "name": "Celtics", "abbreviation": "BOS"}, {"id": "18", "name": "Knicks", "abbreviation": "NY"},
         {"id": "14", "name": "Heat", "abbreviation": "MIA"}]
SEED = {"season": "2025-26", "through": "2026-04-12", "ratings": {"celtics": 1600.0, "knicks": 1550.0, "heat": 1450.0}}


def ev(day, home, away, hp, ap, completed=True):
    return {"date": f"{day}T23:30Z", "seasonType": {"type": 2}, "competitions": [{
        "status": {"type": {"completed": completed, "state": "post" if completed else "pre"}},
        "competitors": [{"id": home, "homeAway": "home", "score": {"value": hp}},
                        {"id": away, "homeAway": "away", "score": {"value": ap}}]}]}


EVENTS = [ev("2026-10-22", "2", "18", 110, 100), ev("2026-10-24", "14", "2", 101, 99),
          ev("2026-10-26", "18", "14", 120, 90), ev("2026-12-12", "2", "14", 0, 0, completed=False)]


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(elo_live, "load_seed", lambda: SEED)
    monkeypatch.setattr(elo_live, "team_list", lambda lg: TEAMS)
    monkeypatch.setattr(elo_live, "season_schedule", lambda lg, tid, y, cur: {
        "events": [e for e in EVENTS if any(c["id"] == tid for c in e["competitions"][0]["competitors"])]})


def test_walk_matches_offline_elo(patched):
    got = elo_live.current_ratings(LG, date(2026, 12, 10))
    assert got["games"] == 3 and got["through"] == "2026-10-26"
    # same games through engine.elo directly, starting from the seed regressed once for the new season
    r = {k: elo.season_reset(SEED["ratings"][n]) for k, n in [("2", "celtics"), ("18", "knicks"), ("14", "heat")]}
    for h, a, hp, ap in [("2", "18", 110, 100), ("14", "2", 101, 99), ("18", "14", 120, 90)]:
        r[h], r[a] = elo.update(r[h], r[a], hp, ap)
    for tid, v in r.items():
        assert got["ratings"][tid] == pytest.approx(v)


def test_slate_day_excludes_later_games(patched):
    got = elo_live.current_ratings(LG, date(2026, 10, 24))   # only the 10-22 game is before the slate
    assert got["games"] == 1


def test_season_end_year():
    assert elo_live.season_end_year(date(2026, 12, 10)) == 2027
    assert elo_live.season_end_year(date(2027, 3, 1)) == 2027


def test_failure_returns_empty(monkeypatch):
    monkeypatch.setattr(elo_live, "team_list", lambda lg: (_ for _ in ()).throw(RuntimeError("down")))
    assert elo_live.current_ratings(LG, date(2026, 12, 10)) == {}


def _proj(margin, total=230.0, adj=0.0):
    return {"pts_home": (total + margin) / 2, "pts_away": (total - margin) / 2, "total": total,
            "spread_home": -margin, "home_win_prob": 0.5, "adj_margin": adj}


GAME = {"home": {"id": "2"}, "away": {"id": "14"}, "neutral": False}


def test_blend_math():
    ratings = {"2": 1600.0, "14": 1488.0}           # Elo margin = (1600 + 100 - 1488) / 28 = 7.571
    out = teams.elo_blend(LG, GAME, _proj(3.0, adj=-1.0), ratings, gp=30)
    w = teams.elo_weight("NBA", 30)
    assert w == pytest.approx(0.6)
    exp = w * (212 / 28 - 1.0) + (1 - w) * 3.0
    assert -out["spread_home"] == pytest.approx(exp)
    assert out["total"] == 230.0 and out["pts_home"] + out["pts_away"] == pytest.approx(230.0)
    assert out["home_win_prob"] > 0.5 and out["model_raw"]["spread_home"] == -3.0


def test_blend_weight_early_season():
    assert teams.elo_weight("NBA", 0) == 1.0
    assert teams.elo_weight("NBA", 5) == pytest.approx(10 / 15)
    assert teams.elo_weight("NCAAB", 5) is None


def test_blend_skips_unknown_team():
    p = _proj(3.0)
    assert teams.elo_blend(LG, GAME, p, {"2": 1600.0}, 10) is p
