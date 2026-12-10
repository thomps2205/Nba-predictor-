"""Per-quarter rebuild of a real game (Celtics at Hawks, 2026-12-08) must add up to ESPN's official box score."""
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import quarters as q  # noqa: E402

S = json.loads(gzip.decompress((ROOT / "tests/fixtures/espn_pbp_401937079.json.gz").read_bytes()))


def test_quarters_sum_to_official_box():
    rows = q.parse_game(S)
    bad = q.validate(S, rows)
    assert bad.pop("players") == 18
    assert all(v == 0 for v in bad.values()), bad


def test_quarter_shape():
    rows = q.parse_game(S)
    assert {r["period"] for r in rows} == {1, 2, 3, 4}
    for period in (1, 2, 3, 4):     # 5 players a side for 12 minutes = 120 player-minutes per team per quarter
        for team in ("ATL", "BOS"):
            mins = sum(r["min"] for r in rows if r["period"] == period and r["team"] == team)
            assert abs(mins - 60.0) < 0.5, (period, team, mins)
    tatum = [r for r in rows if r["name"] == "Jayson Tatum"]
    assert [r["pts"] for r in tatum] == [7, 12, 14, 0]
