"""engine/elo.py must reproduce tests/fixtures/elo_parity.json exactly; ports of the feature builder use the same file."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import elo  # noqa: E402

FIX = json.loads((ROOT / "tests/fixtures/elo_parity.json").read_text())


def test_params_unchanged():
    p = FIX["params"]
    assert (p["mean"], p["k"], p["home_adv"], p["season_carry"]) == (elo.MEAN, elo.K, elo.HOME_ADV, elo.SEASON_CARRY)


def test_games_match_fixture():
    games = pd.DataFrame([g["input"] for g in FIX["games"]])
    games.insert(0, "GAME_ID", [f"g{i}" for i in range(len(games))])
    out, ratings = elo.run_elo(games)
    for row, g in zip(out.to_dict("records"), FIX["games"]):
        for k, v in g["expected"].items():
            assert row[k] == pytest.approx(v, abs=FIX["tolerance"]), (g["input"], k)
    for team, v in FIX["final_ratings"].items():
        assert ratings[team] == pytest.approx(v, abs=FIX["tolerance"])


def test_features_are_pre_game():
    """No leakage: a game's pre-game rating equals the team's post rating from its previous game (same season)."""
    out, _ = elo.run_elo(pd.DataFrame([g["input"] for g in FIX["games"]]).assign(GAME_ID=range(len(FIX["games"]))))
    first = out.iloc[0]
    assert first.elo_home_pre == first.elo_away_pre == elo.MEAN
    assert out.iloc[3].elo_home_pre == pytest.approx(out.iloc[2].elo_away_post)  # BOS, same season


def test_probability_symmetry():
    assert elo.expected(1600, 1500) + elo.expected(1500, 1600) == pytest.approx(1.0)
    assert elo.home_win_prob(1500, 1500) > 0.5
