"""Regenerate tests/fixtures/elo_parity.json from engine/elo.py.

The fixture is language-neutral: a short game sequence (with a season change) plus the exact pre-game
ratings and win probabilities Python produces. Any port of the feature builder (Kotlin, Swift, JS, an ONNX
pre-processing graph) should load it and match every number to 1e-9. Only regenerate on purpose, when the
Elo maths is meant to change.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import elo  # noqa: E402

GAMES = [  # date, season, home, away, home_pts, away_pts
    ("2023-04-01", "2022-23", "BOS", "NYK", 118, 101),
    ("2023-04-02", "2022-23", "NYK", "MIA", 99, 105),
    ("2023-04-03", "2022-23", "MIA", "BOS", 120, 119),
    ("2023-04-04", "2022-23", "BOS", "MIA", 140, 95),
    ("2023-10-25", "2023-24", "NYK", "BOS", 104, 108),
    ("2023-10-26", "2023-24", "MIA", "NYK", 110, 112),
]

games = pd.DataFrame(GAMES, columns=["GAME_DATE", "SEASON_YEAR", "home", "away", "home_pts", "away_pts"])
games.insert(0, "GAME_ID", [f"g{i}" for i in range(len(games))])
out, ratings = elo.run_elo(games)
fixture = {
    "params": {"mean": elo.MEAN, "k": elo.K, "home_adv": elo.HOME_ADV, "season_carry": elo.SEASON_CARRY},
    "tolerance": 1e-9,
    "games": [
        {"input": {k: (int(r[k]) if k.endswith("pts") else r[k]) for k in ["GAME_DATE", "SEASON_YEAR", "home", "away", "home_pts", "away_pts"]},
         "expected": {k: float(r[k]) for k in ["elo_home_pre", "elo_away_pre", "p_home", "elo_home_post", "elo_away_post"]}}
        for r in out.to_dict("records")
    ],
    "final_ratings": ratings,
}
path = ROOT / "tests/fixtures/elo_parity.json"
path.write_text(json.dumps(fixture, indent=2) + "\n")
print(f"wrote {path}")
