"""engine/ml_model.py (plain-Python tree evaluator) must reproduce xgboost's predictions on real feature rows,
including rows with missing values. Fixture written by scripts/train_ml.py at export time."""
import json
import math
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import ml_features as mf, ml_model  # noqa: E402

MODEL = ml_model.load()
FIX = ROOT / "tests/fixtures/ml_parity.json"
pytestmark = pytest.mark.skipif(MODEL is None or not FIX.exists(), reason="no exported model")


def test_matches_xgboost():
    fx = json.loads(FIX.read_text())
    assert any(None in r["x"] for r in fx["rows"]), "fixture should exercise missing values"
    for r in fx["rows"]:
        x = [float("nan") if v is None else v for v in r["x"]]
        assert ml_model.predict(MODEL, x) == pytest.approx(r["p"], abs=fx["tolerance"])


def test_feature_names_match_builder():
    assert MODEL["feature_names"][:len(mf.FEATURE_NAMES)] == mf.FEATURE_NAMES


def test_live_feature_path_runs():
    """ESPN stat map + team profile -> a full vector -> a sane probability."""
    stats = {v: 1.0 for v in mf.ESPN_KEYS.values()} | {"avgpoints": 115.0, "avgfieldgoalsattempted": 88.0,
                                                        "avgfieldgoalsmade": 42.0, "avgfreethrowsattempted": 22.0}
    prof = {"gp": 20, "w": 12, "l": 8, "pa": 112.0, "last_date": date(2026, 12, 8),
            "log": [{"pf": 110, "pa": 100}] * 10}
    h = mf.from_espn(stats, prof, date(2026, 12, 10))
    a = mf.from_espn(stats, prof | {"w": 5, "l": 15, "last_date": date(2026, 12, 9)}, date(2026, 12, 10))
    assert a["rest_days"] == 1 and h["rest_days"] == 2
    x = mf.game_vector(h, a) + [1550.0, 1450.0, 100.0][:len(MODEL["feature_names"]) - len(mf.FEATURE_NAMES)]
    p = ml_model.predict(MODEL, x)
    assert 0.0 < p < 1.0 and not math.isnan(p)
