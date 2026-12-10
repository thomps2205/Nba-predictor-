"""NBA win-probability model: a gradient-boosted tree ensemble trained offline by scripts/train_ml.py and
exported to engine/data/ml_model.json in a compact, library-free format. Evaluated here in plain Python, so the
app doesn't need the (large) xgboost package. tests/test_ml_model.py checks it reproduces xgboost exactly.

Tree format: [left, right, feature, threshold, default_left, value] arrays per tree. A node is a leaf when
left == -1 (its value is the leaf weight). Go left when x < threshold; a missing (NaN) x follows default_left.
"""
from __future__ import annotations

import json
import math
import struct
from functools import lru_cache
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("data") / "ml_model.json"


def f32(v: float) -> float:
    """Round to float32, as xgboost does with features and split thresholds before comparing them."""
    return struct.unpack("f", struct.pack("f", v))[0] if v == v else v


@lru_cache(maxsize=2)
def load(path: str = str(MODEL_PATH)) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    model = json.loads(p.read_text())
    for t in model["trees"]:
        t[3] = [f32(v) for v in t[3]]
    return model


def margin(model: dict, x: list[float]) -> float:
    x = [f32(v) for v in x]
    total = model["base_margin"]
    for left, right, feat, thr, dleft, value in model["trees"]:
        i = 0
        while left[i] != -1:
            v = x[feat[i]]
            if v != v:                     # NaN
                i = left[i] if dleft[i] else right[i]
            else:
                i = left[i] if v < thr[i] else right[i]
        total += value[i]
    return total


def predict(model: dict, x: list[float]) -> float:
    """Home win probability."""
    if len(x) != len(model["feature_names"]):
        raise ValueError(f"expected {len(model['feature_names'])} features, got {len(x)}")
    return 1.0 / (1.0 + math.exp(-margin(model, x)))


def compact(booster_json: dict) -> dict:
    """xgboost's save_raw('json') model -> the compact format above (binary:logistic, gbtree)."""
    learner = booster_json["learner"]
    base = float(learner["learner_model_param"]["base_score"].strip("[]"))
    trees = []
    for t in learner["gradient_booster"]["model"]["trees"]:
        left, right = t["left_children"], t["right_children"]
        value = [t["split_conditions"][i] if left[i] == -1 else 0.0 for i in range(len(left))]
        trees.append([left, right, t["split_indices"], t["split_conditions"], [int(d) for d in t["default_left"]], value])
    return {"base_margin": math.log(base / (1 - base)), "trees": trees}
