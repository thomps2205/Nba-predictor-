"""Monte Carlo prop simulation: every player prop is played out 10,000 times.

Each simulated game draws the player's opportunity for the night (minutes / touches / targets, including a
small chance the game turns into a blowout and his minutes get cut), then the stat itself from that
opportunity. The mean is the model's projection (pace, defense, injuries, back-to-backs already in it); the
spread comes from the player's own recent games, shrunk toward league-typical spreads when the sample is
small. Count stats (points, rebounds, shots, receptions...) come out as whole numbers, yards can be zero.

P(over a line) = share of the 10,000 simulated games above it. Draws are seeded from the inputs, so the same
player, projection and history always give the same answer, and repeated lines (alt ladders) reuse one run.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np

N_SIMS = 10_000
BLOWOUT_P = {"basketball": 0.08, "football": 0.05, "hockey": 0.0}   # chance a game script cuts his role
# "basketball_p" = a 1st-quarter / 1st-half stat: no blowout cut (blowouts happen in the 2nd half); the spread
# comes from his own period history (small, right-skewed counts -> negative binomial)
BLOWOUT_CUT = {"basketball": 0.72, "football": 0.80, "hockey": 1.0}
# league-typical coefficient of variation of the opportunity factor, per market (prior for small samples)
CV_PRIOR = {
    ("basketball", "PTS"): 0.30, ("basketball", "REB"): 0.32, ("basketball", "AST"): 0.38,
    ("basketball", "PRA"): 0.24, ("football", "PASS"): 0.28, ("football", "RUSH"): 0.55,
    ("football", "REC"): 0.65, ("football", "RECS"): 0.45, ("hockey", "SOG"): 0.35,
    ("hockey", "G"): 0.30, ("hockey", "A"): 0.30, ("hockey", "PTS"): 0.30,
}
YARD_MARKETS = {("football", "PASS"), ("football", "RUSH"), ("football", "REC")}
PRIOR_GAMES = 8  # how many pseudo-games the prior spread counts for


def _seed(*parts) -> int:
    return int(hashlib.md5(repr(parts).encode()).hexdigest()[:8], 16)


def _cv(kind: str, m: str, mean_h: float, var_h: float, n: int, counts: bool) -> float:
    """Opportunity CV from history (variance beyond pure count noise), shrunk to the league prior."""
    prior = CV_PRIOR.get((kind, m), CV_PRIOR.get(("basketball", m), 0.35) * (1.25 if kind == "basketball_p" else 1.0))
    if n < 2 or mean_h <= 0:
        return prior
    excess = max(0.0, var_h - (mean_h if counts else 0.0))
    cv_h = min(1.5, (excess ** 0.5) / mean_h)
    w = n / (n + PRIOR_GAMES)
    return max(0.08, w * cv_h + (1 - w) * prior)


@lru_cache(maxsize=4096)
def _samples(kind: str, m: str, proj: float, hist: tuple, n: int = N_SIMS) -> np.ndarray:
    rng = np.random.default_rng(_seed(kind, m, proj, hist))
    mu = max(float(proj), 0.0)
    if mu <= 0:
        return np.zeros(n)
    h = np.array(hist, dtype=float) if hist else np.array([], dtype=float)
    counts = (kind, m) not in YARD_MARKETS
    # role factor: blowout / game-script cuts, normalised so the mean stays at the projection
    bp, cut = BLOWOUT_P.get(kind, 0.0), BLOWOUT_CUT.get(kind, 1.0)
    if kind == "basketball_p":
        bp = 0.0
    role = np.where(rng.random(n) < bp, cut, 1.0)
    role = role / role.mean()
    if (kind, m) in YARD_MARKETS:
        # zero-inflated gamma: some games he barely touches it
        zero_share = float((h <= 0).mean()) if len(h) else 0.0
        p0 = (zero_share * len(h) + 0.05 * 3) / (len(h) + 3)
        pos = h[h > 0]
        cv = _cv(kind, m, float(pos.mean()) if len(pos) else mu, float(pos.var(ddof=1)) if len(pos) > 1 else 0.0,
                 len(pos), counts=False)
        cv = min(max(cv, 0.30), 1.2)
        mean_pos = mu / max(1e-6, 1 - p0)
        shape = 1 / cv ** 2
        x = rng.gamma(shape, mean_pos / shape, n) * role
        x[rng.random(n) < p0] = 0.0
        return np.round(x)
    # counts: gamma-mixed Poisson (negative binomial) on top of the role factor
    cv = _cv(kind, m, float(h.mean()) if len(h) else mu, float(h.var(ddof=1)) if len(h) > 1 else 0.0, len(h),
             counts=True)
    shape = 1 / cv ** 2
    lam = rng.gamma(shape, mu / shape, n) * role
    return rng.poisson(lam).astype(float)


def samples(kind: str, m: str, proj: float, hist) -> np.ndarray:
    hist_t = tuple(round(float(v), 2) for v in (hist or [])[:10])
    return _samples(kind, m, round(float(proj), 2), hist_t)


def p_over(kind: str, m: str, proj: float, hist, line: float) -> float:
    """Share of simulated games above `line` (e.g. 24.5 -> 25+)."""
    s = samples(kind, m, proj, hist)
    return float((s > line).mean())


def p_at_least(kind: str, m: str, proj: float, hist, t: float) -> float:
    return float((samples(kind, m, proj, hist) >= t).mean())


def summary(kind: str, m: str, proj: float, hist, line: float | None = None) -> dict:
    """Median, 10th-90th percentile range and (if given) the over share, for the report."""
    s = samples(kind, m, proj, hist)
    out = {"n": len(s), "median": float(np.median(s)), "p10": float(np.percentile(s, 10)),
           "p90": float(np.percentile(s, 90)), "mean": float(s.mean())}
    if line is not None:
        out["over"] = float((s > line).mean())
        out["line"] = line
    return out


def market_p_over(kind: str, m: str, hist, book_line: float, q_over: float, target: float) -> float:
    """Market-only chance the stat beats `target`: shift the player's simulated distribution until it matches
    the sportsbook's no-vig over price at its own line (q_over at book_line), then read it at `target`
    (e.g. a PrizePicks line half a point off). No projection model involved."""
    lo, hi = max(0.05, book_line * 0.3), book_line * 2.5 + 3
    for _ in range(22):
        mid = (lo + hi) / 2
        if p_over(kind, m, mid, hist, book_line) < q_over:
            lo = mid
        else:
            hi = mid
    return p_over(kind, m, (lo + hi) / 2, hist, target)
