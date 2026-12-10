"""Pre-tip-off Elo ratings for NBA teams.

Every game gets each team's rating *before* tip-off (so it is safe to use as a model feature),
the home win probability Elo implies, and the post-game update. FiveThirtyEight-style parameters:
K=20, 100-point home-court edge, margin-of-victory multiplier, and 25% regression toward the mean
between seasons.

Input is one row per team per game, the shape nba_api's LeagueGameFinder / TeamGameLogs return and the
NocturneBear NBA-Data-2010-2024 `*_totals_*.csv` files use:
    GAME_ID, GAME_DATE, SEASON_YEAR, TEAM_ABBREVIATION, MATCHUP ("BOS vs. NYK" home / "BOS @ NYK" away), PTS
"""
from __future__ import annotations

import math

import pandas as pd

MEAN = 1505.0
K = 20.0
HOME_ADV = 100.0
SEASON_CARRY = 0.75


def expected(elo_a: float, elo_b: float) -> float:
    """Probability that a team rated elo_a beats a team rated elo_b."""
    return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400.0))


def home_win_prob(home_elo: float, away_elo: float, home_adv: float = HOME_ADV) -> float:
    return expected(home_elo + home_adv, away_elo)


def update(home_elo: float, away_elo: float, home_pts: float, away_pts: float,
           k: float = K, home_adv: float = HOME_ADV) -> tuple[float, float]:
    """Post-game ratings. The margin multiplier damps blowouts by heavy favourites (autocorrelation fix)."""
    p_home = home_win_prob(home_elo, away_elo, home_adv)
    home_won = 1.0 if home_pts > away_pts else 0.0
    margin = abs(home_pts - away_pts)
    winner_diff = (home_elo + home_adv - away_elo) if home_won else (away_elo - home_elo - home_adv)
    mult = ((margin + 3.0) ** 0.8) / (7.5 + 0.006 * winner_diff)
    shift = k * mult * (home_won - p_home)
    return home_elo + shift, away_elo - shift


def season_reset(elo: float, carry: float = SEASON_CARRY) -> float:
    return carry * elo + (1.0 - carry) * MEAN


def canonical_teams(team_games: pd.DataFrame) -> pd.DataFrame:
    """Relocated/renamed franchises (NJN->BKN, NOH->NOP) keep one rating: map every row to the abbreviation
    of the franchise's (TEAM_ID's) most recent row. No-op without a TEAM_ID column."""
    if "TEAM_ID" not in team_games:
        return team_games
    latest = team_games.sort_values("GAME_DATE").groupby("TEAM_ID")["TEAM_ABBREVIATION"].last()
    return team_games.assign(TEAM_ABBREVIATION=team_games["TEAM_ID"].map(latest))


def pair_games(team_games: pd.DataFrame) -> pd.DataFrame:
    """Collapse team-game rows into one row per game: home/away team and points, sorted by date."""
    df = canonical_teams(team_games)[["GAME_ID", "GAME_DATE", "SEASON_YEAR", "TEAM_ABBREVIATION", "MATCHUP", "PTS"]].copy()
    df["is_home"] = df["MATCHUP"].str.contains(" vs. ", regex=False)
    home = df[df.is_home].rename(columns={"TEAM_ABBREVIATION": "home", "PTS": "home_pts"})
    away = df[~df.is_home].rename(columns={"TEAM_ABBREVIATION": "away", "PTS": "away_pts"})
    games = home[["GAME_ID", "GAME_DATE", "SEASON_YEAR", "home", "home_pts"]].merge(
        away[["GAME_ID", "away", "away_pts"]], on="GAME_ID")
    games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"]).dt.date.astype(str)
    return games.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def run_elo(games: pd.DataFrame, ratings: dict[str, float] | None = None,
            start_season: str | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Walk games in date order. Returns (games + elo_home_pre, elo_away_pre, p_home, elo_home_post,
    elo_away_post) and the final ratings, which can seed tonight's slate. Ratings are regressed when a team's
    season changes; pass start_season when the given ratings are already regressed for that season."""
    ratings = dict(ratings or {})
    season_of: dict[str, str] = {t: start_season for t in ratings} if start_season else {}
    rows = []
    for g in games.itertuples(index=False):
        for team in (g.home, g.away):
            if team in season_of and season_of[team] != g.SEASON_YEAR:
                ratings[team] = season_reset(ratings[team])
            season_of[team] = g.SEASON_YEAR
        h, a = ratings.get(g.home, MEAN), ratings.get(g.away, MEAN)
        p = home_win_prob(h, a)
        h2, a2 = update(h, a, g.home_pts, g.away_pts)
        ratings[g.home], ratings[g.away] = h2, a2
        rows.append((h, a, p, h2, a2))
    out = games.copy()
    out[["elo_home_pre", "elo_away_pre", "p_home", "elo_home_post", "elo_away_post"]] = pd.DataFrame(
        rows, index=out.index, columns=range(5)) if rows else pd.DataFrame(columns=range(5))
    return out, ratings


POINTS_PER_ELO = 28.0   # 28 Elo points ~ 1 point of spread (FiveThirtyEight)


def elo_margin(home_elo: float, away_elo: float, neutral: bool = False) -> float:
    """Expected home margin in points."""
    return (home_elo + (0.0 if neutral else HOME_ADV) - away_elo) / POINTS_PER_ELO


def log_loss(df: pd.DataFrame) -> float:
    y = (df.home_pts > df.away_pts).astype(float)
    p = df.p_home.clip(1e-6, 1 - 1e-6)
    return float(-(y * p.map(math.log) + (1 - y) * (1 - p).map(math.log)).mean())
