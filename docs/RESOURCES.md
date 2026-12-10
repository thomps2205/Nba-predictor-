# Outside NBA tools and datasets

## Installed Python libraries (`pip install -r requirements-research.txt`, then `pip install --no-deps nba-on-court`)

| Library | Version tested | Use here |
|---|---|---|
| [swar/nba_api](https://github.com/swar/nba_api) | 1.12.0 | Already the app's optional stats.nba.com enrichment. `scripts/build_elo.py --live <season>` uses `LeagueGameFinder` to add seasons after 2023-24. |
| [basketballrelativity/py_ball](https://github.com/basketballrelativity/py_ball) | 1.42 | Second stats.nba.com wrapper; useful for endpoints and examples that nba_api lacks. |
| [jaebradley/basketball_reference_web_scraper](https://github.com/jaebradley/basketball_reference_web_scraper) | 4.22.1 | Basketball-Reference scraper (MIT). Tested live: season schedule with scores, team and player box scores by day, standings, advanced season totals (PER, BPM, VORP…). It works from cloud hosts, unlike stats.nba.com, so it's the way to fill 2024-25 onward for model training. Basketball-Reference blocks IPs that make more than ~20 requests a minute, so space calls ≥ 3 s apart and keep it out of the live app (ESPN covers that). It needs `tzdata` installed. |
| [shufinskiy/nba-on-court](https://github.com/shufinskiy/nba-on-court) | 0.2.1 | Adds the 10 players on court to every play-by-play row, for lineup and rotation features. Its package pins `numpy<2` and `polyleven<0.9`, which don't build on Python 3.13, so it is installed with `--no-deps` next to current numpy and polyleven. It imports and runs that way. |

## Reference repos and datasets (`scripts/fetch_third_party.sh` → `third_party/`, git-ignored)

| Repo | Size | Licence | What it's for |
|---|---|---|---|
| [NocturneBear/NBA-Data-2010-2024](https://github.com/NocturneBear/NBA-Data-2010-2024) | 92 MB | yes | Box scores and team totals, 2010-11 to 2023-24. `build_elo.py` reads `regular_season_totals_2010_2024.csv`. |
| [luke-lite/NBA-Prediction-Modeling](https://github.com/luke-lite/NBA-Prediction-Modeling) | 183 MB | **none** | Compares Elo with ML classifiers over rolling 10/20/30-game windows in SQLite. Read only; don't copy code. |
| [AmrajKoonar/NBA-Games-Prediction-Model](https://github.com/AmrajKoonar/NBA-Games-Prediction-Model) | 1.4 GB | **none** | Game-outcome model built from box scores and standings. Read only. |
| [kyleskom/NBA-Machine-Learning-Sports-Betting](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting) | 152 MB | **none** | XGBoost / Keras moneyline and O/U models on season-to-date stats.nba.com team stats, with EV and Kelly sizing. Read only. Compared head to head below. |
| [abresler/nbastatR](https://github.com/abresler/nbastatR) | 3 MB | MIT | An **R** data wrapper, not a model. Its main source is stats.nba.com, the same as nba_api, which times out from cloud hosts. It also scrapes Basketball-Reference, HoopsHype salaries, RealGM and Pro Sports Transactions. Its injury feed (rotoworld.com) is a page that's gone, and data.nba.net is retired. It isn't installed: the app is Python, and R adds nothing to its data sources. The useful parts are its MIT-licensed advanced-metric formulas in `R/advanced_metrics.R` (pace, four factors, ORtg/DRtg). |
| [NBA-Betting/NBA_AI](https://github.com/NBA-Betting/NBA_AI) | 17 MB + 1.6 GB DB | MIT | Game models (XGBoost, MLP, ridge, two deep-learning models, ensemble). Its release database holds **2025-26 Vegas opening and closing lines** and every model's predictions, which is what the head-to-head below uses. |
| swar/nba_api, py_ball, nba-on-court | small | MIT / yes | Full source, docs and examples for the libraries above. |

A repo with no licence is all-rights-reserved by default, so study the ideas but write your own code.

## Topic hubs for browsing (these are listings, nothing to install)

* https://github.com/topics/nba-stats-api: API clients, scrapers and SQLite extract scripts
* https://github.com/topics/nba-prediction: game, score and player-projection models (sklearn, XGBoost, LightGBM, NNs)
* https://github.com/topics/nba-stats: analytics scripts, shot charts, lineup tools and multi-season data

## Add-ons built in this repo

* **Elo preprocessor**: `engine/elo.py` (K=20, 100-point home edge, margin multiplier, 75% season carry-over).
  `python scripts/build_elo.py` writes `elo_games` (pre-tip-off ratings + home win prob per game) and
  `elo_current` to `data/nba.sqlite`. Backtest 2010-11 to 2023-24: 65.6% straight-up accuracy, log loss 0.620.
* **Elo in the live app (NBA)**: `engine/elo_live.py` starts from `engine/data/elo_seed.json` (end of 2023-24)
  and walks every ESPN result since then: past seasons are cached for 30 days, and the current season shares the
  app's 3-hour team-schedule cache. The first load is about 90 requests (~16 s); after that it's instant.
  `teams.elo_blend` sets the spread to `w × Elo margin + (1 − w) × model margin`, with
  `w = max(0.6, 10 / (games + 10))`. Tonight's back-to-back and injury adjustments are applied on top of both.
  The total is unchanged. Each NBA card shows an "Elo" pill with Elo's own pick. Backtest
  (`python scripts/backtest_elo_blend.py`), 2011-12 to 2023-24: scoring model log loss 0.629, Elo 0.618, blend 0.616.
  To refresh the seed with newer seasons, run `python scripts/make_elo_seed.py --live 2024-25 2025-26` (this needs
  stats.nba.com). The app works either way, because it walks up to 3 seasons forward from the seed.
* **Rate limiting and caching**: this was already in `engine/common.py`. It spaces requests per host
  (0.6 s for stats.nba.com), retries with backoff, keeps a JSON disk cache in `.cache/` with a TTL for each
  source, falls back to stale cache, and skips a failing source for a cooldown. `build_elo.py --live` adds
  exponential backoff around nba_api.
* **Schema and parity tests**: `tests/fixtures/elo_parity.json` is a language-neutral list of input games
  and the exact outputs expected, with a tolerance. `tests/test_elo_parity.py` checks the Python code
  against it. A Kotlin, Swift or ONNX port of the feature builder should load the same file and match it.
  Regenerate it only on purpose: `python scripts/make_parity_fixture.py`.

## Head to head: this app vs kyleskom's XGBoost (`python scripts/compare_kyleskom.py`)

The comparison uses the same 15,894 games: their dataset joined to our game history, with the winner agreeing
on 99.99% of games. Its features are genuinely pre-game. The team-stats table dated D doesn't include games
played on D.

| Test | kyleskom XGBoost | Our Elo blend (live) | Average of both |
|---|---|---|---|
| Their hold-out, Nov 2024 – Jan 2026: saved model | **69.2% / 0.592** | 66.4% / 0.613 | — |
| Their recipe re-trained, 20 seeds, same hold-out | 69.3% / 0.598 | 66.4% / 0.613 | — |
| Walk-forward by season, 2015-16 – 2025-26 (12,277 games) | 63.9% / 0.636 | 65.0% / 0.622 | 64.9% / **0.621** |
| Walk-forward, 2023-24 onward | 67.3% / 0.610 | 65.9% / 0.615 | 66.4% / **0.603** |
| 2022-23 | 60.1% / 0.662 | 62.6% / 0.647 | 61.9% / **0.646** |
| 2025-26 (to Jan 7) | 69.3% / 0.599 | 66.1% / 0.620 | 68.5% / 0.600 |

Each cell is accuracy / log loss, and lower log loss is better. Their published ~69% is real for 2024-26, but
it isn't typical. Over 11 seasons the Elo blend beats their model, with XGBoost ahead only in the last two
seasons. A 50/50 average is never meaningfully worse than either model and is best overall. Adding our Elo as
extra XGBoost features didn't help.

## Saved data: 2024-25, 2025-26 and 2026-27 so far (in the repo)

* `data/bref/`: raw Basketball-Reference downloads, a schedule with scores per season and team box scores per game
  day. 2024-25 and 2025-26 are complete (regular season, NBA Cup final, play-in, playoffs). 2026-27 runs through
  Dec 9, 2026. Extend it with `python scripts/pull_bref.py 2027`, which only fetches new days.
* `data/team_box_scores_bref.csv`: the same data flattened. There's one row per team per game with opponent,
  home/away, regular vs postseason, score, full box score and Basketball-Reference's advanced rates (TS%, eFG%,
  ORB%, TOV%, ORtg/DRtg…). Rebuild it with `python scripts/export_bref_csv.py`.

| Season | Regular-season games | Postseason games |
|---|---|---|
| 2024-25 | 1,231 (incl. Cup final) | 90 |
| 2025-26 | 1,231 (incl. Cup final) | 91 |
| 2026-27 (to Dec 9) | 342 | — |

## Player box scores: 2024-25, 2025-26, 2026-27 so far (in the repo)

`data/player_box_scores_bref.csv` has one row per player per game (64,539 rows), downloaded from Basketball-Reference
with `python scripts/pull_bref.py --players 2025 2026 2027` and flattened by `scripts/export_bref_players.py`.
Columns: `season, date, game_type, team, opponent, home, won, slug, name, min, pts, reb, ast, fgm, fga, fg3m, fg3a,
ftm, fta, oreb, dreb, stl, blk, tov, pf, plus_minus, game_score`. `slug` is Basketball-Reference's player id.

| Season | Regular season | Postseason |
|---|---|---|
| 2024-25 | 26,331 rows (569 players) | 1,934 rows (266 players) |
| 2025-26 | 26,669 rows (582 players) | 2,047 rows (276 players) |
| 2026-27 (to Dec 9) | 7,558 rows (492 players) | — |

**Cross-checked against ESPN.** These are matched by date and name with the ESPN play-by-play quarters below,
summed per game: 64,311 of 64,523 player-games match. They agree on points 99.92%, 3-pointers 99.99%,
assists 99.68%, rebounds 99.24%, steals 99.52%, blocks 99.71%, turnovers 99.71%, and minutes (within 1)
99.89%. Unmatched rows are name spellings, such as "Ron Holland" vs ESPN's full name.

## Per-quarter player stats: 2024-25, 2025-26, 2026-27 so far (in the repo)

`data/player_quarters_<season>.csv.gz` has one row per player per quarter (OT periods are 5, 6, …) for every game,
including the NBA Cup, play-in and playoffs. It's built from ESPN play-by-play by `engine/quarters.py`. Columns:
`date` (US Eastern game date), `game_id, game_type, team, athlete_id, name, period, min, pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb,
reb, ast, stl, blk, tov, pf`. `athlete_id` is ESPN's id, the same one the app uses.

| Season | Games | Player-quarter rows |
|---|---|---|
| 2024-25 | 1,321 | 98,141 |
| 2025-26 | 1,322 | 100,061 |
| 2026-27 (to Dec 9) | 342 | 26,356 |

**Checked against the official box score.** Each player's quarters are summed and compared with ESPN's
full-game box score. Over 64,536 player-games, every stat agrees for at least 99% of players: points 99.9%,
3-pointers made 99.97%, minutes within 1 minute 99.9%, rebounds 99.0–99.3%. The remaining differences are
plays that ESPN's play-by-play and box score record differently. Quirks handled:
* End-of-quarter heaves aren't charged to the shooter.
* Offensive fouls are sometimes logged only as a turnover play.
* Older games word turnovers without the word "turnover".

Minutes come from tracking who's on the floor: the starters, then substitutions, and at each new quarter whoever
appears before being subbed in. `tests/test_quarters.py` checks a real game exactly, with 60 player-minutes per
team per quarter. Refresh with `python scripts/pull_quarters.py 2027`. Raw play-by-play is cached (git-ignored)
in `data/espn_pbp/`, so changes to the parser re-run offline.

## NBA stats model (live, 25% of the win probability)

`python scripts/pull_bref.py 2025 2026 2027` downloads team box scores for 2024-25 onward into `data/bref/`
(~480 requests, ~40 min, spaced for Basketball-Reference's rate limit). Then `python scripts/train_ml.py --elo-features`
backtests and exports `engine/data/ml_model.json`.

* **Features** (`engine/ml_features.py`, shared by training and the app): season-to-date per-game box-score averages,
  points allowed, win %, last-10 margin, rest days, shooting/turnover/free-throw rates, possessions and ratings for
  each team, their differences, and both pre-game Elo ratings. 90 inputs in all.
* **Train and serve agree:** for all 30 teams this season, ESPN's live inputs match those built from
  Basketball-Reference box scores. The one difference is turnovers. ESPN counts only player turnovers, so the app
  adds a measured 0.79 per game, and after that the average gap is 0.00.
* **Protocol:** walk-forward by season with early stopping. Settings and the 25% weight were chosen on 2013-14 to
  2017-18 only.

| Clean test 2018-19 – 2026-27 (9,859 games) | Accuracy | Log loss | Brier |
|---|---|---|---|
| Elo blend (before) | 65.0% | 0.6246 | 0.2176 |
| XGBoost, box-score stats only | 64.9% | 0.6299 | 0.2198 |
| XGBoost with Elo inputs | 65.4% | 0.6228 | 0.2167 |
| **Live: 25% XGBoost + 75% Elo blend** | 65.1% | **0.6231** | 0.2169 |

The live mix beats the Elo blend on log loss in every one of 2,000 bootstrap resamples of game days (95% interval
for the gain: 0.0009 to 0.0020). A 50/50 mix scored slightly better on the test seasons (0.6223), but that weight
was picked after seeing those seasons, so the pre-chosen 25% stays.

* **Running the model:** `engine/ml_model.py` evaluates the exported trees in plain Python (70 KB file, no xgboost
  in the app). `tests/test_ml_model.py` checks it against xgboost's own predictions on real rows with missing
  values. It compares in float32, as xgboost does.
* **Retrain each summer** (or whenever): re-run both scripts. `pull_bref.py` only fetches days it doesn't have yet.

## Against Vegas: 2025-26 regular season (`python scripts/compare_vs_vegas.py`)

Closing lines come from ESPN and Covers via NBA_AI's database. This app's predictions are walk-forward, using
only earlier seasons and pre-game data. Lower spread MAE, log loss and Brier are better.

| All 970 games with a closing spread and moneyline | Spread MAE | Winner | Log loss | Brier |
|---|---|---|---|---|
| **Vegas closing line** | **11.05** | **69.4%** | **0.570** | **0.194** |
| This app (live model) | 11.63 | 69.0% | 0.599 | 0.206 |
| This app, Elo blend only | 11.62 | 69.3% | 0.601 | 0.206 |
| NBA_AI Phase5 (deep learning; 958 of these games) | 14.13 | 61.5% | 0.698 | 0.241 |

On the 85 games where every NBA_AI model has a genuine pre-game prediction, this app's log loss was 0.461. NBA_AI's
models scored: Ensemble 0.468, Linear 0.477, MLP 0.479, Tree 0.524, Phase3 0.600, Phase5 0.614, and Vegas 0.410.
NBA_AI's Tree, MLP and Linear predictions for most of the season were written on 2025-12-26, after those games, and
aren't marked as backtests, so only their before-tip-off predictions are counted.

* **The app beats every NBA_AI model, but not the market.** Mixing any share of the app's probability into Vegas's
  makes it worse: 100% Vegas scores 0.570, 80/20 scores 0.572, 50/50 is worse still. So the app adds no information
  beyond the closing line.
* **Against the spread:** backing the app's side against the closing line when they differ by at least a point went
  477-501 (48.8%, 95% range 45.6–51.9%). Against opening lines it went 47–49%, and the app's disagreement with the
  opener didn't predict which way the line moved (correlation 0.02). The break-even rate at −110 is 52.4%.
  NBA_AI's Phase5 went 52.4% (49.4–55.3%), which is also not distinguishable from break-even.
