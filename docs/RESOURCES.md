# Outside NBA tools and datasets

## Installed Python libraries (`pip install -r requirements-research.txt`, then `pip install --no-deps nba-on-court`)

| Library | Version tested | Use here |
|---|---|---|
| [swar/nba_api](https://github.com/swar/nba_api) | 1.12.0 | Already the app's optional stats.nba.com enrichment. `scripts/build_elo.py --live <season>` uses `LeagueGameFinder` to add seasons after 2023-24. |
| [basketballrelativity/py_ball](https://github.com/basketballrelativity/py_ball) | 1.42 | Second stats.nba.com wrapper; useful for endpoints and examples that nba_api lacks. |
| [shufinskiy/nba-on-court](https://github.com/shufinskiy/nba-on-court) | 0.2.1 | Adds the 10 players on court to every play-by-play row, for lineup and rotation features. Its package pins `numpy<2` and `polyleven<0.9`, which don't build on Python 3.13, so it is installed with `--no-deps` next to current numpy and polyleven. It imports and runs that way. |

## Reference repos and datasets (`scripts/fetch_third_party.sh` → `third_party/`, git-ignored)

| Repo | Size | Licence | What it's for |
|---|---|---|---|
| [NocturneBear/NBA-Data-2010-2024](https://github.com/NocturneBear/NBA-Data-2010-2024) | 92 MB | yes | Box scores and team totals, 2010-11 to 2023-24. `build_elo.py` reads `regular_season_totals_2010_2024.csv`. |
| [luke-lite/NBA-Prediction-Modeling](https://github.com/luke-lite/NBA-Prediction-Modeling) | 183 MB | **none** | Compares Elo with ML classifiers over rolling 10/20/30-game windows in SQLite. Read only; don't copy code. |
| [AmrajKoonar/NBA-Games-Prediction-Model](https://github.com/AmrajKoonar/NBA-Games-Prediction-Model) | 1.4 GB | **none** | Game-outcome model built from box scores and standings. Read only. |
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
