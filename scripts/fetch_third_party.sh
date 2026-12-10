#!/usr/bin/env bash
# Shallow-clone the reference repos / datasets into third_party/ (git-ignored: ~1.7 GB, mostly
# NBA-Games-Prediction-Model's data). Re-running pulls the latest of each.
set -euo pipefail
cd "$(dirname "$0")/../third_party" 2>/dev/null || { mkdir -p "$(dirname "$0")/../third_party"; cd "$(dirname "$0")/../third_party"; }
repos=(
  swar/nba_api                              # NBA.com stats + live endpoints (source, docs, endpoint list)
  basketballrelativity/py_ball              # stats.nba.com wrapper + analytics examples
  shufinskiy/nba-on-court                   # players on court for each play-by-play event
  NocturneBear/NBA-Data-2010-2024           # CSV box scores / team totals 2010-2024 (feeds build_elo.py)
  luke-lite/NBA-Prediction-Modeling         # Elo vs ML classifiers over rolling 10/20/30-game windows
  AmrajKoonar/NBA-Games-Prediction-Model    # game-outcome model from box scores + standings
  jaebradley/basketball_reference_web_scraper  # Python Basketball-Reference scraper (MIT); also pip-installed
  abresler/nbastatR                         # R data wrapper (MIT): reference for advanced-metric / four-factor formulas
  NBA-Betting/NBA_AI                        # MIT: deep-learning + ML game models; its release DB has 2025-26 closing lines
  kyleskom/NBA-Machine-Learning-Sports-Betting  # XGBoost/NN moneyline + O/U, EV and Kelly (no licence: read only)
)
for r in "${repos[@]}"; do
  d="${r#*/}"
  if [ -d "$d/.git" ]; then git -C "$d" pull -q --ff-only; else git clone -q --depth 1 "https://github.com/$r.git" "$d"; fi
  echo "ok  $r"
done
# NBA_AI's starter database (1.6 GB unpacked): 2025-26 Vegas opening/closing lines + its models' predictions,
# used by scripts/compare_vs_vegas.py
if [ ! -f nba_ai_release/starter.sqlite ]; then
  mkdir -p nba_ai_release
  curl -sSL -o nba_ai_release/NBA_AI_starter.sqlite.gz https://github.com/NBA-Betting/NBA_AI/releases/latest/download/NBA_AI_starter.sqlite.gz
  python3 -c "import gzip,shutil;shutil.copyfileobj(gzip.open('nba_ai_release/NBA_AI_starter.sqlite.gz','rb'),open('nba_ai_release/starter.sqlite','wb'))"
fi
