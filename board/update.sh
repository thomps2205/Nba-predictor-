#!/usr/bin/env bash
# Daily board refresh: pull today's slate (US Eastern date) from ESPN, rebuild board/index.html + board/data.json.
# Usage: bash board/update.sh [YYYY-MM-DD]
set -euo pipefail
cd "$(dirname "$0")/.."
python board/build_data.py "$@" > board/slate.json.tmp
mv board/slate.json.tmp board/slate.json
python board/render.py
python - <<'PY'
import json
d = json.load(open("board/data.json"))
print(f"Board built for {d.get('date')}: {len(d['games'])} games, {len(d['research']['players'])} players, "
      f"{len(d['opps'])} injury boosts")
PY
