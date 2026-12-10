"""Download the 30 NBA team logos (dark-background variant) from ESPN's CDN, shrink them, and store
them as data URIs in board/logos.json (the page can't load remote images)."""
import base64
import io
import json
import sys
from pathlib import Path

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import elo_live  # noqa: E402
from engine.espn import LEAGUES  # noqa: E402

out = {}
for t in elo_live.team_list(LEAGUES["NBA"]):
    logos = t.get("logos") or []
    href = next((l["href"] for l in logos if "dark" in l.get("rel", []) and "scoreboard" not in l.get("rel", [])),
                logos[0]["href"] if logos else None)
    if not href:
        continue
    im = Image.open(io.BytesIO(requests.get(href, timeout=20).content)).convert("RGBA")
    im.thumbnail((48, 48), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    out[t["abbreviation"]] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
(Path(__file__).parent / "logos.json").write_text(json.dumps(out, separators=(",", ":")))
print(len(out), "logos,", sum(len(v) for v in out.values()) // 1024, "KB")
