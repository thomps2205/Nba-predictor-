"""Build the board: board/index.html (the page) + board/data.json (tonight's data, fetched by the page).

    python board/build_data.py > board/slate.json   # live ESPN pull: slate, Elo, props, boosts, research logs
    python board/render.py
"""
import json
import shutil
from pathlib import Path

here = Path(__file__).parent
d = json.loads((here / "slate.json").read_text())
d.pop("notes", None)
for key, name in (("props", "props.json"), ("opps", "opps.json"), ("research", "research.json"), ("logos", "logos.json")):
    f = here / name
    d[key] = json.loads(f.read_text()) if f.exists() else ({} if key == "props" else [])
(here / "data.json").write_text(json.dumps(d, separators=(",", ":")))
shutil.copy(here / "template.html", here / "index.html")
