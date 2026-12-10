"""Merge board/template.html with board/slate.json + board/props.json into board/index.html.

    python board/build_data.py > board/slate.json   # live ESPN pull (slate, Elo, props)
    python board/render.py
"""
import json
from pathlib import Path

here = Path(__file__).parent
d = json.loads((here / "slate.json").read_text())
d.pop("notes", None)
d["props"] = json.loads((here / "props.json").read_text())
d["opps"] = json.loads((here / "opps.json").read_text()) if (here / "opps.json").exists() else []
html = (here / "template.html").read_text().replace("__DATA__", json.dumps(d, separators=(",", ":")).replace("</", "<\\/"))
(here / "index.html").write_text(html)
