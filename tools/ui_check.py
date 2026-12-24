"""Headless UI smoke test for Player Props (Full, 1H, 1Q). Fails (exit 1) if:
  * any rendered dropdown label contains '|' (raw game|player|period keys leaking),
  * the app raises,
  * a 1Q / 1H card is built on fewer than 3 games of its own period history,
  * an Implied (no real line) card is marked BET.
Usage: python tools/ui_check.py            (uses live ESPN data and the normal disk cache)
"""
import os, re, sys

os.environ.setdefault("SHARPBOARD_NO_RELOAD", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from streamlit.testing.v1 import AppTest  # noqa: E402

fails = []


def md(at):
    return " ".join(m.value for m in at.markdown)


def check(at, label, period):
    if at.exception:
        fails.append(f"{label}: exception {at.exception[0].value[:200]}")
    for sb in at.selectbox:
        for o in sb.options:
            if "|" in str(o):
                fails.append(f"{label}: dropdown {sb.key} shows a raw key: {o!r}")
    t = md(at)
    for c in re.findall(r'<div class="pk">.*?<div class="ed', t):
        if "srcchip est" in c and "🟢 BET" in c:
            fails.append(f"{label}: an Implied card is a BET")
        if period:
            m = re.search(r"· L(\d+) \d+/\d+", c)
            if m and int(m.group(1)) < 3:
                fails.append(f"{label}: card on only {m.group(1)} game(s) of {period} history")
    print(f"{label:10s} cards {t.count('class=\"pk\"'):3d}  exceptions {len(at.exception)}")


at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=1800)
at.run()
for per in ("FG", "1H", "1Q"):
    at.segmented_control(key="per_NBA").set_value(per).run()
    check(at, per, "" if per == "FG" else per)
    tg = [x for x in at.toggle if str(x.key).startswith("noline_")]
    if tg:  # also check the cards that are hidden by default
        tg[0].set_value(True).run()
        check(at, per + "+implied", "" if per == "FG" else per)
        tg[0].set_value(False).run()

print("\n".join(fails) if fails else "PASS")
sys.exit(1 if fails else 0)
