"""Chain's IP-Adapter style template takes your picture AND the style picture, and redraws yours in that style
(it used to have only the style picture and make a new picture from words)."""
import re
from pathlib import Path

FLOW = (Path(__file__).resolve().parents[2] / "app/renderer/flow.js").read_text()


def _tpl(tid):
    i = FLOW.index(f'{{ id: "{tid}", cat: "style"')
    return FLOW[i:FLOW.index("links:", i) + 60]


def test_base_plus_style():
    t = _tpl("style")
    assert t.count('type: "pic"') == 2 and 'name: "your picture (the base)"' in t and 'name: "the style to copy"' in t
    assert 'type: "redraw"' in t and "refOn: true" in t and re.search(r"strength: 0\.\d+", t)
    assert 'links: [[0, 2], [1, 2, "ref"]]' in t  # base into In, style into the 🖼 reference
    w = _tpl("stylewords")
    assert 'type: "make", refOn: true' in w
