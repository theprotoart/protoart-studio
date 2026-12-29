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


def test_beginner_names():
    i = FLOW.index('{ id: "styleeasy", cat: "style"')
    j = FLOW.index('{ id: "style", cat: "style"'); k = FLOW.index('{ id: "styletransfer", cat: "style"')
    assert i < j < k  # Easy, Plus, Plus Plus in that order
    assert 'label: "Copy a style: Easy (start here)"' in FLOW and 'label: "Copy a style: Plus (IP-Adapter' in FLOW and 'label: "Copy a style: Plus Plus' in FLOW
    e = FLOW[i:FLOW.index("links:", i) + 40]
    assert 'type: "style"' in e and 'links: [[0, 2], [1, 2, "style"]]' in e


def test_three_styles_template():
    block = _tpl("threestyles")
    assert block.count('type: "edit"') == 3 and "links: [[0, 1], [0, 2], [0, 3]]" in block
    assert block.count("only the way it is drawn changes") == 3
    app = (Path(__file__).resolve().parents[2] / "app/renderer/app.js").read_text()
    assert "3 illustration styles</b>" in app
