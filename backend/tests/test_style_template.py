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


def test_retro_tv_look_and_template():
    app = (Path(__file__).resolve().parents[2] / "app/renderer/app.js").read_text()
    i = app.index('{ id: "tf_retro_tv", label: "📺 Retro TV-movie still", group: "transform", chain: true')
    rec = app[i:app.index('licence:', i)]
    base = rec[rec.index('prompt: "'):]
    assert base.startswith('prompt: "Make this a still from a late-1970s TV movie.') and len(base) < 560  # short: Klein keeps more
    assert "Replace their modern clothes with 1970s clothes that suit them" in base and "add nothing to the face" in base
    assert "beard" not in base and "shirt" not in base and "jacket" not in base  # (a woman came out bearded: the word itself pulls)
    assert "set: { keep_faces: true, match_colors: false }" in rec and "rec.set.match_colors === false" in app
    assert "woman" not in base and "satin" not in base and "makeup" not in base
    assert '"Menswear: no makeup"' in rec and '"Glamour: curls and makeup"' in rec 
    flow = (Path(__file__).resolve().parents[2] / "app/renderer/flow.js").read_text()
    assert "r.set.keep_faces && !mask ? { keep_faces: true }" in flow
    t = _tpl("retrotv")
    assert 'recipe: "tf_retro_tv"' in t and 'prefer: ["flux2_klein9b_mlx_q4"' in t and "links: [[0, 1]]" in t
