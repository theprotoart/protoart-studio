"""🧪 Compose (Double exposure, Place on a surface, Fire trail), ✎ Pencil outline, 🧴 Skin detail, sketch-to-render
Chain templates: wired up, and the window's names never collide with the app's own (Compare uses cmp…)."""
import re
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def _methods(src):
    return set(re.findall(r"^\s{6}(?:async\s+)?([a-zA-Z_]\w*)\s*\([^)]*\)\s*\{", src, re.M))


def test_wired_up():
    html, app = (R / "index.html").read_text(), (R / "app.js").read_text()
    assert '<script src="compose_engine.js"></script>' in html and '<script src="compose_tool.js"></script>' in html
    assert "window.ComposeMixin]" in app
    for q in ("double", "surface", "fire", "skin"):
        assert f'{{ id: "{q}", icon:' in app
    assert 'v-if="cps" class="crop-backdrop paint-backdrop"' in html


def test_no_name_collisions():
    tool = (R / "compose_tool.js").read_text()
    mine = _methods(tool)
    assert {"cpsOpen", "cpsDraw", "cpsSave"} <= mine
    others = "".join((R / f).read_text() for f in ("app.js", "flow.js", "paint_tool.js", "paper_text.js", "video.js") if (R / f).exists())
    clash = [m for m in mine if re.search(r"^\s{4,6}(?:async\s+)?" + m + r"\s*\(", others, re.M)]
    assert not clash, clash
    assert "cps: null" in tool and not re.search(r"\bcmp[A-Z]", tool)


def test_engine_and_templates():
    eng = (R / "compose_engine.js").read_text()
    for fn in ("doubleExposure", "surface", "fireTrail", "wordsPicture", "squareToQuad"):
        assert fn in eng
    paint = (R / "paint_engine.js").read_text()
    assert 'id: "outline"' in paint and 'look.kind === "outline"' in paint and "opts.split" in paint
    flow = (R / "flow.js").read_text()
    for t in ("sketchrender", "sketchflat", "photopencil", "photopencilsplit"):
        assert f'id: "{t}"' in flow
    adj = (R / "adjust.js").read_text()
    assert "uniform float amount, cell, fine, freckles, seed, lines, redness;" in adj and "skLines" in adj
