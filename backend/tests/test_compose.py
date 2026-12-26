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
    for fn in ("doubleExposure", "surface", "fireTrail", "wordsPicture", "squareToQuad", "surfaceModelFor", "flatToImage", "imageToFlat"):
        assert fn in eng


def test_stairs_fold_per_step():
    """🧷 stairs: each tread and riser is its own plane (step edges found), unfolded, noses upright over the feet."""
    eng = (R / "compose_engine.js").read_text()
    assert 'e.kind = e.w === noseW ? "nose" : "foot"' in eng and "lineX(" in eng and "o.arrow" in eng
    assert "bend" not in eng.split("function surfaceModel")[1].split("function wordsPicture")[0]
    tool = (R / "compose_tool.js").read_text()
    assert "flatToImage" in tool and "imageToFlat" in tool and "S.preModel" in tool
    html = (R / "index.html").read_text()
    for k in ("'find'", "'depth'", "'swap'", "'wear'", "'arrow'", "'showSteps'"):
        assert "cpsSetO(" + k in html, k
    # 🏢 round a building: walls between top/bottom points, true widths from perspective; offered in Text & balloons
    assert "function foldsModel" in eng and "focalOf(" in eng and "trueAspect(" in eng
    assert "cpsFold(" in tool and "cpsWrap(" in tool and html.count("cpsWrap('folds'") == 2
    # ✏️ planes drawn by hand (a line on each step edge), a perspective grid, the found steps turned into lines
    assert "function drawGrid" in eng and 'o.shape === "draw"' in eng
    # 🛢 round, blend modes, 🖌 things kept in front
    assert "function roundModel" in eng and 'case "multiply"' in eng and 'case "project"' in eng and "SURF_BLENDS" in eng
    assert "cpsShape('round')" in html and "cpsSetO('blend'" in html and "Keep things in front" in html and "S.mask" in tool
    assert "cpsStep(" in tool and "cpsStepsToLines(" in tool and "cpsShape('draw')" in html and "cpsSetO('showGrid'" in html
    paint = (R / "paint_engine.js").read_text()
    assert 'id: "outline"' in paint and 'look.kind === "outline"' in paint and "opts.split" in paint
    flow = (R / "flow.js").read_text()
    for t in ("sketchrender", "sketchflat", "photopencil", "photopencilsplit"):
        assert f'id: "{t}"' in flow
    adj = (R / "adjust.js").read_text()
    assert "uniform float amount, cell, fine, freckles, seed, lines, redness;" in adj and "skLines" in adj


def _engine(expr):
    import json
    import subprocess
    js = "globalThis.window = globalThis;\n" + (R / "compose_engine.js").read_text() + f"\nconst L = window.ComposeLogic; console.log(JSON.stringify({expr}));"
    return json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)


def test_blend_if():
    """🎚 Blend if: the placed picture shows only where it, and the photo under it, are within the light ranges, with a
    split handle fading softly; [0, 0, 255, 255] everywhere = off (costs nothing)."""
    r = _engine("[L.bifRamp(10, [30, 30, 255, 255]), L.bifRamp(40, [30, 30, 255, 255]), L.bifRamp(50, [0, 100, 255, 255]),"
                " L.bifRamp(240, [0, 0, 200, 250]), L.bifOn({top: [0, 0, 255, 255], under: [0, 0, 255, 255]}), L.bifOn(null),"
                " L.bifOn({under: [40, 40, 255, 255]}), L.bifAlpha({top: [0, 0, 255, 255], under: [60, 60, 255, 255]}, 255, 0, 0, 20, 20, 20)]")
    assert r[0] == 0 and r[1] == 1 and abs(r[2] - 0.5) < 1e-9 and abs(r[3] - 0.2) < 1e-9
    assert r[4] is False and r[5] is False and r[6] is True and r[7] == 0
    eng = (R / "compose_engine.js").read_text()
    assert "a *= bifAlpha(bif, cr, cg, cb, B[j], B[j + 1], B[j + 2])" in eng and "applyBlendIf(t, out, W, H, o.bif)" in eng
    html, tool = (R / "index.html").read_text(), (R / "compose_tool.js").read_text()
    assert html.count('class="cps-bif cps-bif-dock"') == 1 and 'class="cps-dock"' in html and "cpsBifDown(" in tool and "e.altKey" in tool
    assert html.count("cpsBifSplitToggle(row[0])") == 1 and "cpsBifJoin(" in html and "this.cpsBifSplit(which)" in tool
    assert "photoshop" not in html.split('class="cps-bif cps-bif-dock"')[1].split("</details>")[0].lower()
    # 🖌 the brush's size as a ring, ↶ undo (⌘Z); 🎚 the bar keeps its width, and dragging draws at most every 80 ms
    assert "cpsBrushRing(" in tool and 'class="cps-brush-ring"' in html and "cpsMaskUndo()" in html and "cpsKey(e)" in tool
    assert "cpsBifLive" in tool and "80 - (performance.now() - last)" in tool


def test_corner_words_meet():
    """🏢 Corners & walls: two walls with hand-placed guides agree on heights at the shared corner (words crossing it
    used to step up or down)."""
    r = _engine("""(() => {
      const T = [[100, 200], [500, 150], [900, 260]], B = [[110, 800], [500, 900], [880, 760]];
      const planes = [];
      for (let i = 0; i < 2; i++) { const q = [T[i], T[i + 1], B[i + 1], B[i]], H = L.squareToQuad(q); planes.push({quad: q, H, Hi: L.invert3(H)}); }
      planes[0].prev = null; planes[0].next = planes[1]; planes[1].prev = planes[0]; planes[1].next = null;
      const out = [];
      for (const t of [0.2, 0.5, 0.8]) {
        const pt = (() => { const H = planes[0].H, w = H[6] + H[7] * t + H[8]; return [(H[0] + H[1] * t + H[2]) / w, (H[3] + H[4] * t + H[5]) / w]; })();
        const raw1 = (() => { const h = planes[1].Hi, w = h[6] * pt[0] + h[7] * pt[1] + h[8]; return (h[3] * pt[0] + h[4] * pt[1] + h[5]) / w; })();
        out.push([L.foldT(planes[0], 1, t), L.foldT(planes[1], 0, raw1), t, raw1, L.foldT(planes[0], 0, t)]);
      }
      return out; })()""")
    for a, b, t, raw1, outer in r:
        assert abs(a - b) < 1e-9, (a, b)          # the same height on both sides of the corner
        assert abs(outer - t) < 1e-12              # the outer edge keeps its own
    assert any(abs(t - raw1) > 0.005 for _, _, t, raw1, _ in r)  # (the two walls really disagreed before)


def test_zoom_and_library():
    """🔍 the Compose window zooms out (points past the photo's edges) and in; 📚 Library opens over it."""
    html, tool = (R / "index.html").read_text(), (R / "compose_tool.js").read_text()
    assert "cpsZoomBy(-1)" in html and ":style=\"{zoom: cps.zoom || 1}\"" in html and "cpsZoomWheel(" in tool
    assert "Math.max(-1.5," in tool
    assert "'lib-over': !!paint || !!ptext || !!cps" in html
