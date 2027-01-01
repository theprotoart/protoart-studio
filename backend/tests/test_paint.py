"""🖌 Paint: nine looks painted from a photo in the window (no AI), easy to find (Home, Tools, every picture,
Image to image, Library, right-click, Chain, and from the painted 🎨 Styles and 🧭 Atlas looks), saved through
adjust_save, and optionally refined by AI."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "app" / "renderer"


def _node(code):
    js = (R / "paint_engine.js").read_text()
    out = subprocess.run(["node", "-e", js + "\n" + code], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_looks():
    looks = _node("console.log(JSON.stringify(globalThis.PaintLogic.LOOKS.map((l) => [l.id, l.kind, !!l.words])))")
    assert [l[0] for l in looks] == ["oil", "impasto", "watercolor", "pastel", "colorpencil", "sketch", "ink", "engraving", "comic", "illus", "outline", "graphite", "charcoal", "stencil", "lineart", "pointillism"]
    assert all(l[2] for l in looks)  # (each has its words for ✨ Make it richer with AI)


def test_analysis_and_strokes_follow_the_picture():
    # a picture with a vertical edge: the direction field runs along it (strokes follow the shapes)
    r = _node("""
const L = globalThis.PaintLogic, w = 64, h = 64, d = new Uint8ClampedArray(w * h * 4);
for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const j = (y * w + x) * 4, v = x < 32 ? 40 : 220; d[j] = d[j + 1] = d[j + 2] = v; d[j + 3] = 255; }
const A = L.analyse({ width: w, height: h, data: d });
const a = A.ang[32 * w + 31];
const s = L.makeStrokes(A, L.LOOKS[0], Object.assign({}, L.DEFAULTS), 1);
console.log(JSON.stringify({ along: Math.abs(Math.cos(a)), n: s.length, lo: A.Ln[0], hi: A.Ln[w - 1] }));
""")
    assert r["along"] < 0.2  # (cos ≈ 0: vertical, along the edge)
    assert r["n"] > 20 and r["lo"] < 0.02 and r["hi"] > 0.98  # (levelled: the picture's own dark and light ends)


def test_easy_to_find_and_wired():
    html = (R / "index.html").read_text()
    for need in ('<script src="paint_engine.js"></script>', 'ref="paintCanvas"', "paintOpen(r.path)", "paintOpen(ctx.r.path)",
                 "paintOpen(tool.source.path)", "paintOpen(i2iLatest.path)", "paintOpen(detail.path)", "🖌 Paint it (instant)",
                 "paintLookFor(zstyle.applied.name)", "paintLookFor(atlas.v.medium)", "n.type === 'paint'", "👁 Hold to compare",
                 "💾 Save to the Library", "✨ Make it richer with AI"):
        assert need in html, need
    app = (R / "app.js").read_text()
    assert 'tab: "paint", icon: "🖌", title: "Paint a photo"' in app and 'if (t === "paint") return this.paintOpen("", "graphite")' in app
    assert 'id: "paint", icon: "🖌", label: "Paint"' in app and "window.PaintMixin, window.ComposeMixin]" in app
    assert (R / "assets" / "home" / "paint_after.jpg").exists()
    flow = (R / "flow.js").read_text()
    assert 'id: "paint", icon: "🖌", label: "Paint (no AI)"' in flow and 'id: "paintrefine"' in flow
    be = (ROOT / "backend" / "bee_backend.py").read_text()
    assert 'painted = a.get("editor") == "Paint"' in be and '{"paint": adjust} if painted' in be
    tool = (R / "paint_tool.js").read_text()
    assert 'editor: "Paint", path' in tool and "createImageBitmap" in (R / "paint_engine.js").read_text()


def test_painted_styles_map_to_looks():
    js = "global.window = {PaintLogic: {LOOKS: [], PAPERS: [], DEFAULTS: {}}};\n" + (R / "paint_tool.js").read_text() + """
const m = window.PaintMixin.methods;
console.log(JSON.stringify(["Oil painting", "Palette-knife", "Watercolour", "Pencil sketch", "Comic book", "Pointillist", "Candid photo", "Anime", "Pastel Futurism"].map((n) => m.paintLookFor(n))));"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out == ["oil", "impasto", "watercolor", "sketch", "comic", "pointillism", "", "", ""]


def test_stencil_hatching_library_and_nav():
    from pathlib import Path
    R = Path(__file__).resolve().parents[2] / "app" / "renderer"
    eng, tool, html = (R / "paint_engine.js").read_text(), (R / "paint_tool.js").read_text(), (R / "index.html").read_text()
    assert 'id: "stencil"' in eng and 'look.kind === "stencil"' in eng and "level: 0.5, tones: 1" in eng
    assert "hatch: 1, hatch_gap: 1" in eng and "Math.min(1, hz * 1.5)" in eng
    assert 'k: "hatch", label: "Hatching"' in tool and 'k: "level", label: "Threshold"' in tool
    assert "this.session.unshift" not in tool  # 🖌 saved to the Library only, not into Create's session
    assert "paintFromLibrary()" in html and "lib-over" in html and 'class="nav-paint"' in html
    assert "paintHoldStart()" in html and "holdSize" in tool


def test_graphite_and_charcoal():
    eng, tool = (R / "paint_engine.js").read_text(), (R / "paint_tool.js").read_text()
    assert 'id: "graphite"' in eng and 'id: "charcoal"' in eng and 'look.kind === "graphite"' in eng
    assert "const q = Math.min(2.2, Math.max(1, outW / w))" in eng  # (crisp strokes when saved full size)
    assert 'k: "fade", label: "Edges"' in tool and "paintSlVal(sl)" in (R / "index.html").read_text()
    js = "global.window = {PaintLogic: {LOOKS: [], PAPERS: [], DEFAULTS: {}}};\n" + tool + """
const m = window.PaintMixin.methods;
console.log(JSON.stringify(["Graphite portrait", "Charcoal & chalk study", "Pencil sketch"].map((n) => m.paintLookFor(n))));"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out == ["graphite", "charcoal", "sketch"]
    app = (R / "app.js").read_text()
    assert 'id: "tf_fx_graphite"' in app and 'id: "tf_fx_charcoal"' in app
