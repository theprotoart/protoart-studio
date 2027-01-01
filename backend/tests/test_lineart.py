"""✒️ Separate line art (no AI, a see-through PNG), the line art / colouring page / colour in looks, and their
Chain templates and quick tool."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "app" / "renderer"

FAKE = """
class Ctx { constructor(c) { this.c = c; } createImageData(w, h) { return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; }
  putImageData(im) { this.c.img = im; } getImageData() { return this.c.img; } }
globalThis.OffscreenCanvas = class { constructor(w, h) { this.width = w; this.height = h; } getContext() { return new Ctx(this); } };
"""


def _picture_js():
    # white paper; a light-blue filled shape with a dark circle line drawn on it; a line on white; a solid black block
    return """
const W = 300, H = 200, data = new Uint8ClampedArray(W * H * 4);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
  let r = 255, g = 255, b = 255;
  if (x > 30 && x < 150 && y > 30 && y < 175) { r = 120; g = 170; b = 230; }  // (a big share: not stretched to black)
  if (Math.abs(Math.hypot(x - 90, y - 100) - 45) < 1.6) { r = g = b = 20; }
  if (Math.abs(y - 20) < 1.2 && x > 160 && x < 280) { r = g = b = 30; }
  if (x > 200 && x < 260 && y > 80 && y < 160) { r = g = b = 10; }
  const j = (y * W + x) * 4; data[j] = r; data[j + 1] = g; data[j + 2] = b; data[j + 3] = 255;
}
"""


def _run(js):
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_lines_lifted_off_onto_see_through():
    if not shutil.which("node"):
        return
    js = FAKE + f"require({json.dumps(str(R / 'paint_engine.js'))});\n" + _picture_js() + """
const L = globalThis.PaintLogic, A = L.analyse({ width: W, height: H, data }), res = [];
(async () => {
  for (const o of [{ method: "find" }, { method: "find", solid: false }, { method: "find", clear: false, sheet: "#ffffff" }]) {
    const cv = await L.render(A, "lineart", Object.assign({}, L.DEFAULTS, o), W, H), d = cv.img.data;
    const px = (x, y) => Array.from(d.slice((y * W + x) * 4, (y * W + x) * 4 + 4));
    res.push({ lineOnFill: px(135, 100), fill: px(70, 70), white: px(20, 180), lineOnWhite: px(220, 20), blob: px(230, 120), fillEdge: px(41, 100) });
  }
  console.log(JSON.stringify(res));
})();
"""
    see, nosolid, paper = _run(js)
    assert see["lineOnFill"][3] > 200 and see["lineOnWhite"][3] > 200  # the lines, wherever they are
    assert see["fill"][3] == 0 and see["white"][3] == 0 and see["fillEdge"][3] < 40  # a flat colour fill isn't a line
    assert see["blob"][3] > 200 and nosolid["blob"][3] == 0 and nosolid["lineOnFill"][3] > 200  # ⬛ Solid blacks
    assert paper["white"] == [255, 255, 255, 255] and paper["fill"] == [255, 255, 255, 255] and paper["lineOnFill"][0] < 60


def test_darkness_to_see_through():
    """◑ The mask way (a black layer, the picture inverted as its mask): ink as dark as the pixel, greys kept exactly,
    off-white paper see-through."""
    if not shutil.which("node"):
        return
    js = FAKE + f"require({json.dumps(str(R / 'paint_engine.js'))});\n" + """
const W = 200, H = 100, data = new Uint8ClampedArray(W * H * 4);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
  const v = x < 50 ? 236 : x < 100 ? 128 : x < 150 ? 10 : 255;  // (off-white scan paper, a pencil grey, ink, white)
  const j = (y * W + x) * 4; data[j] = data[j + 1] = data[j + 2] = v; data[j + 3] = 255;
}
const L = globalThis.PaintLogic, A = L.analyse({ width: W, height: H, data });
(async () => {
  const cv = await L.render(A, "lineart", Object.assign({}, L.DEFAULTS, { method: "exact" }), W, H), d = cv.img.data;
  const px = (x, y) => Array.from(d.slice((y * W + x) * 4, (y * W + x) * 4 + 4));
  const cv2 = await L.render(A, "lineart", Object.assign({}, L.DEFAULTS, { inkx: 2 }), W, H), d2 = cv2.img.data;  // (the default: ◑)
  const px2 = (x, y) => d2[(y * W + x) * 4 + 3];
  console.log(JSON.stringify({ paper: px(25, 50), grey: px(75, 50), ink: px(125, 50), white: px(175, 50),
                               x2: { paper: px2(25, 50), grey: px2(75, 50), ink: px2(125, 50) } }));
})();
"""
    r = _run(js)
    assert r["paper"][3] == 0 and r["white"][3] == 0  # the paper, even off-white, goes see-through
    assert r["ink"][3] > 245 and r["ink"][:3] == [18, 18, 18]  # ink: solid, in the ink colour
    assert 90 < r["grey"][3] < 170  # a pencil grey: half see-through (kept, not cut to ink or paper)
    g = r["grey"][3] / 255  # 💪 Ink strength ×2 = the layer duplicated and merged: 1 − (1 − a)²
    assert abs(r["x2"]["grey"] / 255 - (1 - (1 - g) ** 2)) < 0.03 and r["x2"]["paper"] == 0 and r["x2"]["ink"] > 250


def test_auto_picks_the_way_by_colour():
    """✒️ Auto: a black-and-white drawing → ◑ Darkness → see-through; a coloured one → 🔍 Find the lines."""
    if not shutil.which("node"):
        return
    js = FAKE + f"require({json.dumps(str(R / 'paint_engine.js'))});\n" + _picture_js() + """
const L = globalThis.PaintLogic, A = L.analyse({ width: W, height: H, data });
const g = new Uint8ClampedArray(data); for (let j = 0; j < g.length; j += 4) { const v = (g[j] + g[j + 1] + g[j + 2]) / 3; g[j] = g[j + 1] = g[j + 2] = v; }
const B = L.analyse({ width: W, height: H, data: g });
console.log(JSON.stringify({ colour: L.lineartMethod(A, "auto"), bw: L.lineartMethod(B, undefined), forced: L.lineartMethod(B, "find"),
                             dflt: L.DEFAULTS.method }));
"""
    r = _run(js)
    assert r == {"colour": "find", "bw": "exact", "forced": "find", "dflt": "exact"}  # (◑ is the default; Auto on request)


def test_wired_up():
    app = (R / "app.js").read_text()
    flow = (R / "flow.js").read_text()
    html = (R / "index.html").read_text()
    tool = (R / "paint_tool.js").read_text()
    assert '{ id: "lineart", icon: "✒️", label: "Separate line art"' in app and 'lineart: () => this.paintOpen(' in app
    assert 'lineart: ["Lines", "Fewer", "More"]' in tool and 'cx.fillStyle = "#fff"' in tool
    assert "paint-checker" in html and "paintSet('clear'" in html and "paintSet('solid'" in html and "n.look === 'lineart'" in html
    for t in ("tf_fx_lineart", "tf_fx_sketchclean", "tf_fx_colorin"):
        assert f'{{ id: "{t}",' in app
    assert '{ id: "lines", icon: "✒️", label: "Line art & colouring"' in flow
    for t in ("lineartsep", "coloringpage", "sketchink", "lineartcolour", "sketchcolour"):
        assert f'{{ id: "{t}", cat: "lines"' in flow
    assert '{ id: "removebg", cat: "fix"' in flow and '{ type: "tool", tool: "cutout" }' in flow
    assert '{ h: "✒️ Line art, colouring pages and colouring in"' in app and '"1.6.55: ✒️ Line art and colouring pages"' in app


def test_stencil_shapes_works_at_high_detail():
    """◐ Stencil: Shapes (Fine ↔ Bold) changes the picture even with Detail at its top (Mac: "I don't see what this
    slider is affecting": it was × (1.4 − Detail), nothing at Detail 1.5)."""
    if not shutil.which("node"):
        return
    js = FAKE + f"require({json.dumps(str(R / 'paint_engine.js'))});\n" + _picture_js() + """
const L = globalThis.PaintLogic, A = L.analyse({ width: W, height: H, data });
(async () => {
  const run = async (brush) => (await L.render(A, "stencil", Object.assign({}, L.DEFAULTS, { detail: 1.5, brush }), W, H)).img.data;
  const a = await run(0.3), b = await run(4);
  let diff = 0; for (let i = 0; i < a.length; i += 4) diff += Math.abs(a[i] - b[i]) > 60 ? 1 : 0;
  console.log(JSON.stringify({ changed: diff / (a.length / 4) }));
})();
"""
    r = _run(js)
    assert r["changed"] > 0.005, r


def test_tools_split_keeps_each_pictures_shape():
    """Tools → Split: the canvas has the original's shape and each picture is contained (a cut-out cropped to the
    subject squeezed the square original into its tall shape: "weird warping")."""
    js = (R / "app.js").read_text()
    i = js.index("async cmpDraw() {")
    body = js[i:js.index("i2iSlideDrag(e) {", i)]
    assert "1600 / Math.max(a.naturalWidth, a.naturalHeight)" in body and "ctx.drawImage(b, ...fit(b));" in body


def test_line_weight_in_darkness_mode():
    """◑ Darkness → see-through: Thin ↔ Thick changes the lines (Mac: "the thin and thick slider doesn't seem to make a
    difference"; it only fed 🔍 Find the lines)."""
    if not shutil.which("node"):
        return
    js = FAKE + f"require({json.dumps(str(R / 'paint_engine.js'))});\n" + _picture_js() + """
const L = globalThis.PaintLogic, A = L.analyse({ width: W, height: H, data });
(async () => {
  const ink = async (brush) => { const d = (await L.render(A, "lineart", Object.assign({}, L.DEFAULTS, { method: "exact", brush }), W, H)).img.data;
    let s = 0; for (let i = 3; i < d.length; i += 4) s += d[i]; return s / (d.length / 4) / 255; };
  console.log(JSON.stringify({ thin: await ink(0.3), mid: await ink(1), thick: await ink(4) }));
})();
"""
    r = _run(js)
    assert r["thin"] < r["mid"] < r["thick"], r


def test_detail_in_darkness_mode():
    """◑ Darkness → see-through: Clean ↔ Detailed changes the result both ways (Mac: "same with the clean and
    detailed slider"); the middle is the lines as drawn."""
    if not shutil.which("node"):
        return
    js = FAKE + f"require({json.dumps(str(R / 'paint_engine.js'))});\n" + _picture_js() + """
const L = globalThis.PaintLogic, A = L.analyse({ width: W, height: H, data });
(async () => {
  const run = async (detail) => (await L.render(A, "lineart", Object.assign({}, L.DEFAULTS, { method: "exact", detail }), W, H)).img.data;
  const mid = await run(0.5), clean = await run(0), det = await run(1.5);
  const diff = (a, b) => { let n = 0; for (let i = 3; i < a.length; i += 4) n += Math.abs(a[i] - b[i]) > 8 ? 1 : 0; return n / (a.length / 4); };
  console.log(JSON.stringify({ clean: diff(mid, clean), detailed: diff(mid, det) }));
})();
"""
    r = _run(js)
    assert r["clean"] > 0.002 and r["detailed"] > 0.002, r


def test_remove_background_for_every_look():
    """✂ Remove the background: outside the subject's matte the result is see-through, for Stencil (an opaque look)
    and Separate line art alike (Mac: "background not clearly removed … stencil, pencil outline, graphite, pen and ink
    and engraving need the option")."""
    if not shutil.which("node"):
        return
    js = FAKE + f"require({json.dumps(str(R / 'paint_engine.js'))});\n" + _picture_js() + """
const L = globalThis.PaintLogic, A = L.analyse({ width: W, height: H, data });
const m = new Float32Array(W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) m[y * W + x] = x < W / 2 ? 1 : 0;
A.mask = { w: W, h: H, m };
(async () => {
  const out = {};
  for (const look of ["stencil", "engraving", "lineart"]) {
    const d = (await L.render(A, look, Object.assign({}, L.DEFAULTS, { nobg: true, method: "exact" }), W, H)).img.data;
    const a = (x, y) => d[(y * W + x) * 4 + 3];
    out[look] = { right: a(W - 5, H >> 1), keptLeft: look === "lineart" ? -1 : a(5, H >> 1) };
  }
  const off = (await L.render(A, "stencil", Object.assign({}, L.DEFAULTS), W, H)).img.data;
  out.off = off[((H >> 1) * W + W - 5) * 4 + 3];
  console.log(JSON.stringify(out));
})();
"""
    r = _run(js)
    for look in ("stencil", "engraving", "lineart"):
        assert r[look]["right"] == 0, (look, r)
    assert r["stencil"]["keptLeft"] == 255 and r["off"] == 255  # (the subject stays; off: nothing removed)


def test_oil_paint_texture_slider_changes_the_paint():
    """🖼 Oil paint's Texture slider (Mac: "I don't see any difference when adjusting the slider"): Smooth is flat paint,
    Rough has raised ridges and bristle streaks, so the picture's fine detail changes a lot."""
    if not shutil.which("node"):
        return
    js = FAKE + f"require({json.dumps(str(R / 'paint_engine.js'))});\n" + _picture_js() + """
const L = globalThis.PaintLogic, A = L.analyse({ width: W, height: H, data });
(async () => {
  const rough = async (t) => {
    const d = (await L.render(A, "oil", Object.assign({}, L.DEFAULTS, { texture: t }), W, H)).img.data;
    let s = 0, n = 0;
    for (let y = 1; y < H; y++) for (let x = 1; x < W; x++) { const i = (y * W + x) * 4; s += Math.abs(d[i] - d[i - 4]) + Math.abs(d[i] - d[i - W * 4]); n++; }
    return s / n;
  };
  console.log(JSON.stringify({ smooth: await rough(0), mid: await rough(1), rough: await rough(3) }));
})();
"""
    r = _run(js)
    assert r["rough"] > r["mid"] * 1.6 and r["mid"] > r["smooth"] * 1.8, r  # (before: only the canvas weave changed, ×1.5)


def test_unused_sliders_are_greyed_out():
    """Paint: a slider shown with a look that doesn't use it is greyed out with a zigzag (Mac: "it should be grayed out
    with the zigzag line through it"). Detail does nothing in the hatched looks (Pen and ink…), Variation nothing in
    Stencil: painted with each slider at both ends, the picture stays the same, so they're marked inert."""
    if not shutil.which("node"):
        return
    js = FAKE + f"require({json.dumps(str(R / 'paint_engine.js'))});\n" + _picture_js() + """
const L = globalThis.PaintLogic, A = L.analyse({ width: W, height: H, data });
(async () => {
  const diff = async (look, k, lo, hi) => {
    const a = (await L.render(A, look, Object.assign({}, L.DEFAULTS, { [k]: lo }), W, H)).img.data;
    const b = (await L.render(A, look, Object.assign({}, L.DEFAULTS, { [k]: hi }), W, H)).img.data;
    let d = 0; for (let i = 0; i < a.length; i++) d += Math.abs(a[i] - b[i]); return d / a.length;
  };
  console.log(JSON.stringify({ inkDetail: await diff("ink", "detail", 0, 1.5), stencilVar: await diff("stencil", "variation", 0, 1),
                               oilDetail: await diff("oil", "detail", 0, 1.5) }));
})();
"""
    r = _run(js)
    assert r["inkDetail"] == 0 and r["stencilVar"] == 0 and r["oilDetail"] > 1, r
    tool = (R / "paint_tool.js").read_text()
    assert 'k: "detail"' in tool and 'inert: ["engrave"]' in tool and '"stencil", "illus"] }' in tool
    html = (R / "index.html").read_text()
    assert html.count("paintInert(sl)") >= 4 and ".paint-slider.inert::after" in (R / "style.css").read_text()
