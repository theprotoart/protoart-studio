"""📐 Perspective: ⚡ Auto finds a leaning building's edges, the warp makes them upright, the app's maths (perspective.js,
for the live preview) agrees with OpenCV's (for the saved picture), and the commands are wired up."""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
JS = (ROOT / "app" / "renderer" / "perspective.js").read_text()


def _leaning(path):
    import cv2
    from PIL import Image
    W, H = 1200, 900
    img = np.full((H, W, 3), 235, np.uint8)
    cv2.fillPoly(img, [np.int32([[400, 150], [800, 150], [950, 850], [250, 850]])], (120, 140, 170))
    for t in np.linspace(0, 1, 9):
        cv2.line(img, (int(400 + 400 * t), 150), (int(250 + 700 * t), 850), (30, 30, 30), 4)
    for y in (300, 500, 700):
        cv2.line(img, (200, y), (1000, y), (40, 40, 40), 3)
    Image.fromarray(img).save(path)


def _node(expr):
    out = subprocess.run(["node", "-e", JS + f"\nconst L = globalThis.PerspectiveLogic; console.log(JSON.stringify({expr}));"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_auto_then_straight():
    import perspective
    with tempfile.TemporaryDirectory() as d:
        p = str(Path(d) / "lean.png")
        _leaning(p)
        g = perspective.auto_guides(p)
        assert g["v"] and g["size"] == [1200, 900]
        (a0, a1), (b0, b1) = g["v"]
        assert a0[1] < a1[1] and a0[0] < b0[0]  # top first; left line first
        assert abs(a0[0] - a1[0]) > 40  # they really lean
        t = _node(f"L.target('v', {{v: {json.dumps(g['v'])}}}, 1)")
        out = perspective.warp(p, t["src"], t["dst"], crop=True)
        assert out.mode == "RGB" and out.size[0] > 300 and out.size[1] > 300
        p2 = str(Path(d) / "straight.png")
        out.save(p2)
        (c0, c1), _ = perspective.auto_guides(p2)["v"]
        assert abs(c0[0] - c1[0]) < 6, (c0, c1)  # upright now
        whole = perspective.warp(p, t["src"], t["dst"], crop=False)
        assert whole.mode == "RGBA" and whole.getchannel("A").getextrema()[0] == 0  # see-through corners


def test_js_matches_opencv():
    import cv2
    src = [[322, 100], [280, 800], [878, 102], [920, 798]]
    dst = [[301, 100], [301, 800], [899, 102], [899, 798]]
    Hjs = np.array(_node(f"L.homography({src}, {dst})")).reshape(3, 3)
    Hcv = cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))
    assert np.allclose(Hjs, Hcv / Hcv[2, 2], atol=1e-6)


def test_every_mode_makes_its_guides_straight():
    g = {"v": [[[300, 100], [260, 800]], [[900, 100], [950, 800]]], "h": [[[100, 200], [1100, 260]], [[100, 700], [1100, 650]]],
         "rect": [[300, 250], [900, 220], [920, 700], [280, 650]]}
    for mode in ("v", "h", "vh", "rect"):
        r = _node(f"(() => {{ const s = L.solve('{mode}', {json.dumps(g)}, 1, 1200, 900); return {{d: s.src.map((p) => L.apply(s.H, p)), dst: s.dst, box: s.box, quad: s.quad}}; }})()")
        assert np.allclose(r["d"], r["dst"], atol=1e-3), mode
        d = r["dst"]
        if mode == "v":
            assert abs(d[0][0] - d[1][0]) < 1e-6 and abs(d[2][0] - d[3][0]) < 1e-6
        if mode == "h":
            assert abs(d[0][1] - d[1][1]) < 1e-6 and abs(d[2][1] - d[3][1]) < 1e-6
        if mode in ("vh", "rect"):
            assert abs(d[0][1] - d[1][1]) < 1e-6 and abs(d[0][0] - d[3][0]) < 1e-6
        b = r["box"]
        assert b["w"] > 300 and b["h"] > 200
    half = _node(f"L.target('v', {json.dumps(g)}, 0.5)")
    assert half["dst"][0][0] == (300 + 280) / 2  # Intensity 50: half way


def test_biggest_rect_is_inside():
    import perspective
    quad = [(0, 0), (1000, 80), (950, 700), (40, 640)]
    x, y, w, h = perspective.biggest_rect(quad)
    assert w > 800 and h > 500
    js = _node(f"L.biggestRect({json.dumps([list(q) for q in quad])})")
    assert abs(js["w"] * js["h"] - w * h) / (w * h) < 0.05


def test_wired_up():
    app = (ROOT / "backend" / "bee_backend.py").read_text()
    assert 'cmd == "perspective_auto"' in app and 'cmd == "perspective_save"' in app and '"perspective_auto", "perspective_save"' in app
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert '<script src="perspective.js"></script>' in html and 'v-if="ppersp"' in html
    for where in ("'tools')", "'i2i')", "perspOpen(ctx.r)", "perspOpen(detail)"):
        assert where in html, where
    js = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "window.PerspectiveMixin" in js and '{ id: "perspective", icon: "📐"' in js


def test_too_strong_is_limited_not_blank():
    """📐 Guides on a street's kerbs (lines meeting near the picture) can't be made fully level: the preview used to
    show it and 💾 saved a blank picture. Now the app applies the strongest correction that still works (and says so),
    and the backend refuses a fold-over instead of saving an empty picture."""
    g = {"h": [[[100, 980], [520, 430]], [[930, 990], [560, 430]]]}
    r = _node(f"(() => {{ const f = L.solve('h', {json.dumps(g)}, 1, 1024, 1024), u = L.solveUpTo('h', {json.dumps(g)}, 1, 1024, 1024);"
              " return {full: !!f, used: u && u.used, box: u && u.s.box}; })()")
    assert r["full"] is False and 0.3 < r["used"] < 1 and r["box"]["w"] * r["box"]["h"] >= 1024 * 1024 * 0.12
    ok = _node(f"L.solveUpTo('v', L.defaults(1200, 900), 0.8, 1200, 900).used") if "defaults(" in JS else 0.8
    assert ok == 0.8
    js = (ROOT / "app" / "renderer" / "perspective.js").read_text()
    assert "intensity: s.used" in js and "perspLimitText()" in (ROOT / "app" / "renderer" / "index.html").read_text()
    from PIL import Image
    import perspective
    with tempfile.TemporaryDirectory() as d:
        p = str(Path(d) / "street.png")
        Image.new("RGB", (1024, 1024), (128, 128, 128)).save(p)
        src = [[100, 980], [520, 430], [930, 990], [560, 430]]
        dst = [[100, 705], [520, 705], [930, 710], [560, 710]]
        try:
            perspective.warp(p, src, dst)
            raise AssertionError("a fold-over was saved")
        except ValueError as e:
            assert "too strong" in str(e)


def test_guides_past_the_edges():
    """📐 a corner of a window or wall outside the photo: guides may be dragged past its edges (to −1×…2× its size),
    with 🔍 zoom out for room around it, and the backend straightens with such points."""
    js = (ROOT / "app" / "renderer" / "perspective.js").read_text()
    assert "Math.max(-p.W, Math.min(p.W * 2," in js and "perspZoomBy(" in js and "* (p.zoom || 1)" in js
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert 'class="persp-zoom"' in html and "perspZoomBy(-1)" in html
    from PIL import Image
    import perspective
    with tempfile.TemporaryDirectory() as d:
        p = str(Path(d) / "wall.png")
        Image.new("RGB", (1024, 1024), (128, 128, 128)).save(p)
        src = [[150, 230], [1100, -40], [1024, 1030], [150, 760]]   # (two corners past the photo's edges)
        r = _node(f"(() => {{ const t = L.target('rect', {{rect: {json.dumps(src)}}}, 1); return t && t.dst; }})()")
        out = perspective.warp(p, src, r, crop=True)
        assert out.size[0] > 200 and out.size[1] > 200
