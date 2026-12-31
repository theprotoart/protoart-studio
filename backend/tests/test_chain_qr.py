"""▦ Chain: a QR code step (vendor/qrcode.js, MIT) makes a code that really scans, for QR Code Monster v2 (monster-labs,
OpenRAIL++, downloaded on first use from its v2/ folder) as a Make step's guide; workflows on/off by picked steps; a
template is added beside the steps already on the canvas unless you choose to replace them."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "app" / "renderer"


def _js(expr):
    js = ("globalThis.window = undefined;\n" + (R / "vendor" / "qrcode.js").read_text() + "\nglobalThis.qrcode = qrcode;\n"
          + (R / "flow.js").read_text() + f"\nconst L = globalThis.FlowLogic;\nconsole.log(JSON.stringify({expr}));")
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout)


def test_qr_scans():
    if not shutil.which("node"):
        return
    import cv2
    text = "https://example.com/protoart?é=1"
    rows = _js(f"L.qrModules({json.dumps(text)}, 'H')")
    lay = _js(f"L.qrLayout({len(rows)}, 768)")
    cell, at = lay["cell"], lay["at"]
    img = np.full((768, 768), 0x80, np.uint8)
    img[at - 2 * cell: at + cell * (len(rows) + 2), at - 2 * cell: at + cell * (len(rows) + 2)] = 255
    for r, row in enumerate(rows):
        for c, d in enumerate(row):
            if d:
                img[at + r * cell: at + (r + 1) * cell, at + c * cell: at + (c + 1) * cell] = 0
    got, _pts, _ = cv2.QRCodeDetector().detectAndDecode(img)
    assert got == text
    assert cell >= 16 or len(rows) > 40      # (16 px squares, what QR Code Monster was trained with, when it fits)
    assert _js("L.qrModules('', 'H')") is None


def test_wired():
    import controlnet as cnet
    assert cnet.TYPES["qrcode"][1] == "monster-labs/control_v1p_sd15_qrcode_monster" and cnet.SUBFOLDER["qrcode"] == "v2"
    from PIL import Image
    m = cnet.make_map("qrcode", Image.new("RGB", (64, 64), (128, 128, 128)), 128, 128)
    assert m.size == (128, 128)
    src = (ROOT / "backend" / "controlnet.py").read_text()
    assert 'from_pretrained(repo, subfolder=sub' in src
    flow, html = (R / "flow.js").read_text(), (R / "index.html").read_text()
    assert '{ id: "qr", icon: "▦", label: "QR code"' in flow and 'id: "qrklein"' in flow and 'recipe: "tf_illusion"' in flow and "flowQrOwn(n)" in html and 'guideType: "qrcode"' in flow and "flowQrSave(n)" in flow
    assert '<script src="vendor/qrcode.js"></script>' in html and "n.type === 'qr'" in html
    assert "flowPickedOff()" in html and "fn-groupoff" in html
    assert 'return v == null ? true : !!v;' in flow                       # ＋ keep the canvas: on by default
    assert 'qrcode-generator' in (ROOT / "THIRD_PARTY_NOTICES.md").read_text()
    be = (ROOT / "backend" / "bee_backend.py").read_text()
    assert 'qr = a.get("editor") == "QR code"' in be


def test_hidden_picture_step():
    """🌀 Hidden picture in Chain as in Image to image: a button, a panel (scene, Draw with, How visible), the strength sent."""
    flow, html = (R / "flow.js").read_text(), (R / "index.html").read_text()
    assert "flowAddIllusion()" in html and 'class="fn-illusion"' in html and "flowIllusionScene(n" in html and "flowIllusionVisible(n" in html
    assert 'r.id === "tf_illusion" && Number(n.recipeWeight)' in flow and 'if (id === "tf_illusion") return this.flowMakeIllusion(n);' in flow
    assert '{ id: "hidden", cat: "style", icon: "🌀"' in flow


def test_picture_look_any_model():
    """🖼 Create's Picture look for models without Redux / IP-Adapter: the style read into words you see, added on request."""
    app, html = (R / "app.js").read_text(), (R / "index.html").read_text()
    assert 'v-if="lookPicShown()"' in html and "lookPicInsert()" in html
    assert 'this.runJob("interrogate", { path: L.path, mode: "style" })' in app
    assert 'this.family !== "flux" && !(["sd15", "sdxl"].includes(this.family) && m.engine !== "mlx")' in app


def test_boxes_keep_what_you_type():
    """A text or number box that saves on Return / click-away keeps what's being typed when the page re-draws (it put
    the old value back: Chain's Hidden picture scene “kept changing back to an Italian village”)."""
    import re
    html = (R / "index.html").read_text()
    bad = []
    for t in re.findall(r"<(?:input|textarea)\b[^>]*>", html, re.S):
        ty = (re.search(r'type="(\w+)"', t) or [None, "text"])[1]
        if ty in ("text", "number") and ":value=" in t and "@change" in t and "@input" not in t and "v-model" not in t:
            bad.append(re.sub(r"\s+", " ", t)[:120])
    assert not bad, bad


def test_tips_for_everything():
    """💬 tips.js explains controls with no title of their own (the audit found 558 that showed nothing)."""
    js = (R / "tips.js").read_text()
    assert "function fallbackTip(node)" in js and "function contextOf(node, near)" in js and "function cardTip(node)" in js
    assert "|| (node.matches && node.matches(CONTROL + \", summary\") ? fallbackTip(node) : \"\")" in js


def test_no_brand_comparisons_in_hints():
    """Hints and templates explain things in plain words, not by another app's name (“like Photoshop's …”)."""
    import re
    for name in ("flow.js", "app.js", "index.html"):
        txt = re.sub(r"//[^\n]*", "", (R / name).read_text())  # (code comments don't show)
        assert not re.search(r"like (a )?Photoshop|Photoshop('s| style)|style of Photoshop", txt), name
    js = (R / "flow.js").read_text()
    assert 'id: "illusion",' not in js and 'id: "illusionclip"' in js and "tool: \"camera\", at: [2, 0]" in js


def test_chain_hidden_picture_same_steps_as_image_to_image():
    """🌀 Chain's Hidden picture has Image to image's steps: 1 Pick a shape (Word / Shape / Your own, Threshold, Solid,
    Light parts, black and white first), 2 Hide it in, Draw with, How visible + Recommended, More options."""
    html = (R / "index.html").read_text()
    a = html.index('class="fn-illusion"'); panel = html[a:html.index('class="fn-enh"', a)]
    for s in ("Pick a shape", "🔤 Word", "⭐ Shape", "🖼 Your own", 'aria-label="Threshold: black point"', 'aria-label="Threshold: white point"', "Solid silhouette", "Light parts are the shape",
              "Make it black and white first", "Hide it in", "Draw with:", "How visible", "Recommended:", "Subtle", "★ Balanced", "Bold",
              "Best results", "Stack the letters", "Invert", "shapeFonts()", "shapeList()", "flowIllPrevUrl(n)"):
        assert s in panel, s
    js = (R / "flow.js").read_text()
    assert "await this.flowIllInput(n, path)" in js and 'call("make_shape"' in js and "this.shapeDraw(cv, W, H, s)" in js
    assert 'n.recipe === "tf_illusion" && !!n.ill && ["word", "ready"].includes(n.ill.how)' in js  # (a word needs no cable)
    app = (R / "app.js").read_text()
    assert "async shapeDraw(cv, W, H, st)" in app and "async shapeThresholdDraw(cv, src, p)" in app and 'this.shp.how === "own" } : {};' in app


def test_hidden_picture_settings_in_library_info():
    """🌀 The Library's info shows how a hidden picture was made: the shape (and Threshold), the scene, the model,
    How visible, and whether it was made black and white first (Image to image and Chain)."""
    import sys
    sys.path.insert(0, str(R.parents[1] / "backend"))
    app = (R / "app.js").read_text(); js = (R / "flow.js").read_text()
    assert "illusionInfo(o) {" in app and '"How visible":' in app and '"Drawn with":' in app and "Threshold ${p.thr || 128}" in app
    assert "Turned into a black-and-white stencil first" in app
    assert "recipe_opts: this.flowIllInfo(n, m)" in js and "Threshold ${s.thr || 128}" in js
    eng = (R.parents[1] / "backend" / "engine.py").read_text()
    assert 'settings["edit"]["stencil"] = stencilled' in eng
