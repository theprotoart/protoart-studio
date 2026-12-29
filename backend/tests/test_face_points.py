"""🎯 Face points (Google GLR v4): exact outlines of the face and its parts, 😀 Copy an expression, and the selection
tool's part choice. The model itself (33 MB) isn't in the repository: the checks that run it only run where it's been
downloaded."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import face_points as fp  # noqa: E402

B = Path(__file__).resolve().parents[1]
R = B.parent / "app" / "renderer"


def _fake_face():
    """729 points shaped like a level face: a big oval for the face, two eye rings, a mouth, a nose."""
    pts = np.zeros((729, 2), np.float32)
    t = lambda n: np.linspace(0, 2 * np.pi, n, endpoint=False)  # noqa: E731
    def ring(names, cx, cy, rx, ry):
        for n in names:
            idx = fp.PARTS[n]
            a = t(len(idx))
            pts[idx] = np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)
    ring(["face"], 500, 500, 160, 210)
    ring(["eye_left"], 570, 440, 34, 16)
    ring(["eye_left_open", "iris_left"], 570, 440, 24, 9)
    ring(["eye_right"], 430, 440, 34, 16)
    ring(["eye_right_open", "iris_right"], 430, 440, 24, 9)
    ring(["nose", "nose_lines"], 500, 520, 22, 14)
    ring(["mouth", "tongue"], 500, 600, 50, 9)
    return pts


def test_parts_cover_the_model_points():
    d = json.loads((B / "face_points_parts.json").read_text())
    assert d["points"] == 729
    every = [i for v in d["parts"].values() for i in v]
    assert max(every) < 729 and min(every) >= 0
    assert len(d["parts"]["face"]) == 262 and len(d["parts"]["iris_left"]) == 8 and len(d["parts"]["tongue"]) == 66
    for name in ("face", "eye_left", "eye_right", "mouth", "nose"):
        assert d["parts"][name]


def test_outlines_and_plausible():
    pts = _fake_face()
    face = fp.outlines(pts, "face")
    assert len(face) == 1 and len(face[0]) >= 8
    assert len(fp.outlines(pts, "eyes")) == 2
    nose = np.asarray(fp.outlines(pts, "nose")[0])
    assert nose[:, 1].min() < 450  # (reaches up to between the eyes)
    assert fp.plausible(pts, [340, 290, 660, 710])
    assert not fp.plausible(pts, [0, 0, 60, 60])          # a tiny box far away: not this face


def test_expression_mouth_words():
    pts = _fake_face()
    assert fp.expression(pts)["words"] == ["the mouth closed"]
    idx = fp.PARTS["mouth"]
    a = np.linspace(0, 2 * np.pi, len(idx), endpoint=False)
    pts[idx] = np.stack([500 + 50 * np.cos(a), 600 + 50 * np.sin(a)], 1)  # a wide-open mouth
    e = fp.expression(pts)
    assert e["words"] == ["the mouth wide open"] and e["mouth_open"] > 0.5


def test_face_mask_and_fallback():
    m = fp.face_mask((200, 200), [[[50, 50], [150, 50], [150, 150], [50, 150]]], grow=4, blur=2)
    a = np.asarray(m)
    assert a[100, 100] == 255 and a[5, 5] == 0
    import detailer
    from PIL import Image
    old = fp.folder
    fp.folder = lambda: Path("/nonexistent/glr")  # not downloaded: the oval, as before
    try:
        assert detailer.exact_face(Image.new("RGB", (300, 300)), [100, 100, 200, 200]) is None
        crop, region, mask = detailer.face_crop(Image.new("RGB", (300, 300)), (100, 100, 200, 200), work=128)
        assert mask.size == (128, 128) and np.asarray(mask).max() > 200
    finally:
        fp.folder = old


def test_real_model_when_downloaded():
    if not fp.ready():
        return  # (only where the 33 MB model is on this machine)
    from PIL import Image, ImageDraw
    import detailer
    im = Image.new("RGB", (400, 400), (90, 70, 60))
    ImageDraw.Draw(im).ellipse([120, 90, 280, 310], fill=(200, 160, 130))
    got = fp.find(im, [120, 90, 280, 310])
    assert got is not None and got[0].shape == (729, 2)
    assert not fp.plausible(got[0], [120, 90, 280, 310], got[1])  # a plain oval is no face: the model is unsure
    blank = Image.new("RGB", (300, 200), (50, 50, 50))
    assert detailer.exact_face(blank, (120, 60, 170, 120)) is None  # no face here: the oval mask, not a made-up outline


def test_wiring():
    eng = (B / "engine.py").read_text()
    bee = (B / "bee_backend.py").read_text()
    app = (R / "app.js").read_text()
    html = (R / "index.html").read_text()
    flow = (R / "flow.js").read_text()
    assert "def face_outlines(self, args):" in eng and 'if kind == "face_outlines":' in bee
    assert 'args.get("recipe") == "tf_copy_expression"' in eng and "def _expression_prepare" in eng
    assert eng.count("self._face_points_once()") >= 4
    assert 'call("face_outlines", { path: src, boxes: this.selFaces.boxes })' in app and "selFacePolys(" in app
    assert '{ id: "tf_copy_expression", label: "😀 Copy an expression"' in app and "set: { keep_faces: false }" in app
    assert "selFacePart === o[0]" in html
    assert '{ id: "copyexpr", cat: "faces"' in flow and 'recipe: "tf_copy_expression"' in flow
    lock = (B / "requirements.lock.txt").read_text()
    assert "ai-edge-litert==2.5.0" in lock and "backports.strenum==1.2.8" in lock
    assert fp.FILES["model.tflite"].startswith("3bc19356") and fp.SUBDIR == "v4_0/tflite/glr_head_small"
