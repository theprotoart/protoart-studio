"""🔁 Face swap extras: keep what's in front of the face, only the face itself, the likeness slider, the expression."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FakeNet:
    def __init__(self, fn, names=("input",)):
        self.fn, self.names = fn, names

    def get_inputs(self):
        return [type("I", (), {"name": n})() for n in self.names]

    def run(self, _outs, feed):
        return self.fn(feed)


def swapper():
    import faceswap
    s = object.__new__(faceswap.FaceSwapper)
    s.emit, s._extra, s.size, s.model = (lambda m: None), {}, 64, "hyperswap"
    return s


def test_soft_mask_and_rotation():
    import faceswap
    m = np.zeros((64, 64), np.float32)
    m[16:48, 16:48] = 1
    soft = faceswap._soft(m, 2)
    assert soft[32, 32] == 1.0 and soft[0, 0] == 0.0 and 0 <= soft.min() and soft.max() <= 1
    r = faceswap._rotation(0, 90, 0)
    assert np.allclose(r @ np.array([1, 0, 0]), [0, 0, -1], atol=1e-6)  # (yaw turns x toward -z)
    assert np.allclose(faceswap._rotation(10, 20, 30) @ faceswap._rotation(10, 20, 30).T, np.eye(3), atol=1e-6)


def test_occlusion_and_region_masks():
    s = swapper()
    # the occluder: something in front of the left half of the face (NHWC 256 in, (1, 256, 256, 1) out)
    s._extra["occluder"] = FakeNet(lambda f: [np.concatenate([np.zeros((1, 256, 128, 1)), np.ones((1, 256, 128, 1))], 2)])
    crop = np.full((64, 64, 3), 128, np.uint8)
    occ = s.occlusion_mask(crop)
    assert occ.shape == (64, 64) and occ[32, 4] == 0 and occ[32, 60] == 1
    seen = {}

    def parse(f):
        seen["x"] = f["input"]
        out = np.zeros((1, 19, 512, 512), np.float32)
        out[0, 17] = 1  # hair everywhere…
        out[0, 1, 128:384, 128:384] = 2  # …but skin in the middle
        return [out]
    s._extra["parser"] = FakeNet(parse)
    reg = s.region_mask(crop)
    assert seen["x"].shape == (1, 3, 512, 512) and reg[32, 32] > 0.95 and reg[2, 2] == 0


def test_likeness_slider():
    s = swapper()
    s._arc = lambda image, face, raw=False: np.array([0.0, 1.0], np.float32)
    lat = np.array([[1.0, 0.0]], np.float32)
    assert s.balanced(lat, None, {}, 0.5) is lat  # (the middle: as the model makes it)
    soft, strong = s.balanced(lat, None, {}, 0.0), s.balanced(lat, None, {}, 1.0)
    assert np.allclose(soft, [[0.65, 0.35]]) and np.allclose(strong, [[1.35, -0.35]])


def test_expression_restorer_runs_the_three_models():
    s = swapper()
    got = {}
    s._extra["lp_feature"] = FakeNet(lambda f: [np.ones((1, 32, 16, 64, 64), np.float32)])

    def motion(f):
        x = f["input"]
        smile = float(x.mean())  # (stands in for "the expression read from this face")
        pts = np.zeros((1, 21, 3), np.float32)
        return [np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), np.ones((1, 1)), np.zeros((1, 3)),
                np.full((1, 21, 3), smile, np.float32), pts]
    s._extra["lp_motion"] = FakeNet(motion)

    def gen(f):
        got.update(f)
        return [np.full((1, 3, 512, 512), 0.5, np.float32)]
    s._extra["lp_generator"] = FakeNet(gen, ("feature_volume", "source", "target"))
    orig = np.full((300, 300, 3), 200, np.uint8)
    swapped = np.full((300, 300, 3), 50, np.uint8)
    face = {"landmarks": np.array([[110, 120], [190, 120], [150, 160], [120, 200], [180, 200]], np.float32)}
    out = s.restore_expression(orig, swapped, face, amount=1.0)
    assert out.shape == swapped.shape and out[150, 150, 0] != 50  # (the face was redrawn)
    assert got["source"].mean() > got["target"].mean()  # (driven toward the original's expression)
    assert s.restore_expression(orig, swapped, face, amount=0) is swapped


def test_a_failing_extra_is_skipped():
    s = swapper()
    s.skipped = []

    def boom(f):
        raise RuntimeError("bad shape")
    s._extra["occluder"] = FakeNet(boom)
    assert s._try("occlusion", s.occlusion_mask, np.zeros((64, 64, 3), np.uint8)) is None and s.skipped == ["occlusion"]


def test_face_boxed_by_hand():
    """▭ Drag a box over the face: the five points come from the box (eyes above the nose above the mouth, inside
    it), and the engine's face finder, looking only inside the box, places them on the real face when it finds one."""
    import re
    import subprocess
    import shutil
    import json as _json
    import faceswap
    from PIL import Image
    app = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    if shutil.which("node"):
        i = app.index("function swapFaceFromBox(")
        fn = app[i:app.index("\n}\n", i) + 2]
        js = fn + "\nconsole.log(JSON.stringify([swapFaceFromBox([0.6, 0.5, 0.2, 0.1]), swapFaceFromBox([0.1, 0.1, 0.11, 0.3])]));"
        out = _json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30).stdout)
        f, tiny = out
        assert tiny is None
        assert f["box"] == [0.2, 0.1, 0.6, 0.5]
        (lx, ly), (rx, ry) = f["eyes"]
        assert 0.2 < lx < rx < 0.6 and ly == ry < f["nose"][1] < f["mouth"][0][1] < 0.5
    assert re.search(r"extra\.mark_boxes = ", app)

    class Net:
        def detect_faces(self, bgr, conf_threshold=0.5):
            h, w = bgr.shape[:2]  # one face in the middle of whatever it is shown
            return [[w * 0.3, h * 0.3, w * 0.7, h * 0.7, 0.9, w * 0.4, h * 0.45, w * 0.6, h * 0.45, w * 0.5, h * 0.55,
                     w * 0.42, h * 0.62, w * 0.58, h * 0.62]]
    stub = False
    try:
        import torch  # noqa: F401
    except ImportError:  # (no torch on this machine: find_faces only needs its no_grad; taken away again below)
        import contextlib
        import types
        sys.modules["torch"] = types.SimpleNamespace(no_grad=contextlib.nullcontext)
        stub = True
    try:
        check_refine(faceswap)
    finally:
        if stub:
            sys.modules.pop("torch", None)


def check_refine(faceswap):
    from PIL import Image

    class Net:
        def detect_faces(self, bgr, conf_threshold=0.5):
            h, w = bgr.shape[:2]  # one face in the middle of whatever it is shown
            return [[w * 0.3, h * 0.3, w * 0.7, h * 0.7, 0.9, w * 0.4, h * 0.45, w * 0.6, h * 0.45, w * 0.5, h * 0.55,
                     w * 0.42, h * 0.62, w * 0.58, h * 0.62]]
    img = Image.new("RGB", (1000, 800))
    lm = faceswap.refine_in_box(Net(), img, [400, 300, 600, 500])
    assert lm and len(lm) == 5
    assert 400 < lm[0][0] < lm[1][0] < 600 and 300 < lm[0][1] < lm[3][1] < 500  # back in the picture's pixels, in the box

    class Nobody:
        def detect_faces(self, bgr, conf_threshold=0.5):
            return []
    assert faceswap.refine_in_box(Nobody(), img, [400, 300, 600, 500]) is None
