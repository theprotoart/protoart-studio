"""Models VisoMaster-Fusion also uses, run with this app's own code (as FaceFusion feeds them):
🔁 AlphaFace and GhostFace v1-v3 swappers, 🔍 thorough occlusion (XSeg 1 + 2 + 3), 🙂 GPEN-BFR restore, 🎨 DDColor."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faceswap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class Net:
    """An ONNX session stand-in."""
    def __init__(self, fn, names=("input",), types=None, shape=None):
        self.fn, self.names, self.types, self.shape = fn, names, types or {}, shape or [1, 3, "h", "w"]
        self.calls = 0

    def get_inputs(self):
        return [type("I", (), {"name": n, "type": self.types.get(n, "tensor(float)"), "shape": self.shape})()
                for n in self.names]

    def run(self, _outs, feed):
        self.calls += 1
        return self.fn(feed)


def _swapper(model):
    s = faceswap.FaceSwapper.__new__(faceswap.FaceSwapper)
    s.model, s.size = model, faceswap.MODELS[model]["size"]
    s.emit, s._extra, s.emap, s.converter = (lambda m: None), {}, None, None
    s.in_names, s.in_types = ["source", "target"], {"source": "tensor(float)", "target": "tensor(float)"}
    return s


def test_models_listed_with_licences():
    M = faceswap.MODELS
    assert M["alphaface"]["repo"] == "facefusion/models-3.9.0" and M["alphaface"]["kind"] == "alphaface"
    assert "non-commercial" in M["alphaface"]["licence"]
    for n, mb in ((1, 515), (2, 739), (3, 856)):
        g = M[f"ghost{n}"]
        assert (g["file"], g["size"], g["mb"], g["kind"], g["tpl"]) == (f"ghost_{n}_256.onnx", 256, mb, "ghost", "arcface_112_v1")
        assert "Apache-2.0" in g["licence"]
    assert faceswap.needs("ghost2")[-1] == ("facefusion/models-3.4.0", "crossface_ghost.onnx")
    assert len(faceswap.needs("alphaface")) == 2 and faceswap.download_mb("alphaface") == 0
    assert faceswap.download_mb("ghost1") == 170 + 515 + 22
    assert faceswap.model_of("nope") == "hyperswap"


def test_ghost_template_is_facefusions_arcface_112_v1():
    t = faceswap.template(256, "arcface_112_v1")
    assert np.allclose(t[0], [0.35473214 * 256, 0.45658929 * 256])
    assert not np.allclose(t, faceswap.template(256))


def test_identity_for_each_kind():
    raw = np.arange(512, dtype=np.float32) + 1
    a = _swapper("alphaface")  # ArcFace as it comes out
    assert np.allclose(a._latent(raw), raw.reshape(1, -1))
    g = _swapper("ghost2")  # through the converter, not normalised afterwards
    g.converter = Net(lambda f: [f["input"] * 2])
    assert np.allclose(g._latent(raw), raw.reshape(1, -1) * 2) and g.converter.calls == 1
    h = _swapper("hyperswap")  # normalised
    assert np.isclose(np.linalg.norm(h._latent(raw)), 1, atol=1e-5)


def test_run_scaling_per_kind():
    rng = np.random.default_rng(1)
    crop = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    for model, signed in (("ghost1", True), ("alphaface", False)):
        s = _swapper(model)
        seen = {}

        def echo(feed, seen=seen):
            seen.update(feed)
            return [feed["target"].astype(np.float32)]
        s.swapper = Net(echo, ("source", "target"))
        out = s._run(crop, np.ones((1, 512), np.float32))
        assert np.abs(out.astype(int) - crop.astype(int)).max() <= 1, model
        assert (seen["target"].min() < -0.5) == signed, model


def test_balance_uses_raw_target_for_ghost():
    for model, raw in (("ghost3", True), ("alphaface", False)):
        s = _swapper(model)
        got = {}
        s._arc = lambda image, face, raw=False, got=got: (got.update(raw=raw), np.ones(512, np.float32))[1]
        s.balanced(np.zeros((1, 512), np.float32), None, {}, 1.0)
        assert got["raw"] is raw, model


def test_thorough_occlusion_uses_three_finders():
    assert faceswap.occlusion_mode(True) == "one" and faceswap.occlusion_mode("many") == "many"
    assert faceswap.occlusion_mode(False) is None and faceswap.occlusion_mode(None) is None
    assert faceswap.EXTRAS["occluder2"]["file"] == "xseg_2.onnx" and faceswap.EXTRAS["occluder3"]["repo"] == "facefusion/models-3.2.0"
    s = _swapper("hyperswap")
    used = []
    for k, v in (("occluder", 1.0), ("occluder2", 0.0), ("occluder3", 1.0)):
        def fn(feed, v=v, k=k):
            used.append(k)
            m = np.full((1, 256, 256, 1), 1.0, np.float32)
            m[0, :128] = v
            return [m]
        s._extra[k] = Net(fn)
    crop = np.zeros((128, 128, 3), np.uint8)
    one = s.occlusion_mask(crop, "one")
    assert used == ["occluder"] and one.min() > 0.99
    used.clear()
    many = s.occlusion_mask(crop, "many")
    assert used == ["occluder", "occluder2", "occluder3"]
    assert many[:40].max() < 0.01 and many[-20:].min() > 0.99  # the top half: one finder saw something in front


def test_gpen_restore():
    from postprocess import face_restore as fr
    assert fr.model_key("gpen512") == "gpen512" and fr.model_key("GPEN1024") == "gpen1024" and fr.model_key("x") == "codeformer"
    assert fr.face_size("gpen1024") == 1024 and fr.face_size("codeformer") == 512
    assert fr.MODELS["gpen512"]["file"] == "gpen_bfr_512.onnx" and fr.MODELS["gpen512"]["onnx"]
    face = np.random.default_rng(2).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    seen = {}

    def echo(feed):
        seen.update(feed)
        return [feed["input"]]
    out = fr.FaceRestorer._run_onnx(Net(echo, ("input", "weight"), {"weight": "tensor(double)"}), face)
    assert np.abs(out.astype(int) - face.astype(int)).max() <= 1
    assert seen["weight"].dtype == np.float64 and seen["input"].shape == (1, 3, 64, 64) and seen["input"].min() < -0.5


def test_ddcolor_round_trip():
    import cv2
    from PIL import Image
    import colorize as col
    assert col.size_of(300) == 256 and col.size_of(500) == 512 and col.size_of("x") == 256
    assert col.model_of("artistic") == "artistic" and col.model_of(None) == "ddcolor" and "Apache-2.0" in col.LICENCE
    # a colour picture; the stand-in model answers with that picture's own colours (ab), so the result must match it
    yy, xx = np.mgrid[0:96, 0:128]
    rgb = np.stack([xx * 2, yy * 2, 255 - xx], -1).clip(0, 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    seen = {}

    def model(feed):
        x = feed["input"]
        seen["shape"] = x.shape
        assert np.allclose(x[0, 0], x[0, 1], atol=1e-3)  # grey in
        return [cv2.resize(lab[:, :, 1:], (x.shape[3], x.shape[2])).transpose(2, 0, 1)[None]]
    out = np.asarray(col.colorize(Net(model), Image.fromarray(rgb), size=256))
    assert seen["shape"] == (1, 3, 256, 256)
    assert np.abs(out.astype(int) - rgb.astype(int)).mean() < 4
    half = np.asarray(col.colorize(Net(model), Image.fromarray(rgb), amount=0.5))
    assert np.abs(half.astype(int) - rgb.astype(int)).mean() < 4  # (same colours in and out: blending changes nothing)
    fixed = Net(model, shape=[1, 3, 384, 384])  # a model exported at one size is run at that size
    col.colorize(fixed, Image.fromarray(rgb), size=256)
    assert seen["shape"] == (1, 3, 384, 384)


def test_wired_up():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    eng = (ROOT / "backend" / "engine.py").read_text()
    for m in ("alphaface", "ghost1", "ghost2", "ghost3", "gpen512", "gpen1024"):
        assert f'id: "{m}"' in app, m
    assert 'occlusion: sw.occlusion === false ? false : sw.occlusion === "many" ? "many" : true' in app
    assert "fsw.occlusion_mode(args.get(\"occlusion\"))" in eng and '"colorize": ["colorize"]' in eng
    assert 'id="rack-colorize"' in html and "toolColorize" in html and 'colorize: { post: ["colorize"] }' in app
