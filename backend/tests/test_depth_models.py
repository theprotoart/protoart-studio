"""🌊 Depth Anything 3 and Marigold as depth readers: DA3's answer is turned the right way round (near = white) by
agreeing with V2 Small, it's fed at its own size (with a views dimension when asked), and only the Apache-2.0 sizes are
offered. Plus 📸 Real photo's prompt phrases."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import depth_models as dm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _guide(h=64, w=64):
    g = np.zeros((h, w), np.float32)
    g[16:48, 16:48] = 1.0  # a near square
    return g


def test_orient_both_ways():
    g = _guide()
    near_big = g * 0.8 + 0.1             # inverse depth: near is big
    far_big = 10.0 - g * 8.0              # metric depth: far is big
    for raw in (near_big, far_big):
        d = dm.orient(raw, g)
        assert d.min() >= 0 and d.max() <= 1
        assert d[32, 32] > 0.9 and d[2, 2] < 0.1


class _Net:
    def __init__(self, shape, outs):
        self.shape, self.outs, self.seen = shape, outs, None

    def get_inputs(self):
        return [type("I", (), {"name": "pixel_values", "shape": self.shape})()]

    def get_outputs(self):
        return [type("O", (), {"name": n})() for n, _ in self.outs]

    def run(self, _o, feed):
        self.seen = feed["pixel_values"].shape
        return [fn(self.seen) for _, fn in self.outs]


def test_da3_feeds_its_size_and_picks_depth():
    from PIL import Image
    d = dm.DA3.__new__(dm.DA3)
    d.net = _Net([1, 1, 3, "h", "w"], [("conf", lambda s: np.ones((1, s[-2], s[-1]))), ("depth", lambda s: np.arange(s[-2] * s[-1], dtype=np.float32).reshape(1, s[-2], s[-1]))])
    d.inp = d.net.get_inputs()[0]
    raw = d.raw(Image.new("RGB", (100, 60)))
    assert d.net.seen == (1, 1, 3, dm.DA3_SIDE, dm.DA3_SIDE) and raw.shape == (60, 100) and raw[-1, -1] > raw[0, 0]
    d.net = _Net([1, 3, 392, 392], [("predicted_depth", lambda s: np.ones((1, s[-2], s[-1])))])
    d.inp = d.net.get_inputs()[0]
    d.raw(Image.new("RGB", (50, 50)))
    assert d.net.seen == (1, 3, 392, 392)


def test_only_free_sizes_and_wiring():
    import controlnet as cnet
    assert set(dm.DA3_FILES.values()) == {"da3_small.onnx", "da3_base.onnx", "da3mono_large.onnx"}
    for k in ("da3_small", "da3_base", "da3_large"):
        assert cnet.DEPTH_MODELS[k][2] == "Apache 2.0" and cnet.depth_size(k) == k
    assert cnet.depth_is_big("da3_large") and cnet.depth_is_big("marigold") and not cnet.depth_is_big("da3_base")
    assert dm.MARIGOLD_RUNS == {"marigold": 1, "marigold_fine": 4}
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    for k in ("da3_small", "da3_base", "da3_large", "marigold", "marigold_fine"):
        assert f'id: "{k}", label:' in app, k


def test_real_photo_phrases():
    js = r"""
    const fs = require('fs');
    const src = fs.readFileSync(process.argv[1], 'utf8');
    const start = src.indexOf('const REAL_FIXES = ['), end = src.indexOf('const REAL_TEMPLATE');
    const REAL_FIXES = eval(src.slice(start + 'const REAL_FIXES = '.length, end).trim().replace(/;$/, ''));
    console.log(JSON.stringify(REAL_FIXES.map((f) => (f.parts || f.variants.flatMap((v) => v.parts)))));
    """
    r = subprocess.run(["node", "-e", js, str(ROOT / "app" / "renderer" / "app.js")], capture_output=True, text=True)
    parts = json.loads(r.stdout)
    assert len(parts) == 5 and all(p for p in parts)
    assert all("," not in w for ps in parts for w in ps)  # each phrase can be found and taken out again
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "realToggle(f)" in html and "realTemplate" in html and "REAL_FIXES" in app_text()


def app_text():
    return (ROOT / "app" / "renderer" / "app.js").read_text()
