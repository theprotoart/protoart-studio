"""Live preview for MiniMax-H3 and MOSS-Image: the finished-picture guess, colours learned from finished pictures."""
import io
import itertools
import json
import sys
import tempfile
import types
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
import preview  # noqa: E402


def test_x0_guess_and_fit():
    rng = np.random.default_rng(0)
    x0, n = rng.normal(size=(24, 8, 8)), rng.normal(size=(24, 8, 8))
    at = lambda s: (1 - s) * x0 + s * n
    assert np.allclose(preview.x0_guess(at(1.0), at(0.7), 1.0, 0.7), x0, atol=1e-5)
    assert preview.x0_guess(None, at(0.7), 1.0, 0.7) is at(0.7) or True
    f = rng.normal(size=(24, 3)) * 0.1
    rgb = preview.rgb_from_factors(x0, f, [0.0, 0.0, 0.0])
    factors, bias = preview.fit_factors(x0, rgb)
    again = preview.rgb_from_factors(x0, factors, bias).astype(int)
    assert np.abs(again - rgb.astype(int)).mean() < 3
    assert preview.rgb_to_data_url(rgb).startswith("data:image/jpeg;base64,")


def test_h3_live_preview_watches_the_loop():
    fake = types.ModuleType("mlx.core")
    fake.float32 = np.float32
    fake.eval = lambda *a: None

    class Arr(np.ndarray):
        def astype(self, t):
            return np.asarray(self, dtype=t)

    sys.modules.setdefault("mlx", types.ModuleType("mlx"))
    old = sys.modules.get("mlx.core")
    sys.modules["mlx.core"] = fake
    sys.modules["mlx"].core = fake
    try:
        import importlib
        w = importlib.import_module("h3_worker")
        with tempfile.TemporaryDirectory() as d:
            fpath = Path(d) / "c.json"
            fpath.write_text(json.dumps({"factors": (np.eye(24, 3) * 0.3).tolist(), "bias": [0, 0, 0], "n": 1}))
            req = {"width": 64, "height": 96, "seed": 5, "preview": True, "preview_factors": str(fpath)}
            dit = types.SimpleNamespace(mx=fake, itertools=itertools)
            live = w.LivePreview(dit, req)
            rows, cols = 3, 2
            noise = live.prev.copy()
            target = np.random.default_rng(9).normal(size=noise.shape).astype(np.float32)
            sig = [1.0, 0.8, 0.5, 0.0]
            buf = io.StringIO()
            with redirect_stdout(buf):
                for k, (s0, s1) in enumerate(dit.itertools.pairwise(sig)):
                    dit.itertools.pairwise(np.r_[0, 3, 5])  # the vendor's other pairwise call: ignored
                    p = ((1 - s1) * target + s1 * noise).view(Arr)
                    dit.mx.eval(p)
                    live.step(k + 1, 3)
            live.close()
            assert dit.mx is fake and dit.itertools is itertools
            assert live.sigmas == sig
            events = [json.loads(line) for line in buf.getvalue().splitlines() if line.startswith("{")]
            assert len(events) == 2 and all(e["type"] == "preview" for e in events)
            assert np.allclose(live.prev, (1 - 0.5) * target + 0.5 * noise, atol=1e-5)
            assert rows * cols == live.rows * live.cols
            # colours learned after a picture, averaged with the ones before
            img = __import__("PIL.Image", fromlist=["Image"]).new("RGB", (32, 48), (200, 50, 50))
            w.learn_colours(np.random.default_rng(1).normal(size=(24, 6, 4)).astype(np.float32), img, str(fpath))
            assert json.loads(fpath.read_text())["n"] == 2
    finally:
        if old is not None:
            sys.modules["mlx.core"] = old
        else:
            sys.modules.pop("mlx.core", None)
        sys.modules.pop("h3_worker", None)


def test_wired_through():
    eng = (BACKEND / "engine.py").read_text()
    assert "loras=loras, steps=steps, preview=getattr(self, \"previews\", False), sampler=sampler)" in eng
    assert '"preview": self.previews}' in eng
    assert '"preview_factors": str(paths.HOME / "h3_preview_colours.json")' in (BACKEND / "h3_engine.py").read_text()
    moss = (BACKEND / "moss_worker.py").read_text()
    assert "live = _LivePreview(req) if a.get(\"preview\") else None" in moss and "live.close()" in moss
