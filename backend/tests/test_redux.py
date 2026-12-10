"""🧲 FLUX.1 Redux: reference pictures for FLUX.1 on the fast engine (mflux's Flux1Redux)."""
import tempfile
from pathlib import Path

from PIL import Image

import engine
import mlx_worker
import paths


def _eng():
    return engine.Engine.__new__(engine.Engine)


def test_redux_args():
    old = paths.HOME
    with tempfile.TemporaryDirectory() as d:
        paths.HOME = Path(d)
        try:
            pic = Path(d) / "ref.png"
            Image.new("RGB", (64, 48), (200, 30, 30)).save(pic)
            e = _eng()
            assert e._redux_args({}, "flux", None) is None
            assert e._redux_args({"redux": {"images": []}}, "flux", None) is None
            r = e._redux_args({"redux": {"images": [str(pic), str(pic)], "strength": 0.4}}, "flux", None)
            assert len(r["images"]) == 2 and r["strengths"] == [0.4, 0.4] and r["names"] == ["ref.png", "ref.png"]
            assert all(Path(x).exists() for x in r["images"])
            r = e._redux_args({"redux": {"image": str(pic), "strength": 9}}, "flux", None)  # (one picture, clamped)
            assert r["strengths"] == [2.0]
            for fam, init in (("flux2", None), ("flux", "/tmp/start.png")):
                try:
                    e._redux_args({"redux": {"images": [str(pic)]}}, fam, init)
                    raise AssertionError("should refuse")
                except engine.UserError:
                    pass
        finally:
            paths.HOME = old


def test_worker_knows_the_redux_files():
    assert mlx_worker.REDUX_REPO == "black-forest-labs/FLUX.1-Redux-dev"
    assert any(p.startswith("image_encoder/") for p in mlx_worker.REDUX_PATTERNS)
    assert any(p.startswith("image_embedder/") for p in mlx_worker.REDUX_PATTERNS)
