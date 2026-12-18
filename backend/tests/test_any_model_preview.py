"""🖼 A live preview for any model: latents of any layout, colours learned from the finished picture, PCA at first."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _preview(tmp):
    os.environ["PROTOART_HOME"] = tmp
    import importlib
    import preview
    preview = importlib.reload(preview)
    preview._MAPS = None
    return preview


def test_layouts():
    p = _preview(tempfile.mkdtemp())
    H, W = 256, 384
    assert p.to_grid(np.zeros((1, 16, H // 8, W // 8)), H, W).shape == (16, 32, 48)        # Krea 2
    assert p.to_grid(np.zeros((1, 32, H // 8, W // 8)), H, W).shape == (32, 32, 48)        # FIBO 2
    assert p.to_grid(np.zeros((16, 1, H // 8, W // 8)), H, W).shape == (16, 32, 48)        # Z-Image
    assert p.to_grid(np.zeros((1, (H // 16) * (W // 16), 64)), H, W).shape == (64, 16, 24)  # Qwen-Image 2.1 tokens
    assert p.to_grid(np.zeros((1, H // 16, W // 16, 32)), H, W).shape == (32, 16, 24)      # channels last
    try:
        p.to_grid(np.zeros((7, 5)), H, W)
        assert False
    except ValueError:
        pass


def test_learns_colours_and_pca_first():
    from PIL import Image
    tmp = tempfile.mkdtemp()
    p = _preview(tmp)
    rng = np.random.default_rng(0)
    c, h, w = 16, 32, 48
    g = rng.normal(size=(c, h, w)).astype(np.float32)
    mix = rng.normal(scale=0.08, size=(c, 3)).astype(np.float32)
    rgb = np.clip(np.einsum("chw,cr->hwr", g, mix), -1, 1)
    img = Image.fromarray(((rgb + 1) * 127.5).astype(np.uint8)).resize((w * 8, h * 8), Image.NEAREST)
    st = {}
    first = p.colours(g, "cls:new.Model", st)          # nothing learned yet: PCA
    assert first.shape == (h, w, 3) and "pca_basis" in st
    assert p.any_model_preview(g, "cls:new.Model", st).startswith("data:image/jpeg")
    assert p.learn("cls:new.Model", g, img, keep=0.0)
    got = p.colours(g, "cls:new.Model").astype(np.float32) / 127.5 - 1
    assert np.abs(got - rgb).mean() < 0.05             # the learned mix gives the picture's colours back
    assert (Path(tmp) / "preview_colours.json").exists()
    p._MAPS = None
    assert "cls:new.Model" in p._maps()                # kept for next time
    os.environ.pop("PROTOART_HOME", None)


def test_worker_wiring():
    src = (Path(__file__).resolve().parents[1] / "mlx_worker.py").read_text()
    assert "def call_in_loop(self, t, seed, prompt, latents, config, time_steps, denoised=None)" in src
    assert "preview.any_model_preview(cur, key, st)" in src and "_learn_preview(worker, out)" in src
    assert 'fam_ != "flux3"' not in src  # (FLUX 3 has a preview now too)
