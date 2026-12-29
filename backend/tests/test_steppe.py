"""🌾 Steppe 2× upscaler (MLX port of TensorForger's Steppe-Flux.2) and 📐 drawing at the size that fits, then Steppe."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import steppe_mlx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_window_helpers_match_the_reference_rules():
    m = steppe_mlx.shift_mask(16, 24)
    assert m.shape == (6, 64, 64)
    assert m[0].all()                                  # a window inside the picture: everything attends
    assert not m[-1].all() and m[-1].diagonal().all()  # the wrapped corner window: four regions, each to itself
    r = steppe_mlx.relative_index()
    assert r.shape == (64, 64) and r.min() == 0 and r.max() == 224 and (np.diag(r) == 112).all()
    assert steppe_mlx._groups(512) == 32 and steppe_mlx._groups(48) == 24


def test_vendored_reference_is_unchanged_and_licensed():
    v = ROOT / "vendor" / "steppe"
    assert (v / "LICENSE-steppe").read_text().startswith("MIT License")
    assert "TensorForger/ComfyUI-Steppe" in (v / "SOURCE.txt").read_text()
    assert "class SteppeFluxTransformer" in (v / "flux_transformer.py").read_text()
    assert (ROOT.parent / "Check Steppe.command").exists()


def test_wired_in():
    e = (ROOT / "engine.py").read_text()
    assert "def steppe_upscale(self" in e and '"cmd": "steppe"' in e
    assert 'memory.fits_px(model_id, "generate")' in e and 'memory.fits_px(edit_id, "edit_words", defaults="edit_words_hq" if hq else None)' in e
    assert 'settings["drawn_at"]' in e and '"type": "drawn_size"' in e
    w = (ROOT / "mlx_worker.py").read_text()
    assert 'elif cmd == "steppe":' in w and "def _flux2_vae_only(" in w and "normalize_latents" in w
    b = (ROOT / "bee_backend.py").read_text()
    assert 'kind == "steppe_upscale"' in b and '"steppe_upscale", "make3d"' in b
    j = (ROOT / "jobclock.py").read_text()
    assert '"drawn_size"' in j and '"job_model"' in j
    h = (ROOT.parent / "app" / "renderer" / "index.html").read_text()
    assert "tup.engine = 'steppe'" in h
    a = (ROOT.parent / "app" / "renderer" / "app.js").read_text()
    assert '"steppe_upscale", { ...cur, scale:' in a and "plainArgs.fit_memory = false" in a


def test_size_limits():
    import engine
    assert engine.Engine.steppe_limit_px(8) == 4_200_000      # 1024 × 1024 → 2048 × 2048 on an 8 GB Mac
    assert engine.Engine.steppe_limit_px(16) == 9_500_000
    assert engine.Engine.steppe_limit_px(64) == 16_800_000
