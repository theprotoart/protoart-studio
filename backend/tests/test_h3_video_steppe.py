"""🌾 Steppe-H3-Video for the app's H3 video latents: the bundled package (vendor/steppe_h3) takes the app's layout
(24, frames, h, w) with a batch in front and gives (24, frames, 2h, 2w) (a tiny random network here, where PyTorch is
installed); the worker's stage and the engine's option are wired."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))


def test_layout_doubles():
    try:
        import torch
    except Exception:
        return
    sys.path.insert(0, str(HERE / "vendor"))
    from steppe_h3.h3_video_transformer import H3VideoConfig, H3VideoUpscalerTransformer
    from steppe_h3.latent_spaces import get_latent_space
    from steppe_h3.sampling import UpscaleSettings, upscale_latents
    torch.manual_seed(0)
    net = H3VideoUpscalerTransformer(H3VideoConfig(width=64, depth=2, head_dim=32, condition_dim=32), guided=False).eval()
    lat = torch.randn(1, 24, 7, 4, 6)  # (2 + 5n latent frames, as H3 video makes)
    s = UpscaleSettings(spatial=True, steps=2, shift=1.0, hff=-1.0)
    with torch.no_grad():
        out = upscale_latents(net, get_latent_space("h3_video"), lat, s, torch.device("cpu"), lambda: None)
    assert tuple(out.shape) == (1, 24, 7, 8, 12)  # (an untrained tiny network: only the layout means anything)


def test_wired():
    w = (HERE / "h3_video_worker.py").read_text()
    assert 'elif name == "steppe":' in w and "latents_big.npz" in w
    e = (HERE / "h3_video_engine.py").read_text()
    assert 'STEPPE = {"repo": "TensorForger/Steppe-H3-Video"' in e and '+ (["steppe"] if steppe else [])' in e
    assert (HERE / "vendor" / "steppe_h3" / "LICENSE-steppe").exists()
