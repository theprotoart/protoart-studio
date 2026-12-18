"""🖼 Z-Image's live preview: its (16, 1, h, w) latents become a picture."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import preview  # noqa: E402


def test_shapes():
    z = np.random.randn(16, 1, 24, 32).astype(np.float32)
    assert preview.zimage_latents(z).shape == (16, 24, 32)
    assert preview.zimage_latents(z[None]).shape == (16, 24, 32)
    assert preview.zimage_latents(z[:, 0]).shape == (16, 24, 32)
    url = preview.latent_to_data_url(preview.zimage_latents(z), "flux")
    assert url.startswith("data:image/jpeg;base64,")
    try:
        preview.zimage_latents(np.zeros((4, 1, 8, 8)))
        assert False
    except ValueError:
        pass


def test_worker_allows_zimage():
    src = (Path(__file__).resolve().parents[1] / "mlx_worker.py").read_text()
    assert 'PREVIEW_GENERIC = ("zimage",)' in src and "fam_ in PREVIEW_GENERIC" in src
    assert 'if fam == "flux" and lat.ndim != 3' in src
