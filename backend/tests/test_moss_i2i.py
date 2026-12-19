"""🖼 MOSS-Image image to image (moss_worker._flow_sample with _INIT): it starts part-way down from the picture, and
with a mask the unpainted part ends exactly as the picture."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, "/tmp/mm")


def test_start_and_keep():
    try:
        import mlx.core as mx
        import moss_image_mlx.pipeline  # noqa: F401
    except ImportError:
        return
    import numpy as np
    import moss_worker as W

    class Req:
        steps, shift, sigmas, seed, guidance = 20, 3.0, [], 7, 1.0
        step_guidance, step_lora, slg_layers, slg_scale, slg_start, slg_stop, uncond_skip_layers = [], [], (), 0, 0, 1, ()
        width = height = 64

        def validate(self, n):
            pass

    class Model:  # predicts "move towards 0.5 everywhere": velocity = noise - picture, picture = 0.5
        layers = []
        config = {"latent_channels": 4}
        calls = 0

        def __call__(self, x, t, cond, skip=()):
            Model.calls += 1
            s = t / 1000.0
            return (x - 0.5) / max(s, 1e-3)

    import moss_image_mlx.pipeline as P
    P.set_strength = lambda *a, **k: None
    x0 = mx.zeros((1, 4, 4, 4))
    mask = np.zeros((1, 1, 4, 4), np.float32)
    mask[..., :, 2:] = 1.0  # redraw the right half only
    W._INIT.clear()
    W._INIT.update(x0=x0, strength=0.5, mask=mx.array(mask))
    steps = []
    out = W._flow_sample(Model(), Req(), None, None, None, lambda i, n: steps.append((i, n)), "euler")
    W._INIT.clear()
    o = np.array(out)
    assert steps[-1][1] == 10 and len(steps) == 10  # half of the 20 steps
    assert np.allclose(o[..., :2], 0.0, atol=1e-4)  # the kept half: the picture exactly
    assert np.allclose(o[..., 2:], 0.5, atol=0.05)  # the painted half: what the model drew
