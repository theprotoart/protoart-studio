"""👁 MOSS-Image's live preview with the app's own samplers (ER-SDE, UniPC, DPM++ 2M…): _flow_sample hands the step's
picture guess to the preview (the sampler's mx.eval isn't the pipeline's, so nothing was shown before)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_guess_reaches_preview():
    try:
        import mlx.core as mx
    except ImportError:
        return
    import moss_worker as W
    sent = []
    W.send = sent.append
    live = object.__new__(W._LivePreview)
    live.mx, live.last, live.lat, live.prev = mx, 0.0, None, None
    W._GUESS[0] = mx.random.normal((1, 128, 8, 8))
    live.step(3, 25)
    assert sent and sent[-1]["type"] == "preview" and sent[-1]["src"].startswith("data:image")
    assert W._GUESS[0] is None


def test_flow_sample_sets_guess():
    src = (Path(__file__).resolve().parent.parent / "moss_worker.py").read_text()
    assert "_GUESS[0] = denoised" in src
