"""🧷 Keep the untouched parts pixel-perfect: a local edit keeps the rest of the original exactly; a whole-picture
change is left as it is."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_local_and_whole():
    try:
        import numba  # noqa: F401
        import cv2  # noqa: F401
    except ImportError:
        return
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
    from postprocess.pixel_perfect import keep_untouched
    rng = np.random.default_rng(0)
    base = Image.fromarray((rng.random((384, 512, 3)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))
    ed = base.filter(ImageFilter.GaussianBlur(1.2))  # the model softened everything a little…
    ImageDraw.Draw(ed).ellipse((200, 150, 300, 250), fill=(30, 200, 60))  # …and changed one thing
    out, how = keep_untouched(base, ed)
    o, b = np.asarray(out), np.asarray(base)
    assert how == "kept" and (o[:100, :100] == b[:100, :100]).all() and abs(o[200, 250].astype(int) - [30, 200, 60]).max() < 10
    night = Image.fromarray((np.asarray(base) * 0.35).astype(np.uint8))  # the whole picture darker: a global edit
    back, how = keep_untouched(base, night)
    assert how == "whole" and (np.asarray(back) == np.asarray(night)).all()
