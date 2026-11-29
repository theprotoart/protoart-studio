"""Image to image at a smaller size (Full · ¾ · ½ of the picture's size) for quicker pictures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_size_scale_makes_it_smaller():
    import engine
    cap = engine._max_side("sd15")
    assert engine.init_size(1536, 1024, "sd15") == (cap, int(1024 * cap / 1536))       # Full: as before
    assert engine.init_size(1536, 1024, "sd15", scale=0.5) == (cap // 2, int(1024 * cap / 1536 * 0.5))
    assert engine.init_size(600, 400, "sd15", scale=0.75) == (450, 300)               # a small picture gets smaller too
    assert engine.init_size(1536, 1024, "sd15", max_side=640, scale=0.5) == (320, int(1024 * 640 / 1536 * 0.5))


def test_buttons_send_it():
    app = (Path(__file__).resolve().parents[2] / "app" / "renderer").joinpath("index.html").read_text()
    assert app.count("form.size_scale = s[0]; form.use_init_size = true") == 2  # Image to image and Style transfer
