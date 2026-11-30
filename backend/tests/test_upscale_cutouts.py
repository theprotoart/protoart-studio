"""🧩 Upscaling a see-through picture (a ✂ cut-out) keeps it see-through, the hidden colour under its transparent
part never shows (it came back as a blue background with sketchy lines), the Z-Image detail words don't ask for a
photograph on a drawing, and Tools shows the before / after when an upscale finishes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _cutout():
    im = Image.new("RGBA", (40, 30), (0, 80, 255, 0))   # hidden blue under the see-through part
    for x in range(10, 30):
        for y in range(5, 25):
            im.putpixel((x, y), (250, 200, 40, 255))      # the figure
    return im


def test_flatten_and_put_back():
    rgb, alpha = engine.split_alpha(_cutout())
    assert rgb.mode == "RGB" and alpha is not None
    assert rgb.getpixel((1, 1)) == (0, 0, 0)               # not the hidden blue: on black, as the app shows it
    assert rgb.getpixel((20, 15)) == (250, 200, 40)
    big = engine.put_alpha(rgb.resize((80, 60)), alpha)
    assert big.mode == "RGBA" and big.getpixel((2, 2))[3] == 0 and big.getpixel((40, 30))[3] == 255


def test_plain_pictures_unchanged():
    rgb, alpha = engine.split_alpha(Image.new("RGB", (8, 8), (9, 9, 9)))
    assert alpha is None and rgb.getpixel((0, 0)) == (9, 9, 9)
    rgb, alpha = engine.split_alpha(Image.new("RGBA", (8, 8), (9, 9, 9, 255)))  # opaque PNG: nothing to keep
    assert alpha is None
    assert engine.put_alpha(rgb, None) is rgb


def test_all_three_upscalers_use_it():
    e = (ROOT / "backend" / "engine.py").read_text()
    for name in ("def detail_upscale", "def tiled_upscale", "def steppe_upscale"):
        body = e[e.index(name):]
        body = body[:body.index("\n    def ", 10)]
        assert "split_alpha(image)" in body and "put_alpha(out, alpha)" in body, name
    d = e[e.index("def detail_upscale"):]
    d = d[:d.index("\n    def ", 10)]
    assert "photograph" not in d  # a drawing stays a drawing


def test_tools_shows_before_and_after():
    a = (ROOT / "app" / "renderer" / "app.js").read_text()
    t = a[a.index("    async toolTiled() {"):]
    t = t[:t.index("\n    },")]
    assert t.count("this.tool.latest = r") == 2 and "this.tool.latest = null" in t
