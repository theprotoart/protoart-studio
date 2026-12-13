"""▭ An area marked on a Chain 🖼 Picture: only that area may change. The mask came from a canvas as white on opaque
black with an alpha channel, read as "opaque = change it" → the whole picture changed. Both kinds now read right."""
import base64
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _png(im):
    b = io.BytesIO()
    im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def _box(bg):
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (512, 512), bg)
    ImageDraw.Draw(im).rectangle((100, 100, 200, 160), fill=(255, 255, 255, 255))
    return im


def test_white_on_opaque_black_is_only_the_box():
    import detailer
    m = detailer.decode_mask(_png(_box((0, 0, 0, 255))), (1024, 1024))
    assert m.getbbox() is not None
    x0, y0, x1, y1 = m.getbbox()
    assert 190 <= x0 <= 210 and 390 <= x1 <= 410 and 190 <= y0 <= 210 and 310 <= y1 <= 330


def test_white_on_see_through_and_painted_strokes_still_work():
    import detailer
    m = detailer.decode_mask(_png(_box((0, 0, 0, 0))), (512, 512))
    assert m.getbbox() and m.getbbox()[0] >= 95 and m.getbbox()[2] <= 205
    from PIL import Image, ImageDraw  # (a brush stroke: a coloured opaque line on see-through)
    im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(im).line((10, 10, 60, 10), fill=(255, 40, 40, 255), width=8)
    s = detailer.decode_mask(_png(im), (256, 256))
    assert s.getbbox() and s.getbbox()[3] < 30


def test_chain_box_mask_is_see_through_around_it():
    src = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "flow.js").read_text()
    i = src.index("boxMask(b, size = 512) {")
    body = src[i:src.index("},", i)]
    assert "clearRect" in body and 'fillStyle = "#000"' not in body


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")
