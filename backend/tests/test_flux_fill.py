"""🖌 FLUX.1 Fill (flux_fill_copy.py + engine._flux_fill_edit): the copy's size for the Mac's memory, where it's kept, that
it's routed from Edit with words / Expand / Inpaint, and that only the painted area changes (the fast engine is stood
in for: it "draws" a red picture)."""
import sys
import threading
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import flux_fill_copy as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_bits_and_folder():
    assert F.bits_for_ram(8) == 3 and F.bits_for_ram(16) == 4 and F.bits_for_ram(64) == 8
    assert F.copy_dir("/Volumes/X/AAA", 3) == Path("/Volumes/X/Protoart FLUX Fill/FLUX.1-Fill-dev q3")
    assert "transformer/*" in F.PATTERNS and F.REPO == "black-forest-labs/FLUX.1-Fill-dev"


def test_catalogue_and_routes():
    import engine
    spec = engine.all_models()["flux_fill_mlx"]
    assert spec["flux_fill"] and spec["gated"] and spec["family"] == "flux" and spec["defaults"]["cfg"] == 30.0
    src = (ROOT / "backend" / "engine.py").read_text()
    for where in ("def edit_words", "def outpaint_klein", "def generate(self"):
        body = src[src.index(where):]
        body = body[: body.index("\n    def ", 10)]
        assert "_flux_fill_edit(" in body, where
    w = (ROOT / "backend" / "mlx_worker.py").read_text()
    assert 'variant == "fill"' in w and 'kw["masked_image_path"]' in w
    assert "vae_fix = self._texture_vae_root(spec, allow_download) if variant != \"fill\" else None" in src


def _engine(tmp, image):
    import engine
    from PIL import Image
    e = engine.Engine.__new__(engine.Engine)
    e.emit = lambda ev: None
    e.previews = False
    e.cancel_event = threading.Event()
    e._source_picture = lambda args: ({"path": None, "id": None}, image)
    seen = {}

    def load(spec, loras, **kw):
        seen["variant"] = kw.get("variant")
        return 8

    def request(msg, on_event=None):
        seen["req"] = msg
        assert Path(msg["fill_image"]).exists() and Path(msg["fill_mask"]).exists()
        Image.new("RGB", (msg["width"], msg["height"]), (255, 0, 0)).save(msg["out"])

    e._mlx_load = load
    e.mlx = types.SimpleNamespace(request=request)
    seen["home"] = engine.paths.HOME
    engine.paths.HOME = Path(tmp)  # (put back by each test)
    return e, seen


def test_only_the_painted_area_changes(tmp_path):
    import base64
    import io
    import engine
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (1200, 900), (20, 120, 200))
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rectangle([500, 400, 620, 520], fill=255)
    buf = io.BytesIO()
    mask.save(buf, "PNG")
    e, seen = _engine(tmp_path, image)
    spec = engine.all_models()["flux_fill_mlx"]
    try:
        out = e._flux_fill_edit({"prompt": "a red box", "mask": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                                 "_return_image": True}, "flux_fill_mlx", spec)
    finally:
        engine.paths.HOME = seen["home"]
    res = out["image"]
    assert seen["variant"] == "fill" and seen["req"]["cfg"] == 30.0
    assert res.size == image.size
    assert res.getpixel((560, 460)) == (255, 0, 0)          # inside: filled
    assert res.getpixel((50, 50)) == (20, 120, 200)          # far outside: the original's own pixels
    assert res.getpixel((400, 460)) == (20, 120, 200)
    # (this stand-in model paints everything red: what it changed just past the paint is kept, as the preview shows it,
    # but no further than a band around the painted area)
    assert out["settings"]["inpaint"]["cropped"] is True     # a small area: worked on cropped, at full size


def test_expand_keeps_the_picture(tmp_path):
    import engine
    from PIL import Image
    image = Image.new("RGB", (640, 480), (10, 200, 30))
    e, seen = _engine(tmp_path, image)
    try:
        out = e._flux_fill_edit({"outpaint": {"left": 128, "right": 0, "top": 0, "bottom": 64}, "_return_image": True},
                                "flux_fill_mlx", engine.all_models()["flux_fill_mlx"])
    finally:
        engine.paths.HOME = seen["home"]
    res = out["image"]
    assert res.size == (768, 544)
    assert res.getpixel((5, 5)) == (255, 0, 0)               # the new edge: filled
    assert res.getpixel((128 + 320, 240)) == (10, 200, 30)   # the picture, exactly
    assert "continues" in seen["req"]["prompt"]
