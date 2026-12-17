"""✂ Crop: the exact pixels in the box, saved as a new Library picture linked to the original."""
from PIL import Image


def test_crop_save(tmp_path):
    import bee_backend
    import paths
    import library as L
    saved = (paths.HOME, paths.IMAGES_DIR, bee_backend.library)
    try:
        paths.HOME, paths.IMAGES_DIR = tmp_path, tmp_path / "images"
        bee_backend.library = L.Library(tmp_path / "lib.db")
        _run(tmp_path, bee_backend.library, bee_backend)
    finally:
        paths.HOME, paths.IMAGES_DIR, bee_backend.library = saved


def _run(tmp_path, lib, bee_backend):
    im = Image.new("RGB", (100, 60), (0, 0, 0))
    for x in range(100):
        for y in range(60):
            im.putpixel((x, y), (x, y, 7))
    src = tmp_path / "src.png"
    im.save(src)
    rec0 = lib.add_image(str(src), {"prompt": "p", "width": 100, "height": 60})
    fn = getattr(bee_backend, "handle_quick")
    rec = fn("crop_save", {"image_id": rec0["id"], "box": {"x": 10.4, "y": 5, "w": 30, "h": 20}})
    out = Image.open(rec["path"]).convert("RGB")
    assert out.size == (30, 20) and out.getpixel((0, 0)) == (10, 5, 7) and out.getpixel((29, 19)) == (39, 24, 7)
    assert rec["settings"]["edited_in"] == "Crop" and rec["settings"]["crop"] == {"x": 10, "y": 5, "w": 30, "h": 20}
    big = fn("crop_save", {"path": str(src), "box": {"x": -50, "y": -5, "w": 999, "h": 999}})  # (kept inside the picture)
    assert Image.open(big["path"]).size == (100, 60)
