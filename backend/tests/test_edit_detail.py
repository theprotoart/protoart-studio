"""🔍 Edit with words' Detail: the size the model edits at (Standard / Sharp / Full size)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_phone_picture_sizes():
    from engine import edit_work_side
    # a tall 828 × 1792 phone picture on an 8 GB Mac: Standard edited it at 512 × 1120 (soft), Sharp at its own size
    assert edit_work_side(828, 1792, 8, "standard") == 768
    assert edit_work_side(828, 1792, 8, "sharp") == 1218
    assert edit_work_side(828, 1792, 8, None) == 1218  # Sharp is the default
    assert edit_work_side(828, 1792, 8, "nonsense") == 1218


def test_caps_and_floor():
    from engine import edit_work_side
    assert edit_work_side(512, 512, 8, "sharp") == 1024  # never below 1024 (small pictures are worked on bigger)
    assert edit_work_side(4000, 3000, 8, "sharp") == 1280
    assert edit_work_side(4000, 3000, 8, "full") == 1536
    assert edit_work_side(4000, 3000, 32, "full") == 2048
    assert edit_work_side(4000, 3000, 32, "standard") == 1024


def test_memory_default_for_detail():
    import memory
    assert memory.fits_px("x", "edit_words", ram=8, history=[], defaults="edit_words_hq") >= 816 * 1776
    assert memory.fits_px("x", "edit_words", ram=8, history=[]) < 816 * 1776
    swapped = [{"model": "x", "kind": "edit_words", "width": 816, "height": 1776, "swap_mb": 5000}]
    assert memory.fits_px("x", "edit_words", ram=8, history=swapped, defaults="edit_words_hq") < 816 * 1776


def test_wired():
    root = Path(__file__).resolve().parents[2]
    eng = (root / "backend" / "engine.py").read_text()
    assert 'detail = "standard" if krea else args.get("edit_detail")' in eng and 'side = edit_work_side(image.width, image.height, ram, detail)' in eng
    assert 'defaults="edit_words_hq" if hq else None' in eng
    js = (root / "app" / "renderer" / "app.js").read_text()
    assert 'plainArgs.edit_detail = loadJSON("protoart.editDetail", "sharp")' in js
    html = (root / "app" / "renderer" / "index.html").read_text()
    assert "setEditDetail('sharp')" in html and "setEditDetail('full')" in html


def test_nine_b_on_small_mac_and_size_logged():
    root = Path(__file__).resolve().parents[2]
    eng = (root / "backend" / "engine.py").read_text()
    # a 9B Klein on an 8 GB Mac: Sharp edits at Standard's size (it swapped 85 GB and took 30 minutes at full size)
    assert 'spec.get("klein_size") == "9b" or "9b" in str(spec.get("mlx_base") or "")' in eng
    assert "hq = hq and not nine_small" in eng
    # ⏱ the size drawn always goes to the speed report, so what swaps is learned (it was missing: width/height null)
    assert 'if (ew, eh) == (width, height):  # ⏱ the size drawn' in eng


def test_steppe_too_big_makes_as_big_as_fits():
    root = Path(__file__).resolve().parents[2]
    eng = (root / "backend" / "engine.py").read_text()
    i = eng.index("def steppe_upscale")
    body = eng[i:eng.index("weights = try_to_load_from_cache", i)]
    assert "too big to double here: made as big as this Mac can" in body and "raise UserError(f\"That picture is too big to double" not in body
    import engine
    lim = engine.Engine.steppe_limit_px(8)
    w, h = 816, 1376  # (the Mac's case: over the 8 GB limit when doubled)
    assert w * h * 4 > lim and w * h * 1.2 < lim
    f = (lim / 4 / (w * h)) ** 0.5
    assert 1.6 < 2 * f < 2  # it still comes out ~1.7× bigger
