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
    assert 'edit_work_side(image.width, image.height, ram, "standard" if krea else args.get("edit_detail"))' in eng
    assert 'defaults="edit_words_hq" if hq else None' in eng
    js = (root / "app" / "renderer" / "app.js").read_text()
    assert 'plainArgs.edit_detail = loadJSON("protoart.editDetail", "sharp")' in js
    html = (root / "app" / "renderer" / "index.html").read_text()
    assert "setEditDetail('sharp')" in html and "setEditDetail('full')" in html
