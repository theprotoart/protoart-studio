"""💪 Keep your picture's likeness (Picture 1) in Edit with words and Chain's Edit step: the first picture's weight in
the likeness plan (refweights), so the edit holds on to the character's face and look through every step."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def test_weights():
    import refweights
    assert refweights.clean_weights([1.6], 1) == [1.6] and refweights.clean_weights([5], 1) == [2.0]
    assert refweights.needed([1.6]) and not refweights.needed([1.0])


def test_wired_up():
    e = (ROOT / "backend" / "engine.py").read_text()
    a = (ROOT / "app" / "renderer" / "app.js").read_text(); f = (ROOT / "app" / "renderer" / "flow.js").read_text()
    h = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert 'pic_like = refweights.clean_weights([args.get("picture_likeness", 1.0)], 1)[0]' in e
    assert "ref_weights = [pic_like] + [" in e and "abs(pic_like - 1.0) > 1e-3" in e
    assert "out.picture_likeness = +this.form.pic_likeness" in a and "picLikenessOn(id) {" in a
    assert "picture_likeness: Number(n.picLikeness)" in f and "Number(n.picLikeness) || 1," in f
    assert "💪 Keep your picture's likeness" in h and "💪 Keep its likeness" in h
