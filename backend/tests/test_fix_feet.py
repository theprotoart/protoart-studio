"""🦶 Fix feet and 🦵 Fix arms & legs: the same crop-redraw-put-back as 🖐 Fix hands, with the newer edit models told
what to fix (Klein, FLUX 3 Klein, Qwen-Image 2.1 Edit); feet are found, limbs come from a box you draw."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_parts_and_words():
    assert set(engine.BODY_PARTS) == {"hands", "feet", "limbs"}
    w = engine.Engine._fix_words("foot", (40, 40, 60, 60), (0, 0, 100, 100), "bare feet on sand")
    assert "five separate toes" in w and "one foot at the end of one leg" in w
    w = engine.Engine._fix_words("limbs", (10, 10, 90, 90), (0, 0, 100, 100), "sitting")
    assert "no fused, merged, extra or missing limbs" in w


def test_feet_found_by_words():
    class E:
        def __init__(self):
            self.asked = []

        def hand_boxes(self, image, word="hand"):
            self.asked.append(word)
            return [] if word == "foot" else [(0, 0, 20, 20)]
    e = E()
    assert engine.Engine.foot_boxes(e, None) == [(0, 0, 20, 20)] and e.asked == ["foot", "feet"]


def test_newer_models_edit_and_ui():
    src = (ROOT / "backend" / "engine.py").read_text()
    assert 'edit = spec.get("family") in ("flux2", "flux3") or (body and spec.get("family") == "qwen21")' in src
    assert 'raise UserError("🦵 Fix limbs: draw a box' in src
    js = (ROOT / "app" / "renderer" / "i2i_canvas.js").read_text()
    assert 'what: pt.id === "feet" ? "feet" : "hands"' in js and "target: pt.id" in js
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert 'id: "fixfeet"' in flow and 'id: "fixlimbs"' in flow and 'part === "limbs" ? { boxes: box }' in flow
    be = (ROOT / "backend" / "bee_backend.py").read_text()
    assert '"feet": "🦶 Fix feet · "' in be
