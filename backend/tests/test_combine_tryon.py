"""🧩 Combine has 👗 Try on clothes (Edit with words' 👗 Change outfit: a jacket, trousers, shoes, a hat or bag) and
🧩 Mix two pictures (the two-picture recipes) as buttons of their own, so they aren't buried in Edit with words."""
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def test_buttons_and_group():
    html = (R / "index.html").read_text()
    js = (R / "i2i_canvas.js").read_text()
    assert '@click="pickTryOn()"' in html and '@click="pickMix()"' in html
    assert 'if (this.isCombineEdit()) return "combine";' in js
    assert 'this.form.edit_recipe === "tf_outfit"' in js and "try on clothes" in js
    # in those two only their own card shows (not the 50 looks, shapes and patterns above it)
    assert '<template v-if="!isTryOn() && !isCharSwap()">' in html and '<template v-if="!isCombineEdit() && !isCharSwap()">' in html
    app = (R / "app.js").read_text()
    assert '{ id: "tf_outfit", label: "👗 Change outfit"' in app
