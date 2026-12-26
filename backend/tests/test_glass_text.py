"""🧊 Glass text look: Fill Opacity for every text, the glass effect (shadow knocked out, pillow emboss with a ring-double
gloss, inner glow, fine edge), the ready-made look and its sliders."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TT = (ROOT / "app" / "renderer" / "text_tool.js").read_text()
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()


def test_effect_and_fill_opacity():
    assert "fillOpacity: 1," in TT and "glass: 0, glassAngle: 130, glassShine: 80" in TT
    assert "if (L.glass > 0) return glassBody(ctx, L, spots, setup, bw, bh, u);" in TT
    for part in ('put(sh, "multiply", 0.15)', "0.5 - 0.5 * Math.cos(4 * Math.PI * t)", 'put(hc, "lighter")',
                 'put(gc, "screen"', "function floatBlur("):
        assert part in TT, part


def test_look_and_sliders():
    assert 'glass: { colour: "#ffffff", fillOpacity: 0, glass: 5.3, glassAngle: 130, glassShine: 80 }' in APP
    assert HTML.count("txPreset('glass')") == 2 and HTML.count('v-model.number="txLayer().glassShine"') == 2
    assert "🧊 Glass text" in APP
