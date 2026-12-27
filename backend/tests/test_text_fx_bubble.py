"""🫧 Glossy bubble: a Fill a shape text style (puffy, candy-gloss 3D plastic letters), with no app or brand names."""
import re
from pathlib import Path

APP = (Path(__file__).resolve().parents[2] / "app/renderer/app.js").read_text()


def test_bubble_text_style():
    block = APP[APP.index("const TEXT_FX = ["):APP.index("const TEXT_FX_PROMPT")]
    line = next(l for l in block.splitlines() if 'id: "bubble"' in l)
    assert "🫧 Glossy bubble" in line and "inflated 3D plastic" in line and "around:" in line
    assert not re.search(r"illustrator|photoshop|adobe", line, re.I)
    assert "🫧 Glossy bubble" in APP[APP.index('{ h: "🔤 Fill a shape'):]  # in How to
