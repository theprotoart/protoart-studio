"""🖌 Paint rebuild: the new kinds, ⭐ saved settings, the quick-then-sharp preview, and 🎨 the style swatch."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE = (ROOT / "app/renderer/paint_engine.js").read_text()
TOOL = (ROOT / "app/renderer/paint_tool.js").read_text()
HTML = (ROOT / "app/renderer/index.html").read_text()
sys.path.insert(0, str(ROOT / "backend"))


def test_kinds():
    assert 'id: "pastel", icon: "🖍", label: "Pastel", kind: "chalk"' in ENGINE
    assert 'id: "pointillism", icon: "⚫", label: "Dots", kind: "pointil"' in ENGINE
    assert 'label: "Colour pencil", kind: "engrave", scratch: true, pencil: true' in ENGINE
    assert 'label: "Pencil sketch", kind: "engrave", scratch: true, pencil: true' in ENGINE
    assert "the glazes nest" in ENGINE and 'look.kind === "chalk" || look.kind === "pointil"' in ENGINE


def test_saved_settings_and_fast_preview():
    for k in ("paintFavSave()", "paintFavUse(f)", "paintFavRemove(f)", "protoart.paintFavs"):
        assert k in TOOL or k in HTML
    assert "＋ Save these settings" in HTML and "Use my saved settings…" in HTML
    assert "FAST = 720" in TOOL and "paintRender(true)" in TOOL


def test_swatch():
    from PIL import Image
    import style_swatch
    im = Image.new("RGB", (400, 300), (200, 30, 30))
    out = style_swatch.swatch(im, seed=3)
    assert out.size[0] == out.size[1] and out.size[0] >= 1000
    eng = (ROOT / "backend/engine.py").read_text()
    assert 'args.get("recipe") == "tf_style_transfer" and args.get("style_swatch")' in eng
