"""🧷 Place on a billboard (Chain): the design goes onto the four corners of the selected surface, in perspective."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def test_corners_and_place():
    import place_surface
    photo = Image.new("RGB", (400, 300), (90, 120, 160))
    quad = [(80, 60), (330, 90), (320, 230), (90, 250)]  # a billboard seen at an angle
    ImageDraw.Draw(photo).polygon(quad, fill=(200, 200, 200))
    mask = Image.new("L", photo.size, 0); ImageDraw.Draw(mask).polygon(quad, fill=255)
    q = place_surface.corners_from_mask(mask)
    assert q is not None and np.abs(q - np.array(quad, np.float32)).max() < 6
    design = Image.new("RGB", (160, 90), (220, 30, 30))
    out = place_surface.place(photo, design, q, fit="fill", shading=0.6)
    a = np.asarray(out)
    assert a[160, 200, 0] > 150 and a[160, 200, 1] < 90     # red inside the billboard
    assert tuple(a[10, 10]) == (90, 120, 160)               # the sky untouched
    assert place_surface.corners_from_mask(Image.new("L", (100, 100), 0)) is None


def test_wired_up():
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text(); html = (ROOT / "app" / "renderer" / "index.html").read_text()
    be = (ROOT / "backend" / "bee_backend.py").read_text()
    assert '{ id: "straighten", icon: "📐"' in flow and '{ id: "surface", icon: "🧷"' in flow
    assert 'n.tool === "surface") out.push({ key: "design"' in flow and 'call("place_surface"' in flow and "PL.solveUpTo(mode, g," in flow
    assert '{ id: "billboard", cat: "mockup"' in flow and '{ id: "straightenup", cat: "mockup"' in flow
    assert "n.tool === 'straighten'" in html and "n.tool === 'surface'" in html and 'if cmd == "place_surface":' in be
