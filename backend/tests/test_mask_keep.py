"""🛡 Keep what I paint / a Select set to Keep it: the painted area is turned round, so the edit changes everything
except it (asked for after Spectral Graft's examples: hair that must not change)."""
import base64
import io
import os
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def _url(im):
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def test_keep_turns_the_mask_round():
    import tempfile
    tmp_path = Path(tempfile.mkdtemp())
    import bee_backend
    import detailer
    pic = tmp_path / "p.png"; Image.new("RGB", (64, 64), "grey").save(pic)
    m = Image.new("RGBA", (64, 64), (0, 0, 0, 0)); m.paste((255, 255, 255, 255), (0, 0, 32, 64))  # left half painted
    a = {"init_image": str(pic), "mask": _url(m), "mask_keep": True}
    bee_backend.keep_mask(a)
    out = detailer.decode_mask(a["mask"], (64, 64))
    assert out.getpixel((10, 30)) == 0 and out.getpixel((50, 30)) == 255 and a["mask_kept"]
    b = {"init_image": str(pic), "mask": _url(m)}  # (off: untouched)
    bee_backend.keep_mask(b)
    assert "mask_kept" not in b


def test_wired_up():
    app = (ROOT / "app" / "renderer" / "app.js").read_text(); html = (ROOT / "app" / "renderer" / "index.html").read_text()
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text(); be = (ROOT / "backend" / "bee_backend.py").read_text()
    assert "🛡 Keep what I paint" in html and "this.mask.keep ? { mask_keep: true }" in app
    assert "🛡 Keep it" in html and "src && src.keep ? { mask_keep: true }" in flow and "keep: !!n.keep" in flow
    assert "    keep_mask(a)" in be and '"kept_painted": bool(args.get("mask_kept"))' in (ROOT / "backend" / "engine.py").read_text()


def test_library_picker_over_3d_mockup():
    html = (ROOT / "app" / "renderer" / "index.html").read_text(); css = (ROOT / "app" / "renderer" / "style.css").read_text()
    assert "gm3.open || d3.open}" in html and ".modal.top.lib-pick-back.lib-over { z-index: 950; }" in css


def test_chain_mockup_and_angle_steps():
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text(); m3 = (ROOT / "app" / "renderer" / "mockup3d.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert '{ id: "mockup3d", icon: "🧥"' in flow and '{ id: "angle", icon: "📷"' in flow and '"Mockups, angles & perspective", tools: ["mockup3d", "angle", "surface", "straighten"]' in flow
    for t in ("mockup3dtee", "mockup3dpattern", "angles", "anglemockup"):
        assert f'{{ id: "{t}", cat: "mockup"' in flow
    assert "async gm3Render(path, o = {})" in m3 and "this.gm3Render(path," in flow and "camPrompt(az, el, zoom, said" in flow
    assert "n.tool === 'mockup3d'" in html and "n.tool === 'angle'" in html


def test_brushes_register():
    c = (ROOT / "app" / "renderer" / "compose_tool.js").read_text(); a = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "rgba(${col},0.85)" in c and "step = Math.max(1, r * 0.3)" in c
    i = a.index("    maskDown(e) {"); j = a.index("    maskMove(e) {")
    assert "e.target.setPointerCapture" not in a[i:j] and "this.maskCapture(e);" in a[i:j]
