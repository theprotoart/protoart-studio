"""◐ Paint's preview (Mac video: the picture jumped between two sizes as a slider moved; "use my scroll wheel to zoom
in"; "click outside of that window to close"): shown at one size whatever its resolution, scroll-wheel zoom at the
pointer with drag to move and double-click to fit, and a click outside the window closes it."""
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def test_preview_keeps_one_size_and_zooms():
    tool = (R / "paint_tool.js").read_text()
    html = (R / "index.html").read_text()
    assert "p.disp = { w: Math.round(out.width * fit), h: Math.round(out.height * fit) }" in tool
    assert ':style="paintView()"' in html and '@wheel.prevent="paintWheel($event)"' in html and '@dblclick="paintZoomReset()"' in html
    assert "Math.min(8, z0 * Math.exp(-e.deltaY * 0.0015))" in tool


def test_click_outside_closes():
    html = (R / "index.html").read_text()
    assert '@pointerdown.self="paintOutside = true"' in html and "paintOutside && !paint.saving && paintClose()" in html
