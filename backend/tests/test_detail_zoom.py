"""🔍 The big picture viewer (a picture opened from Create or the Library) zooms with the mouse wheel around the
pointer, drags to look around when zoomed, has the − / % / + / Fit / 1:1 pill like Tools, and starts at Fit for
each picture."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_viewer_zooms():
    h = (ROOT / "app" / "renderer" / "index.html").read_text()
    i = h.index('<div class="detail-img')
    block = h[i:h.index("</div>", h.index("nsfw-reveal", i))]
    assert "@wheel=\"zoomWheel('detail', $event)\"" in block and "zoomPanDown('detail', $event)" in block
    assert ":style=\"zoomStyle('detail')\"" in block and "zoomReset('detail')" in block and "zoomOneToOne('detail')" in block
    a = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert 'detail: ".detail-img"' in a and "detail: { z: 1, x: 0, y: 0 }" in a
    w = a[a.index("    zoomWheel(k, e) {"):]
    w = w[:w.index("\n    },")]
    assert 'k === "detail"' in w  # a plain mouse wheel zooms there (nothing to scroll)
    assert 'if (k === "detail") return true;' in a  # drag moves the zoomed picture
    watch = a[a.index("    detail(d) {"):]
    assert 'this.zoomReset("detail")' in watch[:watch.index("\n    },")]
