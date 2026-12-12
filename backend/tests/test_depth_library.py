"""📌 Saved depth maps (Chain): kept small and grey as "<name>_depth.png", listed newest first, deleted by name;
the Hidden picture / Threshold sliders say what each end does; Replace subject / Copy pose templates."""
from pathlib import Path

import paths

ROOT = Path(__file__).resolve().parents[2]


def test_save_list_delete():
    import tempfile
    from PIL import Image
    import depth_library
    old = paths.HOME
    tmp_path = Path(tempfile.mkdtemp())
    paths.HOME = tmp_path
    try:
        _check(tmp_path, depth_library, Image)
    finally:
        paths.HOME = old


def _check(tmp_path, depth_library, Image):
    src = tmp_path / "x.png"
    Image.new("RGB", (2000, 1000), (90, 90, 90)).save(src)
    r = depth_library.save(str(src), "Living room / two people!")
    assert r["name"] == "Living room  two people".replace("  ", " ") and r["width"] == 768 and r["height"] == 384
    assert Path(r["path"]).name.endswith("_depth.png")
    with Image.open(r["path"]) as im:
        assert im.mode == "L"
    r2 = depth_library.save(str(src), "Living room / two people!")
    assert r2["name"].endswith(" 2")
    names = [m["name"] for m in depth_library.listing()]
    assert set(names) == {r["name"], r2["name"]}
    assert depth_library.delete(r["name"]) and not depth_library.delete("../x")
    assert [m["name"] for m in depth_library.listing()] == [r2["name"]]


def test_ui_wired():
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert "flowDepthPickOpen(n)" in html and "flowDepthSave(n)" in html and "async flowDepthSave(n)" in flow
    assert "more hidden · looks like a normal scene" in html and "only the darkest parts" in html and "illusion-picks" in html
    assert 'id: "replacesubject"' in flow and 'id: "copypose"' in flow


def test_wider_ranges():
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert 'min="0.3" max="2.5" step="0.05" :value="illusionStrength()"' in html and "v >= 0.3 && v <= 2.5" in app
    assert 'min="1" max="254" step="1" :value="shp.thr || 128"' in html
    assert 'min="-10" max="10" step="0.05" v-model.number="l.weight" @change="vidSave()"' in html
    assert 'min="0" max="2.5" step="0.05" v-model.number="n.guideScale"' in html


def test_save_from_drawn_picture_and_editor():
    import base64
    import io
    import tempfile
    from PIL import Image
    import depth_library
    old = paths.HOME
    paths.HOME = Path(tempfile.mkdtemp())
    try:
        buf = io.BytesIO()
        Image.new("L", (1000, 500), 128).save(buf, "PNG")
        r = depth_library.save(None, "adjusted", "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
        assert r["width"] == 768 and r["height"] == 384 and Path(r["path"]).name == "adjusted_depth.png"
        assert depth_library.folder_path().endswith("depthmaps")
    finally:
        paths.HOME = old
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert "flowDepthImport" in html and "flowDepthEditSave" in html and 'ref="depthEdit"' in html
    assert "n.override" in flow and "📌 your adjusted map" in flow
    assert "Adjust &amp; save to the depth map library" in html
    assert ':checked="+form.swap.expression > 0"' in html
