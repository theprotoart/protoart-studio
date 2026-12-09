"""📌 Saved depth maps (Chain): kept small and grey as "<name>_depth.png", listed newest first, deleted by name;
the Hidden picture / Threshold sliders say what each end does; Replace subject / Copy pose templates."""
from pathlib import Path

import paths

ROOT = Path(__file__).resolve().parents[2]


def test_save_list_delete(tmp_path, monkeypatch):
    from PIL import Image
    import depth_library
    monkeypatch.setattr(paths, "HOME", tmp_path)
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
