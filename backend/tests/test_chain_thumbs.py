"""🖼 Chain's step pictures: the Library's thumbnails by path (not the full-size files)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import library  # noqa: E402


def test_ids_for_paths():
    d = Path(tempfile.mkdtemp())
    lib = library.Library(d / "lib.sqlite")
    a = lib.add_image(str(d / "a.png"), {"prompt": "a"})
    b = lib.add_image(str(d / "b.png"), {"prompt": "b"})
    ia, ib = (x["id"] if isinstance(x, dict) else x for x in (a, b))
    got = lib.ids_for_paths([str(d / "a.png"), str(d / "b.png"), str(d / "none.png"), ""])
    assert got == {str(d / "a.png"): ia, str(d / "b.png"): ib}
    assert lib.ids_for_paths([]) == {}


def test_wired():
    root = Path(__file__).resolve().parents[2]
    assert 'cmd == "thumbs_for_paths"' in (root / "backend" / "bee_backend.py").read_text()
    html = (root / "app" / "renderer" / "index.html").read_text()
    assert 'flowPic(n.result)' in html and 'flowPic(n.path)' in html
    js = (root / "app" / "renderer" / "app.js").read_text()
    assert "small ? 20000 : 1500" in js
