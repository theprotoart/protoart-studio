"""Tools after a ✏️ PhotoCraft edit and on cut-outs: Enhance keeps a see-through picture see-through (it came out
on white), an edit saved in PhotoCraft becomes the picture in Tools (Enhance used the original), the Split view is
centred in its box (it sat at the left, half the box empty), and Split & save all's buttons stay in their panel."""
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app" / "renderer" / "app.js").read_text()


def _method(name):
    start = APP.index(f"    {name}(")
    return APP[start:APP.index("\n    },", start)].strip() + "\n}"


def test_enhance_keeps_see_through():
    e = (ROOT / "backend" / "engine.py").read_text()
    body = e[e.index("    def postprocess(self, args, force=False):"):]
    body = body[:body.index("\n    def ", 10)]
    assert "split_alpha(" in body and "put_alpha(out, alpha" in body
    assert 'Image.open(src["path"]).convert("RGB")' not in body


def _adopt(source, recs):
    js = ("const o = { tool: " + json.dumps({"source": source, "latest": {"id": 1}}) + ", status: '', "
          + _method("adoptEdits").replace("adoptEdits(", "adoptEdits: function(", 1) + " };\n"
          f"o.adoptEdits({json.dumps(recs)}); console.log(JSON.stringify({{s: o.tool.source, l: o.tool.latest}}));")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-600:]
    return json.loads(r.stdout)


def test_photocraft_edit_becomes_the_tools_picture():
    if not shutil.which("node"):
        return
    src = {"path": "/p/orig.png", "image_id": 1904, "width": 463, "height": 1024, "label": "Library image #1904"}
    edit = {"id": 1910, "path": "/p/orig_edited.png", "parent_id": 1904, "width": 463, "height": 1024,
            "settings": {"edited_from": "/p/orig.png"}}
    out = _adopt(src, [edit])
    assert out["s"]["image_id"] == 1910 and out["s"]["path"] == "/p/orig_edited.png" and out["l"] is None
    other = dict(edit, id=1911, parent_id=5, settings={"edited_from": "/p/else.png"})
    assert _adopt(src, [other])["s"]["image_id"] == 1904               # someone else's edit: Tools stays
    dropped = {"path": "/x/drop.png", "image_id": None, "width": 0, "height": 0, "label": "drop.png"}
    assert _adopt(dropped, [dict(edit, parent_id=None, settings={"edited_from": "/x/drop.png"})])["s"]["image_id"] == 1910
    assert "this.adoptEdits(r.imported)" in _method("async checkEdits")


def test_split_view_centred():
    css = (ROOT / "app" / "renderer" / "rack.css").read_text()
    rule = re.search(r"\.cmp-stage\.cmp-split \{([^}]*)\}", css).group(1)
    assert "display: flex" in rule and "width: 100%" in rule


def test_sheet_buttons_wrap():
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    i = html.index('@click="cutSplitSheet"')
    row = html[html.rindex("<div", 0, i):i]
    assert "wrap" in row


def test_library_tiles_show_the_whole_picture():
    """Full-length characters lost their head and feet in the Library's square tiles (object-fit: cover)."""
    css = (ROOT / "app" / "renderer" / "style.css").read_text()
    rule = re.search(r"\n\.gallery img \{([^}]*)\}", css).group(1)
    assert "object-fit: contain" in rule
