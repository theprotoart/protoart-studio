"""🎨 Styles phase 3: 35 more of our own (photo kinds, Art, Design, illustration and pixel art), each with a sentence
form for Z-Image / FLUX / Klein / MiniMax and a short tag form with a negative for SD; the Art and Design tabs."""
import json
import shutil
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def _load():
    js = ("global.window = {};" f"require({json.dumps(str(R / 'zimage_styles.js'))});"
          f"require({json.dumps(str(R / 'style_tags.js'))});"
          "console.log(JSON.stringify({z: window.Z_STYLES, t: window.STYLE_TAGS}));")
    return json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)


def test_new_styles_and_tags():
    if not shutil.which("node"):
        return
    d = _load()
    z, t = d["z"], d["t"]
    assert len(z) == 184
    ids = [s["cat"] + "/" + s["name"] for s in z]
    assert len(set(ids)) == len(ids)
    assert sum(s["cat"] == "Art" for s in z) == 12 and sum(s["cat"] == "Design" for s in z) == 10
    for s in z:
        assert s["cat"] + "/" + s["name"] in t, s["name"]
    for s in z[149:]:  # ours: short enough for the sentence models, no "YOUR CONTEXT" frame, a tag form that fits SD
        assert s["pre"].endswith(" ") and not s["post"].startswith((".", " ")), s["name"]
        assert len(s["pre"]) + len(s["post"]) < 420, s["name"]
        tags, neg = t[s["cat"] + "/" + s["name"]]
        assert 3 <= len(tags.split(",")) <= 9 and neg, s["name"]


def test_tabs_and_popular():
    html = (R / "index.html").read_text()
    app = (R / "app.js").read_text()
    assert "'Art', 'Design', 'Wild', 'Effects', 'Library']" in html and "one of 184" in html
    for sid in ("Art/Oil Painting", "Design/Clay Figure", "Design/Flat Vector"):
        assert f'"{sid}"' in app[app.index("const STYLE_POPULAR"):app.index("];", app.index("const STYLE_POPULAR"))]


if __name__ == "__main__":
    test_new_styles_and_tags()
    test_tabs_and_popular()
    print("ok")
