"""📚 Change outfit (and the other recipes with picture boxes): each box can take a picture from the Library, not
only a file from Finder: the person, a top, trousers, shoes, an accessory or a whole outfit."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()


def _method(name):
    start = APP.index(f"    {name}(")
    body = APP[start:APP.index("\n    },", start)].strip() + "\n}"
    return body.replace(f"{name}(", f"{name}: function(", 1).replace("async ", "", 1) if body.startswith("async") \
        else body.replace(f"{name}(", f"{name}: function(", 1)


def test_picking_fills_the_box():
    if not shutil.which("node"):
        return
    names = ("openLibPicker", "libPickerChoose", "tfFromLibrary", "personFromLibrary", "tfSlotLabel")
    js = ("const o = { form: {tf: {pics: {top: '/a.png'}}, init_image: null}, libPicker: {open: false, rows: [], text: '', more: false, onPick: null, title: ''},"
          " libPickerQuery() { this.queried = true; },\n" + ",\n".join(_method(n) for n in names) + " };\n"
          "o.tfFromLibrary({id: 'bottom', label: 'Trousers or skirt (optional)'});\n"
          "const t1 = o.libPicker.open && o.queried && o.libPicker.title;\n"
          "o.libPickerChoose({id: 7, path: '/lib/pants.png'});\n"
          "o.personFromLibrary(); o.libPickerChoose({id: 8, path: '/lib/her.png'});\n"
          "console.log(JSON.stringify({t1, pics: o.form.tf.pics, init: o.form.init_image, open: o.libPicker.open}));")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads(r.stdout)
    assert out["t1"] and "Trousers" in out["t1"]
    assert out["pics"] == {"top": "/a.png", "bottom": "/lib/pants.png"} and out["init"] == "/lib/her.png" and not out["open"]


def test_every_box_has_the_button_and_the_window_exists():
    assert '@click.stop="tfFromLibrary(sl)"' in HTML and '@click.stop="personFromLibrary()"' in HTML
    assert 'v-if="libPicker.open"' in HTML and "libPickerChoose(r)" in HTML
    assert 'call("library_query"' in APP[APP.index("    async libPickerQuery("):]


def test_tiles_have_their_own_height():
    """The picker's tiles overlapped (a square tile in a grid squeezed into the window: its rows shrank under it)."""
    import re
    css = (ROOT / "app" / "renderer" / "style.css").read_text()
    grid = re.search(r"\n\.lib-picker-grid \{([^}]*)\}", css).group(1)
    assert "grid-auto-rows: 132px" in grid and "align-content: start" in grid and "flex: 1 1 auto" in grid
    fig = re.search(r"\n\.lib-picker-grid figure \{([^}]*)\}", css).group(1)
    assert "aspect-ratio" not in fig and "height: 132px" in fig
    smoke = (ROOT / "packaging" / "ui_smoke" / "smoke.js").read_text()
    assert "tiles overlap" in smoke


def test_deselect_the_picked_look():
    """▶ Run every look: a ✕ Deselect button un-picks the look (clicking the tile again did, but nothing said so)."""
    i = HTML.index("lookBatch.which = 'star'")
    row = HTML[i:HTML.index("</div>", i)]
    assert 'v-if="form.edit_recipe && editRecipe()"' in row and '@click="pickEditRecipe(form.edit_recipe)"' in row and "Deselect" in row
