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
