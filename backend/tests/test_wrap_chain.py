"""🌀 Wrap onto shape (Chain step `wrap` and Image to image → 🛹 Mockup's 🌀 Wrap): a design input, Mockup's placement
with the wrap settings, the template, and the page's controls."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "app" / "renderer"


def _js(expr):
    js = "globalThis.window = undefined;\n" + (R / "flow.js").read_text() + \
         f"\nconst L = globalThis.FlowLogic;\nconsole.log(JSON.stringify({expr}));"
    r = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_the_wrap_step_takes_a_design_and_sends_mockups_settings():
    if not shutil.which("node"):
        return
    got = _js('{ports: L.ports({type: "wrap"}).map((p) => p.key), need: L.need({id: 1, type: "wrap"}, [{from: 0, to: 1}], null, {}),'
              ' place: L.wrapPlace({type: "wrap"}), flat: L.wrapPlace({type: "wrap", wrapMap: "off"}),'
              ' clamp: L.wrapPlace({type: "wrap", wrapX: 9, wrapScale: -1}), depth: L.wrapPlace({type: "wrap", wrapMap: "depth"}).wrap_map}')
    assert got["ports"] == ["in", "design"]
    assert "design" in got["need"]  # nothing cabled into its design yet
    p = got["place"]
    assert p["wrap_map"] == "light" and p["wrap_x"] == 0.6 and p["blend"] == "multiply" and p["turn"] == 0 and p["fit"] == "fit"
    assert "wrap_x" not in got["flat"]
    assert got["clamp"]["wrap_x"] == 2 and got["clamp"]["scale"] == 0.1
    assert got["depth"] == "depth"


def test_its_template_and_the_pages_controls():
    flow = (R / "flow.js").read_text()
    assert 'id: "wrapshirt"' in flow and '[1, 3, "design"]' in flow
    assert 'design: from("design")' in flow and 'call("mockup_save", { product: path, design: design || "", place, area: mask || null })' in flow
    html = (R / "index.html").read_text()
    assert "n.type === 'wrap'" in html and "mockWrap(o[0])" in html and "mock-paint" in html
    assert "'combine', 'mockup', 'recolor'].includes(form.i2i_mode)" in html  # 🖌 the print area is painted on the picture
    mock = (R / "mockup.js").read_text()
    assert "mockArea()" in mock and 'runJob("mockup_depth"' in mock and "wrap_map: m.wrap" in mock
    assert "fillGrow" in html and "fill_grow: this.fillGrow" in (R / "app.js").read_text()
