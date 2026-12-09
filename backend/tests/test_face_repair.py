"""🩹 Repair a damaged face with photos of the person: the recipe (Image to image), the Chain template (edit with the
photos → Face swap from the same photos → Restore faces → Enhance) and the Tools hand-off."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
FLOW = (ROOT / "app" / "renderer" / "flow.js").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()


def test_recipe_and_tools_button():
    assert 'id: "face_repair"' in APP and "flowFaceRepairFrom(tool.source && tool.source.path)" in HTML


def test_template_builds():
    if not shutil.which("node"):
        return
    js = ("globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n"
          "globalThis.EDIT_RECIPES = [{ id: 'face_repair', prompt: 'Restore this damaged photograph.' }];\n" + FLOW +
          "\nconst M = globalThis.FlowMixin.methods;"
          "\nconst me = { flow: { nodes: [], links: [], next: 1, msg: '', running: false, tplAdd: false }, flowUi: {}, models: [], isInstalled: () => true,"
          " ramBlocked: () => false, sortModels: (x) => x, flowCanDownload: () => false };"
          "\nfor (const k of Object.keys(M)) if (typeof M[k] === 'function') me[k] = M[k].bind(me);"
          "\nme.flowFaceRepairFrom('/p/damaged.jpg');"
          "\nconst ns = me.flow.nodes, id = (i) => ns[i].id;"
          "\nconsole.log(JSON.stringify({ types: ns.map((n) => n.type), first: ns[0].path, edit: [ns[3].recipe, ns[3].pics, ns[3].prompt.split('\\n').length],"
          " swap: [ns[4].swapModel, ns[4].facePics], links: me.flow.links.filter((l) => l.to === id(4)).map((l) => (l.port || 'in') + '<' + ns.findIndex((n) => n.id === l.from)) }));")
    p = subprocess.run(["node"], input=js, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-800:]
    out = json.loads(p.stdout)
    assert out["types"] == ["pic", "pic", "pic", "edit", "faceswap", "tool", "tool"] and out["first"] == "/p/damaged.jpg"
    assert out["edit"] == ["face_repair", 2, 2] and out["swap"] == ["hyperswap", 1]
    assert sorted(out["links"]) == ["f2<2", "face<1", "in<3"]
