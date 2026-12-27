"""🧩 A 9B-only recipe LoRA (🧬 Smart character swap, 👤 Replace character) runs on your own Klein 9B file, not the
built-in Klein 9B (a client's custom Klein 9B was swapped out), in Image to image and in Chain."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app/renderer/app.js").read_text()
FLOW = (ROOT / "app/renderer/flow.js").read_text()


def _method(src, name):
    i = src.index("    " + name + "(")
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i:k + 1].strip()
    raise AssertionError(name)


def _run(js):
    node = shutil.which("node")
    if not node:
        return None
    return json.loads(subprocess.run([node, "-e", js], capture_output=True, text=True, check=True).stdout)


def test_image_to_image_keeps_your_klein_9b():
    assert "edit_model: this.recipeKleinModel(r, file)" in APP
    assert 'this.recipeIs9b(r, file) ? "flux2_klein9b_mlx_q4"' not in APP.replace(_method(APP, "recipeKleinModel"), "")
    js = """
const o = {
  %s, %s,
  edit: "", own: [{id: "my9", klein: "9b"}, {id: "my4", klein: "4b"}],
  editModelId() { return this.edit; },
  editModelsOwnKlein() { return this.own; },
  kleinSize(id) { const m = this.own.find((x) => x.id === id); return id === "flux2_klein9b_mlx_q4" ? "9b" : (m && m.klein) || "4b"; },
};
const r = {files: {"9b": {name: "smart"}}}, f = r.files["9b"];
const out = [];
for (const e of ["my9", "my4", "flux2_klein_mlx_q4"]) { o.edit = e; out.push(o.recipeKleinModel(r, f)); }
console.log(JSON.stringify(out));
""" % (_method(APP, "recipeIs9b"), _method(APP, "recipeKleinModel"))
    got = _run(js)
    if got is not None:
        assert got == ["my9", "flux2_klein9b_mlx_q4", "flux2_klein9b_mlx_q4"]


def test_chain_keeps_your_klein_9b():
    js = """
const o = {
  %s, %s, %s, %s,
  models: [{id: "flux2_klein9b_mlx_q4"}, {id: "my9"}, {id: "my4"}],
  own: [{id: "my9", klein: "9b"}, {id: "my4", klein: "4b"}],
  editModelsOwnKlein() { return this.own; },
  kleinSize(id) { const m = this.own.find((x) => x.id === id); return id === "flux2_klein9b_mlx_q4" ? "9b" : (m && m.klein) || "4b"; },
  rec: {files: {"9b": {name: "smart"}}},
  flowRecipe(n) { return this.rec; },
  flowKrea() { return false; },
};
const out = [];
for (const id of ["my9", "my4"]) { const n = {model: id}; out.push(o.flowRecipeModel(n, {id}).id); }
console.log(JSON.stringify(out));
""" % (_method(FLOW, "flowRecipeFile"), _method(FLOW, "flowRecipeOn"), _method(FLOW, "flowRecipeModel"), _method(FLOW, "flowOwnKlein9"))
    got = _run(js)
    if got is not None:
        assert got == ["my9", "flux2_klein9b_mlx_q4"]
    assert "this.flowOwnKlein9(m.id)" in _method(FLOW, "flowPreferred")
