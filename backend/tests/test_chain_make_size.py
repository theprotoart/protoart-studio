"""📐 Chain: a Make step has its own shape and size (or Create's), sent to the job and part of what its picture
depends on."""
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "app" / "renderer"


def _app_method(name):
    src = (R / "app.js").read_text()
    m = re.search(r"^    " + name + r"\(.*?^    \},\n", src, re.S | re.M)
    return m.group(0)


def test_make_step_size():
    if not shutil.which("node"):
        return
    js = ("globalThis.window = undefined;\n" + (R / "flow.js").read_text() + "\nconst M = globalThis.FlowMixin.methods;\n"
          "const A = {" + _app_method("sizeShapes") + _app_method("sizeForShape") + "};\n"
          """const vm = { models: [{id: "k", family: "flux2"}, {id: "s", family: "sd15"}], flowSave() {}, sizePresets: [],
                     sizeShapes: A.sizeShapes.call({}) };
          vm.sizeForShape = A.sizeForShape.bind(vm);
          for (const k of ["flowMakeSize", "flowMakeSizeSet", "flowMakeSizeTurn", "flowMakeSizeCustom", "FLOW_MAKE_SIDES"]) vm[k] = M[k].bind(vm);
          const n = {model: "k", size: null}, out = [vm.flowMakeSize(n)];
          vm.flowMakeSizeSet(n, "2:3"); out.push(vm.flowMakeSize(n));
          vm.flowMakeSizeSet(n, "2:3", 1280); out.push(vm.flowMakeSize(n));
          vm.flowMakeSizeTurn(n); out.push([n.size, vm.flowMakeSize(n)]);
          out.push(vm.flowMakeSize({model: "s", size: {shape: "1:1", side: 1024}}));
          vm.flowMakeSizeSet(n, ""); out.push(n.size);
          vm.flowMakeSizeSet(n, "2:3"); vm.flowMakeSizeSet(n, "custom"); const fromShape = {...n.size};
          vm.flowMakeSizeCustom(n, "w", 1000); vm.flowMakeSizeCustom(n, "h", 1500); const typed = vm.flowMakeSize(n);
          vm.flowMakeSizeTurn(n); out.push([fromShape, typed, vm.flowMakeSize(n), vm.flowMakeSize({size: {shape: "custom", w: 99999, h: 10}})]);
          console.log(JSON.stringify(out));""")
    r = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    o = json.loads(r.stdout)
    assert o[0] is None
    w, h = o[1]["w"], o[1]["h"]
    assert w < h and abs(w / h - 2 / 3) < 0.04 and w % 16 == 0 and h % 16 == 0 and 0.85 < (w * h) ** 0.5 / 1024 < 1.15
    assert (o[2]["w"] * o[2]["h"]) ** 0.5 > (w * h) ** 0.5 * 1.15
    assert o[3][0]["shape"] == "3:2" and o[3][1]["w"] > o[3][1]["h"]
    assert o[4]["w"] == o[4]["h"] and o[4]["w"] <= 704            # SD 1.5 sizes stay near what it was trained on
    assert o[5] is None
    fs, typed, turned, wild = o[6]
    assert fs["shape"] == "custom" and fs["w"] == w and fs["h"] == h          # ✏️ starts from the size it was on
    assert typed == {"w": 1008, "h": 1504, "custom": True} and turned["w"] == 1504 and turned["h"] == 1008
    assert wild["w"] == 4096 and wild["h"] == 256


def test_wired():
    flow, html = (R / "flow.js").read_text(), (R / "index.html").read_text()
    assert "if (own) { args.width = own.w; args.height = own.h; args.use_init_size = false;" in flow
    assert "(this.flowMakeSize && this.flowMakeSize(n)) ? [this.flowMakeSize(n).w, this.flowMakeSize(n).h] : [f.width, f.height]" in flow
    assert 'v-if="n.type === \'make\'" class="fn-scale fn-size"' in html and "Create's size ({{ form.width }}" in html and '<option value="custom">' in html
