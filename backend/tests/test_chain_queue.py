"""⏳ Chain's queue: each queued chain lists its steps (what each does, its model, its words, its LoRAs) and its
models, can move up or down, and can be cancelled on its own."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_queued_chain_steps_models_and_order():
    if not shutil.which("node"):
        return
    expr = """(() => {
      const M = globalThis.FlowMixin.methods;
      const me = { flow: { nodes: [], links: [], next: 1, running: true, pending: [] }, flowUi: {}, form: { swap: {} }, sortModels: (x) => x,
                   isInstalled: () => true, ramBlocked: () => false, flowCanDownload: () => false, editorName: () => "PhotoCraft",
                   models: [{ id: "k9", label: "FLUX.2 Klein 9B · 4-bit · ⚡ fast engine", family: "flux2", engine: "mlx" }],
                   swapModels: [{ id: "hyperswap", label: "★ HyperSwap 1c" }] };
      for (const k of Object.keys(M)) if (typeof M[k] === "function") me[k] = M[k].bind(me);
      me.flowSave = () => {};
      const pic = me.flowAdd("pic", { x: 0, y: 0 }, false); pic.path = "/a/b/me.jpg";
      const ed = me.flowAdd("edit", { x: 400, y: 0 }, false); ed.model = "k9"; ed.prompt = "make it night"; ed.loras = [{ name: "night.safetensors", weight: 0.8 }];
      const fs = me.flowAdd("faceswap", { x: 800, y: 0 }, false);
      me.flow.links.push({ from: pic.id, to: ed.id }, { from: ed.id, to: fs.id }, { from: pic.id, to: fs.id, port: "face" });
      me.flowQueueAdd(); ed.prompt = "make it rain"; me.flowQueueAdd();
      const q = me.flow.pending[0];
      const steps = me.flowQueueSteps(q), models = me.flowQueueModels(q);
      me.flowQueueMove(1, -1); const moved = me.flow.pending[0].label;
      me.flowQueueRemove(0);
      return { steps, models, moved, left: me.flow.pending.map((x) => x.label) };
    })()"""
    js = "globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n" + \
         (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\nconsole.log(JSON.stringify({expr}));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    out = json.loads(p.stdout)
    st = out["steps"]
    assert st[0]["title"].startswith("🖼") and st[0]["pic"] == "me.jpg"
    assert st[1]["model"] == "FLUX.2 Klein 9B" and st[1]["words"] == "make it night" and st[1]["loras"] == ["night 0.8"]
    assert st[2]["model"] == "HyperSwap 1c"
    assert out["models"] == ["FLUX.2 Klein 9B", "HyperSwap 1c"]
    assert "rain" in out["moved"] and len(out["left"]) == 1 and "night" in out["left"][0]


if __name__ == "__main__":
    test_queued_chain_steps_models_and_order()
    print("ok")
