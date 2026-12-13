"""📂 ComfyUI workflows for FLUX.2 Klein image to image, and SD ControlNets: bypassed (Ctrl+B) LoRAs and save nodes are
left out like ComfyUI does, Klein's zeroed negative stays empty, a resize to a longest side isn't listed as missing,
a Klein KSampler on an encoded picture opens as ✏️ Edit with words with a Klein model (never an SD 1.5 model that
shares words like “real”), a LoRA is matched only by words that say what it is (not “r128”), a ControlNet becomes
the step's 🦴 guide, and Depth Anything 3's Small / Base exports get the camera inputs they ask for."""
import json
import shutil
import subprocess
from pathlib import Path

import comfy_chain

ROOT = Path(__file__).resolve().parents[2]


def _node(i, t, wv, inputs=(), outputs=(), mode=0):
    return {"id": i, "type": t, "mode": mode, "widgets_values": wv,
            "inputs": [{"name": n, "link": l} for n, l in inputs], "outputs": [{"name": n, "links": ls} for n, ls in outputs]}


# the Klein image to image workflow: two LoRAs and the SaveImage bypassed, a resize to 1080, a zeroed negative
KLEIN = {"nodes": [
    _node(8, "UNETLoader", ["real-dream-klein9b-1-fp8.safetensors", "default"]),
    _node(17, "LoraLoaderModelOnly", ["klein_9B_Turbo_r128.safetensors", 0.39], [("model", 19)], mode=4),
    _node(18, "LoraLoaderModelOnly", ["klein_9B_Turbo_r128.safetensors", 1], [("model", 21)], mode=4),
    _node(13, "CLIPTextEncode", ["realistic face"]),
    _node(12, "ConditioningZeroOut", [], [("conditioning", 13)]),
    _node(19, "LoadImage", ["face.jpeg", "image"]),
    _node(20, "ImageScaleToMaxDimension", ["area", 1080], [("image", 23)]),
    _node(21, "VAEEncode", [], [("pixels", 24)]),
    _node(24, "KSampler", [7, "randomize", 4, 1, "euler", "beta", 0.3],
          [("model", 30), ("positive", 32), ("negative", 31), ("latent_image", 33)]),
    _node(25, "VAEDecode", [], [("samples", 34)]),
    _node(16, "PreviewImage", [], [("images", 36)]),
    _node(15, "SaveImage", ["x"], [("images", 38)], mode=4)],
    "links": [[13, 13, 0, 12, 0, "C"], [19, 8, 0, 17, 0, "M"], [21, 17, 0, 18, 0, "M"], [23, 19, 0, 20, 0, "I"],
              [24, 20, 0, 21, 0, "I"], [30, 18, 0, 24, 0, "M"], [31, 12, 0, 24, 2, "C"], [32, 13, 0, 24, 1, "C"],
              [33, 21, 0, 24, 3, "L"], [34, 24, 0, 25, 0, "L"], [36, 25, 0, 16, 0, "I"], [38, 25, 0, 15, 0, "I"]]}

SD_DEPTH = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "architecturerealmix_v11.safetensors"}},
    "2": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "control_v11f1p_sd15_depth_fp16.safetensors"}},
    "3": {"class_type": "LoadImage", "inputs": {"image": "depth.png"}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "modern house", "clip": ["1", 1]}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry", "clip": ["1", 1]}},
    "6": {"class_type": "ControlNetApplyAdvanced", "inputs": {"positive": ["4", 0], "negative": ["5", 0], "control_net": ["2", 0],
                                                              "image": ["3", 0], "strength": 0.9, "start_percent": 0, "end_percent": 1}},
    "7": {"class_type": "EmptyLatentImage", "inputs": {"width": 768, "height": 512, "batch_size": 1}},
    "8": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 20, "cfg": 7, "sampler_name": "euler", "scheduler": "normal",
                                               "denoise": 1, "model": ["1", 0], "positive": ["6", 0], "negative": ["6", 1],
                                               "latent_image": ["7", 0]}},
    "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
    "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0]}}}


def test_bypassed_nodes_zeroed_negative_and_resize():
    r = comfy_chain.to_chain(KLEIN)
    assert [s["type"] for s in r["steps"]] == ["pic", "redraw"], r
    st = r["steps"][1]
    assert st["loras"] == [] and st["negative_prompt"] == "" and st["prompt"] == "realistic face"
    assert st["model_name"] == "real-dream-klein9b-1-fp8.safetensors" and st["strength"] == 0.3
    assert r["skipped"] == []


def test_controlnet_becomes_the_guide():
    r = comfy_chain.to_chain(SD_DEPTH)
    pic, make = r["steps"]
    assert pic["type"] == "pic" and make["type"] == "make"
    assert (make["guide"], make["guide_type"], make["guide_scale"]) == (pic["id"], "depth", 0.9)
    assert make["negative_prompt"] == "blurry" and make["prompt"] == "modern house"


def test_da3_camera_inputs():
    import depth_models as d
    assert d.camera_input("extrinsics_in", ["b", "v", 4, 4], 504, 504).shape == (1, 1, 4, 4)
    k = d.camera_input("intrinsics_in", ["b", "v", 3, 3], 504, 378)
    assert k.shape == (1, 1, 3, 3) and k[0, 0, 0, 2] == 252 and k[0, 0, 1, 2] == 189 and k[0, 0, 2, 2] == 1


def test_klein_img2img_opens_as_redraw_with_a_klein_model():
    if not shutil.which("node"):
        return
    r = comfy_chain.to_chain(KLEIN)
    r["steps"][1]["loras"] = [{"name": "klein_9B_Turbo_r128", "weight": 1}]  # (as if it were switched on)
    expr = """(async () => {
      globalThis.call = async () => (%s);
      const M = globalThis.FlowMixin.methods, L = globalThis.FlowLogic;
      const models = [{id: "sd15real", label: "Evan Selfi 3 dreamlookai_realistic-vision-v3", family: "sd15", engine: "torch"},
                      {id: "flux2_klein9b_mlx_q4", label: "FLUX.2 Klein 9B · 4-bit", family: "flux2", engine: "mlx", klein: true}];
      const me = { flow: { nodes: [], links: [], next: 1, msg: "" }, form: { prompt: "", width: 512, height: 512, seed: -1, negative_prompt: "" },
                   models, loras: [{name: "Vikkie 12img 1200iter mod size 16 epic real-lora-r128", family: "flux2"}],
                   isInstalled: () => true, ramBlocked: () => false, sortModels: (x) => x, flowSave() {} };
      for (const k of ["flowAdd", "flowModels"]) me[k] = M[k].bind(me);
      const ok = await M.flowImportComfy.call(me, { text: "{}" });
      return { ok, nodes: me.flow.nodes.map((n) => [n.type, n.model, n.prompt, n.loras.length]), msg: me.flow.msg };
    })()""" % json.dumps(r)
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["ok"]
    assert got["nodes"][1] == ["redraw", "flux2_klein9b_mlx_q4", "realistic face", 0], got  # (Klein redraws a picture now)
    assert "Evan" not in got["msg"] and "Vikkie" not in got["msg"]


def test_chain_kept_in_its_picture(tmp_path=None):
    import tempfile
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    import chain_embed
    d = Path(tempfile.mkdtemp())
    p = d / "a.png"
    meta = PngInfo()
    meta.add_text("parameters", "a cat")
    Image.new("RGB", (8, 8), (10, 20, 30)).save(p, pnginfo=meta)
    chain = {"kind": "protoart_chain", "version": 1, "nodes": [{"id": "n1", "type": "make"}], "links": []}
    assert chain_embed.embed(str(p), chain)
    assert chain_embed.read(str(p)) == chain
    with Image.open(p) as im:
        assert im.info.get("parameters") == "a cat" and im.getpixel((0, 0)) == (10, 20, 30)
    j = d / "b.jpg"
    Image.new("RGB", (8, 8)).save(j)
    assert not chain_embed.embed(str(j), chain) and chain_embed.read(str(j)) is None
    assert not chain_embed.embed(str(p), {"kind": "other"})


def test_simple_view_and_next_steps():
    if not shutil.which("node"):
        return
    expr = """(() => {
      const M = globalThis.FlowMixin.methods;
      const me = { flow: { nodes: [], links: [], next: 1, msg: "", full: false, running: false }, flowUi: {}, models: [],
                   isInstalled: () => true, ramBlocked: () => false, sortModels: (x) => x };
      for (const k of ["flowAdd", "flowModels", "flowSave", "flowNext", "flowAddNext", "flowAdv"]) me[k] = M[k].bind(me);
      const a = me.flowAdd("make", {x: 0, y: 0}, false);
      const before = me.flowNext(a).map((x) => x.label);
      const b = me.flowAddNext(a, me.flowNext(a)[1]);
      const adv = [me.flowAdv(a)];
      a.loras = [{name: "x", weight: 1}]; adv.push(me.flowAdv(a));
      return { before, b: [b.type, b.tool], links: me.flow.links, after: me.flowNext(a).length, adv };
    })()"""
    got = _js_flow(expr)
    assert got["before"] == ["🙂 Face fix", "⬆ Upscale", "✏️ Edit with words"]
    assert got["b"] == ["tool", "enhance"] and got["links"] == [{"from": "n1", "to": "n2"}] and got["after"] == 0
    assert got["adv"] == [False, True]


def _js_flow(expr):
    js = "globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n" + \
         (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\nconsole.log(JSON.stringify({expr}));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout)


def test_dropped_workflows_are_not_saved_by_themselves():
    """A ComfyUI workflow or a chain file opened in Chain isn't kept in ⭐ My chains unless you press ⭐ Save as a
    preset… (flow.offer "save", its name ready)."""
    if not shutil.which("node"):
        return
    r = comfy_chain.to_chain(KLEIN)
    expr = """(async () => {
      const calls = [];
      globalThis.call = async (cmd, a) => { calls.push(cmd); return cmd === "chain_save" ? { name: a.name } : (%s); };
      const M = globalThis.FlowMixin.methods;
      const models = [{id: "flux2_klein9b_mlx_q4", label: "FLUX.2 Klein 9B · 4-bit", family: "flux2", engine: "mlx", klein: true}];
      const me = { flow: { nodes: [], links: [], next: 1, msg: "", offer: "" }, flowUi: { importName: "My_house_workflow.json" },
                   form: { prompt: "", width: 512, height: 512, seed: -1, negative_prompt: "" }, models, loras: [],
                   isInstalled: () => true, ramBlocked: () => false, sortModels: (x) => x, flowSave() {}, flowMineLoad: async () => {},
                   flowChainData: () => ({}) };
      for (const k of ["flowAdd", "flowModels", "flowSaveMine"]) me[k] = M[k].bind(me);
      await M.flowImportComfy.call(me, { text: "{}" });
      const first = { offer: me.flow.offer, name: me.flow.offerName, calls: calls.slice() };
      me.flowUi.importName = "chain.json";
      M.flowImportText.call(me, JSON.stringify({ kind: "protoart_chain", name: "Night look", nodes: [{ id: "n1", type: "make" }], links: [] }));
      const second = { offer: me.flow.offer, name: me.flow.offerName };
      me.flowUi.saveName = "Night look";
      await me.flowSaveMine("Night look");
      return { first, second, after: me.flow.offer, calls };
    })()""" % json.dumps(r)
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["first"]["offer"] == "save" and got["first"]["name"] == "My house workflow"
    assert "chain_save" not in got["first"]["calls"]
    assert got["second"] == {"offer": "save", "name": "Night look"}
    assert got["after"] == "" and got["calls"].count("chain_save") == 1  # saved only when asked
