"""🔗 Chain tab (flow.js): steps connected with cables. The chain knows what each model can do ("some models can only
edit and some can only generate"): MOSS-Image only makes new pictures, FLUX.2 Klein / FLUX 3 Klein / MiniMax-H3 edit
with words, SD 1.5 / SDXL / Z-Image / ERNIE / FLUX can start from a picture. Cables: a Make step has no In, each In
takes one cable, an Out can feed several steps (branches), no loops. Steps run each after the one feeding it."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _js(expr):
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\nconst L = globalThis.FlowLogic;\nconsole.log(JSON.stringify({expr}));"
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


MODELS = {
    "moss": {"id": "moss_image", "family": "moss", "engine": "mlx", "label": "MOSS-Image"},
    "klein": {"id": "flux2_klein_mlx_q4", "family": "flux2", "engine": "mlx", "label": "FLUX.2 Klein"},
    "h3": {"id": "h3_image", "family": "h3", "engine": "h3", "label": "MiniMax-H3"},
    "zit": {"id": "zimage_turbo_mlx", "family": "zimage", "engine": "mlx", "label": "Z-Image Turbo"},
    "sdxl": {"id": "file:juggernaut", "family": "sdxl", "engine": "torch", "label": "Juggernaut"},
    "inpaint": {"id": "sd15_inpaint", "family": "sd15", "engine": "torch", "inpaint": True, "label": "SD 1.5 Inpainting"},
}


def test_each_model_only_where_it_fits():
    if not shutil.which("node"):
        return
    caps = _js("Object.fromEntries(Object.entries(%s).map(([k, m]) => [k, L.caps(m)]))" % json.dumps(MODELS))
    assert caps["moss"] == {"make": True, "redraw": False, "edit": False}
    assert caps["klein"] == {"make": True, "redraw": False, "edit": True}
    assert caps["h3"] == {"make": True, "redraw": False, "edit": True}
    assert caps["zit"] == {"make": True, "redraw": True, "edit": False}
    assert caps["sdxl"] == {"make": True, "redraw": True, "edit": False}
    assert caps["inpaint"] == {"make": False, "redraw": False, "edit": False}
    why = _js("[L.cantWhy(%s, 'redraw'), L.cantWhy(%s, 'redraw'), L.cantWhy(%s, 'edit'), L.cantWhy(%s, 'edit')]"
              % (json.dumps(MODELS["moss"]), json.dumps(MODELS["klein"]), json.dumps(MODELS["zit"]), json.dumps(MODELS["h3"])))
    assert "only makes new pictures" in why[0] and "Make step" in why[0]
    assert "Edit with words step" in why[1]
    assert "Redraw step" in why[2]
    assert why[3] is None


def test_cables_and_order():
    if not shutil.which("node"):
        return
    nodes = [{"id": "a", "type": "make"}, {"id": "b", "type": "redraw"}, {"id": "c", "type": "edit"},
             {"id": "d", "type": "tool"}, {"id": "e", "type": "tool"}]
    links = [{"from": "a", "to": "b"}, {"from": "b", "to": "c"}, {"from": "b", "to": "d"}]  # b branches to c and d
    got = _js("[L.canLink(N, K, 'b', 'a'), L.canLink(N, K, 'a', 'c'), L.canLink(N, K, 'c', 'b'), L.canLink(N, K, 'c', 'e'),"
              " L.canLink(N, K, 'e', 'e'), L.order(N.slice().reverse(), K).map((n) => n.id)]"
              .replace("N", json.dumps(nodes)).replace("K", json.dumps(links)))
    assert "no In" in got[0]  # Make makes from words: nothing goes into it
    assert "already has a picture" in got[1]
    assert "already has a picture" in got[2] or "loop" in got[2]
    assert got[3] is None  # a branch off the edit step is fine
    assert got[4]
    order = got[5]
    assert order.index("a") < order.index("b") < order.index("c") and order.index("b") < order.index("d")
    loop = _js("L.canLink(%s, %s, 'c', 'b')" % (json.dumps(nodes), json.dumps([{"from": "a", "to": "b"}, {"from": "b", "to": "c"}])))
    assert "already" in loop  # b's In is taken
    loop2 = _js("L.canLink(%s, %s, 'c', 'a2')" % (json.dumps(nodes + [{"id": "a2", "type": "redraw"}]),
                                                 json.dumps([{"from": "a2", "to": "b"}, {"from": "b", "to": "c"}])))
    assert "loop" in loop2


def test_open_a_saved_chain_and_reuse_unchanged_steps():
    """⤓ Save / 📂 Open: a chain file with an unknown step type, a cable to nowhere and a loop opens without them.
    ♻ a step's signature changes when its settings or the picture coming in change (so only those are made again)."""
    if not shutil.which("node"):
        return
    chain = {"kind": "protoart_chain", "version": 1,
             "nodes": [{"id": "n1", "type": "make", "x": 10, "y": 10}, {"id": "n2", "type": "redraw", "x": 300, "y": 10},
                       {"id": "n7", "type": "edit"}, {"id": "bad", "type": "rocket"}],
             "links": [{"from": "n1", "to": "n2"}, {"from": "n2", "to": "n7"}, {"from": "n7", "to": "n2"}, {"from": "n2", "to": "ghost"}]}
    expr = """(() => {
      const M = globalThis.FlowMixin.methods, f = { nodes: [], links: [], next: 1, msg: "" };
      const me = { flow: f, flowSave() {}, post: { enh: {}, film: {}, cut: {} }, tup: {}, faceArgs: () => ({}),
                   form: { prompt: "a fox", width: 1024, height: 1024, seed: 5, negative_prompt: "", loras: [] } };
      const ok = M.flowImportText.call(me, %s);
      const bad = M.flowImportText.call({ ...me, flow: { msg: "" } }, "{}");
      const n2 = f.nodes.find((n) => n.id === "n2");
      const a = M.flowSig.call(me, n2, "in1"), b = M.flowSig.call(me, n2, "in1"), c = M.flowSig.call(me, n2, "in2");
      n2.strength = 0.6; const d = M.flowSig.call(me, n2, "in1");
      const mk = f.nodes.find((n) => n.id === "n1"), s1 = M.flowSig.call(me, mk, "");
      me.form.prompt = "a wolf"; const s2 = M.flowSig.call(me, mk, "");
      return { ok, bad, ids: f.nodes.map((n) => n.id), links: f.links, next: f.next, same: a === b, input: a !== c, strength: a !== d, prompt: s1 !== s2 };
    })()""" % json.dumps(json.dumps(chain))
    r = _js(expr)
    assert r["ok"] and not r["bad"]
    assert r["ids"] == ["n1", "n2", "n7"]  # the unknown step type is left out
    assert r["links"] == [{"from": "n1", "to": "n2"}, {"from": "n2", "to": "n7"}]  # no loop, no cable to nowhere
    assert r["next"] == 8
    assert r["same"] and r["input"] and r["strength"] and r["prompt"]


def test_comfy_workflow_becomes_steps():
    """📂 Open a ComfyUI workflow in Chain: the steps the backend read (comfy_chain) are laid out, cabled, given the
    closest model of yours that can do them, and the first Make's size / seed / negative go into Create."""
    if not shutil.which("node"):
        return
    import comfy_chain
    import tests.test_comfy_chain as T
    r = comfy_chain.to_chain(T.API)
    expr = """(async () => {
      globalThis.call = async () => (%s);
      const M = globalThis.FlowMixin.methods, L = globalThis.FlowLogic;
      const models = [{id: "sdxl_base", label: "SDXL Base", family: "sdxl", engine: "torch"},
                      {id: "jugg", label: "JuggernautXL v9", path: "/m/juggernautXL_v9.safetensors", family: "sdxl", engine: "torch"},
                      {id: "moss", label: "MOSS-Image", family: "moss", engine: "mlx"}];
      const me = { flow: { nodes: [], links: [], next: 1, msg: "" }, form: { prompt: "", width: 512, height: 512, seed: -1, negative_prompt: "" },
                   models, isInstalled: () => true, ramBlocked: () => false, sortModels: (x) => x, flowSave() {} };
      for (const k of ["flowAdd", "flowModels"]) me[k] = M[k].bind(me);
      const ok = await M.flowImportComfy.call(me, { text: "{}" });
      return { ok, nodes: me.flow.nodes.map((n) => [n.type, n.model, n.tool, n.strength, n.scale]), links: me.flow.links.length,
               form: me.form, msg: me.flow.msg, fam: [L.familyOf("z_image_turbo_bf16"), L.familyOf("ponyDiffusionV6XL"), L.familyOf("x")] };
    })()""" % json.dumps(r)
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["ok"]
    assert got["nodes"] == [["make", "jugg", "enhance", 0.35, 1.5], ["hires", "jugg", "enhance", 0.45, 1.5],
                            ["tool", "", "enhance", 0.35, 1.5], ["tool", "", "faces", 0.35, 1.5]], got["nodes"]
    assert got["links"] == 3
    assert (got["form"]["width"], got["form"]["height"], got["form"]["seed"], got["form"]["negative_prompt"]) == (832, 1216, 42, "blurry")
    assert "SomeCustomColorGrade" in got["msg"] and "inkwash" in got["msg"]
    assert got["fam"] == ["zimage", "sdxl", None]


def test_hires_fix_face_fix_and_upscale_steps():
    """Hi-res fix, Face fix and Upscale are one click each on the bar (they were hard to find inside 🧰 Tool)."""
    if not shutil.which("node"):
        return
    got = _js("[L.TYPES.map((t) => t.id), L.QUICK.map((q) => q.tool), L.TOOLS.map((t) => t.id),"
              " L.cantWhy(%s, 'hires'), L.cantWhy(%s, 'hires'), L.type('hires').in]"
              % (json.dumps(MODELS["zit"]), json.dumps(MODELS["moss"])))
    types, quick, tools, zit, moss, has_in = got
    assert "hires" in types and has_in
    assert quick == ["faces", "enhance"] and all(q in tools for q in quick)
    assert zit is None  # a model that can redraw can do a hires fix
    assert "only makes new pictures" in moss
    # x1.5 of 1024 x 768 in steps of 64; x2 of 1024 stops at 2048 on the long side; SD 1.5 stops at 1536
    sizes = _js("[L.hiresSize(1024, 768, 1.5), L.hiresSize(1536, 1024, 2), L.hiresSize(1024, 1024, 2, 1536), L.hiresSize(512, 512)]")
    assert sizes == [{"w": 1536, "h": 1152}, {"w": 2048, "h": 1344}, {"w": 1536, "h": 1536}, {"w": 768, "h": 768}]
