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
    r = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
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
    assert caps["moss"] == {"make": True, "redraw": True, "edit": True}  # (🖼 MOSS-Image starts from a picture too; ✏️ edits with its edit LoRA)
    assert caps["klein"] == {"make": True, "redraw": True, "edit": True}  # (Klein starts from a picture on the fast engine)
    assert caps["h3"] == {"make": True, "redraw": False, "edit": True}
    assert caps["zit"] == {"make": True, "redraw": True, "edit": False}
    assert caps["sdxl"] == {"make": True, "redraw": True, "edit": False}
    assert caps["inpaint"] == {"make": False, "redraw": False, "edit": False}
    why = _js("[L.cantWhy(%s, 'redraw'), L.cantWhy(%s, 'redraw'), L.cantWhy(%s, 'edit'), L.cantWhy(%s, 'edit')]"
              % (json.dumps(MODELS["moss"]), json.dumps(MODELS["klein"]), json.dumps(MODELS["zit"]), json.dumps(MODELS["h3"])))
    assert why[0] is None  # (🖼 MOSS-Image redraws now)
    assert why[1] is None  # (Klein redraws too now)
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
    assert "takes words, not a picture" in got[0]  # Make's In only takes words (a Prompt list or Describe)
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
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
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
    assert quick[:4] == ["faces", "enhance", "detail", "tiled"] and "extract" in quick and all(q in tools for q in quick)
    assert zit is None  # a model that can redraw can do a hires fix
    assert moss is None  # (🖼 MOSS-Image can redraw now, so it can do a hires fix)
    # x1.5 of 1024 x 768 in steps of 64; x2 of 1024 stops at 2048 on the long side; SD 1.5 stops at 1536
    sizes = _js("[L.hiresSize(1024, 768, 1.5), L.hiresSize(1536, 1024, 2), L.hiresSize(1024, 1024, 2, 1536), L.hiresSize(512, 512)]")
    assert sizes == [{"w": 1536, "h": 1152}, {"w": 2048, "h": 1344}, {"w": 1536, "h": 1536}, {"w": 768, "h": 768}]


def test_typed_ports_guide_reference_and_text():
    """Like ComfyUI: a step can take more than one input. Make / Redraw / Hi-res fix get a 🦴 guide (ControlNet) and a
    🖼 reference (IP-Adapter) when switched on; Make's In takes words (📋 Prompt list, 📝 Describe), not a picture;
    🎯 Select hands its selection to the next step. A step runs once everything feeding it has."""
    if not shutil.which("node"):
        return
    nodes = [{"id": "p", "type": "pic"}, {"id": "g", "type": "pic"}, {"id": "list", "type": "prompts"},
             {"id": "mk", "type": "make", "guideOn": True}, {"id": "rd", "type": "redraw"}, {"id": "sel", "type": "select"},
             {"id": "ds", "type": "describe"}, {"id": "mk2", "type": "make"}]
    links = [{"from": "list", "to": "mk"}, {"from": "g", "to": "mk", "port": "guide"}, {"from": "p", "to": "sel"},
             {"from": "sel", "to": "rd"}, {"from": "p", "to": "ds"}, {"from": "ds", "to": "mk2"}]
    got = _js("""[L.ports(N[3]).map((p) => p.key), L.ports(N[4]).map((p) => p.key), L.ports({type: "redraw", refOn: true, guideOn: true}).map((p) => p.key),
                 L.canLink(N, K, 'p', 'mk'), L.canLink(N, K, 'list', 'rd'), L.canLink(N, K, 'p', 'mk', 'guide'), L.canLink(N, K, 'p', 'rd', 'ref'),
                 L.canLink(N, [], 'ds', 'mk'), L.order(N.slice().reverse(), K).map((n) => n.id),
                 L.need(N[3], K, null), L.need({id: "x", type: "make", refOn: true}, [], null), L.need(N[5], K, null),
                 L.need({id: "sd", type: "make", guideOn: true}, [{from: "g", to: "sd", port: "guide"}], {family: "zimage", engine: "mlx"}),
                 L.need({id: "fd", type: "facedetail"}, [{from: "p", to: "fd"}], {family: "zimage", engine: "mlx"}),
                 L.need({id: "fd", type: "facedetail"}, [{from: "p", to: "fd"}], {family: "sdxl", engine: "torch"})]"""
              .replace("N", json.dumps(nodes)).replace("K", json.dumps(links)))
    (mk_ports, rd_ports, both, pic_to_make, list_to_redraw, guide_taken, ref_off, words_ok, order,
     mk_ready, ref_missing, sel_words, guide_on_fast, fd_fast, fd_sd) = got
    assert mk_ports == ["in", "guide"] and rd_ports == ["in"] and both == ["in", "guide", "ref"]
    assert "takes words" in pic_to_make and "gives words" in list_to_redraw
    assert "already" in guide_taken and "no In" not in (ref_off or "") and ref_off  # the reference is off on rd
    assert words_ok is None
    assert order.index("list") < order.index("mk") and order.index("g") < order.index("mk")
    assert order.index("p") < order.index("sel") < order.index("rd") and order.index("ds") < order.index("mk2")
    assert mk_ready is None  # Make's words In is optional; its guide is cabled
    assert "reference" in ref_missing
    assert "Say what to select" in sel_words
    assert "SD 1.5 and SDXL" in guide_on_fast
    assert fd_fast is None and fd_sd is None  # 🎭 Face detail runs on Z-Image too now (crop, redraw, stitch back)


def test_templates_are_valid_chains():
    """📚 Every template's steps are real step types and every cable is one the canvas would accept."""
    if not shutil.which("node"):
        return
    got = _js("""L.TEMPLATES.map((t) => {
      const nodes = t.steps.map((s, i) => ({ id: "s" + i, ...s }));
      const links = [], bad = [];
      for (const [a, b, port] of t.links) {
        const why = L.canLink(nodes, links, "s" + a, "s" + b, port || "in");
        if (why) bad.push(why); else links.push({ from: "s" + a, to: "s" + b, port: port || "in" });
      }
      const unknown = t.steps.filter((s) => !L.TYPES.some((x) => x.id === s.type)).map((s) => s.type);
      const needs = nodes.map((n) => L.need({ ...n, words: n.words || "x", prompt: n.prompt || (n.type === "prompts" ? "a\\nb" : n.type === "qr" ? "https://x" : ""), path: "p" }, links, null, { relightPrompt: "x" })).filter(Boolean);
      return { id: t.id, bad, unknown, needs, n: t.steps.length };
    })""")
    ids = [t["id"] for t in got]
    assert len(ids) == len(set(ids)) >= 12
    for t in got:
        assert not t["bad"] and not t["unknown"] and not t["needs"], t


def test_run_passes_selection_words_guide_and_batches():
    """▶ Run with the new steps: 🎯 Select's selection reaches Edit with words as its mask, 📝 Describe's words become
    the next Make's prompt, a 🦴 guide picture becomes the ControlNet image, a step's own LoRAs go with it, and a 📋
    Prompt list runs the chain once per line."""
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const M = globalThis.FlowMixin.methods, L = globalThis.FlowLogic;
      const calls = [];
      globalThis.call = async (cmd, a) => { calls.push([cmd, a]); return cmd === "find_words" ? { mask: "data:mask", found: true } : null; };
      const models = [{ id: "sdxl", label: "SDXL", family: "sdxl", engine: "torch" }, { id: "klein", label: "Klein", family: "flux2", engine: "mlx" },
                      { id: "flux2_klein_mlx_q4", label: "FLUX.2 Klein", family: "flux2", engine: "mlx" }];
      let k = 0;
      const me = { flow: { nodes: [], links: [], next: 1, msg: "", reuse: false }, models, loras: [{ name: "ink", family: "sdxl" }],
        controlTypes: [{ id: "sdxl_openpose", map: "openpose", family: "sdxl" }],
        form: { prompt: "", seed: 3, steps: 20, cfg: 5, width: 1024, height: 1024, negative_prompt: "", loras: [] }, family: "sdxl",
        post: { relight: {}, enh: {}, film: {}, cut: {} }, tup: {}, status: "", error: "",
        isInstalled: () => true, ramBlocked: () => false, sortModels: (x) => x, flowSave() {}, fileUrl: (p) => p, faceArgs: () => ({}),
        h3EditArgs: () => ({}), createArgs: (o) => ({ ...o }),
        runJob: async (cmd, a) => { calls.push([cmd, a]); if (cmd === "interrogate") return { prompt: "a red barn in snow" };
                                     return { id: ++k, path: "/out/" + k + ".png" }; } };
      for (const f of Object.keys(M)) if (!(f in me)) me[f] = M[f].bind(me);
      me.flowDims = async () => [800, 600];
      const add = (type, set) => Object.assign(me.flowAdd(type, null, false), set);
      // chain 1: picture → select → edit ; picture → describe → make(guide = picture, LoRA)
      const p = add("pic", { path: "/me.png" }), sel = add("select", { words: "the shirt" }), ed = add("edit", { model: "flux2_klein_mlx_q4", prompt: "make it red" });
      const ds = add("describe"), mk = add("make", { model: "sdxl", guideOn: true, loras: [{ name: "ink", weight: 0.7 }] });
      me.flow.links.push({ from: p.id, to: sel.id }, { from: sel.id, to: ed.id }, { from: p.id, to: ds.id }, { from: ds.id, to: mk.id },
                         { from: p.id, to: mk.id, port: "guide" });
      await me.flowRun();
      const one = { calls: calls.splice(0), msg: me.flow.msg, err: me.error };
      // chain 2: a prompt list of 3 lines → make
      Object.assign(me.flow, { nodes: [], links: [] });
      const lst = add("prompts", { prompt: "a cat\\na dog\\n\\na fox" }), m2 = add("make", { model: "sdxl" });
      me.flow.links.push({ from: lst.id, to: m2.id });
      await me.flowRun();
      return { one, two: calls.filter((c) => c[0] === "generate").map((c) => c[1].prompt), msg2: me.flow.msg, err2: me.error };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    one = got["one"]
    assert not one["err"] and not one["msg"], one
    kinds = [c[0] for c in one["calls"]]
    assert kinds == ["find_words", "edit_words", "interrogate", "generate", "chain_embed"], kinds  # (then the chain goes into its pictures)
    find, edit, _, gen = (c[1] for c in one["calls"][:4])
    assert find["words"] == "the shirt" and (find["width"], find["height"]) == (800, 600)
    assert edit["mask"] == "data:mask" and edit["prompt"] == "make it red" and edit["init_image"] == "/me.png"
    assert gen["prompt"] == "a red barn in snow"  # Describe's words, Make's own being empty
    assert gen["control"]["type"] == "sdxl_openpose" and gen["control_image"] == "/me.png"
    assert gen["loras"] == [{"name": "ink", "weight": 0.7}]
    assert got["two"] == ["a cat", "a dog", "a fox"] and not got["err2"]


def test_picture_dropped_on_a_picture_step_fills_it():
    """Dropping a picture from Finder onto a 🖼 Picture step sets that step's picture (as Choose a picture… does);
    dropped on the empty canvas it still makes a new Picture step there."""
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const asked = [];  // a plain picture: the backend answers {found: false} (no error, no traceback); an old one threw
      globalThis.call = async (cmd, a) => { asked.push(a); if (/dog/.test(a.path)) return { found: false }; throw new Error("no workflow"); };
      globalThis.window = { bee: { pathForFile: (f) => "/pics/" + f.name } };
      const M = globalThis.FlowMixin.methods;
      const me = { flow: { nodes: [{ id: 1, type: "pic", x: 0, y: 0 }, { id: 2, type: "redraw", x: 300, y: 0 }], links: [], next: 3, msg: "" },
                   flowSave() {}, flowPoint: () => ({ x: 600, y: 400 }) };
      me.flowAdd = (type, at) => { const n = { id: me.flow.next++, type, ...at }; me.flow.nodes.push(n); return n; };
      const ev = (id, name) => ({ dataTransfer: { files: [{ name, type: "image/png" }] },
                                  target: { closest: () => (id ? { dataset: { flowNode: String(id) } } : null) } });
      M.flowDrop.call(me, ev(1, "cat.png"));
      const onStep = me.flow.nodes.map((n) => [n.id, n.type, n.path || null]);
      M.flowDrop.call(me, ev(null, "dog.png"));
      await new Promise((r) => setTimeout(r, 10));
      M.flowDrop.call(me, ev(2, "x.png"));  // on a step that isn't a Picture step: a new Picture step, as before
      await new Promise((r) => setTimeout(r, 10));
      return { onStep, probe: asked.every((a) => a.probe === true), after: me.flow.nodes.map((n) => [n.id, n.type, n.path || null]) };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["onStep"] == [[1, "pic", "/pics/cat.png"], [2, "redraw", None]] and got["probe"]
    assert got["after"] == [[1, "pic", "/pics/cat.png"], [2, "redraw", None], [3, "pic", "/pics/dog.png"],
                            [4, "pic", "/pics/x.png"]]


def test_guide_on_a_model_that_cannot_use_it_says_so_first():
    """A 🦴 guide switched on for a Z-Image (not SD) step: the step says the guide needs an SD model (or switch it
    off) instead of asking for a guide cable that couldn't help; ▶ Run chain's tooltip says the same."""
    if not shutil.which("node"):
        return
    expr = """(() => {
      const L = globalThis.FlowLogic, M = globalThis.FlowMixin.methods;
      const z = { id: "z", family: "zimage", engine: "mlx" }, sd = { id: "s", family: "sdxl", engine: "torch" };
      const step = { id: 2, type: "redraw", guideOn: true, model: "z" };
      const links = [{ from: 1, to: 2 }];
      const me = { flow: { nodes: [{ id: 1, type: "pic", path: "/a.png" }, step], links }, models: [z, sd] };
      me.flowProblem = (n) => L.need(n, links, me.models.find((x) => x.id === n.model));
      me.flowType = M.flowType ? M.flowType.bind(me) : (t) => L.TYPES.find((x) => x.id === t);
      const blocked = M.flowBlocked.call(me);
      return { z: L.need(step, links, z), sd: L.need(step, links, sd), blocked,
               sdStep: [M.flowSDStep.call(me, step), M.flowSDStep.call(me, { model: "s" })] };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\nconsole.log(JSON.stringify({expr}));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert "SD 1.5 and SDXL" in got["z"] and "switch the guide off" in got["z"]
    assert got["sd"].startswith("Cable a picture into its guide")
    assert got["blocked"].startswith("Redraw: A guide (ControlNet)")
    assert got["sdStep"] == [False, True]


def test_chain_jobs_are_tagged_and_redraw_tips():
    """🔗 Every job a Chain step starts carries from_chain (so its pictures stay on the Chain and in the Library, not
    in Image to image's preview), and Redraw explains instruction-style prompts and too little change for a style."""
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const L = globalThis.FlowLogic, M = globalThis.FlowMixin.methods;
      const sent = [];
      const me = { models: [{ id: "z", family: "zimage", defaults: { steps: 8, cfg: 1 } }], form: { prompt: "", steps: 20, cfg: 5, seed: 1 },
                   post: { enh: { seed: 1 } }, faceArgs: () => ({}),
                   createArgs: (a) => ({ ...a }), runJob: async (cmd, args) => { sent.push([cmd, args.from_chain]); return { path: "/r.png" }; } };
      me.flowGuideType = () => "openpose";
      await M.flowStep.call(me, { type: "redraw", model: "z", prompt: "a cat", strength: 0.5 }, { path: "/a.png" });
      await M.flowStep.call(me, { type: "tool", tool: "enhance" }, { path: "/a.png" });
      const tips = ["turn this cat into a colorful Victorian style oil painting", "a colourful Victorian oil painting of a tabby cat",
                    "a tabby cat on a blanket"].map((p) => L.redrawTip({ type: "redraw", prompt: p, strength: 0.55 }));
      return { sent, tips, hi: L.redrawTip({ type: "redraw", prompt: "an oil painting of a cat", strength: 0.8 }),
               other: L.redrawTip({ type: "make", prompt: "turn this into x", strength: 0.5 }) };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["sent"] == [["generate", True], ["postprocess", True]]
    assert "Edit with words" in got["tips"][0] and "70" in got["tips"][1] and got["tips"][2] == ""
    assert "pose" in got["hi"] and "Edit with words" in got["hi"] and got["other"] == ""


def test_chain_step_shows_its_own_live_preview():
    """🔴 The live preview of a Chain step's job shows in that step (not in Create); another tab's job running
    meanwhile doesn't show there."""
    if not shutil.which("node"):
        return
    expr = """(() => {
      const M = globalThis.FlowMixin.methods;
      const me = { flow: { running: true, at: 2 }, opts: { previews: true }, livePreview: { job: 7, src: "data:x" },
                   runningJob: { id: 7 }, jobIsChain: (j) => j.id === 7 };
      const a = M.flowLive.call(me, { id: 2 }), other = M.flowLive.call(me, { id: 3 });
      me.jobIsChain = () => false;
      const create = M.flowLive.call(me, { id: 2 });
      return { a, other, create };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\nconsole.log(JSON.stringify({expr}));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    assert json.loads(p.stdout) == {"a": "data:x", "other": "", "create": ""}


def test_enhance_from_a_chain_is_named_by_its_file():
    import bee_backend as b
    assert b.job_label("postprocess", {"action": "enhance", "path": "/x/cat_1.png"}) == "Enhance & upscale · cat_1.png"
    assert b.job_label("postprocess", {"action": "faces", "image_id": 5}) == "Restore faces · image #5"


def test_edit_takes_extra_pictures():
    """✏️ Edit with words takes Picture 2–4 on their own inputs (a character for a pose, an outfit, a style): they go
    to the edit as its extra pictures, in order; the 🐈 template cables a pose picture and a 'who' picture into one."""
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const L = globalThis.FlowLogic, M = globalThis.FlowMixin.methods;
      const sent = [];
      const me = { models: [{ id: "k", family: "flux2" }], form: { seed: 3 }, runJob: async (cmd, args) => { sent.push([cmd, args]); return { path: "/r.png" }; },
                   flowRecipe: () => null, flowRecipeLora: () => null };
      const n = { id: 9, type: "edit", model: "k", prompt: "the cat from Picture 2 in the pose of Picture 1", pics: 2 };
      await M.flowStep.call(me, n, { path: "/pose.png" }, { p2: { path: "/cat.png" }, p3: { path: "/style.png" } });
      const ports = L.ports(n).map((p) => p.key);
      const t = L.TEMPLATES.find((x) => x.id === "posestyle");
      const nodes = t.steps.map((s, i) => ({ id: "s" + i, ...s })), links = [];
      const bad = t.links.map(([a, b, port]) => L.canLink(nodes, links.concat(), "s" + a, "s" + b, port || "in")).filter(Boolean);
      const missing = L.need({ ...n, pics: 1 }, [{ from: 1, to: 9 }], null);
      const me2 = { flow: { links: [{ from: 1, to: 9, port: "p3" }, { from: 2, to: 9, port: "p2" }] }, flowSave() {} };
      const nn = { id: 9, type: "edit", pics: 2 };
      M.flowPics.call(me2, nn, -1);
      return { args: sent[0][1], ports, bad, missing, after: [nn.pics, me2.flow.links.map((l) => l.port)] };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["args"]["init_image"] == "/pose.png" and got["args"]["refs"] == ["/cat.png", "/style.png"]
    assert got["args"]["from_chain"] is True and got["args"]["face_refs"] is True  # 🔍 face close-ups by default
    assert got["ports"] == ["in", "p2", "p3"] and got["bad"] == []
    assert "picture 2" in got["missing"]
    assert got["after"] == [1, ["p2"]]


def test_plain_picture_probe_answers_without_an_error(tmp_path):
    """🔗 A picture with no ComfyUI workflow inside, dropped on Chain: {"found": False}, not an error with a traceback."""
    import bee_backend
    from PIL import Image
    pic = tmp_path / "cat.png"
    Image.new("RGB", (8, 8)).save(pic)
    assert bee_backend.handle_quick("comfy_chain", {"path": str(pic), "probe": True}) == {"found": False}
    try:
        bee_backend.handle_quick("comfy_chain", {"path": str(pic)})
        raise AssertionError("without probe it still says what's wrong")
    except ValueError:
        pass


def test_a_job_the_engine_never_answers_says_so():
    """⏳ A Chain step sent while the engine says nothing (still starting, a busy drive): a note, not silence."""
    src = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "this._heardAt = Date.now();" in src and "setTimeout(() => this.engineQuiet(started, args), ENGINE_QUIET_MS)" in src
    import re
    body = re.search(r"engineQuiet\(started, args\) \{(.*?)\n    \},", src, re.S).group(1)
    assert "_heardAt || 0) >= started" in body and "from_chain" in body and "this.flow.msg" in body
    assert "Restart engine" in re.search(r"const ENGINE_QUIET_MSG = (.*?);\n", src, re.S).group(1)


def test_face_swap_and_style_transfer_steps():
    """🔁 Face swap takes the face on its own cable; 🎨 Style transfer takes the style on one and runs on the edit models."""
    if not shutil.which("node"):
        return
    k, sdxl = json.dumps(MODELS["klein"]), json.dumps(MODELS["sdxl"])
    got = _js(f"""({{
      fs: L.ports({{ type: "faceswap" }}).map((p) => p.key),
      st: L.ports({{ type: "style" }}).map((p) => p.key),
      klein: L.cantWhy({k}, "style"), sdxl: L.cantWhy({sdxl}, "style"),
      need: L.need({{ id: "b", type: "faceswap" }}, [{{ from: "a", to: "b", port: "in" }}], null),
      prompt: L.stylePrompt("strong", "keep the red scarf"), plain: L.stylePrompt("nope", ""),
      groups: L.TYPES.filter((t) => ["faceswap", "style"].includes(t.id)).map((t) => t.group),
      tpl: L.TEMPLATES.filter((t) => ["faceswap", "styletransfer"].includes(t.id)).map((t) => t.steps.map((s) => s.type).join(">")),
    }})""")
    assert got["fs"] == ["in", "face"] and got["st"] == ["in", "style"]
    assert got["klein"] is None and "Redraw" in got["sdxl"]  # an SDXL model can't follow an edit: it says where it fits
    assert "face" in got["need"]  # the Face cable is needed
    assert got["prompt"].startswith("Picture 1 is the content, Picture 2 is the style") and "from scratch" in got["prompt"] \
        and got["prompt"].endswith("keep the red scarf")
    assert "exactly the same" in got["plain"]  # an unknown amount: balanced
    assert got["groups"] == ["change", "change"]
    assert got["tpl"] == ["pic>pic>faceswap>facedetail>tool", "pic>pic>style>hires>tool"]


def test_edit_recipe_and_face_detail_on_a_newer_model():
    """✏️ An Edit step with a recipe sends its LoRA and wording; 🎭 Face detail on Z-Image runs the crop-and-redraw job."""
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const M = globalThis.FlowMixin.methods, sent = [];
      const rec = { id: "head_swap", label: "Head swap", prompt: "head_swap: …", files: { "4b": { name: "bfs_head_v1_flux-klein_4b" } } };
      const me = { models: [{ id: "flux2_klein_mlx_q4", family: "flux2", engine: "mlx" }, { id: "zit", family: "zimage", engine: "mlx" }],
                   form: { seed: 5 }, runJob: async (cmd, args) => { sent.push([cmd, args]); return { path: "/r.png" }; },
                   flowRecipe: () => rec, flowRecipeLora: () => ({ name: "bfs_head_v1_flux-klein_4b" }) };
      await M.flowStep.call(me, { id: 1, type: "edit", model: "flux2_klein_mlx_q4", prompt: "", recipe: "head_swap", pics: 1, loras: [] },
                            { path: "/body.png" }, { p2: { path: "/face.png" } });
      await M.flowStep.call(me, { id: 2, type: "facedetail", model: "zit", strength: 0.3, prompt: "" }, { path: "/x.png" }, {});
      let err = "";
      try { await M.flowStep.call({ ...me, flowRecipeLora: () => null }, { id: 3, type: "edit", model: "flux2_klein_mlx_q4", recipe: "head_swap", pics: 1 }, { path: "/a" }, {}); }
      catch (e) { err = e.message; }
      return { edit: sent[0], face: sent[1], err };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    cmd, a = got["edit"]
    assert cmd == "edit_words" and a["loras"] == [{"name": "bfs_head_v1_flux-klein_4b", "weight": 1.0}]
    assert a["recipe"] == "head_swap" and a["prompt"] == "head_swap: …" and a["refs"] == ["/face.png"] and a["face_refs"] is True
    cmd, a = got["face"]
    assert cmd == "face_redraw" and a["model"] == "zit" and a["strength"] == 0.3 and a["path"] == "/x.png"
    assert "Download" in got["err"]


def test_templates_by_goal_hands_faces_and_extra_pictures():
    """📚 Every template sits under one of the goals; 🖐 Fix hands runs the hand job; 🔁 a face can be picked from the
    left; ✏️ a recipe's words name Pictures 3–4; your own words get a hint for pictures they don't mention."""
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const L = globalThis.FlowLogic, M = globalThis.FlowMixin.methods, sent = [];
      const cats = L.TPL_CATS.map((c) => c.id);
      const stray = L.TEMPLATES.filter((t) => !cats.includes(t.cat)).map((t) => t.id);
      const me = { models: [{ id: "flux2_klein_mlx_q4", family: "flux2", engine: "mlx" }], form: { seed: 1, swap: {} },
                   runJob: async (cmd, args) => { sent.push([cmd, args]); return { path: "/r.png" }; } };
      await M.flowStep.call(me, { id: 1, type: "handfix", model: "flux2_klein_mlx_q4", strength: 0.5, prompt: "" }, { path: "/a.png" }, {});
      globalThis.loadJSON = () => true;
      await M.flowStep.call(me, { id: 2, type: "faceswap", which: "left:1" }, { path: "/g.png" }, { face: { path: "/f.png" } });
      const n = { recipe: "head_swap", pics: 3, prompt: "head_swap: the words" };
      M.flowSyncExtraLine.call({ flowExtraLine: M.flowExtraLine }, n);
      const after3 = n.prompt;
      n.pics = 1; M.flowSyncExtraLine.call({ flowExtraLine: M.flowExtraLine }, n);
      const own = M.flowUnnamedPics({ pics: 2, prompt: "put the jacket from Picture 2 on him" });
      return { stray, hand: sent[0], swap: sent[1], after3, after1: n.prompt, own,
               klein: L.cantWhy({ id: "k", family: "flux2", engine: "mlx", label: "K" }, "handfix"),
               sd: L.cantWhy({ id: "s", family: "sdxl", engine: "torch", label: "S" }, "handfix") };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["stray"] == []
    cmd, a = got["hand"]
    assert cmd == "face_redraw" and a["target"] == "hands" and a["strength"] == 0.5
    cmd, a = got["swap"]
    assert cmd == "faceswap" and a["which"] == "left:1" and a["face"] == "/f.png"
    assert got["after3"].endswith("Pictures 3 and 4 are more photos of the person in Picture 2: use them too for the exact face, hair and features.")
    assert got["after1"] == "head_swap: the words"  # the line goes when the extra pictures do
    assert got["own"] == [3]
    assert got["klein"] is None and "can't fix hands" in got["sd"]


def test_library_picture_goes_into_chain():
    """🔗 Send to Chain: the first empty Picture step takes it, else a new Picture step; a Library drag on the canvas too."""
    if not shutil.which("node"):
        return
    expr = """(() => {
      const M = globalThis.FlowMixin.methods;
      const me = { tab: "library", flow: { nodes: [{ id: 1, type: "pic", path: "/a.png" }, { id: 2, type: "pic" }], links: [], next: 3, msg: "" },
                   flowSave() {}, flowPoint: () => ({ x: 5, y: 6 }) };
      me.flowAdd = (type, at) => { const n = { id: me.flow.next++, type, ...(at || {}) }; me.flow.nodes.push(n); return n; };
      M.sendToChain.call(me, { path: "/b.png" });
      const first = me.flow.nodes.map((n) => n.path || null);
      M.sendToChain.call(me, { path: "/c.png" });
      const ev = { dataTransfer: { files: [], getData: () => JSON.stringify({ id: 9, path: "/d.png" }) }, target: { closest: () => null } };
      M.flowDrop.call(me, ev);
      return { tab: me.tab, first, all: me.flow.nodes.map((n) => [n.type, n.path || null]) };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\nconsole.log(JSON.stringify({expr}));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["tab"] == "flow" and got["first"] == ["/a.png", "/b.png"]
    assert got["all"] == [["pic", "/a.png"], ["pic", "/b.png"], ["pic", "/c.png"], ["pic", "/d.png"]]


def test_group_photo_template_and_duplicate():
    """👥 Group photo: one Face swap step, faces A, B… from the left, photos A1 A2 (person A), B1 (person B); ⧉ Duplicate
    copies a step's settings without its picture or cables."""
    if not shutil.which("node"):
        return
    expr = """(() => {
      const L = globalThis.FlowLogic, t = L.TEMPLATES.find((x) => x.id === "faceeach");
      const sw = t.steps.find((s) => s.type === "faceswap");
      const node = { type: "faceswap", which: "each", persons: [2, 1] };
      const ports = L.ports(node).map((p) => p.key + ":" + p.label);
      const people = L.people(node, { p0_0: { path: "/a1.png" }, p0_1: { path: "/a2.png" }, p1_0: { path: "/b1.png" } });
      const onlyB = L.people(node, { p1_0: { path: "/b1.png" } });
      const M = globalThis.FlowMixin.methods;
      const me = { flow: { nodes: [{ id: 1, type: "faceswap", x: 10, y: 20, which: "left:1", facePics: 2, result: "/r.png", rec: { id: 4 } }], links: [{ from: 1, to: 2 }], next: 2, sel: null },
                   flowSave() {} };
      me.flowAdd = (type, at) => { const n = { id: me.flow.next++, type, ...at }; me.flow.nodes.push(n); return n; };
      M.flowDuplicate.call(me, me.flow.nodes[0]);
      return { cat: t.cat, which: sw.which, links: t.links.filter((l) => l[2]).map((l) => l[2]), ports, people, onlyB,
               copy: me.flow.nodes[1], nlinks: me.flow.links.length };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\nconsole.log(JSON.stringify({expr}));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["cat"] == "faces" and got["which"] == "each" and got["links"] == ["p0_0", "p1_0"]
    assert got["ports"] == ["in:picture", "p0_0:A1", "p0_1:A2", "p1_0:B1"]
    assert got["people"] == [{"which": "left:0", "face": "/a1.png", "more": ["/a2.png"]}, {"which": "left:1", "face": "/b1.png", "more": []}]
    assert got["onlyB"] == [{"which": "left:1", "face": "/b1.png", "more": []}]
    c = got["copy"]
    assert c["type"] == "faceswap" and c["which"] == "left:1" and c["facePics"] == 2 and c["x"] == 40 and c["y"] == 60
    assert "result" not in c and "rec" not in c and got["nlinks"] == 1


def test_dropping_several_photos():
    """Several photos dropped at once: on the canvas a Picture step each; on a person's row of Face swap (Replace several
    people) they become that person's photos (A1, A2…); on Replace one person, the Face and its extra photos."""
    if not shutil.which("node"):
        return
    expr = """(() => {
      globalThis.window = { bee: { pathForFile: (f) => "/p/" + f.name } };
      const M = globalThis.FlowMixin.methods;
      const mk = () => { const me = { flow: { nodes: [{ id: 1, type: "faceswap", x: 600, y: 0, which: "each", persons: [1, 1] }], links: [], next: 2 }, flowSave() {},
                         flowPoint: () => ({ x: 10, y: 20 }) };
                         me.flowAdd = (type, at) => { const n = { id: me.flow.next++, type, ...at }; me.flow.nodes.push(n); return n; }; return me; };
      const ev = (...names) => ({ dataTransfer: { files: names.map((name) => ({ name, type: "image/png" })), getData: () => "" }, target: { closest: () => null } });
      const a = mk(); M.flowDropPhotos.call(a, ev("a1.png", "a2.png"), a.flow.nodes[0], 0);
      const b = mk(); M.flowDropPhotos.call(b, ev("x.png"), b.flow.nodes[0], undefined); M.flowDropPhotos.call(b, ev("y.png"), b.flow.nodes[0], undefined);
      const c = mk(); c.flow.nodes[0].which = "left:0"; M.flowDropPhotos.call(c, ev("f.png", "g.png", "h.png"), c.flow.nodes[0], -1);
      const d = mk(); M.flowDrop.call(d, ev("1.png", "2.png", "3.png"));
      const ports = (me) => me.flow.links.map((l) => l.port + "=" + me.flow.nodes.find((n) => n.id === l.from).path);
      return { a: ports(a), ap: a.flow.nodes[0].persons, b: ports(b), c: ports(c), cf: c.flow.nodes[0].facePics,
               d: d.flow.nodes.filter((n) => n.type === "pic").map((n) => [n.path, n.y]) };
    })()"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\nconsole.log(JSON.stringify({expr}));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["a"] == ["p0_0=/p/a1.png", "p0_1=/p/a2.png"] and got["ap"] == [2, 1]
    assert got["b"] == ["p0_0=/p/x.png", "p1_0=/p/y.png"]
    assert got["c"] == ["face=/p/f.png", "f2=/p/g.png", "f3=/p/h.png"] and got["cf"] == 2
    assert got["d"] == [["/p/1.png", 20], ["/p/2.png", 350], ["/p/3.png", 680]]


def test_run_skips_a_problem_step_and_continues():
    """▶ Run chain with a ⚠ step offers ▶ Run without that step (passed over like ⏸ Bypass); after a step stops,
    ▶ Continue the run re-uses the steps that finished; 🔤 Change its text opens Image to image → Text & balloons."""
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const M = globalThis.FlowMixin.methods;
      const made = [];
      const mk = (fail) => {
        const me = { flow: { nodes: [{ id: 1, type: "pic", path: "/a.png" }, { id: 2, type: "redraw", prompt: "x" }, { id: 3, type: "edit", prompt: "" }],
                             links: [{ from: 1, to: 2 }, { from: 2, to: 3 }], reuse: false, offer: "" }, form: {}, status: "",
                     flowSave() {}, flowTitle: (n) => n.type, flowDownloadsFirst: async () => true,
                     flowSig: (n) => "s" + n.id,
                     flowProblem: (n) => (n.type === "edit" && !n.prompt ? "Say what to change" : null),
                     flowStep: async (n) => { if (fail && fail.n === n.id && fail.left-- > 0) throw new Error("boom"); made.push(n.id); return { path: "/out" + n.id + ".png" }; } };
        me.flowRun = M.flowRun; return me;
      };
      const a = mk(); await a.flowRun(); const blocked = [a.flow.offer, made.length];
      await a.flowRun({ skip: true }); const skipped = [a.flow.nodes[2].status.startsWith("⏭"), made.slice()];
      made.length = 0;
      const b = mk({ n: 3, left: 1 }); b.flow.nodes[2].prompt = "night"; await b.flowRun(); const stopped = [b.flow.offer, made.slice()];
      made.length = 0; await b.flowRun({ resume: true });
      const t = { form: {}, detail: 1, flow: {}, openI2I: async function () { this.tab = "i2i"; }, pickI2iMode(m) { this.mode = m; }, i2iTxFind() { this.found = true; }, $nextTick: async () => {} };
      await M.flowTextEdit.call(t, { type: "edit", result: "/r.png" });
      return { blocked, skipped, stopped, resumed: made, text: [t.form.init_image, t.tab, t.mode, t.found] };
    })().then((r) => console.log(JSON.stringify(r)))"""
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\n{expr};"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["blocked"] == ["skip", 0]
    assert got["skipped"] == [True, [2]]
    assert got["stopped"] == ["resume", [2]]
    assert got["resumed"] == [3]
    assert got["text"] == ["/r.png", "i2i", "text", True]


def test_step_loras_reorder_and_saved_weight():
    """A step's LoRAs move up/down (▲ ▼) and start at the weight you saved (★), shared with Create."""
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "flowLoraMove(n, i, d)" in flow and "this.loraDefaultWeight(name)" in flow
    assert "flowLoraMove(n, li, -1)" in html and "flowLoraMove(n, li, 1)" in html
    assert "setLoraDefaultWeight(l.name, l.weight)" in html.split('class="fn-loras"')[1].split("</select>")[0]


def test_create_loras_reorder():
    """☰ drag to reorder Create's / Image to image's / Edit with words' / Add detail's LoRA lists (it replaced ▲ ▼, Jan 2027)."""
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "loraMove(list, i, d)" in app and "loraDrop(list, i)" in app
    assert html.count('loraDragStart($event, form.loras, i)') == 2 and 'loraDragStart($event, form.edit_loras, li)' in html
    assert 'loraDragStart($event, det.loras, i)' in html and "loraMove(form.loras" not in html


def test_i2i_own_loras_detail_and_swap():
    """🧬 Add detail takes your LoRAs for its engine; Add detail / Face swap hand an edit-model LoRA to Edit with words."""
    cv = (ROOT / "app" / "renderer" / "i2i_canvas.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    eng = (ROOT / "backend" / "engine.py").read_text()
    assert "detLorasFor()" in cv and "args.loras = mine" in cv and "i2iLoraToEdit(kind)" in cv and "f.edit_refs = [face]" in cv
    assert "i2iLoraToEdit('detail')" in html and "i2iLoraToEdit('swap')" in html
    assert "self._mlx_load(spec, mine, extra_loras=loras)" in eng


def test_head_swap_own_lora():
    """🧬 a recipe's own LoRA (BFS head swap…) can be swapped for yours, on the edit model of its type."""
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "const own = this.recipeOwnLora(r);" in app and "setRecipeOwn(r, name)" in app
    assert "!this.recipeOwnLora(rec) && !this.editRecipeLora(rec)" in app
    assert "setRecipeOwn(editRecipe(), $event.target.value)" in html


def test_fix_lora_type_where_picked():
    """🏷 a LoRA taken for the wrong type can be fixed right where LoRAs are picked."""
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "ltFixOpen(name" in app and "async ltFixSet(family)" in app
    assert html.count("ltFixOpen(") >= 6 and 'v-for="t in loraTypeChoices"' in html  # (a computed list, not a call)


def test_amodal_recipe_and_step_sampler_menus():
    """🫥 the amodal-mask recipe (Klein 9B Base when there) + Chain / edit sampler menus grouped as Create's."""
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    bee = (ROOT / "backend" / "bee_backend.py").read_text()
    assert 'id: "tf_amodal"' in app and "if (r.base9)" in app
    assert '"loras/flux2-klein-schematic-amodal-segmentation-lora.safetensors"): "flux2"' in bee
    assert html.count("stepSamplerMenu(") == 2 and "samplerPicksFor(fam, list)" in app


def test_chain_leaves_out_models_too_big_for_this_mac():
    """Chain offered Krea 2 Turbo 4-bit (16 GB+) on an 8 GB Mac and a template picked it: it stopped at macOS's GPU time
    limit while loading. Chain's model lists leave out every model the Mac hasn't the memory for (Jan 2027)."""
    js = (ROOT / "app" / "renderer" / "flow.js").read_text()
    i = js.index("flowModels(type, keep) {")
    body = js[i:js.index("flowCanDownload(m) {", i)]
    assert "&& !this.ramBlocked(m);" in body and 'm.id === "flux2_klein9b_mlx_q4" && this.ramBlocked' not in body
