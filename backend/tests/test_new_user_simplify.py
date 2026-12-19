"""New-user simplifications: Chain's 👉 Next strip (the first ⚠ in run order with a button that fixes it, else ✓ Ready),
a template's description on one line, plainer words; Image to image's ⛔ modes the picked model can't do (zigzag lines,
a line saying why); ⚡ Fast / ⚖ Balanced / ✨ Best from the model's own defaults."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()
FLOW = (ROOT / "app" / "renderer" / "flow.js").read_text()
CSS = (ROOT / "app" / "renderer" / "rack.css").read_text()


def method(src, name):
    i = src.index("    " + name + "(")
    return src[i:src.index("\n    },", i) + 6]


def test_chain_next_strip():
    assert 'class="flow-next"' in HTML and "flowFix(flowTodo())" in HTML and 'class="flow-issues"' not in HTML
    assert "Skip steps that haven't changed" in HTML and "follow a pose / shape" in HTML
    assert ".flow-msg.clamp" in CSS and "flowTodo()" in FLOW and "flowFixKind(" in FLOW


def test_fix_kind():
    if not shutil.which("node"):
        return
    body = FLOW[FLOW.index("      flowFixKind(n, text) {"):]
    body = body[:body.index("\n      },") + 9]
    js = "const M = {" + body + "};\nconsole.log(JSON.stringify([" + ",".join(
        f"M.flowFixKind({n}, {json.dumps(t)}).act" for n, t in [
            ("{type: 'pic'}", "Choose a picture"), ("{type: 'make'}", "No model for this step yet (Models tab)"),
            ("{type: 'make'}", "Write what to make (or write a prompt in Create)"), ("{type: 'redraw'}", "Cable a picture into its In")]) + "]));"
    out = json.loads(subprocess.run(["node"], input=js, capture_output=True, text=True, check=True).stdout)
    assert out == ["pick", "models", "type", "go"]


def test_i2i_modes_greyed():
    assert HTML.count("cant: !!i2iModeWhy(") == 9 and "i2i-cant-line" in HTML and "button.cant" in CSS
    assert "    i2iModeWhy(mode) {" in APP


def test_speed_tiers():
    if not shutil.which("node"):
        return
    body = method(APP, "qualityValues") + ",\n" + method(APP, "qualityTier")
    js = ("const M = {" + body + "};\nconst me = { currentModel: { defaults: { steps: 25, width: 1024, height: 1024 } }, sys: { ram_gb: 8 }, form: { width: 1024, height: 1024, steps: 25 } };"
          "me.qualityValues = M.qualityValues;\nconst few = { ...me, currentModel: { defaults: { steps: 8, width: 1024, height: 1024 } } };\n"
          "console.log(JSON.stringify([M.qualityValues.call(me, 'fast'), M.qualityValues.call(me, 'best'), M.qualityValues.call(me, 'fast', 'i2i'),"
          " M.qualityValues.call(few, 'fast', 'i2i'), M.qualityValues.call(few, 'best', 'i2i'), M.qualityTier.call(me)]));")
    out = json.loads(subprocess.run(["node"], input=js, capture_output=True, text=True, check=True).stdout)
    assert out == [{"steps": 15, "width": 768, "height": 768}, {"steps": 38, "width": 1024, "height": 1024}, {"steps": 15},
                   {"steps": 6}, {"steps": 10}, "balanced"]


def test_speed_recipes_zimage_turbo():  # ⚡ ⚖ ✨ on Z-Image Turbo: the user's tested sampler / steps / size
    if not shutil.which("node"):
        return
    i = APP.index("const SPEED_RECIPES = ["); j = APP.index("\n];", i) + 3
    body = method(APP, "speedRecipe") + ",\n" + method(APP, "qualityValues")
    js = (APP[i:j] + "\nconst M = {" + body + "};\nconst me = { family: 'zimage', currentModel: { id: 'z-image-turbo', label: 'Z-Image Turbo', defaults: { steps: 9, width: 1024, height: 1024 } },"
          " samplers: [{ id: 'flow_euler' }, { id: 'euler_substep' }, { id: 'unipc' }, { id: 'dpmpp_2m' }], form: { width: 1216, height: 832 } };"
          " me.speedRecipe = M.speedRecipe;\nconst base = { ...me, currentModel: { id: 'z-image', label: 'Z-Image', defaults: { steps: 28, width: 1024, height: 1024 } } };"
          "\nconsole.log(JSON.stringify([M.qualityValues.call(me, 'fast'), M.qualityValues.call(me, 'balanced'), M.qualityValues.call(me, 'best', 'i2i'), !!M.speedRecipe.call(base, base.currentModel)]));")
    out = json.loads(subprocess.run(["node"], input=js, capture_output=True, text=True, check=True).stdout)
    assert out == [{"steps": 9, "sampler": "euler_substep", "width": 1216, "height": 832},
                   {"steps": 18, "sampler": "unipc", "width": 1216, "height": 832}, {"steps": 25, "sampler": "dpmpp_2m"}, False]
    assert "Math.min(12, Math.round(Number(n.steps)))" not in FLOW and "min(12, int(" not in (Path(__file__).resolve().parent.parent / "engine.py").read_text()


def test_chain_running_line_enhance_and_depthref():
    assert 'class="flow-next running"' in HTML and "etaText(runningJob)" in HTML
    assert "flowEnhance(n)" in HTML and "async flowEnhance(n)" in FLOW and "enhancing, _enhTo" in FLOW
    assert 'id: "depthref"' in FLOW and "flowTplShown()" in HTML and "NODE_W + 70" not in FLOW
    assert ".fn-head > span:not(.fn-tools)" in CSS
    assert "no step finished for" in APP and "slow = { step: done + 1" in APP


def test_template_search():
    if not shutil.which("node"):
        return
    js = ("globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n" + FLOW +
          "\nconst M = globalThis.FlowMixin.methods; const me = { flowUi: { tplQ: 'depth reference' }, flow: { tplCat: 'faces' } };"
          "\nconst a = M.flowTplShown.call(me).map((t) => t.id); me.flowUi.tplQ = ''; const b = M.flowTplShown.call(me).every((t) => t.cat === 'faces');"
          "\nconsole.log(JSON.stringify([a.includes('depthref'), b]));")
    out = json.loads(subprocess.run(["node"], input=js, capture_output=True, text=True, check=True).stdout)
    assert out == [True, True]


def test_chain_queue():
    assert "＋ Add to queue" in HTML and 'class="flow-queue"' in HTML and "flowQueueNext(true)" in HTML
    if not shutil.which("node"):
        return
    js = ("globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n" + FLOW +
          "\nconst M = globalThis.FlowMixin.methods; let ran = 0;"
          "\nconst me = { flow: { nodes: [{ id: 'n1', type: 'make', prompt: 'a red fox in snow', x: 0, y: 0 }], links: [], next: 2, pending: [], running: true, stopped: false, msg: '' },"
          " flowTitle: () => 'Make', flowSave() {}, flowRun() { ran++; }, $nextTick: (f) => f() };"
          "\nglobalThis.setTimeout = (f) => f(); for (const k of ['flowQueueAdd', 'flowQueueNext']) me[k] = M[k].bind(me);"
          "\nme.flowQueueAdd(); me.flow.nodes[0].prompt = 'changed'; const label = me.flow.pending[0].label;"
          "\nme.flow.running = false; me.flow.stopped = true; me.flowQueueNext(); const held = [me.flow.pending.length, ran];"
          "\nme.flowQueueNext(true);"
          "\nconsole.log(JSON.stringify([label, held, me.flow.pending.length, ran, me.flow.nodes[0].prompt]));")
    out = json.loads(subprocess.run(["node"], input=js, capture_output=True, text=True, check=True).stdout)
    assert out == ["1 step · “a red fox in snow”", [1, 0], 0, 1, "a red fox in snow"]
