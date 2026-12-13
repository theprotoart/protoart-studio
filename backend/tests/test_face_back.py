"""🙂 Original face back and 🖌 Finish by hand (Chain): after an edit or a restore, the starting photo's own faces put back on the result,
each on the face in the same place (🧩 Photo blend, no AI)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def _face(cx, cy, s=40):
    lm = np.array([[cx - s * .3, cy - s * .2], [cx + s * .3, cy - s * .2], [cx, cy], [cx - s * .25, cy + s * .3], [cx + s * .25, cy + s * .3]], np.float32)
    return {"box": [cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], "score": .9, "landmarks": lm}


def test_same_place_picks_the_face_where_it_was():
    import faceswap as fsw
    lat = {"faces": [{"lm": "A", "at": fsw._centre(_face(100, 100), 400, 400)}, {"lm": "B", "at": fsw._centre(_face(300, 120), 400, 400)}]}
    # the result is twice the size (an upscale): the same places, in proportion
    assert fsw.same_place(lat, _face(600, 240), (800, 800))["lm"] == "B"
    assert fsw.same_place(lat, _face(200, 200), (800, 800))["lm"] == "A"
    assert fsw.same_place(lat, _face(400, 780), (800, 800)) is None  # nobody was there
    assert fsw.same_place({}, _face(1, 1), (10, 10)) is None


def test_swap_by_place_puts_each_face_back():
    import faceswap as fsw
    from PIL import Image
    sw = fsw.FaceSwapper.__new__(fsw.FaceSwapper)
    sw.model, sw.emit = "blend", (lambda m: None)
    src = Image.new("RGB", (400, 400), (200, 150, 120))
    dst = Image.new("RGB", (400, 400), (90, 90, 90))
    faces = {id(src): [_face(100, 100), _face(300, 120)], id(dst): [_face(300, 122), _face(102, 98), _face(200, 380)]}
    sw.faces = lambda image, min_score=0.6: faces[id(image)]
    used = []

    def fake(bgr, face, latent, boost=1, occlusion=False, region=False, amount=1.0):
        used.append((round(float(face["landmarks"][2][0])), round(float(latent["lm"][2][0])), amount))
        return bgr
    sw.swap_face = fake
    out, n = sw.swap(src, dst, which="all", by_place=True, amount=0.8)
    assert n == 2 and sorted(used) == [(102, 100, 0.8), (300, 300, 0.8)]  # the third face (nobody there) is left alone


def test_chain_step():
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const M = globalThis.FlowMixin.methods, sent = [];
      const me = { flow: { nodes: [], links: [], next: 1, running: false }, flowUi: {}, models: [], form: { seed: 1, swap: {} }, sortModels: (x) => x, isInstalled: () => true, ramBlocked: () => false, flowCanDownload: () => false,
                   runJob: async (cmd, args) => { sent.push([cmd, args]); return { path: "/r.png" }; } };
      for (const k of Object.keys(M)) if (typeof M[k] === "function") me[k] = M[k].bind(me);
      me.flowSave = () => {};
      const pic = me.flowAdd("pic", { x: 0, y: 0 }, false); pic.path = "/orig.png";
      const ed = me.flowAdd("edit", { x: 400, y: 0 }, false); me.flow.links.push({ from: pic.id, to: ed.id });
      const item = me.flowNext(ed).find((x) => x.faceback);
      const none = me.flowFaceBackItem(pic);
      const fb = me.flowAddNext(ed, item);
      const cabled = me.flow.links.filter((l) => l.to === fb.id).map((l) => (l.port || "in") + "<" + l.from).sort();
      await M.flowStep.call(me, fb, { path: "/edited.png" }, {});  // (no Face cable: the chain's starting picture)
      const ready = globalThis.FlowLogic.need(fb, me.flow.links, null);
      return { item: !!item, none, title: me.flowTitle(fb), cabled, pic: pic.id, ed: ed.id, sent: sent[0], ready };
    })()"""
    js = "globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n" + \
         (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    out = json.loads(p.stdout)
    assert out["item"] and out["none"] is None and out["title"] == "🙂 Original face back" and out["ready"] is None
    assert out["cabled"] == [f"in<{out['ed']}"]  # (no cable for the original: it's found by itself)
    cmd, a = out["sent"]
    assert cmd == "faceswap" and a["swapper"] == "blend" and a["by_place"] is True and a["face"] == "/orig.png"
    assert a["init_image"] == "/edited.png" and a["restore"] is False and a["amount"] == 1



def test_finish_by_hand_waits_for_the_saved_picture():
    """🖌 The chain opens the picture and the original in PhotoCraft and carries on with the picture saved there;
    ⏭ Carry on as it is, and ■ Stop, end the wait too."""
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const M = globalThis.FlowMixin.methods, opened = [];
      const me = { flow: { nodes: [], links: [], next: 1, running: false }, flowUi: {}, models: [], form: { seed: 1, swap: {} }, sortModels: (x) => x,
                   isInstalled: () => true, ramBlocked: () => false, flowCanDownload: () => false, editorName: () => "PhotoCraft", error: "",
                   editWithOriginal: async (r, o) => { opened.push([r.path, o]); }, editIn: async (r) => { opened.push([r.path]); } };
      for (const k of Object.keys(M)) if (typeof M[k] === "function") me[k] = M[k].bind(me);
      me.flowSave = () => {};
      const pic = me.flowAdd("pic", { x: 0, y: 0 }, false); pic.path = "/orig.png";
      const ed = me.flowAdd("edit", { x: 400, y: 0 }, false); me.flow.links.push({ from: pic.id, to: ed.id });
      const labels = me.flowNext(ed).map((x) => x.label);
      const h = me.flowAddNext(ed, me.flowNext(ed).find((x) => x.type === "hand"));
      const p1 = M.flowStep.call(me, h, { path: "/edited.png" }, {});
      await new Promise((r) => setTimeout(r, 10));
      me.flowAdoptEdits([{ id: 9, path: "/other.png", settings: { edited_from: "/orig.png" } }]);  // (the original saved: not it)
      const waiting = !!me._flowHand;
      me.flowAdoptEdits([{ id: 10, path: "/mine.png", settings: { edited_from: "/edited.png" } }]);
      const got = await p1;
      const p2 = M.flowStep.call(me, h, { path: "/e2.png" }, {}); await new Promise((r) => setTimeout(r, 5));
      me.flowHandDone(h, "skip"); const skipped = await p2;
      const p3 = M.flowStep.call(me, h, { path: "/e3.png" }, {}); await new Promise((r) => setTimeout(r, 5));
      me.flowStop(); const stopped = await p3;
      return { labels, opened, waiting, got: got.path, skipped: skipped.path, stopped };
    })()"""
    js = "globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n" + \
         (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    out = json.loads(p.stdout)
    assert "🙂 Original face back" in out["labels"] and "✋ Touch up in PhotoCraft" in out["labels"]
    assert out["opened"][0] == ["/edited.png", "/orig.png"] and out["waiting"] is True
    assert out["got"] == "/mine.png" and out["skipped"] == "/e2.png" and out["stopped"] is None



def test_face_back_then_touch_up():
    """🙂 + ✋ in one step: the face goes back, then the result opens in PhotoCraft with the original and the chain
    carries on with the picture saved there."""
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const M = globalThis.FlowMixin.methods, opened = [];
      const me = { flow: { nodes: [], links: [], next: 1, running: false }, flowUi: {}, models: [], form: { seed: 1, swap: {} }, sortModels: (x) => x,
                   isInstalled: () => true, ramBlocked: () => false, flowCanDownload: () => false, editorName: () => "PhotoCraft", error: "",
                   runJob: async () => ({ path: "/faceback.png" }),
                   editWithOriginal: async (r, o) => { opened.push([r.path, o]); }, editIn: async (r) => { opened.push([r.path]); } };
      for (const k of Object.keys(M)) if (typeof M[k] === "function") me[k] = M[k].bind(me);
      me.flowSave = () => {};
      const pic = me.flowAdd("pic", { x: 0, y: 0 }, false); pic.path = "/orig.png";
      const ed = me.flowAdd("edit", { x: 400, y: 0 }, false); me.flow.links.push({ from: pic.id, to: ed.id });
      const fb = me.flowAddNext(ed, me.flowNext(ed).find((x) => x.faceback)); fb.thenHand = true; me.flow.running = true;
      const p = M.flowStep.call(me, fb, { path: "/edited.png" }, {});
      await new Promise((r) => setTimeout(r, 10));
      const waiting = fb.handWaiting;
      me.flowAdoptEdits([{ id: 3, path: "/touched.png", settings: { edited_from: "/faceback.png" } }]);
      const got = await p;
      return { opened, waiting, got: got.path, after: fb.handWaiting };
    })()"""
    js = "globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n" + \
         (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    out = json.loads(p.stdout)
    assert out["opened"] == [["/faceback.png", "/orig.png"]] and out["waiting"] is True
    assert out["got"] == "/touched.png" and out["after"] is False



def test_touch_up_from_tools_goes_after_the_last_picture():
    """✋ Tools ▾ → Touch up (and right-click): after the chain's last picture, the original photo attached, first in
    the right-click ＋ Then… list."""
    if not shutil.which("node"):
        return
    expr = """(() => {
      const M = globalThis.FlowMixin.methods;
      const me = { flow: { nodes: [], links: [], next: 1, running: false }, flowUi: {}, models: [], form: { seed: 1, swap: {} }, sortModels: (x) => x,
                   isInstalled: () => true, ramBlocked: () => false, flowCanDownload: () => false, editorName: () => "PhotoCraft" };
      for (const k of Object.keys(M)) if (typeof M[k] === "function") me[k] = M[k].bind(me);
      me.flowSave = () => {};
      const pic = me.flowAdd("pic", { x: 0, y: 0 }, false); pic.path = "/orig.png";
      const ed = me.flowAdd("edit", { x: 400, y: 0 }, false); me.flow.links.push({ from: pic.id, to: ed.id });
      const up = me.flowAdd("tool", { x: 800, y: 300 }, false); up.tool = "enhance"; me.flow.links.push({ from: ed.id, to: up.id });
      me.flow.sel = null;
      const ctxFirst = me.flowCtxThen(up)[0].label;
      const h = me.flowAdd("hand");  // (the bar's ＋ and Tools ▾ both end here)
      return { from: me.flow.links.filter((l) => l.to === h.id).map((l) => l.from), up: up.id, orig: h.handOriginal, ctxFirst, msg: me.flow.msg };
    })()"""
    js = "globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n" + \
         (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\nconsole.log(JSON.stringify({expr}));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    out = json.loads(p.stdout)
    assert out["from"] == [out["up"]] and out["orig"] is True
    assert out["ctxFirst"] == "✋ Touch up in PhotoCraft" and "original photo attached" in out["msg"]



def test_touch_up_with_a_cabled_original():
    """✋ a picture cabled into the Touch up step's optional "original" opens beside it, not the chain's first photo;
    with nothing cabled it's still the photo the chain started from."""
    if not shutil.which("node"):
        return
    expr = """(async () => {
      const M = globalThis.FlowMixin.methods, L = globalThis.FlowLogic, opened = [];
      const me = { flow: { nodes: [], links: [], next: 1, running: false }, flowUi: {}, models: [], form: { seed: 1, swap: {} }, sortModels: (x) => x,
                   isInstalled: () => true, ramBlocked: () => false, flowCanDownload: () => false, editorName: () => "PhotoCraft", error: "",
                   editWithOriginal: async (r, o) => { opened.push([r.path, o]); }, editIn: async (r) => { opened.push([r.path]); } };
      for (const k of Object.keys(M)) if (typeof M[k] === "function") me[k] = M[k].bind(me);
      me.flowSave = () => {};
      const scene = me.flowAdd("pic", { x: 0, y: 0 }, false); scene.path = "/scene.png";
      const face = me.flowAdd("pic", { x: 0, y: 400 }, false); face.path = "/face.png";
      const ed = me.flowAdd("edit", { x: 400, y: 0 }, false); me.flow.links.push({ from: scene.id, to: ed.id });
      ed.result = "/edited.png";
      const h = me.flowAddTouchUp(ed);
      const ports = L.ports(h).map((p) => p.key + (p.optional ? "?" : ""));
      const need0 = L.need(h, me.flow.links, null);
      me.flow.running = true;
      let p = M.flowStep.call(me, h, { path: "/edited.png" }, {}); await new Promise((r) => setTimeout(r, 5)); me.flowHandDone(h, "skip"); await p;
      me.flow.links.push({ from: face.id, to: h.id, port: "original" });
      p = M.flowStep.call(me, h, { path: "/edited.png" }, { original: { path: "/face.png" } }); await new Promise((r) => setTimeout(r, 5)); me.flowHandDone(h, "skip"); await p;
      me.flow.running = false; h.result = "/mine.png";
      me.flowEditOut(h, true);
      return { ports, need0, opened, label: me.flowFaceFromLabel(h) };
    })()"""
    js = "globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n" + \
         (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    out = json.loads(p.stdout)
    assert out["ports"] == ["in", "original?"] and out["need0"] is None
    assert out["opened"] == [["/edited.png", "/scene.png"], ["/edited.png", "/face.png"], ["/mine.png", "/face.png"]]
    assert "cabled into original" in out["label"]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "ok")
