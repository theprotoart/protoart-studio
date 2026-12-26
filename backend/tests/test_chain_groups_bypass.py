"""⛓ Chain: a bypassed step never stops ▶ Run chain (cabled or not; with nothing coming in it and the steps after it
are passed over), separate workflows on one canvas run on their own (▶▶ on a workflow's first step), and ▶ Run chain
runs the ready workflows while one with a ⚠ waits."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(expr):
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + f"\n{expr};"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout)


def test_bypass_and_groups():
    if not shutil.which("node"):
        return
    got = _run("""(async () => {
      const M = globalThis.FlowMixin.methods, L = globalThis.FlowLogic, made = [];
      const mk = (nodes, links) => {
        const me = { flow: { nodes, links, reuse: false, offer: "", msg: "" }, form: {}, status: "", models: [],
                     flowSave() {}, flowTitle: (n) => n.type + n.id, flowDownloadsFirst: async () => true, flowSig: (n) => "s" + n.id,
                     flowType: (t) => L.type(t), post: {},
                     flowStep: async (n, src) => { made.push(n.id); return { path: "/out" + n.id + ".png" }; } };
        for (const k of ["flowRun", "flowProblem", "flowBlocked", "flowReadyGroups", "flowGroupCount", "flowGroupHead", "flowRunGroup"]) me[k] = M[k].bind(me);
        me.flowModels = () => []; me.isInstalled = () => true; me.flowCanDownload = () => true; me.flowRecipe = () => null; me.flowGuideType = () => null;
        return me;
      };
      // A: picture → redraw-free tool steps; B: a SeedVR2-like tool step on its own, bypassed (no cable in)
      const nodes = [{ id: 1, type: "pic", path: "/a.png" }, { id: 2, type: "tool", tool: "enhance" }, { id: 3, type: "tool", tool: "seedvr2", bypass: true },
                     { id: 4, type: "tool", tool: "faces" }];
      const a = mk(nodes, [{ from: 1, to: 2 }, { from: 3, to: 4 }]);
      const blocked = a.flowBlocked();
      await a.flowRun();
      const r1 = { blocked, made: made.slice(), s3: a.flow.nodes[2].status, s4: a.flow.nodes[3].status, msg: a.flow.msg };
      // two separate workflows; ▶▶ runs just one; ▶ Run chain runs the ready one while the other has a ⚠
      made.length = 0;
      const b = mk([{ id: 1, type: "pic", path: "/a.png" }, { id: 2, type: "tool", tool: "enhance" },
                    { id: 5, type: "pic", path: "/b.png" }, { id: 6, type: "tool", tool: "enhance" }, { id: 7, type: "tool", tool: "faces" }],
                   [{ from: 1, to: 2 }, { from: 5, to: 6 }]);
      const heads = b.flow.nodes.filter((n) => b.flowGroupHead(n)).map((n) => n.id);
      await b.flowRunGroup(b.flow.nodes[2]);
      const onlyB = made.slice(); made.length = 0;
      await b.flowRun();
      return { r1, heads, onlyB, readyRun: made.slice(), msg: b.flow.msg, blocked2: b.flowBlocked() };
    })().then((r) => console.log(JSON.stringify(r)))""")
    r1 = got["r1"]
    assert r1["blocked"] == ""                                        # the bypassed, uncabled step doesn't block
    assert r1["made"] == [2] and r1["s3"].startswith("⏸") and r1["s4"].startswith("⏸")
    assert set(got["heads"]) == {1, 5, 7}                             # ▶▶ on each workflow's first step
    assert got["onlyB"] == [6]                                         # ▶▶ ran just that workflow
    assert got["readyRun"] == [2, 6] and "Not run" in got["msg"] and "tool7" in got["msg"]  # the ⚠ one waited
    assert got["blocked2"] == ""
