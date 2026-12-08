"""🔗 Chain: ⇆ Before / after (the whole chain's start found up the In cables), 🎨 colours for a step and everything
after it, and the ⚠ / ⓘ bar's notes."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _logic(js):
    code = "global.window = {}; require(process.argv[1]); const L = globalThis.FlowLogic;\n" + js
    r = subprocess.run(["node", "-e", code, str(ROOT / "app" / "renderer" / "flow.js")], capture_output=True, text=True)
    return json.loads(r.stdout.strip().splitlines()[-1]), r.stderr


def test_downstream_and_start():
    out, err = _logic("""
    const nodes = [{id: 'a', type: 'pic', path: '/p.png'}, {id: 'b', type: 'edit', result: '/b.png'}, {id: 'c', type: 'tool', result: '/c.png'},
                   {id: 'm', type: 'make', result: '/m.png'}, {id: 'r', type: 'redraw', result: '/r.png'}, {id: 'x', type: 'pic', path: '/face.png'}];
    const links = [{from: 'a', to: 'b'}, {from: 'b', to: 'c'}, {from: 'x', to: 'b', port: 'p2'}, {from: 'm', to: 'r'}];
    console.log(JSON.stringify([[...L.downstream('a', links)].sort(), [...L.downstream('c', links)],
      L.chainStart('c', nodes, links), L.chainStart('r', nodes, links), L.chainStart('m', nodes, links),
      L.colorHex('blue'), L.colorHex('')]));
    """)
    assert out == [["a", "b", "c"], ["c"], "/p.png", "/m.png", "", "#3d7be0", ""], err


def test_wired_up():
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert 'n.before = (src && src.path) || "";' in flow and "flowNotes(n)" in flow and "flowIssues()" in flow
    assert 'class="flow-cmp-back"' in html and "flowCompareChain" in html and "flowColor(flowCtxNode()" in html
    assert "'--fn-color': flowColorHex(n)" in html and "flowFocus(it.id)" in html
