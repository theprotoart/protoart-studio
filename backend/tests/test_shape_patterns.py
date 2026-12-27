"""🔤 Fill a shape: the illusion patterns (spirals, rings, checkerboards, QR-style squares, nested corners) next to
the heart, star…, and ↻ Rotate / ⇋ Flip / ⇵ Flip for any ready shape. Drawn on a real canvas in a browser here."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app" / "renderer" / "app.js").read_text()


def test_patterns_listed_and_buttons_there():
    for pid in ("spiral", "spiral_bold", "rings", "checker2", "checker4", "checker5", "checker8", "qr", "corners"):
        assert f'id: "{pid}"' in APP, pid
    h = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "shpTurn(90)" in h and "shpFlip('h')" in h and "shpFlip('v')" in h


def test_drawn_with_turns_and_flips():
    if not shutil.which("node"):
        return
    start = APP.index("const SHAPES = [")
    shapes = APP[start:APP.index("const CHOICE_THUMBS", start)]  # the shapes and the patterns pushed after them
    i = APP.index("    async shapeDraw(cv, W, H, st) {")
    draw = APP[i:APP.index("\n    },", i)].strip().replace("async shapeDraw(", "async function shapeDraw(", 1) + "\n}"
    js = r"""
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  const out = await p.evaluate(async ([shapes, draw]) => {
    eval(shapes + "\nwindow.SHAPES = SHAPES;");
    const fn = eval("(" + draw.replace("async function shapeDraw(", "async function(") + ")");
    const dark = (cv, x, y) => cv.getContext('2d').getImageData(x, y, 1, 1).data[0] < 128;
    const res = {};
    for (const sh of SHAPES) {
      const cv = document.createElement('canvas');
      const ok = await fn.call({ shp: { how: 'ready', ready: sh.id, invert: false, rot: 0 } }, cv, 256, 256);
      const d = cv.getContext('2d').getImageData(0, 0, 256, 256).data; let n = 0;
      for (let k = 0; k < d.length; k += 4) if (d[k] < 128) n++;
      res[sh.id] = { ok, black: n / (256 * 256) };
    }
    // checker2: top-left black; flipped left-right: top-left white; turned 90°: top-left white too
    const c = async (st) => { const cv = document.createElement('canvas'); await fn.call({ shp: Object.assign({ how: 'ready', ready: 'checker2' }, st) }, cv, 256, 256); return dark(cv, 20, 20); };
    res.turns = [await c({}), await c({ flipH: true }), await c({ flipV: true }), await c({ rot: 90 }), await c({ rot: 180 })];
    const h = async (st) => { const cv = document.createElement('canvas'); await fn.call({ shp: Object.assign({ how: 'ready', ready: 'heart' }, st) }, cv, 256, 256); return [dark(cv, 128, 200), dark(cv, 128, 56)]; };
    res.heartFlip = [await h({}), await h({ flipV: true })];
    // ⤢ Size: half size leaves the corners of a full-frame pattern white; 100% is as before
    const sz = async (size) => { const cv = document.createElement('canvas'); await fn.call({ shp: { how: 'ready', ready: 'checker2', size } }, cv, 256, 256); return dark(cv, 20, 20); };
    res.size = [await sz(100), await sz(50)];
    return res;
  }, [process.argv[1], process.argv[2]]);
  console.log(JSON.stringify(out)); await b.close();
})();
"""
    r = subprocess.run(["node", "-e", js, shapes, draw], capture_output=True, text=True, timeout=120,
                       cwd=str(ROOT / "packaging" / "ui_smoke"))
    if r.returncode and "Cannot find module 'playwright'" in r.stderr:
        return  # no browser library on this Mac (it's only in the build machine's test tools): nothing to draw with
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads(r.stdout)
    for pid in ("spiral", "spiral_bold", "rings", "checker2", "checker4", "checker5", "checker8", "qr", "corners"):
        assert out[pid]["ok"] and 0.2 < out[pid]["black"] < 0.8, (pid, out[pid])
    assert out["turns"] == [True, False, False, False, True]  # (a 2 × 2 board turned 180° looks the same)
    assert out["heartFlip"] == [[True, False], [False, True]]  # the point at the bottom; flipped: at the top
    assert out["size"] == [True, False]  # half size: the corner is background
