"""🎨 VAE choice everywhere an SD 1.5 / SDXL model draws: Create (as before), Image to image (the same list, shared,
each model remembering its own), Chain steps (their own VAE, else the one their model remembers, never Create's
model's), and the style helpers that use another model (that model's remembered VAE). Also: FLUX.2 Klein starts from
a picture on the fast engine (🔄 Change it, Chain's Redraw), and Klein 9B on 8 GB Macs reads extra pictures at 512."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()
FLOW = (ROOT / "app" / "renderer" / "flow.js").read_text()
ENGINE = (ROOT / "backend" / "engine.py").read_text()


def test_vae_in_image_to_image_and_chain():
    assert 'class="vae-row i2i-vae"' in HTML and HTML.count('@change="rememberVae"') == 2
    assert "flowVaes(n)" in HTML and "n.vae = $event.target.value" in HTML
    assert 'args.vae = m && ["sd15", "sdxl"].includes(m.family)' in FLOW
    assert APP.count("vae: this.vaeFor(m)") == 3 and 'sampler: "", vae: "",' not in APP


def test_vae_for_a_model():
    if not shutil.which("node"):
        return
    i = APP.index("    vaeFor(m) {")
    body = APP[i:APP.index("\n    },", i) + 6]
    js = ("const M = {" + body + "};\nconst me = { vaeByModel: { a: 'mse', b: 'mse', c: '__own__' }, vaes: [{ name: 'mse', family: 'sd15' }] };\n"
          "console.log(JSON.stringify([M.vaeFor.call(me, {id: 'a', family: 'sd15'}), M.vaeFor.call(me, {id: 'b', family: 'sdxl'}),"
          " M.vaeFor.call(me, {id: 'c', family: 'sd15'}), M.vaeFor.call(me, {id: 'z', family: 'sd15'}), M.vaeFor.call(me, null)]));")
    out = json.loads(subprocess.run(["node"], input=js, capture_output=True, text=True, check=True).stdout)
    assert out == ["mse", "", "__own__", "", ""]


def test_klein_starts_from_a_picture_and_9b_extras_smaller():
    assert '"krea2", "flux2", "moss"]' in APP and 'const REDRAW_FAST = ["zimage", "ernie", "flux", "qwen21", "krea2", "flux2", "moss"]' in FLOW
    assert "FLUX.2 Klein changes a picture with ✨ Edit with words (Image to image): pick it there." not in ENGINE
    assert 'if edit_id == "flux2_klein9b_mlx_q4" and 0 < ram < 12:' in ENGINE and "ref_area = min(ref_area, 512 * 512)" in ENGINE
    assert '!["flux2", "moss"].includes(m.family); },  // (Face detail\'s fast kinds: not Klein)' in FLOW
