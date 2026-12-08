"""🕺 MiniMax-H3 Pose transfer recipe (its LoRA fetched from its page, the pose picture handed over first, H3's own LoRA
list for edits), and Thresholds: Image to image's shape drawn live as the slider moves, Chain's Cut out / Edge map /
Black shape steps with Threshold sliders that move without saving at every step."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()
FLOW = (ROOT / "app" / "renderer" / "flow.js").read_text()
ENGINE = (ROOT / "backend" / "engine.py").read_text()


def test_pose_recipe_and_its_lora():
    import bee_backend
    assert bee_backend.RECIPE_HF_LORAS[("supermansundies/Minimax-H3-Image-Pose-Transfer-Lora",
                                        "minimax-h3-image_pose-transfer_v2.safetensors")] == "h3"
    i = APP.index('id: "pose_transfer"')
    rec = APP[i:APP.index("\n  { id:", i)]
    assert "h3: true" in rec and "pose_first: true" in rec and 'sampler: "lcm"' in rec and "<Picture 1>" in rec
    assert 'edit_model: "h3_image"' in APP and "pose_first: !!r.pose_first" in APP
    assert "ref_files[0], ref_files[1] = ref_files[1], ref_files[0]" in ENGINE and "loras=h3_loras" in ENGINE
    assert "def _h3_edit_loras" in ENGINE


def test_shape_slider_is_live_and_saved_on_release():
    assert 'shapeLiveDraw()" @change="shapeRemake(true)"' in HTML and "async shapeLiveDraw()" in APP
    assert "finally { this.shpLive = false; }" in APP


def test_chain_threshold_sliders():
    for t in ("cutout", "canny", "shape"):
        assert f"n.showOpts && n.tool === '{t}'" in HTML
    assert 'id: "shape", icon: "⬛"' in FLOW and 'call("make_shape"' in FLOW
    assert "threshold: own.threshold ?? o.threshold" in FLOW
    a = HTML.index('<template v-else-if="n.type === \'tool\'">')
    seg = HTML[a:HTML.index("n.tool === 'camera'", a) + 3000]
    assert "@change=\"flowSetOpt(n, 'threshold', +$event.target.value)\"" not in seg  # (live now, saved on release)
    js = "globalThis.window = undefined;\n" + FLOW + """
      const M = globalThis.FlowMixin.methods, me = { post: { cut: { threshold: 0.4, grow: 2 }, depth: {} } };
      console.log(JSON.stringify(["cutout", "canny", "shape"].map((t) => M.flowToolBase.call(me, t))));"""
    out = json.loads(subprocess.run(["node"], input=js, capture_output=True, text=True, check=True).stdout)
    assert out == [{"threshold": 0.4, "grow": 2}, {"low": 100, "high": 200}, {"threshold": 128, "solid": False, "light": False}]
