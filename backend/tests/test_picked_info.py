"""The picture info names what was picked: a recipe's own choices (Fill a shape, Seamless pattern, a look's boxes),
MiniMax-H3's speed and layout preset, Tools' film look."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_recipe_opts_kept_short():
    ro = engine.recipe_opts({"recipe_opts": {"Shape": "the word “LOVE”", "Inverted": "", "x" * 50: "y" * 200}})
    assert ro["Shape"] == "the word “LOVE”" and "Inverted" not in ro
    assert all(len(k) <= 30 and len(v) <= 120 for k, v in ro.items())
    assert engine.recipe_opts({}) is None and engine.recipe_opts({"recipe_opts": "nope"}) is None


def test_h3_layout_preset_named():
    assert engine.look_info({"h3_preset": "📓 Manga draft page"}) == {"h3_preset": "📓 Manga draft page"}
    assert engine.look_info({"h3_preset": "any"}) == {}


def test_wired_up():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    eng = (ROOT / "backend" / "engine.py").read_text()
    assert "pickedInfo(detail)" in html and "    pickedInfo(d) {" in app
    assert app.count("recipe_opts: this.shapeOpts(") == 2 and 'recipe: "tf_pattern"' in app and "this.tfOpts(rec)" in app
    assert 'settings["recipe_opts"] = recipe_opts(args)' in eng and '"h3_speed": {2: "draft", 4: "balanced"}' in eng


def test_use_these_settings_brings_edits_back():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    eng = (ROOT / "backend" / "engine.py").read_text()
    assert 'if (["word_edit", "combined", "camera_angle"].includes(r.kind)) return this.reuseEdit(r);' in app
    assert app.count("recipe_state: ") >= 3 and "    shapeState() {" in app
    for key in ('settings["init_image"]', 'settings["user_prompt"]', 'settings["edit_refs"]', 'settings["recipe_state"]', 'settings["h3_side"]'):
        assert key in eng, key
    assert 'cmd == "file_exists"' in (ROOT / "backend" / "bee_backend.py").read_text()


def test_no_2048_edits_under_16gb_and_eta_doesnt_freeze():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "h3_speed: this.h3SpeedEdit() ?" in app and "this.sys.ram_gb >= 15.5" in app
    assert "elapsed + (pr.steps - pr.step) * pace + 2" in app and "taking longer than usual: almost done…" in app


def test_first_step_time_doesnt_make_the_clock_jump():
    """⏱ A 4-step ✨ Edit with words (~70 s a step, ~40 s loading Klein and its LoRAs first): after step 1 the clock
    counts the 3 steps left at the learned pace, not the time so far × 4 (that jumped from ~5 to ~8 minutes)."""
    import shutil
    import subprocess
    if not shutil.which("node"):
        return
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    body = app[app.index("    jobEtas() {"):app.index("    elapsedText() {")]
    pm = next(line for line in app.splitlines() if line.startswith("const perfModelOf = "))  # (a helper jobEtas uses)
    js = (pm + "\nconst DEFAULT_JOB_S = {};\nconst M = {" + body + "};\n"
          "const now = 1000000; const me = { queue: [{ id: 1, cmd: 'edit_words', model: 'k', state: 'running' }], jobStartedAt: now - 110000,"
          " clockNow: () => now, progress: { job: 1, step: 1, steps: 4, image: 1, images: 1 }, perf: { models: {}, jobs: { edit_words: 300 }, pace: { 'edit_words:k': 70 } },"
          " genLeft: () => null, models: [], lastModel: 'k' };\n"
          "console.log(JSON.stringify(M.jobEtas.call(me)[0].remaining));")
    r = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-600:]
    left = json.loads(r.stdout)
    assert 200 <= left <= 220, left  # 3 × 70 s (+2), not 110 × 4 − 110 = 330


def test_edit_pictures_go_in_at_the_working_size():
    """FLUX 3 reads its pictures at the size they come in: a big one asked an 8 GB Mac for one 8.4 GB block."""
    from PIL import Image
    fit = engine.Engine._edit_fit
    big = fit(Image.new("RGB", (1536, 2048)), 656 * 880)
    assert big.width * big.height <= 656 * 880 and big.width % 16 == 0 and big.height % 16 == 0
    assert abs(big.width / big.height - 0.75) < 0.03
    small = Image.new("RGB", (300, 400))
    assert fit(small, 1024 * 1024) is small
    eng = (ROOT / "backend" / "engine.py").read_text()
    assert "self._edit_fit(image, ew * eh).save(first)" in eng and "self._edit_fit(im.convert(\"RGB\"), ref_area).save(p)" in eng


def _etas(job, progress, perf, elapsed):
    import subprocess
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    body = app[app.index("    jobEtas() {"):app.index("    elapsedText() {")]
    pre = "\n".join(line for line in app.splitlines()
                    if line.startswith("const perfModelOf = "))
    start = app.index("const DEFAULT_JOB_S = ")
    pre += "\n" + app[start:app.index("};", start) + 2]
    js = (pre + "\nconst M = {" + body + "};\nconst now = 1e7; const me = { queue: [" + json.dumps(job) + "], jobStartedAt: now - "
          + str(elapsed * 1000) + ", clockNow: () => now, progress: " + json.dumps(progress) + ", perf: " + json.dumps(perf)
          + ", genLeft: () => null, models: [], lastModel: '', timing: {} };\nconsole.log(JSON.stringify(M.jobEtas.call(me)[0]));")
    r = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-600:]
    return json.loads(r.stdout)


def test_minimax_edit_time_is_its_own():
    """⏱ A MiniMax-H3 edit (6 steps of minutes each on 8 GB) isn't timed like FLUX.2 Klein's 4-minute edits: after its
    first step the rest is counted at MiniMax-H3's pace (it said ~4 min for 25+), and on a long first step with no
    figure to go by the clock says it can't tell (it sat at 00:01)."""
    import shutil
    if not shutil.which("node"):
        return
    job = {"id": 1, "cmd": "edit_words", "edit_model": "h3_image", "state": "running"}
    klein = {"models": {}, "jobs": {"edit_words": 220}, "pace": {"edit_words:flux2_klein9b_mlx_q4": 52}}
    e = _etas(job, {"job": 1, "step": 1, "steps": 6}, klein, 960)
    assert e["remaining"] > 20 * 60, e  # 5 steps left at ~5 min, not 4 min
    e = _etas(job, {"job": 1, "step": 0, "steps": 6}, klein, 2400)
    assert e["unknown"], e
    k = _etas({"id": 1, "cmd": "edit_words", "edit_model": "flux2_klein9b_mlx_q4", "state": "running"},
              {"job": 1, "step": 2, "steps": 4}, klein, 110)
    assert not k.get("unknown") and k["remaining"] < 200, k


def test_chain_edit_step_speed():
    """⚡ A Chain Edit / Style step can be made quicker or finer (it always took the model's own steps)."""
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "flowEditSteps(n, m)" in flow and flow.count("...(this.flowEditSteps ? this.flowEditSteps(n, m) : {})") == 2
    assert "fn-speed" in html and "flowEditStepsShown(n," in html
