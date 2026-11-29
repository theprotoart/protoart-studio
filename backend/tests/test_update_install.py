"""↻ Install and restart: the new app is copied in while the old one is still open (so reopening it too soon can't
leave the old version), and the script that runs after quitting only swaps the folders and opens the new app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_copy_before_quit_swap_after():
    main = (ROOT / "app" / "main.js").read_text()
    body = main[main.index('handle("update:install"'):main.index('handle("update:openPage"')]
    prep, swap = body.index("const prep = ["), body.index("const script = [")
    assert prep < swap and "ditto" in body[prep:swap] and "ditto" not in body[swap:]
    assert body.index("await new Promise((done)") < body.index("app.quit()")      # the copy finishes before quitting
    assert "kill -0" in body[swap:] and "mv " in body[swap:] and "open " in body[swap:]
    assert "await shell.openPath(dmg)" in body[prep:swap + 2000]                    # a failed copy opens the installer


def test_installing_shown_and_ram_text():
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "upd.busy === 'install'" in html and "Installing…" in html
    assert "needRamText(m)" in html and "GB+ is faster" in app


def test_sweet_treat_faces_and_font():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    blk = app[app.index('id: "tf_sweet"'):][:3000]
    assert 'kind: "choice"' in blk and '"cupcake"' in blk and '"own"' in blk and "exact form" in blk
    assert 'x[0] === "own")' in app                                   # typing your own treat picks My own
    assert 'id: "faces", icon: "🙂"' in app and "selFaceAt(p, sub)" in app and 'call("faceswap_faces"' in app
    word = html[html.index("<template v-if=\"shp.how === 'word'\">"):][:2500]
    assert "shape-font-own" in word                                    # own font right under the font buttons


def test_style_transfer():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    blk = app[app.index('id: "tf_style_transfer"'):][:3500]
    assert 'sec: "style"' in blk and '"strong", "Strong"' in blk and '"exact", "Exact layout"' in blk and "keep_faces" not in blk
    assert 'text.split("the style reference").join(n ? `Picture ${n}` : "the style described below")' in app
    assert "pickEditRecipe('tf_style_transfer')" in html and "!x.sec)" in html


def test_style_transfer_instantstyle():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    body = app[app.index("    styleSdxlArgs(m) {"):][:3000]
    assert 'take: "style"' in body and 'type: "union:canny"' in body and 'i2i_mode: "change"' in body
    assert '(f.tf.words || {}).engine === "sdxl") return this.styleSdxl()' in app
    eng = (ROOT / "backend" / "engine.py").read_text()
    assert 'return {"up": {"block_0": [0.0, scale, 0.0]}}' in eng   # InstantStyle: the style block only


def test_choice_lines_in_prompt_box():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "function tfStartPrompt(r, words = {})" in app and "    tfChoose(sl, v) {" in app
    assert 'if (line && !text.includes(line)) adds.push(line)' in app and '@click="tfChoose(sl, o[0])"' in html


def test_fast_models_and_controlnet():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    body = app[app.index("    async generateI2I() {"):][:24000]
    assert "let skipCN = false" in body and "pose_image: f.init_image" in body and "if (!f.control.type || skipCN)" in body
    assert "changes your picture with Change it only: tick “Start from this picture” and take the ControlNet off" not in body


def test_quick_edits_are_tiles_and_stats_script():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    for rid in ["tf_outfit", "tf_into_scene", "tf_together", "tf_remove_people", "tf_remove_one", "tf_tidy_bg", "tf_game_cover"]:
        blk = app[app.index(f'id: "{rid}"'):][:600]
        assert 'sec: "fix"' in blk, rid
    assert "const EDIT_QUICK = [];" in app and "const H3_QUICK = [];" in app
    assert app.index("const LOADING_ART") < app.index("const EDIT_RECIPES")
    src = (ROOT / "packaging" / "download_stats.py").read_text()
    assert "api.github.com/repos/" in src and "downloadsAllTime" in src and "download-stats.csv" in src


def test_controlnet_skips_slow_dbee_copy():
    src = (BACKEND / "controlnet.py").read_text() if "BACKEND" in globals() else open(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "controlnet.py")).read()
    assert "_official_cached(repo) or kind in _dbee_failed()" in src
    i = src.index("if dbee:")
    assert src.index("cn = clean_from_unet(unet)", i) < src.index("tdict_reader.TDict(dbee)", i)
    assert "_dbee_failed(add=kind)" in src


def test_style_transfer_reads_the_style_and_stays_3d():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    app = (root / "app" / "renderer" / "app.js").read_text()
    assert 'this.runJob("interrogate", { path: style, mode: "style" })' in app
    assert 'f.edit_recipe === "tf_style_transfer" && !(await this.styleWords())' in app
    assert "never a flat drawing or 2D cartoon" in app
    assert '"style": ("Describe only the visual style' in (root / "backend" / "vlm.py").read_text()
    html = (root / "app" / "renderer" / "index.html").read_text()
    assert '<div id="sx-card-here"></div>' in html and 'to="#sx-card-here"' in html


def test_keep_the_face_wiring():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    app = (root / "app" / "renderer" / "app.js").read_text()
    eng = (root / "backend" / "engine.py").read_text()
    assert '["face", "👤 Keep the face", ""]' in app
    assert '(this.sys.ram_gb || 8) >= 15.5 && this.sdxlForStyle() ? "instantid" : "faceid"' in app
    assert "face_id: { image: f.init_image" in app and "instant_id: { image: f.init_image" in app
    assert "self._face_id_embeds(pipe, face_pack, ip_image, cfg > 1)" in eng
    assert "self._instantid_embeds(pipe, iid_pack, cfg > 1)" in eng
    assert 'weight_name=_iid.ADAPTER, image_encoder_folder=None' in eng


def test_instantid_helpers():
    import sys, pathlib
    import numpy as np
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    import instant_id as iid
    try:
        import cv2  # noqa: F401
    except ImportError:
        return
    img = iid.draw_kps((256, 320), np.array([[90, 120], [160, 120], [125, 160], [100, 200], [150, 200]], np.float32))
    assert img.size == (256, 320) and np.asarray(img).max() > 0

    class FakeCN:
        def forward(self, *a, encoder_hidden_states=None, **kw):
            return encoder_hidden_states
    cn = FakeCN()
    holder = {}
    iid.feed_face_tokens(cn, holder)
    assert cn.forward(1, encoder_hidden_states=np.zeros((2, 77, 8))).shape == (2, 77, 8)  # no tokens: the prompt

    class T:  # tokens with .shape and .to
        shape = (2, 16, 8)
        def to(self, dt): return self
    class E:
        shape = (2, 77, 8)
        dtype = None
    holder["tokens"] = T()
    assert isinstance(cn.forward(1, encoder_hidden_states=E()), T)
    h2 = {"tokens": None}
    iid.feed_face_tokens(cn, h2)  # a new picture's holder is read, not the first one
    assert isinstance(cn.forward(1, encoder_hidden_states=E()), E)


def test_from_pipe_keeps_quantized_parts():
    import pathlib
    eng = (pathlib.Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert eng.count(".from_pipe(") == 2  # only inside _from_pipe (and its docstring)
    assert 'if getattr(m, "is_quantized", False) and isinstance(m, torch.nn.Module):' in eng


def test_8gb_style_jobs_lighter():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    eng = (root / "backend" / "engine.py").read_text()
    app = (root / "app" / "renderer" / "app.js").read_text()
    assert 'net.set_attention_slice("auto" if slice_attn else None)' in eng  # the ControlNet sliced too
    assert "step_seen = threading.Event()" in eng and "first_step = threading.Event()" not in eng
    assert 'cap = min(cap, max(384, int(args["max_side"])))' in eng
    assert "{ max_side: 640 }" in app and "{ max_side: 832 }" in app
