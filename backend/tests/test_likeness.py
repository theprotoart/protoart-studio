"""💪 Likeness per extra picture (refweights.py): where the bias goes in each model's attention, the weights from the
app, and that the engine, the Mac worker, the PC worker and the app pass them along."""
import math
from pathlib import Path

import refweights as rw

ROOT = Path(__file__).resolve().parents[2]
ENG = (ROOT / "backend" / "engine.py").read_text()
MLXW = (ROOT / "backend" / "mlx_worker.py").read_text()
PCW = (ROOT / "backend" / "pc_worker.py").read_text()
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()


def test_weights_are_cleaned_and_padded():
    assert rw.clean_weights([1.5, "x", 9, -1, float("nan")], 6) == [1.5, 1.0, 2.0, 0.0, 1.0, 1.0]
    assert not rw.needed([1, 1.0, "1"]) and rw.needed([1, 0.7])


def test_tail_layout_flux2():
    # [text 2 | drawing 4 | picture 1 (3) | picture 2 (1)]
    p = {"layout": "tail", "weights": [1.0, 2.0], "lens": [3, 1], "draw": 4}
    r0, r1, cols = rw.placement(10, 10, p)
    assert (r0, r1) == (2, 6) and cols == [(9, 10, math.log(2.0))]
    assert rw.placement(6, 10, p)[:2] == (2, 6)  # a cached step: the query is text + drawing
    assert rw.placement(4, 4, p) is None  # the pictures reading themselves
    assert rw.placement(3, 10, p) is None


def test_after_draw_layout_flux3():
    p = {"layout": "after_draw", "weights": [0.5, 1.0], "lens": [3, 1], "draw": 4}
    assert rw.placement(10, 10, p) == (0, 4, [(4, 7, math.log(0.5))])
    assert rw.placement(4, 4, p) is None


def test_where_the_pictures_are():
    t = [0] * 4 + [10] * 3 + [20] * 2
    assert rw.lens_from_t(t) == (4, [3, 2]) and rw.lens_from_t([0, 0]) == (2, None)
    assert rw.lens_from_layers([-1, -1, -2]) == [2, 1]


def test_zero_ignores_a_picture():
    assert rw.log_bias(0) < -9 and rw.log_bias(1) == 0


def test_passed_along():
    assert '"ref_weights": ref_weights' in ENG and "_face_only_refs" in ENG and 'roles[i] not in ("free", "person", "character")' in ENG
    assert "refweights.mlx_watch(m.transformer, fam)" in MLXW and "with refweights.active(likeness):" in MLXW
    assert "lw[i]" in MLXW  # Krea 2: on top of its own boosts
    assert "refweights.torch_install()" in PCW and 'make_plan("tail", refweights.clean_weights(a.get("ref_weights") or [], n),' in PCW
    assert "likenessArgs()" in APP and "refRoleSentences()" in APP and '{ id: "face", label: "😶 Face only" }' in APP
    assert "setRefWeight(i, $event.target.value)" in HTML and "removeEditRef(i)" in HTML and "ref-role-words" in HTML


def test_mlx_bias_matches_the_maths():
    try:
        import mlx.core as mx
        import mlx.core.fast as F
        import numpy as np
    except Exception:  # (not on this computer: the PC, or Linux CI)
        return
    rw.mlx_install()
    mx.random.seed(1)
    q, k, v = (mx.random.normal((1, 1, 10, 8)) for _ in range(3))
    plan = {"layout": "tail", "weights": [3.0, 0.5], "lens": [3, 1], "draw": 4, "applied": 0}
    rw.STATE["plan"], rw.STATE["inside"] = plan, 1
    try:
        got = np.array(F.scaled_dot_product_attention(q, k, v, scale=0.3))
    finally:
        rw.STATE["plan"], rw.STATE["inside"] = None, 0
    s = np.array(q[0, 0] @ k[0, 0].T) * 0.3
    s[2:6, 6:9] += math.log(3)
    s[2:6, 9:10] += math.log(0.5)
    e = np.exp(s - s.max(1, keepdims=True))
    e /= e.sum(1, keepdims=True)
    assert np.allclose(got[0, 0], e @ np.array(v[0, 0]), atol=1e-4) and plan["applied"] == 1


def test_chain_steps_too():
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert "flowPicRole(n, k)" in flow and "ref_weights: ports.map((k) => this.flowPicWeight(n, k))" in flow and "...pick," in flow
    assert "flowSetPic(n, pk, 'picWeights'" in HTML


def test_a_picture_kept_to_an_area():
    # a 4x4 drawing (16 tokens), picture 2 kept to the left half
    p = {"layout": "tail", "weights": [1.0, 1.5], "lens": [16, 4], "draw": 16, "regions": [None, (0, 0, 0.5, 1)], "size": (64, 64)}
    r0, r1, cols = rw.placement(2 + 16 + 20, 2 + 16 + 20, p)
    assert (r0, r1) == (2, 18) and len(cols) == 1
    a, b, v, rows, outside = cols[0]
    assert (a, b) == (34, 38) and v == math.log(1.5) and outside == math.log(1.5 * rw.OUTSIDE)
    assert list(rows[:4]) == [1, 1, 0, 0] and sum(rows) == 8
    assert rw.grid(16, (64, 64)) == (4, 4) and rw.grid(8, (64, 32)) == (2, 4)
    assert rw.needed_any([1, 1], [None, (0, 0, 0.5, 1)]) and not rw.needed_any([1, 1], [None, None])
    assert '"ref_regions": ref_regions' in ENG and "def _area_boxes" in ENG and "REF_AREAS" in APP


def test_colour_cast_is_taken_off_but_new_things_keep_theirs():
    import numpy as np
    import cv2
    from PIL import Image
    import color_match as cm
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur((rng.random((200, 200, 3)) * 255).astype(np.uint8), (0, 0), 2)
    res = base.astype(np.float32)
    res[..., 0] *= 1.15
    res[..., 2] *= 0.85  # a warm cast all over
    res[70:130, 70:130] = [30, 200, 60]  # and a new green thing
    fixed, moved = cm.fix_cast(Image.fromarray(np.clip(res, 0, 255).astype(np.uint8)), Image.fromarray(base))
    f = np.asarray(fixed).astype(float)
    assert moved > 5 and np.abs(f[:50] - base[:50]).mean() < 4 and f[100, 100][1] > 150
    assert 'args.get("cast_fix")' in ENG and "cast_fix: !!this.form.cast_fix" in APP


def test_adonis_recipes_and_chain():
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    bee = (ROOT / "backend" / "bee_backend.py").read_text()
    assert 'id: "tf_adonis"' in APP and 'id: "tf_adonis_post"' in APP and "keep the skin's own colours" in APP
    assert '("n8te0/adonis_flux2klein", "adonis_refine.safetensors"): "flux2"' in bee
    assert 'recipe: "tf_adonis_post"' in flow


def test_keep_the_original_light():
    import numpy as np
    from PIL import Image
    import color_match as cm
    h = w = 96
    light = (60 + 120 * (np.mgrid[0:h, 0:w][1] / w)).astype(np.float32)
    orig = Image.fromarray(np.stack([light, light * 0.5, light * 0.3], -1).astype(np.uint8))
    flat = Image.fromarray(np.stack([np.full((h, w), 80), np.full((h, w), 90), np.full((h, w), 200)], -1).astype(np.uint8))
    g = np.asarray(cm.graft(flat, orig, Image.new("L", (w, h), 255), "light")).astype(float)
    assert g[48, 90].sum() > g[48, 5].sum() + 60 and g[48, 90][2] > g[48, 90][0]  # the light from the left, still blue
    assert cm.graft(flat, orig, Image.new("L", (w, h), 255), "all") is flat
    assert 'args.get("graft") in ("light", "texture")' in ENG


def test_redraws_keep_the_light_and_lose_the_drift(tmp_path=None):
    import tempfile
    import numpy as np
    import cv2
    from PIL import Image
    import engine
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur((rng.random((160, 160, 3)) * 255).astype(np.uint8), (0, 0), 2)
    d = Path(tempfile.mkdtemp())
    Image.fromarray(base).save(d / "orig.png")
    drift = base.astype(np.float32)
    drift[..., 0] *= 1.15
    drift[..., 2] *= 0.85
    out = Image.fromarray(np.clip(drift, 0, 255).astype(np.uint8))
    e = engine.Engine.__new__(engine.Engine)
    same = e._redraw_finish(out, {"init_image": str(d / "orig.png")})
    assert same is out  # nothing asked: nothing done
    fixed = e._redraw_finish(out, {"init_image": str(d / "orig.png"), "redraw_cast_fix": True, "redraw_graft": "light"})
    assert np.abs(np.asarray(fixed).astype(float) - base).mean() < np.abs(drift - base).mean() / 3
    eng = (ROOT / "backend" / "engine.py").read_text()
    assert eng.count("self._redraw_finish(image, args") == 3
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert "redraw_graft: n.graft" in flow and "form.redraw_cast_fix" in HTML
