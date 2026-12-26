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
    assert "refweights.torch_install()" in PCW and 'make_plan("tail", a["ref_weights"])' in PCW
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
    assert "flowPicRole(n, k)" in flow and "ref_weights: ports.map((k) => this.flowPicWeight(n, k))" in flow and "...pick });" in flow
    assert "flowSetPic(n, pk, 'picWeights'" in HTML
