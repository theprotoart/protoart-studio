"""🩹 Krea 2's small copy with the detail fix (krea2_mixed.LOWRANK): a 2-/3-bit layer's strong patterns are kept at full
precision beside it and only the rest is rounded. Needs MLX (skipped without it): checked are that it loses less than
plain rounding, that the copy's files carry it, and that loading puts it back on top of the shrunk layers."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import mlx.core as mx
    import mlx.nn as nn
    HAVE_MLX = True
except ImportError:  # (the app's own tests run without MLX)
    HAVE_MLX = False

import krea2_mixed as K  # noqa: E402


def test_plan_and_wiring_without_mlx():
    assert K.lowrank_plan({"blocks.5.mlp.w1": 2, "blocks.5.attn.wq": 3, "blocks.0.attn.wq": 4}) == {
        "blocks.5.mlp.w1": 64, "blocks.5.attn.wq": 32}
    assert K.FORMAT == 2 and 1 in K.FORMATS  # copies made before the fix still load
    w = (Path(__file__).resolve().parents[1] / "mlx_worker.py").read_text()
    assert "krea2_mixed.attach_detail_fix(m.transformer, path)" in w
    assert w.index("I._apply_lora(m,") < w.index("attach_detail_fix(m.transformer")  # after the LoRAs


def _model():
    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq, self.wv = nn.Linear(128, 128, bias=False), nn.Linear(128, 128, bias=False)

        def __call__(self, x):
            return self.wv(self.wq(x))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attn()

    class T(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = [Block() for _ in range(6)]

        def __call__(self, x):
            for b in self.blocks:
                x = b.attn(x)
            return x

    mx.random.seed(3)
    t = T()
    for b in t.blocks:  # weight-like: heavy-ish tails and a few outlier input channels
        for lin in (b.attn.wq, b.attn.wv):
            w = mx.random.normal(lin.weight.shape) * 0.05
            w = w.at[:, :4].multiply(8.0)
            lin.weight = w
    return t


def test_split_loses_less_than_plain_rounding():
    if not HAVE_MLX:
        return
    mx.set_default_device(mx.cpu)
    w = _model().blocks[3].attn.wv.weight
    x = mx.random.normal((64, 128))
    ref = x @ w.T
    plain = mx.dequantize(*mx.quantize(w, group_size=64, bits=2), group_size=64, bits=2)
    a, b, res = K.lowrank_split(w, 2, 16)
    fixed = mx.dequantize(*mx.quantize(res, group_size=64, bits=2), group_size=64, bits=2) + \
        a.astype(mx.float32) @ b.astype(mx.float32)
    e0 = float(mx.linalg.norm(x @ plain.T - ref))
    e1 = float(mx.linalg.norm(x @ fixed.T - ref))
    assert e1 < 0.7 * e0, (e0, e1)


def test_saved_and_put_back_on_load():
    if not HAVE_MLX:
        return
    mx.set_default_device(mx.cpu)
    from mlx.utils import tree_flatten
    t = _model()
    x = mx.random.normal((8, 128))
    ref = t(x)
    plan = {p: K.bits_for(p, 6) for p, m in tree_flatten(t.leaf_modules(), is_leaf=nn.Module.is_module)
            if isinstance(m, nn.Linear)}
    with tempfile.TemporaryDirectory() as d:
        meta = K.quantize_and_save(t, nn.Linear(4, 4), None, d, keep=True)
        assert meta["lowrank"] and set(meta["lowrank"]) == set(K.lowrank_plan(plan))
        (Path(d) / ".protoart-done").write_text("{}")
        assert K.is_copy(d) and K.has_detail_fix(d)
        # loaded the way load_picture_parts does: a fresh model, shrunk by the plan, filled, then the fix put back
        fresh = _model()
        K.apply_plan(fresh, meta["transformer"])
        K._fill(fresh, K.read_parts(Path(d) / "transformer", meta["files"]["transformer"]), "picture model")
        bare = fresh(x)
        n = K.attach_detail_fix(fresh, d)
        assert n == len(meta["lowrank"])
        got = fresh(x)
        assert float(mx.linalg.norm(got - ref)) < float(mx.linalg.norm(bare - ref))  # the fix brings it closer
