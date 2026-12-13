"""✏️ Krea 2 editing (krea2_edit.py): the LoRA authors' settings, the reference geometry, and (where the fast engine's
mlx / mflux are installed) the transformer taking pictures: unchanged without them, the drawing's shape with them."""
import unittest

from PIL import Image

import krea2_edit as K


def test_settings_follow_the_v2_recommendations():
    one = K.settings("identity")
    assert one["lora"] == K.LORAS["identity"] and one["ref_boost"] == 2.0 and one["place"] == "aligned"
    two = K.settings("identity", two=True)  # the scene aligned (1), the person beside (2-3)
    assert two["place_a"] == "aligned" and two["ref_boost_a"] == 1.0 and two["place"] == "beside" and 2 <= two["ref_boost"] <= 3
    gen = K.settings("general")
    assert gen["lora"] == K.LORAS["general"] and gen["ref_boost"] == 4.0
    assert all(s["steps"] == 8 and s["grounding_px"] == 768 for s in (one, two, gen))


def test_fit_reference_keeps_the_grid():
    _, size = K.fit_reference(Image.new("RGB", (1200, 900)), 768, 576)
    assert size == (768, 576)  # about the same shape: cropped to exactly the drawing's size
    im, size = K.fit_reference(Image.new("RGB", (600, 1200)), 768, 576)
    assert size[0] % 16 == 0 and size[1] % 16 == 0 and size[0] <= 768 and size[1] <= 576 and im.size == size


def test_positions_and_placement():
    p = K.ref_positions(1, 2, 2, 4, 4)
    assert p[0] == [1.0, 1.0, 1.0] and len(p) == 4  # centred on the 4 x 4 drawing
    same, x0 = K.place(p, "aligned", 4, 4, 4.0)
    assert same == p and x0 == 4.0
    beside, x1 = K.place(p, "beside", 4, 4, 4.0)
    assert min(q[2] for q in beside) == 4.0 and x1 == 6.0


def test_boost_columns():
    cols = K.boost_cols([1.0, 2.0], 10, [6, 8])
    assert len(cols) == 1 and cols[0][:2] == (16, 24) and abs(cols[0][2] - 0.6931) < 1e-3


def test_cache_key_is_plain_text():
    k = K.cache_key("make it night", ["/no/such/file.png"], 768)
    assert k.startswith("make it night") and "\x00" not in k
    assert k != K.cache_key("make it night", ["/no/such/other.png"], 768)


def test_transformer_takes_pictures():
    try:
        import mlx.core as mx
        from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer
    except Exception:  # noqa: BLE001  (the fast engine isn't in this Python)
        raise unittest.SkipTest("mlx / mflux not installed")
    mx.random.seed(0)
    t = Krea2Transformer(features=96, tdim=32, txtdim=32, heads=4, kvheads=2, multiplier=2, layers=2, patch=2,
                         channels=16, txtlayers=3, txtheads=2, txtkvheads=2)
    mx.eval(t.parameters())
    x, ctx, ts = mx.random.normal((1, 16, 12, 16)), mx.random.normal((1, 5, 96)), mx.array([0.5])
    plain = t(x, ts, ctx)
    K.install()
    assert float(mx.abs(t(x, ts, ctx) - plain).max()) == 0.0  # no pictures: exactly as before
    t.edit_refs = [{"latent": mx.random.normal((1, 16, 12, 16)), "place": "aligned", "boost": 1.0},
                   {"latent": mx.random.normal((1, 16, 8, 16)), "place": "beside", "boost": 2.5}]
    try:
        out = t(x, ts, ctx)
    finally:
        t.edit_refs = None
    assert out.shape == plain.shape and float(mx.abs(out - plain).max()) > 1e-5


def test_chain_step_sends_the_kind_and_asks_for_its_lora():
    """✏️ A Chain edit step on Krea 2 sends which edit LoRA (keep the person / follow the words), and the chain's
    download question lists the missing edit LoRA once."""
    import json
    import pathlib
    import shutil
    import subprocess
    if not shutil.which("node"):
        return
    root = pathlib.Path(__file__).resolve().parents[2]
    expr = """(async () => {
      const M = globalThis.FlowMixin.methods, sent = [];
      const me = { models: [{ id: "krea2_turbo_mlx_mixed", family: "krea2", engine: "mlx", cached: true }], loras: [],
                   form: { seed: 5 }, runJob: async (cmd, args) => { sent.push([cmd, args]); return { path: "/r.png" }; },
                   flowRecipe: () => null, flowRecipeFile: () => null, flowRecipeLora: () => null, isInstalled: () => true };
      for (const k of ["flowKrea", "flowKreaKind", "flowKreaFile", "flowKreaLora"]) me[k] = M[k];
      const a = { id: 1, type: "edit", model: "krea2_turbo_mlx_mixed", prompt: "put her on a beach", krea2Kind: "identity", pics: 0, loras: [] };
      const b = { id: 2, type: "edit", model: "krea2_turbo_mlx_mixed", prompt: "make it night", pics: 0, loras: [] };
      const c = { id: 3, type: "edit", model: "krea2_turbo_mlx_mixed", prompt: "make it snow", pics: 0, loras: [] };
      await M.flowStep.call(me, a, { path: "/p.png" }, {});
      await M.flowStep.call(me, b, { path: "/p.png" }, {});
      me.flow = { nodes: [a, b, c], links: [] };
      const dl = M.flowDownloads.call(me);
      return { a: sent[0][1], b: sent[1][1], ids: dl.list.map((x) => x.id), krea: dl.krea.length };
    })()"""
    js = "globalThis.window = undefined;\n" + (root / "app" / "renderer" / "flow.js").read_text() + \
         f"\n({expr}).then((v) => console.log(JSON.stringify(v)));"
    p = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout)
    assert got["a"]["krea2_kind"] == "identity" and got["a"]["edit_model"] == "krea2_turbo_mlx_mixed"
    assert got["b"]["krea2_kind"] == "general"
    assert sorted(got["ids"]) == ["lora:krea2_general", "lora:krea2_identity"] and got["krea"] == 3
