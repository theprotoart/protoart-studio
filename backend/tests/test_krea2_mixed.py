"""🪶 Krea 2 Turbo's small copy for 8 GB Macs (krea2_mixed.py): which layers get 2, 3 or 4 bits, where the copy lives,
that a copy made and read back is identical (when MLX and mflux are here: a Mac, or a Linux box with mlx[cpu]), and
that the fast engine loads the copy's picture model alone and reads prompts with the copy's 8-bit reader apart."""
import json
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import krea2_mixed as K  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_bits_by_layer():
    b = K.bits_for
    assert b("blocks.0.mlp.up") == 4 and b("blocks.1.attn.wo") == 4          # the first two blocks
    assert b("blocks.26.mlp.down") == 4 and b("blocks.27.attn.wq") == 4       # the last two
    assert b("blocks.10.mlp.gate") == 2 and b("blocks.10.mlp.up") == 2 and b("blocks.10.mlp.down") == 2
    assert b("blocks.10.attn.wq") == 3 and b("blocks.10.attn.wk") == 3        # where it looks
    assert b("blocks.10.attn.wv") == 2 and b("blocks.10.attn.wo") == 2 and b("blocks.10.attn.gate") == 2
    assert b("txtfusion.blocks.3.attn.wq") == 4 and b("tproj.linear") == 4 and b("txtmlp.linear_in") == 4
    assert b("first") is None and b("last.linear") is None                    # tiny: kept full size
    assert b("blocks.4.mlp.up", layers=6) == 4 and b("blocks.3.mlp.up", layers=6) == 2


def test_where_the_copy_lives():
    base, copy, missing = K.dirs("/Volumes/LaCie/Protoart Krea 2", "/x/hub")
    assert copy == base / "Krea-2-Turbo mixed 2-4-bit" and base == Path("/Volumes/LaCie/Protoart Krea 2")
    assert missing is not Path("/Volumes/LaCie").exists()
    with tempfile.TemporaryDirectory() as d:
        base, copy, missing = K.dirs(None, str(Path(d) / "hub"))        # nothing chosen: beside the downloads
        assert base == Path(d) / "Protoart Krea 2" and not missing
        assert not K.is_copy(copy)
        copy.mkdir(parents=True)
        (copy / "protoart_quant.json").write_text(json.dumps({"format": K.FORMAT}))
        assert not K.is_copy(copy)                                       # half made: not yet
        (copy / ".protoart-done").write_text("{}")
        assert K.is_copy(copy)


def test_made_and_read_back_identical():
    try:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer
        from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE
    except Exception:
        return  # (no MLX here: checked on a Mac, and with mlx[cpu])
    ov = dict(features=256, heads=4, kvheads=2, layers=6, txtdim=128, txtlayers=2, txtheads=2, txtkvheads=2)
    mx.random.seed(0)
    t, vae = Krea2Transformer(**ov), QwenVAE()
    # as mflux's loader leaves Krea 2's decoder: its attention norms flat (384,), where a fresh one has (384, 1, 1)
    n = vae.decoder.mid_block.attentions[0].norm
    n.weight = n.weight.reshape(-1)
    mx.eval(t.parameters(), vae.parameters())
    old = K.SHARD_BYTES
    K.SHARD_BYTES = 200_000
    try:
        with tempfile.TemporaryDirectory() as d:
            m = K.quantize_and_save(t, vae, None, d, overrides=ov, keep=True)
            assert set(m["transformer"].values()) == {2, 3, 4} and len(m["files"]["transformer"]) > 1
            for part in ("transformer", "vae"):  # macOS's "._" files on an exFAT drive: never read
                (Path(d) / part / "._0.safetensors").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 60)
            assert len(K.read_parts(Path(d) / "vae")) == len(K.read_parts(Path(d) / "vae", m["files"]["vae"]))
            t2, v2 = K.load_picture_parts(d)
            a, b = dict(tree_flatten(t.parameters())), dict(tree_flatten(t2.parameters()))
            assert a.keys() == b.keys() and all(mx.array_equal(a[k], b[k]).item() for k in a)
            assert t2.blocks[2].mlp.up.bits == 2 and t2.blocks[2].attn.wq.bits == 3 and t2.blocks[0].mlp.up.bits == 4
    finally:
        K.SHARD_BYTES = old


LOG = []


def test_engine_loads_the_copy_and_reads_prompts_apart():
    class Part:
        def __init__(self, name):
            self.name = name

    class Init:
        @staticmethod
        def _init_config(m, cfg):
            m.prompt_cache = {}
            m.callbacks = types.SimpleNamespace(register=lambda h: None)

        @staticmethod
        def _init_tokenizers(m, path):
            m.tokenizers = {"qwen3vl": "tok"}

        @staticmethod
        def _apply_lora(m, paths, scales, bake, weights):
            assert bake is False and weights.dense_component("transformer") is None
            m.lora_paths, m.lora_scales = [], []

    class Encoder:
        @staticmethod
        def encode_prompt_pair(prompt, negative_prompt, guidance, tokenizer, text_encoder, prompt_cache):
            assert text_encoder.name == "reader8" and tokenizer == "tok"
            LOG.append(("read", prompt))
            prompt_cache[(prompt, negative_prompt, guidance)] = ("emb", None)

    class FakeKrea2:
        def generate_image(self, seed, prompt, num_inference_steps, width, height, guidance, **kw):
            assert (prompt, kw.get("negative_prompt"), guidance) in self.prompt_cache
            assert self.transformer.name == "mixed picture model" and self.text_encoder is None
            LOG.append(("draw", prompt))

            class R:
                image = types.SimpleNamespace(save=lambda out: None)
            return R()

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    stubs = {
        "mlx": mod("mlx"), "mlx.core": mod("mlx.core", eval=lambda *a: None, clear_cache=lambda: None),
        "mlx.nn": mod("mlx.nn", Module=type("Module", (), {"__init__": lambda self: None})),
        "mflux.models.common.config": mod("mflux.models.common.config", ModelConfig=types.SimpleNamespace(
            from_name=lambda b: types.SimpleNamespace(model_name=b))),
        "mflux.models.krea2.krea2_initializer": mod("x", Krea2Initializer=Init),
        "mflux.models.krea2.model.krea2_text_encoder.prompt_encoder": mod("x", Krea2PromptEncoder=Encoder),
        "mflux.models.common.weights.loading.weight_applier": mod("x", WeightApplier=None),
        "mflux.models.common.weights.loading.weight_loader": mod("x", WeightLoader=None),
        "mflux.models.krea2.model.krea2_text_encoder.text_encoder": mod("x", Krea2TextEncoder=None),
    }
    stubs["mlx"].nn, stubs["mlx"].core = stubs["mlx.nn"], stubs["mlx.core"]
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    loads, reads = K.load_picture_parts, K.load_reader
    K.load_picture_parts = lambda path: (Part("mixed picture model"), Part("decoder"))
    K.load_reader = lambda path: Part("reader8")
    try:
        import mlx_worker
        send, mlx_worker.send = mlx_worker.send, (lambda m: None)
        try:
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "protoart_quant.json").write_text("{}")
                assert mlx_worker._krea2_mixed_copy(d) and not mlx_worker._krea2_mixed_copy(d + "/nope")
                w = mlx_worker.Worker()
                w.family, w.low_ram, w.path, w.cls_path = "krea2", True, d, "x:Krea2"
                w.key = (d, "krea-2", (), None, None)

                def load(repo, base, loras, low_ram, force=False, **kw):
                    w.model = None
                    w.model = w._krea2_mixed_build(FakeKrea2, d, base, {})
                w.load = load
                load(*w.key[:2], [], True)
                args = {"prompt": "a koi pond", "seed": 1, "steps": 8, "width": 1024, "height": 1024, "cfg": 1.0,
                        "out": "/tmp/x.png"}
                w.generate(args)
                w.generate({**args, "seed": 2})
                assert LOG == [("read", "a koi pond"), ("draw", "a koi pond"), ("draw", "a koi pond")]
        finally:
            mlx_worker.send = send
    finally:
        K.load_picture_parts, K.load_reader = loads, reads
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_wired_up():
    eng = (ROOT / "backend" / "engine.py").read_text()
    block = eng[eng.index('"krea2_turbo_mlx_mixed": {'):][:600]
    assert '"krea2_mixed": True' in block and '"min_ram_gb": 8' in block and "experimental" in block
    assert 'snapshot_download(krea2_mixed.ORIGINAL_REPO, revision=self.KREA2_MIXED_REV' in eng
    assert '"krea2_mixed.py", [str(orig), str(copy)]' in eng
    src = (ROOT / "backend" / "krea2_mixed.py").read_text()
    assert src.index("mx.set_default_device(mx.cpu)") < src.index("quantize_and_save(holder.transformer")  # (GPU time limit)
    import net  # jobs start offline: the "needs a download" error must be one the backend retries online
    assert net.looks_like_missing_download(Exception("offline: Krea 2's original files aren't on this Mac yet"))
    assert 'raise UserError("offline: Krea 2\'s original files aren\'t on this Mac yet")' in eng
    assert "turbo.safetensors" in K.ORIGINAL_PATTERNS and not any(p.startswith("transformer/") for p in K.ORIGINAL_PATTERNS)
    be = (ROOT / "backend" / "bee_backend.py").read_text()
    assert 'cmd == "krea2_mixed_dir"' in be
