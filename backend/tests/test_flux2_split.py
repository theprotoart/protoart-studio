"""🪶 FLUX.2 Klein 9B on 8 GB Macs: the fast engine builds the picture model without its Qwen3-8B text reader, reads a
new prompt with the reader on its own (the picture model out of memory first, the reader freed after), and the same
prompt again starts at once. mflux and MLX are stood in for (no Apple GPU needed); what's checked is the order."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[2]
LOG = []
LIVE = set()


class Comp:
    def __init__(self, name):
        self.name = name


class Part:
    def __init__(self, name):
        self.name = name
        LIVE.add(name)
        LOG.append(("load", name, frozenset(LIVE)))

    def __del__(self):
        LIVE.discard(self.name)


def _stubs():
    mods = {}

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        mods[name] = m
        return m

    class D:
        @staticmethod
        def get_components():
            return [Comp("vae"), Comp("transformer"), Comp("text_encoder")]

    class NoTE(D):
        @staticmethod
        def get_components():
            return [Comp("vae"), Comp("transformer")]

    class Loaded:
        def __init__(self, names):
            self.names = names

    class WeightLoader:
        @staticmethod
        def load(weight_definition, model_path=None, download_patterns=None):
            names = [c.name for c in weight_definition.get_components()]
            LOG.append(("weights", tuple(names)))
            return Loaded(names)

    class WeightApplier:
        @staticmethod
        def apply_and_quantize(weights, models, quantize_arg, weight_definition):
            assert set(models) == set(weights.names), (models, weights.names)
            assert all(v is not None for v in models.values())
            return 4

    class Init:  # the parts of mflux 0.24's Flux2Initializer that _flux2_without_reader calls
        @staticmethod
        def _init_config(m, cfg):
            m.prompt_cache = {}
            m.model_config = cfg
            m.callbacks = types.SimpleNamespace(register=lambda h: None)

        @staticmethod
        def _load_weights_without_text_encoder(path):
            return WeightLoader.load(NoTE, path)

        @staticmethod
        def _init_tokenizers(m, path):
            m.tokenizers = {"qwen3": "tok"}

        @staticmethod
        def _init_models(m):
            m.vae, m.transformer = Part("vae"), Part("transformer")
            m.text_encoder = None
            if not m.small_text_encoder:
                m.text_encoder = Part("text_encoder")

        @staticmethod
        def _apply_weights(m, weights, q):
            models = {"vae": m.vae, "transformer": m.transformer}
            if not m.small_text_encoder:
                models["text_encoder"] = m.text_encoder
            m.bits = WeightApplier.apply_and_quantize(weights, models, q, NoTE if m.small_text_encoder else D)

        @staticmethod
        def _apply_lora(m, paths, scales, bake, weights):
            m.lora_paths = paths

    class Module:
        def __init__(self):
            pass

    mod("mlx")
    mods["mlx"].nn = mod("mlx.nn", Module=Module)
    mods["mlx"].core = mod("mlx.core", eval=lambda *a: None, clear_cache=lambda: None)
    mod("mflux.models.common.config", ModelConfig=types.SimpleNamespace(
        from_name=lambda b: types.SimpleNamespace(model_name=b, transformer_overrides={}, text_encoder_overrides={})))
    mod("mflux.models.common.weights.loading.weight_loader", WeightLoader=WeightLoader)
    mod("mflux.models.common.weights.loading.weight_applier", WeightApplier=WeightApplier)
    mod("mflux.models.common.compute_precision", ComputePrecision=lambda p: ("precision", p))
    mod("mflux.models.flux2.flux2_initializer", Flux2Initializer=Init)
    mod("mflux.models.flux2.weights.flux2_weight_definition", Flux2KleinWeightDefinition=D)
    mod("mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder", Qwen3TextEncoder=lambda **k: Part("text_encoder"))
    return mods


class FakeKlein9B:
    def _encode_prompt_pair(self, *, prompt, negative_prompt, guidance):
        assert self.text_encoder is not None and self.tokenizers["qwen3"] == "tok"
        LOG.append(("read", prompt, frozenset(LIVE)))
        return ("emb", prompt)

    def generate_image(self, seed, prompt, num_inference_steps, width, height, guidance, **kw):
        assert self._encode_prompt_pair(prompt=prompt, negative_prompt=None, guidance=guidance) == ("emb", prompt)
        LOG.append(("draw", prompt, frozenset(LIVE)))

        class R:
            image = types.SimpleNamespace(save=lambda out: None)
        return R()


def test_reader_never_shares_memory_with_the_picture_model():
    stubs = _stubs()
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import mlx_worker
        send, mlx_worker.send = mlx_worker.send, (lambda m: None)
        try:
            _flow(mlx_worker)
        finally:
            mlx_worker.send = send
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _flow(mlx_worker):
    from mflux.models.common.config import ModelConfig
    w = mlx_worker.Worker()
    w.family, w.low_ram, w.path, w.cls_path, w.f2_parted = "flux2", True, "/models/klein9b", None, True
    w.key = ("mflux-community/flux2-klein-9b-mflux-q4", "flux2-klein-9b", (), None, None)

    def load(repo, base, loras, low_ram, force=False, **kw):
        w.model = None
        w.model = w._flux2_without_reader(FakeKlein9B, "/models/klein9b", ModelConfig.from_name(base), {})
        w._cache_flux2_prompts(w.model)
    w.load = load
    load(*w.key[:2], [], True)
    assert w.model.text_encoder is None and "text_encoder" not in LIVE
    assert ("weights", ("vae", "transformer")) in LOG  # the reader's ~4.6 GB isn't even opened
    assert not w.model.small_text_encoder  # no small reader put in its place

    args = {"prompt": "a red fox", "seed": 1, "steps": 4, "width": 1024, "height": 1024, "cfg": 1.0, "out": "/tmp/x.png"}
    w.generate(args)
    read = [e for e in LOG if e[0] == "read"][-1]
    assert "transformer" not in read[2] and "vae" not in read[2]  # the picture model was out of memory while reading
    assert ("weights", ("text_encoder",)) in LOG
    loads = [e for e in LOG if e[0] == "load"]
    assert all("text_encoder" not in e[2] for e in loads if e[1] == "transformer")  # reader freed before the reload
    draw = [e for e in LOG if e[0] == "draw"][-1]
    assert "text_encoder" not in draw[2] and "transformer" in draw[2]

    n = len(LOG)
    w.generate({**args, "seed": 2})  # the same prompt: no reading, no reloading
    assert [e[0] for e in LOG[n:]] == ["draw"]


def test_wired_up():
    eng = (ROOT / "backend" / "engine.py").read_text()
    block = eng[eng.index('"flux2_klein9b_mlx_q4": {'):][:900]
    assert '"min_ram_gb": 16, "low_memory_min_ram_gb": 8' in block
    wk = (ROOT / "backend" / "mlx_worker.py").read_text()
    assert 'str(base).startswith("flux2-klein-9b") and 0 < total_ram_gb() < 14' in wk
