"""🪶 Qwen-Image 2.1 on 8-16 GB Macs: the fast engine builds the picture model (~4.8 GB at 4-bit) without its Qwen3-VL-8B
text reader (~5 GB), reads a new prompt with the reader on its own (the picture model out of memory first, the reader
freed after), and the same prompt again starts at once. Editing stays 24 GB+. mflux and MLX are stood in for (no Apple
GPU needed); what's checked is the order of the steps and what's in memory at each one."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[2]
LOG = []
LIVE = set()  # the big parts in memory right now


class Comp:
    def __init__(self, name):
        self.name = name
        self.model_attr = None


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

        @staticmethod
        def get_download_patterns():
            return ["vae/*", "transformer/*", "text_encoder/*", "processor/*"]

    class NoReader(D):
        @staticmethod
        def get_components():
            return [c for c in D.get_components() if c.name != "text_encoder"]

        @staticmethod
        def get_download_patterns():
            return [p for p in D.get_download_patterns() if not p.startswith("text_encoder/")]

    class Init:
        @staticmethod
        def init_config(m, cfg):
            m.prompt_cache = {}
            m.model_config = cfg
            m.callbacks = types.SimpleNamespace(register=lambda h: None)

        @staticmethod
        def _init_tokenizers(m, path):
            m.tokenizers = {"qwen21": "tok"}

        @staticmethod
        def load_components(model, root, definition, quantize, validate=False):
            names = tuple(c.name for c in definition.get_components())
            for n in names:
                assert getattr(model, n) is not None, n  # every part listed has its module
            LOG.append(("weights", names))
            model.bits = 4

        @staticmethod
        def apply_lora(m, paths, scales, bake):
            m.lora_paths, m.lora_scales = paths or [], scales or []

    class Encoder:
        @staticmethod
        def encode_prompt(prompt, prompt_cache, tokenizer, text_encoder):
            assert text_encoder is not None and tokenizer == "tok"
            LOG.append(("read", prompt, frozenset(LIVE)))
            return ("emb:" + prompt, "mask")

    class Module:
        def __init__(self):
            pass

    mod("mlx")
    mods["mlx"].nn = mod("mlx.nn", Module=Module)
    mods["mlx"].core = mod("mlx.core", eval=lambda *a: None, clear_cache=lambda: None)
    mod("mflux.models.common.config", ModelConfig=types.SimpleNamespace(
        from_name=lambda b: types.SimpleNamespace(model_name=b)))
    mod("mflux.models.common.compute_precision", ComputePrecision=lambda p: ("precision", p))
    mod("mflux.models.common.resolution.path_resolution",
        PathResolution=types.SimpleNamespace(resolve=lambda path, patterns: Path(path)))
    mod("mflux.models.qwen21.weights.qwen21_weight_definition", Qwen21WeightDefinition=D,
        Qwen21NoTextEncoderWeightDefinition=NoReader)
    mod("mflux.models.qwen21.qwen21_initializer", Qwen21Initializer=Init)
    mod("mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer", Qwen21Transformer=lambda: Part("transformer"))
    mod("mflux.models.qwen21.model.qwen21_vae.qwen21_vae", Qwen21VAE=lambda: Part("vae"))
    mod("mflux.models.qwen21.model.qwen21_text_encoder.qwen21_text_encoder", Qwen21TextEncoder=lambda: Part("text_encoder"))
    mod("mflux.models.qwen21.model.qwen21_text_encoder.qwen21_prompt_encoder", Qwen21PromptEncoder=Encoder)
    return mods


class FakeQwen21:
    def generate_image(self, seed, prompt, num_inference_steps, width, height, guidance, negative_prompt=None, **kw):
        assert prompt in self.prompt_cache, "the prompt should have been read already"
        if negative_prompt:
            assert negative_prompt in self.prompt_cache
        LOG.append(("draw", prompt, frozenset(LIVE)))

        class R:
            image = types.SimpleNamespace(save=lambda out: None)
        return R()


def _with_stubs(fn):
    stubs = _stubs()
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import mlx_worker
        send, mlx_worker.send = mlx_worker.send, (lambda m: None)
        try:
            fn(mlx_worker)
        finally:
            mlx_worker.send = send
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_reader_never_shares_memory_with_the_picture_model():
    _with_stubs(_flow)


def _flow(mlx_worker):
    LOG.clear()
    w = mlx_worker.Worker()
    w.family, w.low_ram, w.path, w.cls_path = "qwen21", True, "/models/qwen21", "x:QwenImage21"
    w.q21_parted = True
    w.key = ("mflux-community/qwen-image-2-1-turbo-mflux-q4", "qwen-image-2.1-turbo", (), None, None)

    def load(repo, base, loras, low_ram, force=False, **kw):
        w.model = None
        w.model = w._qwen21_without_reader(FakeQwen21, "/models/qwen21", base, {})
    w.load = load
    load(*w.key[:2], [], True)
    assert w.model.text_encoder is None and "text_encoder" not in LIVE
    assert ("weights", ("vae", "transformer")) in LOG              # the reader's ~5 GB isn't even opened

    args = {"prompt": "a red fox in the snow", "seed": 1, "steps": 8, "width": 1024, "height": 1024, "cfg": 1.0,
            "out": "/tmp/x.png"}
    w.generate(args)
    read = [e for e in LOG if e[0] == "read"][-1]
    assert "transformer" not in read[2] and "vae" not in read[2]   # the picture model was out of memory while reading
    assert ("weights", ("text_encoder",)) in LOG
    loads = [e for e in LOG if e[0] == "load"]
    assert all("text_encoder" not in e[2] for e in loads if e[1] == "transformer")  # reader freed before the reload
    draw = [e for e in LOG if e[0] == "draw"][-1]
    assert "text_encoder" not in draw[2] and "transformer" in draw[2]

    n = len(LOG)
    w.generate({**args, "seed": 2})                                  # the same prompt: no reading, no reloading
    assert [e[0] for e in LOG[n:]] == ["draw"]

    n = len(LOG)                                                     # a negative prompt with guidance: both read at once
    w.generate({**args, "prompt": "a lighthouse", "negative_prompt": "blurry", "cfg": 3.0})
    reads = [e[1] for e in LOG[n:] if e[0] == "read"]
    assert reads == ["a lighthouse", "blurry"] and LOG[-1][0] == "draw"


def test_wired_up():
    eng = (ROOT / "backend" / "engine.py").read_text()
    for mid in ('"qwen21_turbo_mlx_q4": {', '"qwen21_mlx_q4": {'):
        block = eng[eng.index(mid):][:900]
        assert '"min_ram_gb": 24, "low_memory_min_ram_gb": 8' in block and "24 GB+" not in block.split("label")[1][:80]
    turbo = eng[eng.index('"qwen21_turbo_mlx_q4": {'):][:900]
    assert '"edit_min_ram_gb"' not in turbo                            # it edits on 8 GB Macs too (read in turn)
    assert 'variant == "edit" and spec.get("edit_min_ram_gb")' in eng  # (kept for other models)
    # Create's own memory check goes by the smaller figure too (it said "needs about 24 GB" on an 8 GB Mac)
    gen = eng[eng.index('need = spec.get("min_ram_gb") or 8'):][:300]
    assert 'need = min(need, spec["low_memory_min_ram_gb"])' in gen
    wk = (ROOT / "backend" / "mlx_worker.py").read_text()
    assert 'self.family == "qwen21" and low_ram and variant != "edit"' in wk
    assert 'low_ram and variant == "edit" and ".qwen21." in str(self.cls_path)' in wk
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "editRamBlocked(m)" in app and "editRamBlocked(this.editModelQwen())" in app


class FakeEdit:
    def generate_image(self, seed, prompt, num_inference_steps, width, height, guidance, image_paths=None, **kw):
        pics = [types.SimpleNamespace(tobytes=lambda p=p: p.encode(), size=(8, 8), mode="RGBA") for p in image_paths]
        emb = self._encode_prompt(prompt, pics)           # (as QwenImage21Edit does, with its prepared pictures)
        assert emb[0] == "emb:" + prompt
        LOG.append(("edit", prompt, frozenset(LIVE)))

        class R:
            image = types.SimpleNamespace(save=lambda out: None)
        return R()


def test_editing_reads_words_and_pictures_apart():
    _with_stubs(_edit_flow)


def _edit_flow(mlx_worker):
    LOG.clear()
    w = mlx_worker.Worker()
    w.family, w.low_ram, w.path = "generic", True, "/models/qwen21"
    w.cls_path = "mflux.models.qwen21.variants.edit.qwen_image_21_edit:QwenImage21Edit"
    w.q21e_parted = True
    w.key = ("mflux-community/qwen-image-2-1-turbo-mflux-q4", "qwen-image-2.1-turbo", (), "edit", None)
    w._q21e_pictures = lambda paths, resolution=1024: [types.SimpleNamespace(tobytes=lambda p=p: p.encode(), size=(8, 8),
                                                                              mode="RGBA") for p in paths]

    def build(klass, path, base, lora_kw):            # the picture model alone, its prompt reading on the cache
        m = FakeEdit()
        m.transformer, m.vae, m.text_encoder = Part("transformer"), Part("vae"), None
        m.prompt_cache, m.callbacks = {}, types.SimpleNamespace(register=lambda h: None)
        cache, key = w.q21e_cache, w._q21e_key

        def encode(prompt, images):
            k = key(prompt, images)
            if k not in cache:
                raise RuntimeError("not read")
            return cache[k]
        m._encode_prompt = encode
        return m

    def read(prompts, images):                          # the reader alone
        te = Part("text_encoder")
        assert "transformer" not in LIVE and "vae" not in LIVE
        for p in prompts:
            LOG.append(("read", p, len(images)))
            w.q21e_cache[w._q21e_key(p, images)] = ("emb:" + p, "slots")
        del te

    def load(repo, base, loras, low_ram, force=False, **kw):
        assert kw.get("cls") in (None, w.cls_path)
        w.model = None
        w.model = build(FakeEdit, w.path, base, {})
    w.load, w._qwen21_edit_read = load, read
    load(*w.key[:2], [], True)
    args = {"prompt": "make it night", "seed": 1, "steps": 8, "width": 1024, "height": 1024, "cfg": 1.0,
            "out": "/tmp/x.png", "image_paths": ["/a.png", "/b.png"]}
    w.generate(args)
    assert [e[:2] for e in LOG if e[0] in ("read", "edit")] == [("read", "make it night"), ("edit", "make it night")]
    assert [e[2] for e in LOG if e[0] == "read"] == [2]                     # read with both pictures
    edit = [e for e in LOG if e[0] == "edit"][-1]
    assert "text_encoder" not in edit[2] and "transformer" in edit[2]
    n = len(LOG)
    w.generate({**args, "seed": 2})                                         # same words, same pictures: no reading
    assert [e[0] for e in LOG[n:] if e[0] in ("read", "edit")] == ["edit"]
    n = len(LOG)
    w.generate({**args, "image_paths": ["/a.png", "/c.png"]})               # another picture: read again
    assert [e[0] for e in LOG[n:] if e[0] in ("read", "edit")] == ["read", "edit"]


def test_reader_weights_read_in_on_the_cpu_first():
    # Qwen-Image 2.1 kept on an external drive: its ~4 GB text reader read lazily inside one GPU step ran past macOS's
    # GPU time limit ("GPU Timeout Error", Dec 2026). The reader's weights are read into memory on the CPU first.
    from pathlib import Path
    w = (Path(__file__).resolve().parents[1] / "mlx_worker.py").read_text()
    assert "def _read_in_first(load, module)" in w and "mx.set_default_device(mx.cpu)" in w
    assert w.count("_read_in_first(lambda: I.load_components(holder, self.q21") == 2  # making and editing


def test_a_gpu_error_starts_the_next_job_in_a_fresh_engine():
    # after a GPU timeout macOS ignores the process's GPU work ("SubmissionsIgnored"), so every later job crashed it
    from pathlib import Path
    w = (Path(__file__).resolve().parents[1] / "mlx_worker.py").read_text()
    body = w[w.index('gpu_lost = "kIOGPUCommandBuffer" in text'):]
    assert "os._exit(3)" in body[:900] and "(\\" + '"' not in body[:10]
    e = (Path(__file__).resolve().parents[1] / "mlx_engine.py").read_text()
    assert '"kIOGPUCommandBufferCallbackErrorTimeout" in raw' in e  # (still seen as a GPU timeout: retried once)


def test_model_copies_leave_room_and_aren_t_used_when_stale():
    from pathlib import Path
    w = (Path(__file__).resolve().parents[1] / "mlx_worker.py").read_text()
    assert "KEEP_FREE = 15 << 30" in w and "free < need + KEEP_FREE" in w and "need + (3 << 30)" not in w
    assert "is older than the original: reading the original" in w
