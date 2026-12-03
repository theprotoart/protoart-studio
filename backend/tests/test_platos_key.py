"""🧪 Labs → Plato's Key test (platos_key.py, h3_platos_worker.py, labs_platos.py).
- The rotation + scale is recovered exactly from states that really are a rotated, scaled copy (different sizes too),
  and the linear map is at least as close on states that aren't.
- The worker's layer-by-layer pass (a numpy stand-in for MLX) keeps the asked layers, leaves position 0 out of the rows,
  saves the first token by id, and skips chunks already done.
- fit() pairs the two readers' rows, scores on held-out prompts and keeps the best layer of each kind.
- merge_lm() copies only the language-model tensors of a sharded download into one file, byte for byte."""
import json
import struct
import sys
import types
from pathlib import Path

import numpy as np

import labs_platos
import platos_key
import platos_prompts


def _rot(db, da, rng):
    q, _ = np.linalg.qr(rng.normal(size=(db, da)))
    return q  # db × da, orthonormal columns


def test_rotation_is_recovered():
    rng = np.random.default_rng(0)
    da, db, n = 24, 40, 3000
    a = rng.normal(size=(n, da)) * rng.uniform(0.5, 3, size=da) + 5
    r = _rot(db, da, rng)
    b = 2.5 * (a - a.mean(0)) @ r.T + rng.normal(size=db)
    s = platos_key.Sums(da, db).add(a[:2000], b[:2000])
    m = platos_key.fit_rotation(s)
    got = platos_key.score(m, a[2000:], b[2000:])
    assert got["cos"] > 0.999 and got["r2"] > 0.999, got
    lin = platos_key.score(platos_key.fit_linear(s), a[2000:], b[2000:])
    assert lin["r2"] > 0.999
    # not a rotation (each direction stretched differently): the linear map is the closer one
    b2 = (a - a.mean(0)) @ (r * rng.uniform(0.2, 4, size=da)).T
    s2 = platos_key.Sums(da, db).add(a[:2000], b2[:2000])
    rot2 = platos_key.score(platos_key.fit_rotation(s2), a[2000:], b2[2000:])
    lin2 = platos_key.score(platos_key.fit_linear(s2), a[2000:], b2[2000:])
    assert lin2["r2"] > 0.99 and lin2["r2"] > rot2["r2"], (lin2, rot2)


def test_sums_in_parts_equal_sums_at_once(tmp_path):
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(500, 8)), rng.normal(size=(500, 12))
    one = platos_key.Sums(8, 12).add(a, b)
    parts = platos_key.Sums(8, 12)
    for i in range(0, 500, 77):
        parts.add(a[i:i + 77], b[i:i + 77])
    m1, m2 = platos_key.fit_linear(one), platos_key.fit_linear(parts)
    assert np.allclose(m1["w"], m2["w"]) and np.allclose(platos_key.fit_rotation(one)["w"], platos_key.fit_rotation(parts)["w"])
    platos_key.save(tmp_path / "m.npz", m1, layer=30)
    back = platos_key.load(tmp_path / "m.npz")
    assert back["kind"] == "linear" and int(back["layer"]) == 30 and np.allclose(back["w"], m1["w"], atol=1e-5)
    try:
        platos_key.Sums(8, 12).add(a[:5], b[:6])
        raise AssertionError("rows of different prompts were paired")
    except ValueError:
        pass


class _W:
    """A pretend checkpoint: per-layer projections as numpy, the header the worker reads."""

    def __init__(self, layers, dim, vocab, prefix, seed):
        rng = np.random.default_rng(seed)
        self.lm, self.layers = prefix, layers
        self.table = rng.normal(size=(vocab, dim)).astype(np.float32)
        self.proj = {}
        for i in range(layers):
            for n in ("q", "k", "v", "o"):
                self.proj[f"{prefix}layers.{i}.self_attn.{n}_proj"] = rng.normal(scale=0.1, size=(dim, dim))
            for n in ("gate", "up", "down"):
                self.proj[f"{prefix}layers.{i}.mlp.{n}_proj"] = rng.normal(scale=0.1, size=(dim, dim))
        self.header = {f"{prefix}layers.{i}.input_layernorm.weight": {} for i in range(layers)}
        self.header[prefix + "embed_tokens.weight"] = {"shape": [vocab, dim]}
        self.released = 0

    def __getitem__(self, key):
        return None

    def linear(self, name, x):
        return x @ self.proj[name].T

    def release(self):
        self.released += 1


def _shim():
    """A numpy stand-in for mlx.core and the two h3-image-mlx functions the worker uses."""
    mx = types.ModuleType("mlx.core")
    mx.float32 = np.float32
    mx.sigmoid = lambda x: 1 / (1 + np.exp(-x))
    mx.eval = lambda *a: None
    mx.set_cache_limit = lambda n: None
    mx.fast = types.SimpleNamespace(rope=lambda t, *a, **k: t)
    mlx = types.ModuleType("mlx")
    mlx.core = mx
    text = types.ModuleType("h3_image_mlx.text")
    text.embed = lambda w, key, ids: w.table[np.array(ids)]
    pkg = types.ModuleType("h3_image_mlx")
    core = types.SimpleNamespace(norm=lambda x, w=None, e=0: x, heads=lambda x, d: x, attention=lambda q, k, v, mask=None: np.cumsum(v, 0) / np.arange(1, len(v) + 1)[:, None])
    return {"mlx": mlx, "mlx.core": mx, "h3_image_mlx": pkg, "h3_image_mlx.text": text}, core


def test_worker_states_chunks_and_resume(tmp_path):
    mods, core = _shim()
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    try:
        import h3_platos_worker as hw
        w = _W(layers=4, dim=6, vocab=50, prefix="model.language_model.", seed=2)
        hw.model = lambda path: (core, w, w.lm, w.layers)
        hw.tokenize = lambda tok, prompts: [[(i * 7 + j * 3) % 49 + 1 for j in range(2 + i % 3)] for i in range(len(prompts))]
        lines = []
        hw.out = lambda **kw: lines.append(kw)
        prompts = tmp_path / "p.json"
        prompts.write_text(json.dumps([f"p{i}" for i in range(60)]))
        hw.cmd_states("w", "tok", prompts, "1,final", tmp_path / "s", chunk=25)
        files = sorted((tmp_path / "s").glob("chunk_*.npz"))
        assert [f.name for f in files] == ["chunk_000.npz", "chunk_001.npz", "chunk_002.npz"]
        assert w.released == 3 * 4  # every layer released after each chunk
        z = np.load(files[0])
        assert set(z.files) == {"lengths", "prompts", "L1", "L4"}
        assert list(z["lengths"][:3]) == [2, 3, 4] and z["L4"].shape == ((z["lengths"] - 1).sum(), 6)  # position 0 left out
        f0 = np.load(tmp_path / "s" / "first_000.npz")
        assert list(f0["ids"][:3]) == [1, 8, 15] and f0["L4"].shape == (25, 6)
        # the same pass on one prompt gives the same rows (prompts in a chunk don't mix)
        one = hw.states(core, w, w.lm, w.layers, [hw.tokenize(None, ["x"] * 2)[1]], [4])[4][0]
        assert np.allclose(one[1:], z["L4"][1:3], atol=2e-2)  # prompt 1: rows 1-2
        n = len(lines)
        hw.cmd_states("w", "tok", prompts, "1,final", tmp_path / "s", chunk=25)  # nothing left to do
        assert not [x for x in lines[n:] if x.get("type") == "chunk"]
        # the end of the test: fit on these rows (small = layer 1, big = the final layer)
        report, maps = labs_platos.fit(tmp_path / "s", tmp_path / "s", "L4", ["L1", "L4"], held_out=3)
        assert set(report) == {"L1", "L4"} and report["L4"]["rotation"]["cos"] > 0.999, report  # a layer mapped to itself
        assert maps["rotation"][1] == 4 and maps["linear"][1] == 4
        assert labs_platos.first_tokens(tmp_path / "s", "L4", tmp_path / "first.npz") == len({(i * 7) % 49 + 1 for i in range(60)})
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        sys.modules.pop("h3_platos_worker", None)


def _st(path, tensors):
    head, blob, off = {}, b"", 0
    for k, (dt, arr) in tensors.items():
        raw = arr.tobytes()
        head[k] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blob += raw
        off += len(raw)
    h = json.dumps(head).encode()
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + blob)


def test_merge_keeps_only_the_language_model(tmp_path):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = np.arange(6, dtype=np.uint16)
    _st(tmp_path / "s1.safetensors", {"model.language_model.embed_tokens.weight": ("F32", a), "model.visual.x": ("F32", a)})
    _st(tmp_path / "s2.safetensors", {"model.language_model.layers.0.input_layernorm.weight": ("BF16", b)})
    dst = tmp_path / "lm.safetensors"
    assert labs_platos.merge_lm([tmp_path / "s1.safetensors", tmp_path / "s2.safetensors"], dst) == 2
    raw = dst.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n])
    assert set(head) == {"model.language_model.embed_tokens.weight", "model.language_model.layers.0.input_layernorm.weight"}
    x, y = head["model.language_model.embed_tokens.weight"]["data_offsets"]
    assert np.array_equal(np.frombuffer(raw[8 + n + x:8 + n + y], np.float32).reshape(3, 4), a)
    assert (8 + n) % 8 == 0


def test_prompts_repeatable_and_tests_held_out():
    p = platos_prompts.make(300, seed=0)
    assert p == platos_prompts.make(300, seed=0) and len(set(p)) == 300
    assert not set(platos_prompts.TEST) & set(platos_prompts.make())
    assert any('"' in x for x in p)  # text in the picture is in the set


def test_embedding_reader(tmp_path):
    v = np.array([[1.5, -2.0], [0.25, 3.0]], np.float32)
    bf = (v.view(np.uint32) >> 16).astype(np.uint16)
    _st(tmp_path / "e.safetensors", {"embedding": ("BF16", bf)})
    assert np.allclose(labs_platos.bf16_file(tmp_path / "e.safetensors"), v)


def test_picture_with_a_ready_embedding_skips_the_reader(tmp_path):
    """h3_engine.picture(embedding=…): the 32B reader's stage is skipped and the prompt cache isn't touched."""
    import h3_engine
    import paths
    saved = (h3_engine.ready, h3_engine.files, h3_engine._run, paths.HOME)
    ran = []

    def fake_run(python, args, on_line, cancel_event=None, worker=None):
        ran.append(args[1])
        work = Path(args[2])
        if args[1] == "vae":
            (work / "image.png").write_bytes(b"png")
        return {"seconds": 1}

    emb = tmp_path / "e.safetensors"
    emb.write_bytes(b"mapped")
    try:
        paths.HOME = tmp_path
        h3_engine.ready = lambda: True
        h3_engine.files = lambda: {"text": tmp_path / "missing", "dit": tmp_path / "d"}
        h3_engine._run = fake_run
        h3_engine.picture("py", "a fox", tmp_path / "out.png", 768, 768, 7, embedding=emb)
    finally:
        h3_engine.ready, h3_engine.files, h3_engine._run, paths.HOME = saved
    assert ran == ["dit", "vae"]
    assert (tmp_path / "out.png").read_bytes() == b"png"
    assert not list((tmp_path / "h3-prompts").glob("*.safetensors"))


def test_whole_run_dry(tmp_path):
    """labs_platos.run end to end with stand-ins: the download, the worker (in this process, on the numpy stand-in),
    the pictures. Checks the steps fit together, resume works and the sheet and report are made."""
    import h3_engine
    import paths
    mods, core = _shim()
    saved_mods = {k: sys.modules.get(k) for k in list(mods) + ["huggingface_hub"]}
    sys.modules.update(mods)
    hub = types.ModuleType("huggingface_hub")
    shards = tmp_path / "hf"
    shards.mkdir()
    hub.snapshot_download = lambda repo, allow_patterns=None: str(shards)
    sys.modules["huggingface_hub"] = hub
    import h3_platos_worker as hw
    big = _W(layers=3, dim=10, vocab=60, prefix="model.", seed=5)
    small = _W(layers=4, dim=6, vocab=60, prefix="model.language_model.", seed=6)
    _st(shards / "model-00001.safetensors", {"model.language_model.embed_tokens.weight": ("F32", small.table)})
    hw.model = lambda path: (core, *((big, big.lm, big.layers) if "text" in str(path) else (small, small.lm, small.layers)))
    hw.tokenize = lambda tok, prompts: [[(sum(map(ord, p)) * (j + 3)) % 59 + 1 for j in range(3 + len(p) % 4)] for p in prompts]
    enc = types.ModuleType("x")
    sys.modules["h3_image_mlx.text"].encode = lambda wpath, tok, prompt: (
        hw.states(core, big, big.lm, big.layers, hw.tokenize(None, [prompt]), [big.layers])[big.layers][0], None, 0)
    mods["mlx.core"].ones = lambda n, dtype=None: np.ones(n, np.int32)
    mods["mlx.core"].int32, mods["mlx.core"].bfloat16 = np.int32, np.float32
    mods["mlx.core"].array = lambda x: x

    def save_st(path, d):
        _st(path, {k: ("BF16", (np.asarray(v, np.float32).view(np.uint32) >> 16).astype(np.uint16)) if k == "embedding"
                   else ("I32", np.asarray(v, np.int32)) for k, v in d.items()})
    mods["mlx.core"].save_safetensors = save_st
    pics, calls = [], []

    def fake_run(python, args, on_line, cancel_event=None, worker=None):
        args = [str(a) for a in args]
        calls.append(args[0])
        lines = []
        hw.out = lambda **kw: (lines.append(kw), on_line(kw))
        {"states": lambda: hw.cmd_states(*args[1:6], int(args[6])), "check": lambda: hw.cmd_check(*args[1:4]),
         "embed": lambda: hw.cmd_embed(*args[1:7])}[args[0]]()
        return lines[-1]

    def fake_picture(python, prompt, out, w, h, seed, cancel_event=None, embedding=None):
        from PIL import Image
        Image.new("RGB", (w, h), (90, 30, 30) if embedding else (30, 90, 30)).save(out)
        pics.append(bool(embedding))
        if embedding is None:  # the real reader's embedding goes in the prompt cache
            c = h3_engine.prompt_cache_file(prompt)
            c.parent.mkdir(parents=True, exist_ok=True)
            save_st(c, {"embedding": hw.states(core, big, big.lm, big.layers, hw.tokenize(None, [prompt]), [big.layers])[big.layers][0]})

    saved = (h3_engine.ready, h3_engine.files, h3_engine._run, h3_engine.picture, paths.HOME, labs_platos.CHUNK, paths.hub_cache)
    paths.hub_cache = lambda: tmp_path / "hub"
    (tmp_path / "hub").mkdir()
    du = labs_platos.shutil.disk_usage
    labs_platos.shutil.disk_usage = lambda p: types.SimpleNamespace(free=10e12 if "hub" in str(p) else 30e9)
    events = []
    try:
        paths.HOME = tmp_path
        h3_engine.ready = lambda: True
        h3_engine.files = lambda: {"text": tmp_path / "text-4bit.safetensors", "tokenizer": tmp_path / "tok.json"}
        h3_engine._run, h3_engine.picture = fake_run, fake_picture
        labs_platos.CHUNK = 400
        prompts_saved = platos_prompts.make
        platos_prompts.make = lambda n=1500, seed=0: prompts_saved(120, seed)
        res = labs_platos.run("py", events.append, None)
        n_pics = len(pics)
        res2 = labs_platos.run("py", events.append, None)  # all done: nothing is made again
    finally:
        platos_prompts.make = prompts_saved
        h3_engine.ready, h3_engine.files, h3_engine._run, h3_engine.picture, paths.HOME, labs_platos.CHUNK, paths.hub_cache = saved
        labs_platos.shutil.disk_usage = du
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        sys.modules.pop("h3_platos_worker", None)
    assert Path(res["sheet"]).exists() and res2["sheet"] == res["sheet"]
    assert "hub" in res["sheet"]  # the work went to the drive with more room
    assert n_pics == 3 * len(platos_prompts.TEST) and len(pics) == n_pics
    rep = res["report"]
    assert rep["checked"] and rep["check_rel"] < 1e-6
    assert set(rep["fit"]) == {"L1", "L2", "L3", "L4"} and set(rep["closeness"]) == {"rotation", "linear"}
    assert calls.count("check") == 1 and calls.count("states") == 2
