"""🧪 Labs → Plato's Key test: can a small prompt reader (Qwen3-VL-4B-Instruct, Apache-2.0, ~9 GB) stand in for
MiniMax-H3-Image's 32B one, through one rotation and one scale (platos_key.py)?

Steps (each is kept, so a stopped test carries on where it was):
 1. download the small reader (its language-model part is copied into one file the H3 code can stream),
 2. read 1,500 varied prompts with the small reader (several layers) and with the 32B reader (what H3 uses),
 3. fit Plato's Key's rotation and, as a yardstick, a least-squares linear map; keep the best layer of each,
 4. draw 8 test prompts the maps never saw, with the same seed: 32B reader | Plato's Key | linear map,
 5. put them side by side in one picture (in the Library) with the numbers in report.json.
Everything stays on this Mac in ~/.protoartstudio/labs/platos."""
import json
import os
import shutil
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

import paths
import platos_key
import platos_prompts

SMALL_REPO = "Qwen/Qwen3-VL-4B-Instruct"
SMALL_LAYERS = "0.25,0.5,0.67,0.83,final"  # shares of the small reader's depth (9, 18, 24, 30, 36 of Qwen3-VL-4B's 36)
CHUNK = 150
SIZE, SEED = 768, 20261203
HERE = Path(__file__).resolve().parent
WORKER = HERE / "h3_platos_worker.py"


def home():
    """The test's work folder (~20 GB): on the drive with the most room — the app's folder, or next to your
    downloaded models (often a big external drive). A test already started stays where it is."""
    spots = [paths.HOME / "labs" / "platos", paths.hub_cache() / "protoart-labs" / "platos"]
    for d in spots:
        if (d / "state.json").exists():
            return d

    def free(d):
        try:
            p = d
            while not p.exists():
                p = p.parent
            return shutil.disk_usage(p).free
        except OSError:
            return -1
    d = max(spots, key=free)
    d.mkdir(parents=True, exist_ok=True)
    _note = d / "state.json"
    if not _note.exists():
        _note.write_text("{}")
    return d


def _state():
    try:
        return json.loads((home() / "state.json").read_text())
    except (OSError, ValueError):
        return {}


def _mark(**kw):
    s = _state()
    s.update(kw)
    (home() / "state.json").write_text(json.dumps(s, indent=1))


def merge_lm(files, dst, prefix="model.language_model."):
    """The language-model tensors of a sharded checkpoint, copied byte for byte into one .safetensors file."""
    heads = []
    for f in files:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            head = json.loads(fh.read(n))
        heads.append((f, 8 + n, {k: v for k, v in head.items() if k.startswith(prefix)}))
    new, off = {}, 0
    for _, _, h in heads:
        for k, v in h.items():
            a, b = v["data_offsets"]
            new[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + b - a]}
            off += b - a
    if not new:
        raise ValueError(f"no {prefix} tensors in the download")
    raw = json.dumps(new, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    part = Path(str(dst) + ".part")
    with open(part, "wb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        for f, start, h in heads:
            with open(f, "rb") as src:
                for k, v in h.items():
                    a, b = v["data_offsets"]
                    src.seek(start + a)
                    left = b - a
                    while left:
                        chunk = src.read(min(left, 64 << 20))
                        if not chunk:
                            raise ValueError(f"{Path(f).name} ends early")
                        out.write(chunk)
                        left -= len(chunk)
    part.replace(dst)
    return len(new)


def load_chunks(folder, key):
    """(rows, prompt index of each row) from a states folder, for one layer key ("L36")."""
    rows, owner = [], []
    for f in sorted(Path(folder).glob("chunk_*.npz")):
        if ".tmp" in f.name:
            continue
        z = np.load(f)
        rows.append(z[key].astype(np.float32))
        owner.append(np.repeat(z["prompts"], z["lengths"] - 1))
    return np.concatenate(rows), np.concatenate(owner)


def fit(small_dir, big_dir, big_key, small_keys, held_out=10):
    """For each small layer: fit both maps on 9 prompts in 10, score them on the 10th. Returns the report and the best
    map of each kind (fitted again on everything)."""
    b, ob = load_chunks(big_dir, big_key)
    report, best = {}, {}
    for key in small_keys:
        a, oa = load_chunks(small_dir, key)
        if not np.array_equal(oa, ob):
            raise ValueError("the two readers didn't see the same tokens")
        test = (oa % held_out) == 0
        s = platos_key.Sums(a.shape[1], b.shape[1])
        for i in range(0, int((~test).sum()), 20000):
            idx = np.nonzero(~test)[0][i:i + 20000]
            s.add(a[idx], b[idx])
        res = {}
        for kind, fn in (("rotation", platos_key.fit_rotation), ("linear", platos_key.fit_linear)):
            m = fn(s)
            res[kind] = platos_key.score(m, a[test], b[test])
            if kind not in best or res[kind]["cos"] > best[kind][1]:
                best[kind] = (key, res[kind]["cos"])
        report[key] = res
    maps = {}
    for kind, (key, _) in best.items():
        a, _ = load_chunks(small_dir, key)
        s = platos_key.Sums(a.shape[1], b.shape[1], gram=(kind == "linear"))
        for i in range(0, len(a), 20000):
            s.add(a[i:i + 20000], b[i:i + 20000])
        maps[kind] = (platos_key.fit_rotation if kind == "rotation" else platos_key.fit_linear)(s), int(key[1:])
    return report, maps


def first_tokens(big_dir, big_key, dst):
    """The 32B reader's state for the first token of each prompt seen, by token id (position 0 isn't mapped)."""
    ids, st = [], []
    for f in sorted(Path(big_dir).glob("first_*.npz")):
        z = np.load(f)
        ids.append(z["ids"])
        st.append(z[big_key])
    ids, st = np.concatenate(ids), np.concatenate(st)
    _, keep = np.unique(ids, return_index=True)
    np.savez(dst, ids=ids[keep], states=st[keep])
    return int(len(keep))


def bf16_file(path, key="embedding"):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        head = json.loads(fh.read(n))
        a, b = head[key]["data_offsets"]
        fh.seek(8 + n + a)
        raw = np.frombuffer(fh.read(b - a), np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(head[key]["shape"])


def sheet(rows, labels, dst):
    """The test pictures side by side: one row per prompt, a column per reader, with the prompt under each row."""
    from PIL import Image, ImageDraw, ImageFont
    cell, pad, cap = 384, 12, 46
    w = pad + len(labels) * (cell + pad)
    h = 40 + len(rows) * (cell + cap + pad)
    img = Image.new("RGB", (w, h), (24, 25, 28))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    except OSError:
        font = ImageFont.load_default()
    for c, lab in enumerate(labels):
        d.text((pad + c * (cell + pad), 12), lab, fill=(232, 184, 74), font=font)
    for r, (prompt, pics) in enumerate(rows):
        y = 40 + r * (cell + cap + pad)
        for c, p in enumerate(pics):
            if p and Path(p).exists():
                with Image.open(p) as im:
                    img.paste(im.convert("RGB").resize((cell, cell)), (pad + c * (cell + pad), y))
        text = prompt if len(prompt) < 150 else prompt[:147] + "…"
        d.text((pad, y + cell + 6), text, fill=(200, 196, 188), font=font)
    img.save(dst)
    return dst


def run(python, emit, cancel_event, library=None):
    """The whole test; returns {"sheet": path, "report": {...}}."""
    import h3_engine
    if not h3_engine.ready():
        raise RuntimeError("Make one MiniMax-H3-Image picture first (Create → MiniMax-H3), so it's on this Mac.")
    d, st = home(), _state()
    if not st.get("small_done") and shutil.disk_usage(d).free < 22e9:
        raise RuntimeError(f"The test needs about 20 GB free on the drive it works on ({d}), and there's "
                           f"{shutil.disk_usage(d).free / 1e9:.0f} GB: free some space (or pick a downloads folder on a bigger drive in Settings) and try again.")
    status = lambda msg: emit({"type": "status", "msg": "🧪 Plato's Key test: " + msg})  # noqa: E731
    prog = lambda done, total: emit({"type": "progress", "image": 1, "images": 1, "step": int(done), "steps": max(1, int(total))})  # noqa: E731

    def worker(args, label):
        done = {}

        def on(ev):
            if ev.get("type") == "progress" and "chunk" in ev:
                prog((ev["chunk"] - 1) * ev["layers"] + ev["layer"], ev["chunks"] * ev["layers"])
                status(f"{label}: part {ev['chunk']} of {ev['chunks']}, layer {ev['layer']} of {ev['layers']}")
            if ev.get("type") == "done":
                done.update(ev)
        h3_engine._run(python, args, on, cancel_event, worker=WORKER)
        return done

    # 1. the small reader
    small = d / "qwen3vl4b-lm.safetensors"
    if not small.exists():
        status("downloading the small prompt reader (Qwen3-VL-4B, about 9 GB, once)…")
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(SMALL_REPO, allow_patterns=["*.safetensors", "*.json"]))
        files = sorted(str(p) for p in src.glob("*.safetensors"))
        status("copying its language part into one file…")
        merge_lm(files, small)
    tok = h3_engine.files()["tokenizer"]
    prompts = d / "prompts.json"
    if not prompts.exists():
        prompts.write_text(json.dumps(platos_prompts.make()))
    # 2. both readers on every prompt (first: this pass must give exactly what H3 itself gets from its reader)
    if not st.get("checked"):
        status("checking the reader pass against MiniMax-H3's own (a few minutes)…")
        got = worker(["check", h3_engine.files()["text"], tok, platos_prompts.TEST[0]], "check")
        if got.get("rel") is None or got["rel"] > 0.02:
            raise RuntimeError(f"The test's reader pass doesn't match MiniMax-H3's own (difference {got.get('rel')}): "
                               "the test stopped before the long part. Send the backend log.")
        _mark(checked=True, check_rel=got["rel"])
    t0 = time.time()
    if not st.get("small_done"):
        worker(["states", small, tok, prompts, SMALL_LAYERS, d / "small", CHUNK], "the small reader reads 1,500 prompts")
        _mark(small_done=True, small_s=round(time.time() - t0))
    t0 = time.time()
    if not _state().get("big_done"):
        worker(["states", h3_engine.files()["text"], tok, prompts, "final", d / "big", CHUNK],
               "the 32B reader reads 1,500 prompts (the long part)")
        _mark(big_done=True, big_s=round(time.time() - t0))
    # 3. the maps
    big_key = next(k for k in np.load(sorted((d / "big").glob("chunk_*.npz"))[0]).files if k.startswith("L"))
    if not (d / "rotation.npz").exists():
        status("fitting the maps…")
        small_keys = [k for k in np.load(sorted((d / "small").glob("chunk_*.npz"))[0]).files if k.startswith("L")]
        report, maps = fit(d / "small", d / "big", big_key, small_keys)
        for kind, (m, layer) in maps.items():
            platos_key.save(d / f"{kind}.npz", m, layer=layer)
        n_first = first_tokens(d / "big", big_key, d / "first.npz")
        _mark(fit=report, first_tokens=n_first)
    # 4. the test pictures: the same prompt and seed, three ways
    rows = []
    for i, prompt in enumerate(platos_prompts.TEST):
        if cancel_event is not None and cancel_event.is_set():
            raise h3_engine.Cancelled()
        pics = []
        real = d / f"test_{i}_32b.png"
        if not real.exists():
            status(f"test picture {i + 1} of {len(platos_prompts.TEST)} with the 32B reader…")
            h3_engine.picture(python, prompt, real, SIZE, SIZE, SEED, cancel_event=cancel_event)
        pics.append(str(real))
        for kind in ("rotation", "linear"):
            pic = d / f"test_{i}_{kind}.png"
            if not pic.exists():
                status(f"test picture {i + 1} of {len(platos_prompts.TEST)} with the small reader ({'Plato’s Key' if kind == 'rotation' else 'linear map'})…")
                with tempfile.TemporaryDirectory(prefix="platos-") as tmp:
                    emb = Path(tmp) / "embedding.safetensors"
                    worker(["embed", small, tok, d / f"{kind}.npz", d / "first.npz", prompt, emb], "reading the prompt")
                    h3_engine.picture(python, prompt, pic, SIZE, SIZE, SEED, cancel_event=cancel_event, embedding=emb)
                    shutil.copy(emb, d / f"test_{i}_{kind}.safetensors")
            pics.append(str(pic))
        rows.append((prompt, pics))
        prog(i + 1, len(platos_prompts.TEST))
    # how close each mapped embedding is to the 32B reader's own one (cosine per token, averaged)
    closeness = {}
    for i, prompt in enumerate(platos_prompts.TEST):
        real_emb = h3_engine.prompt_cache_file(prompt)
        if not real_emb or not real_emb.exists():
            continue
        r = bf16_file(real_emb)
        for kind in ("rotation", "linear"):
            f = d / f"test_{i}_{kind}.safetensors"
            if f.exists():
                m = bf16_file(f)
                cos = (r * m).sum(1) / (np.linalg.norm(r, axis=1) * np.linalg.norm(m, axis=1) + 1e-9)
                closeness.setdefault(kind, []).append(float(cos[1:].mean()))
    report = {**_state(), "closeness": {k: round(float(np.mean(v)), 4) for k, v in closeness.items()},
              "small_reader": SMALL_REPO, "size": SIZE, "seed": SEED, "made": time.strftime("%Y-%m-%d %H:%M")}
    (d / "report.json").write_text(json.dumps(report, indent=1))
    dst = sheet(rows, ["32B reader (as now)", "4B reader + Plato's Key", "4B reader + linear map"], d / "platos_key_test.png")
    status("done: the comparison is in the Library")
    return {"sheet": str(dst), "report": report}
