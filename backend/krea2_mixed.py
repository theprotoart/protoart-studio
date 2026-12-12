"""🪶 Krea 2 Turbo for 8 GB Macs (experimental): a copy shrunk unevenly, made once on this Mac from Krea's own files.

Krea 2's picture model has ~12.8 billion weights: 7.2 GB at 4-bit, too big for an 8 GB Mac even with its text reader
loaded on its own (mlx_worker's Krea 2 split). Shrinking every layer to 2 bits (4.0 GB) fits but ruins the pictures,
so the layers get different sizes, by how much the picture suffers when they're rounded:

  * the first two and the last two of its 28 blocks: 4-bit (where the picture is set up and finished)
  * the attention's query and key in the other blocks: 3-bit (they decide where the model looks)
  * the rest of the attention and the feed-forward layers in those blocks (the bulk): 2-bit
  * the text fusion, time and text layers: 4-bit; the very first and last layers stay full size (tiny)

(The copy is worked out on the CPU: see convert.) That's ~4.75 GB, about FLUX.2 Klein 9B's size. Its Qwen3-VL-4B text reader (8 GB at full size) is shrunk to 8-bit
(~4.3 GB), loaded on its own to read each new prompt. Every weight is rounded once, from Krea's full-size files.

  python krea2_mixed.py convert <Krea's download folder> <copy folder>
  python krea2_mixed.py measure <Krea's download folder> [layers]   (🩹 how much the detail fix helps; writes nothing)

writes the copy: transformer/ and text_encoder/ (MLX safetensors in the fast engine's own layer names, already
quantized), vae/, tokenizer/ (copied) and protoart_quant.json (each layer's bits, read back by load_*). It reads one
part of a layer at a time and writes as it goes, so an 8 GB Mac copes (slowly: it reads ~35 GB). Progress and the
result are JSON lines on stdout, as the app's other converters (engine._fast_convert). The originals are only read.
"""
import gc
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

GROUP = 64
EDGE_BLOCKS = 2          # at each end: 4-bit
TEXT_BITS = 8
KEEP_FULL = ("first", "last.linear")
SHARD_BYTES = 1 << 30    # ~1 GB per file written
FORMAT = 2               # 2: with the 🩹 detail fix (LOWRANK); copies made before it (1) still load
FORMATS = (1, 2)
# 🩹 Detail fix (SVDQuant's idea, weights only, no calibration pictures): before a 2- or 3-bit layer is rounded, its
# strongest patterns (a rank-r SVD of the weight, the outliers that set the rounding step) are taken out and kept at
# full precision beside it; only what's left is rounded, which has a much smaller range, so the steps are finer and
# fine detail survives. Worked out from Krea's originals while the copy is made (a few alternating passes of SVD and
# rounding, as LoRaQ / SVDQuant do). ~340 MB more and ~2% more work per step.
LOWRANK = {2: 64, 3: 32}  # bits -> rank
LOWRANK_PASSES = 2
ORIGINAL_REPO = "krea/Krea-2-Turbo"
ORIGINAL_PATTERNS = ["turbo.safetensors", "vae/*.safetensors", "vae/*.json", "text_encoder/*.safetensors",
                     "text_encoder/*.json", "tokenizer/**", "model_index.json"]


def dirs(chosen, hub_cache):
    """-> (the folder chosen for the copy, the copy's folder in it, is that folder's drive missing?). Before one is
    chosen (on its card in 📦 Models), beside the downloaded models."""
    base = Path(chosen) if chosen else Path(hub_cache).parent / "Protoart Krea 2"
    return base, base / "Krea-2-Turbo mixed 2-4-bit", not base.parent.exists()


def bits_for(path, layers=28):
    """Bits for one layer of Krea 2's picture model (by its path in the fast engine's model), or None to keep it."""
    if path in KEEP_FULL:
        return None
    m = re.match(r"blocks\.(\d+)\.(attn|mlp)\.(\w+)$", path)
    if not m:
        return 4
    i, part, name = int(m.group(1)), m.group(2), m.group(3)
    if i < EDGE_BLOCKS or i >= layers - EDGE_BLOCKS:
        return 4
    if part == "mlp":
        return 2
    return 3 if name in ("wq", "wk") else 2


def _quantizable(module):
    w = getattr(module, "weight", None)
    return hasattr(module, "to_quantized") and w is not None and w.ndim == 2 and w.shape[-1] % GROUP == 0


def picture_plan(transformer, layers):
    """{layer path: bits} for every layer of the picture model that gets shrunk."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    plan = {}
    for path, mod in tree_flatten(transformer.leaf_modules(), is_leaf=nn.Module.is_module):
        if _quantizable(mod):
            b = bits_for(path, layers)
            if b:
                plan[path] = b
    return plan


def reader_plan(text_encoder):
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    return {path: TEXT_BITS for path, mod in tree_flatten(text_encoder.leaf_modules(), is_leaf=nn.Module.is_module)
            if _quantizable(mod)}


def apply_plan(module, plan, group=GROUP):
    """Shrink a module's layers as the plan says (mlx's quantize with each layer's own bits)."""
    import mlx.nn as nn
    nn.quantize(module, group_size=group,
                class_predicate=lambda path, m: {"bits": plan[path], "group_size": group}
                if path in plan and hasattr(m, "to_quantized") else False)  # (already rounded: the 🩹 layers)


def _svd_r(m, rank, oversample=8, power=2, seed=0):
    """A rank-`rank` approximation a @ b of a 2-D float32 matrix (randomized SVD, a fixed seed: the same each time)."""
    import mlx.core as mx
    cpu = mx.cpu
    k = min(rank + oversample, min(m.shape))
    om = mx.random.normal((m.shape[1], k), key=mx.random.key(seed))
    y = m @ om
    for _ in range(power):  # sharper singular values; orthonormalised each pass so nothing overflows
        q, _ = mx.linalg.qr(y, stream=cpu)
        y = m @ (m.T @ q)
    q, _ = mx.linalg.qr(y, stream=cpu)
    u, sv, vt = mx.linalg.svd(q.T @ m, stream=cpu)
    r = min(rank, sv.shape[0])
    return (q @ u[:, :r]) * sv[:r], vt[:r]


def lowrank_split(w, bits, rank, group=GROUP, passes=LOWRANK_PASSES):
    """-> (a, b, residual): w ≈ a @ b + residual, a and b in bfloat16 (kept at full precision), the residual (in w's
    own type) to be rounded to `bits`. The parts are chosen so that rounding the residual loses the least: a few
    passes of (round what's left, take the SVD of what the rounding kept)."""
    import mlx.core as mx
    W = w.astype(mx.float32)

    def low(m):
        a, b = _svd_r(m, rank)
        a, b = a.astype(mx.bfloat16), b.astype(mx.bfloat16)
        return a, b, a.astype(mx.float32) @ b.astype(mx.float32)

    a, b, L = low(W)
    for _ in range(passes):
        q = mx.dequantize(*mx.quantize(W - L, group_size=group, bits=bits), group_size=group, bits=bits)
        a, b, L = low(W - q)
        mx.eval(a, b, L)
    res = (W - L).astype(w.dtype)
    mx.eval(a, b, res)
    return a, b, res


def lowrank_plan(plan):
    """{layer path: rank} for the layers of a plan that get the detail fix."""
    return {p: LOWRANK[b] for p, b in plan.items() if b in LOWRANK}


def split_lowrank(module, plan, progress=None, label="detail fix"):
    """Take each planned layer's strong patterns out of its weight (left as the residual, to be rounded by apply_plan)
    -> {"<path>.lr_a": a, "<path>.lr_b": b}. One layer at a time: each original weight is read, split and let go."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    mods = dict(tree_flatten(module.leaf_modules(), is_leaf=nn.Module.is_module))
    ranks = lowrank_plan(plan)
    out = {}
    for i, (path, rank) in enumerate(sorted(ranks.items())):
        mod = mods[path]
        a, b, res = lowrank_split(mod.weight, plan[path], rank)
        mod.weight = res
        # rounded right away (as apply_plan would, which then passes over it): only the small rounded layer stays in
        # memory, never all the residuals at full size
        q = mod.to_quantized(group_size=GROUP, bits=plan[path])
        mx.eval(q.parameters())
        parent, key = _parent(module, path)
        setattr(parent, key, q)
        del mod, res, q
        mods[path] = None
        out[path + ".lr_a"], out[path + ".lr_b"] = a, b
        gc.collect()
        mx.clear_cache()
        if progress:
            progress(label, i + 1, len(ranks))
    return out


def _lowrank_class():
    import mlx.nn as nn

    class LowRankAdd(nn.Module):
        """A shrunk layer plus its 🩹 detail fix: base(x) + x @ bᵀ @ aᵀ."""

        def __init__(self, base, a, b):
            super().__init__()
            self.base, self.lr_a, self.lr_b = base, a, b

        def __call__(self, x):
            y = self.base(x)
            t = (x.astype(self.lr_b.dtype) @ self.lr_b.T) @ self.lr_a.T
            return y + t.astype(y.dtype)

    return LowRankAdd


def _parent(root, path):
    obj = root
    parts = path.split(".")
    for p in parts[:-1]:
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
    return obj, parts[-1]


def attach_lowrank(module, tensors):
    """Wrap each layer that has a detail fix (whatever is there: the shrunk layer, or a LoRA around it). -> count."""
    LowRankAdd = _lowrank_class()
    paths = sorted({k[: -len(".lr_a")] for k in tensors if k.endswith(".lr_a")})
    for path in paths:
        parent, key = _parent(module, path)
        base = parent[int(key)] if key.isdigit() else getattr(parent, key)
        setattr(parent, key, LowRankAdd(base, tensors[path + ".lr_a"], tensors[path + ".lr_b"]))
    return len(paths)


def attach_detail_fix(transformer, folder):
    """🩹 The copy's detail fix on its picture model (copies made before it have none: 0)."""
    m = meta(folder)
    names = (m.get("files") or {}).get("lowrank")
    if not m.get("lowrank") or not names:
        return 0
    return attach_lowrank(transformer, dict(read_parts(Path(folder) / "lowrank", names)))


def has_detail_fix(folder):
    try:
        return bool(meta(folder).get("lowrank"))
    except (OSError, ValueError):
        return False


def _emit(**ev):
    print(json.dumps(ev), flush=True)


def save_parts(module, folder, progress=None, label="", keep=False):
    """Write a module's weights (quantized ones as MLX keeps them: weight, scales, biases) into ~1 GB files, working
    out a few at a time and letting go of each once written, so the whole thing is never in memory at once. The module
    is emptied as it's written (keep=True: left as it is, for tests)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    flat = dict(tree_flatten(module.parameters()))
    if not keep:
        module.clear()  # (an MLX module is a dict of its layers: now only `flat` holds the weights)
    keys = list(flat)
    order, chunk, size, n = [], {}, 0, 0
    for i, k in enumerate(keys):
        v = flat.pop(k)
        mx.eval(v)
        chunk[k] = v
        size += v.nbytes
        # (a quantized layer's weight / scales / biases come out of one step: written into the same file)
        last_of_layer = i + 1 == len(keys) or keys[i + 1].rsplit(".", 1)[0] != k.rsplit(".", 1)[0]
        if size >= SHARD_BYTES and last_of_layer:
            name = f"{n}.safetensors"
            mx.save_safetensors(str(folder / name), chunk)
            order.append(name)
            chunk, size, n = {}, 0, n + 1
            gc.collect()
            mx.clear_cache()
        if progress:
            progress(label, i + 1, len(keys))
    if chunk:
        name = f"{n}.safetensors"
        mx.save_safetensors(str(folder / name), chunk)
        order.append(name)
    del chunk
    gc.collect()
    mx.clear_cache()
    return order


def read_parts(folder, names=None):
    """The weights in a part's files: the ones the copy lists (protoart_quant.json), else its numbered files. Never
    macOS's "._" files, which it writes beside every file on drives formatted for Windows too (exFAT, FAT)."""
    import mlx.core as mx
    folder = Path(folder)
    if names:
        files = [folder / n for n in names]
    else:
        files = sorted((f for f in folder.glob("*.safetensors") if f.stem.isdigit()), key=lambda p: int(p.stem))
    out = []
    for f in files:
        out.extend(mx.load(str(f)).items())
    return out


def quantize_and_save(transformer, vae, text_encoder, out, overrides=None, progress=None, keep=False):
    """Shrink the picture model and text reader by the plan and write the copy into out (a fresh folder)."""
    import mlx.core as mx
    layers = len(transformer.blocks)
    plan = picture_plan(transformer, layers)
    lowrank = split_lowrank(transformer, plan, progress) if LOWRANK else {}
    apply_plan(transformer, plan)
    tplan = reader_plan(text_encoder) if text_encoder is not None else {}
    if text_encoder is not None:
        apply_plan(text_encoder, tplan)
    out = Path(out)
    meta = {"format": FORMAT, "group_size": GROUP, "layers": layers, "transformer_overrides": overrides or {},
            "transformer": plan, "text_encoder": tplan, "lowrank": lowrank_plan(plan) if lowrank else {}}
    files = {"transformer": save_parts(transformer, out / "transformer", progress, "picture model", keep)}
    del transformer
    gc.collect()
    if lowrank:
        (out / "lowrank").mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(out / "lowrank" / "0.safetensors"), lowrank)
        files["lowrank"] = ["0.safetensors"]
        del lowrank
    files["vae"] = save_parts(vae, out / "vae", progress, "picture decoder", keep)
    if text_encoder is not None:
        files["text_encoder"] = save_parts(text_encoder, out / "text_encoder", progress, "text reader", keep)
    meta["files"] = files
    (out / "protoart_quant.json").write_text(json.dumps(meta, indent=1))
    return meta


def meta(folder):
    return json.loads((Path(folder) / "protoart_quant.json").read_text())


def is_copy(folder):
    try:
        return meta(folder).get("format") in FORMATS and (Path(folder) / ".protoart-done").exists()
    except (OSError, ValueError):
        return False


def _fill(module, weights, name):
    """Put the copy's weights into a freshly built module. Every weight must be there, by name; their shapes are the
    ones the module had when the copy was made, which mflux's loader can leave different from a fresh module's (the
    picture decoder's norms: (384,) where a fresh one has (384, 1, 1), the same numbers), so shapes aren't checked."""
    from mlx.utils import tree_flatten
    want = {k for k, _ in tree_flatten(module.parameters()) if not k.endswith(".inv_freq") and k != "inv_freq"}
    have = {k for k, _ in weights if not k.endswith(".inv_freq") and k != "inv_freq"}  # (rotary tables: worked out)
    missing, extra = sorted(want - have), sorted(have - want)
    if missing or extra:
        raise ValueError(f"Krea 2's small copy doesn't fit its {name}: missing {missing[:4]}, extra {extra[:4]}. Make "
                         "it again (delete its folder, then Download).")
    module.load_weights(weights, strict=False)


def load_picture_parts(folder):
    """-> (transformer, vae) of a copy, shrunk as it was made and filled with its weights."""
    import mlx.core as mx
    from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer
    from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE
    m = meta(folder)
    t = Krea2Transformer(**(m.get("transformer_overrides") or {}))
    apply_plan(t, m["transformer"], m.get("group_size", GROUP))
    files = m.get("files") or {}
    _fill(t, read_parts(Path(folder) / "transformer", files.get("transformer")), "picture model")
    vae = QwenVAE()
    _fill(vae, read_parts(Path(folder) / "vae", files.get("vae")), "picture decoder")
    mx.eval(t.parameters(), vae.parameters())
    return t, vae


def load_reader(folder):
    """-> the copy's 8-bit text reader."""
    import mlx.core as mx
    from mflux.models.krea2.model.krea2_text_encoder.text_encoder import Krea2TextEncoder
    m = meta(folder)
    te = Krea2TextEncoder()
    apply_plan(te, m["text_encoder"], m.get("group_size", GROUP))
    _fill(te, read_parts(Path(folder) / "text_encoder", (m.get("files") or {}).get("text_encoder")), "text reader")
    mx.eval(te.parameters())
    return te


def convert(src, out):
    """Krea's download folder -> the copy. Loads Krea 2 the way mflux does (Krea2Initializer), unshrunk and lazily (a
    weight is only read from disk when it's worked out), then shrinks and writes it a part at a time."""
    import mlx.core as mx
    from mflux.models.common.config import ModelConfig
    from mflux.models.krea2.krea2_initializer import Krea2Initializer as I
    # On the CPU, not the GPU: the weights are read from disk as they're worked out, and on an 8 GB Mac (and a slow
    # external drive) one GPU step waiting on that ran past macOS's GPU time limit ("GPU Timeout Error"). The CPU
    # has no such limit; rounding the weights is light work, the reading is what takes the time either way.
    mx.set_default_device(mx.cpu)
    src, out = Path(src), Path(out)
    if not (src / "turbo.safetensors").exists():
        raise ValueError(f"Krea 2 Turbo's turbo.safetensors isn't in {src}")
    part = out.with_name(out.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    cfg = ModelConfig.krea2()
    holder = type("Holder", (), {})()
    weights = I._load_weights(str(src), cfg)
    I._init_models(holder, cfg)
    I._apply_weights(holder, weights, None)
    del weights
    gc.collect()
    started, last = time.time(), [0.0]

    def progress(label, done, total):
        if time.time() - last[0] > 2 or done == total:
            last[0] = time.time()
            _emit(type="progress", done=done, total=total, what=label)

    quantize_and_save(holder.transformer, holder.vae, holder.text_encoder, part,
                      overrides=cfg.transformer_overrides or {}, progress=progress)
    holder.transformer = holder.vae = holder.text_encoder = None
    shutil.copytree(src / "tokenizer", part / "tokenizer", dirs_exist_ok=True)
    (part / ".protoart-done").write_text(json.dumps({"from": ORIGINAL_REPO, "made": int(time.time())}))
    shutil.rmtree(out, ignore_errors=True)
    part.rename(out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
    return {"seconds": round(time.time() - started), "gb": round(size, 2)}


def measure(src, count=6):
    """🩹 How much the detail fix helps on Krea's real weights: a few middle-block layers from turbo.safetensors,
    rounded to 2 bits plainly and with the fix, the output error on random inputs. JSON lines; nothing is written."""
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    w = mx.load(str(Path(src) / "turbo.safetensors"))
    keys = [k for k in sorted(w) if re.search(r"blocks\.1[0-4]\.", k) and k.endswith("weight") and w[k].ndim == 2
            and w[k].shape[-1] % GROUP == 0][: int(count)]
    for k in keys:
        W = w[k].astype(mx.float32)
        x = mx.random.normal((128, W.shape[1]), key=mx.random.key(1))
        ref = x @ W.T
        out = {"layer": k, "shape": list(W.shape)}
        for bits, rank in sorted(LOWRANK.items()):
            plain = mx.dequantize(*mx.quantize(W, group_size=GROUP, bits=bits), group_size=GROUP, bits=bits)
            a, b, res = lowrank_split(W, bits, rank)
            fixed = mx.dequantize(*mx.quantize(res, group_size=GROUP, bits=bits), group_size=GROUP, bits=bits) + \
                a.astype(mx.float32) @ b.astype(mx.float32)
            e0 = float(mx.linalg.norm(x @ plain.T - ref) / mx.linalg.norm(ref))
            e1 = float(mx.linalg.norm(x @ fixed.T - ref) / mx.linalg.norm(ref))
            out[f"{bits}bit"] = {"plain": round(e0, 4), "fixed": round(e1, 4), "less_pct": round(100 * (1 - e1 / e0))}
        _emit(type="measure", **out)
        gc.collect()
        mx.clear_cache()


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "measure":
        measure(sys.argv[2], *(sys.argv[3:4]))
        return
    if len(sys.argv) >= 4 and sys.argv[1] == "convert":
        try:
            r = convert(sys.argv[2], sys.argv[3])
            _emit(type="done", **r)
        except Exception as e:  # (the app shows it; the details go to the log)
            import traceback
            traceback.print_exc()
            _emit(type="error", msg=str(e))
            sys.exit(1)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
