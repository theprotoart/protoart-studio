"""🧩 Your own FLUX.2 Klein checkpoint (one big .safetensors from Civitai or elsewhere: a fine-tune or a merge of
Klein 4B or 9B, like SNOFS Merged or a DARE merge) on the fast engine.

Such a file holds only Klein's picture model (the "transformer"), in ComfyUI's / Black Forest Labs' layer names, and
often shrunk already: bf16 / fp16, 8-bit fp8 ("fp8_scaled") or ComfyUI's int8 ("comfy_quant", a scale per row). The
fast engine reads Klein as a folder (picture model, text reader, picture decoder) in its own names, at 4-bit.

So, once per file: every layer is read (one at a time, so an 8 GB Mac copes), turned back into full numbers, renamed
to the fast engine's layer (the fused q/k/v of the double blocks split in three, the last layer's shift and scale
swapped, as diffusers' own conversion does), shrunk to 4-bit exactly as the ready-made Klein copy is, and written in
the same files and order as that copy. Its text reader, picture decoder and tokenizer are the ready-made Klein's
(linked, not copied): a checkpoint like this doesn't change them. Every layer of the ready-made copy must be found in
the file with the right shape, or nothing is kept (a 4B file can't become a 9B model).

The original file is only read, never changed or moved.
"""
import json
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIZES = {"9b": (8, 24), "4b": (5, 20)}  # (double blocks, single blocks)
REF_REPOS = {"9b": ("mflux-community/flux2-klein-9b-mflux-q4", "fcbc7528d6b4193cca919390a2a8b5b59e601f65"),
             "4b": ("mflux-community/flux2-klein-4b-mflux-q4", None)}
# the same layout from another maker, used when it's the one on this Mac (the app's own FLUX.2 Klein 4B is this one)
REF_ALSO = {"4b": [("ar9av/FLUX.2-klein-4B-mflux-4bit", "86214a1c1caaea43b7c25b452b74ec08cd33d3e7")]}
PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.", "model.")


# ------------------------------------------------------------------------------------------ reading the file
def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 200_000_000:
            raise ValueError("not a safetensors file")
        return json.loads(f.read(n)), 8 + n


def _strip(k):
    for p in PREFIXES:
        if k.startswith(p):
            return k[len(p):]
    return k


def detect(header):
    """{"size": "9b" | "4b", "fmt": "bfl" | "diffusers", "dtype": …} for a FLUX.2 Klein picture model, else None."""
    keys = [_strip(k) for k in header if k != "__metadata__"]
    if not keys or any(m in k for k in keys for m in ("lora_", "lokr_", ".hada_")):
        return None
    if any(k.endswith((".scales", ".biases")) for k in keys) or (header.get("__metadata__") or {}).get("mflux_version"):
        return None  # a part of a fast-engine copy already (mflux's own files, e.g. transformer/0.safetensors), not a checkpoint
    joined = "\n".join(keys)
    if "double_blocks." in joined and "single_blocks." in joined:
        fmt = "bfl"
        dbl = {int(m) for m in re.findall(r"^double_blocks\.(\d+)\.", joined, re.M)}
        sgl = {int(m) for m in re.findall(r"^single_blocks\.(\d+)\.", joined, re.M)}
        flux2 = "double_stream_modulation_img" in joined or "single_stream_modulation" in joined
    elif "single_transformer_blocks." in joined and "transformer_blocks." in joined:
        fmt = "diffusers"
        dbl = {int(m) for m in re.findall(r"^transformer_blocks\.(\d+)\.", joined, re.M)}
        sgl = {int(m) for m in re.findall(r"^single_transformer_blocks\.(\d+)\.", joined, re.M)}
        flux2 = "double_stream_modulation_img" in joined or "attn.to_qkv_mlp_proj" in joined
    else:
        return None
    if not flux2:
        return None  # (FLUX.1 has the same block names, without FLUX.2's shared modulation)
    size = next((s for s, (d, g) in SIZES.items() if len(dbl) == d and len(sgl) == g), None)
    if not size:
        return None
    dtypes = {v.get("dtype") for k, v in header.items() if k != "__metadata__"}
    kind = ("int8" if "I8" in dtypes else "fp8" if any(str(d).startswith("F8") for d in dtypes)
            else "bf16" if "BF16" in dtypes else "fp16" if "F16" in dtypes else "fp32")
    return {"size": size, "fmt": fmt, "dtype": kind}


def detect_file(path):
    try:
        return detect(read_header(path)[0])
    except (OSError, ValueError, struct.error):
        return None


def looks_like_base(path):
    """Klein "base" (not distilled: many steps, real guidance) or the usual 4-step one, from the file's name."""
    n = Path(path).stem.lower().replace("-", " ").replace("_", " ")
    return bool(re.search(r"\bbase\b|undistill|9b base|4b base", n))


# ------------------------------------------------------------------------------------------ where things go
def _home():
    return Path(os.environ.get("PROTOART_HOME") or (Path.home() / ".protoartstudio"))


def _slug(path):
    p = Path(path)
    try:
        st = p.stat()
        tag = f"{st.st_size:x}"
    except OSError:
        tag = "0"
    return re.sub(r"[^\w.-]+", "_", p.stem)[:80] + "-" + tag


def out_dir(path, hub=None):
    """The 4-bit copy: on this Mac's own drive (fast-copies) when there's room, else beside the downloaded models."""
    name = f"klein-own--{_slug(path)}-q4"
    inner = _home() / "fast-copies" / name
    if (inner / ".protoart-done").exists() or not hub:
        return inner
    outer = Path(hub) / "protoart-mlx" / name
    return outer if (outer / ".protoart-done").exists() else inner


def ready(path, hub=None):
    return (out_dir(path, hub) / ".protoart-done").exists()


def reference_dir(size, hub=None):
    """The ready-made Klein copy of this size on this Mac: its copy on this Mac's drive first, else the download."""
    for repo, rev in [REF_REPOS[size]] + REF_ALSO.get(size, []):
        tag = "models--" + repo.replace("/", "--")
        fast = _home() / "fast-copies"
        if fast.is_dir():
            for d in sorted(fast.glob(tag + "--*")):
                if (d / ".protoart-done").exists() and (d / "transformer").is_dir():
                    return d
        roots = [Path(hub)] if hub else []
        roots.append(Path.home() / ".cache" / "huggingface" / "hub")
        for root in roots:
            snaps = root / tag / "snapshots"
            if not snaps.is_dir():
                continue
            cands = [snaps / rev] if rev and (snaps / rev).is_dir() else sorted(snaps.iterdir())
            for c in cands:
                if (c / "transformer" / "model.safetensors.index.json").exists() and (c / "text_encoder").exists():
                    return c
    return None


# ------------------------------------------------------------------------------------------ names
_ONE = [  # fast engine's layer (without .weight / .scales / .biases)  ->  BFL layer, part
    (r"x_embedder", "img_in", None), (r"context_embedder", "txt_in", None),
    (r"time_guidance_embed\.linear_1", "time_in.in_layer", None),
    (r"time_guidance_embed\.linear_2", "time_in.out_layer", None),
    (r"double_stream_modulation_img\.linear", "double_stream_modulation_img.lin", None),
    (r"double_stream_modulation_txt\.linear", "double_stream_modulation_txt.lin", None),
    (r"single_stream_modulation\.linear", "single_stream_modulation.lin", None),
    (r"norm_out\.linear", "final_layer.adaLN_modulation.1", "swap"),
    (r"proj_out", "final_layer.linear", None),
    (r"transformer_blocks\.(\d+)\.attn\.to_q", "double_blocks.{0}.img_attn.qkv", 0),
    (r"transformer_blocks\.(\d+)\.attn\.to_k", "double_blocks.{0}.img_attn.qkv", 1),
    (r"transformer_blocks\.(\d+)\.attn\.to_v", "double_blocks.{0}.img_attn.qkv", 2),
    (r"transformer_blocks\.(\d+)\.attn\.add_q_proj", "double_blocks.{0}.txt_attn.qkv", 0),
    (r"transformer_blocks\.(\d+)\.attn\.add_k_proj", "double_blocks.{0}.txt_attn.qkv", 1),
    (r"transformer_blocks\.(\d+)\.attn\.add_v_proj", "double_blocks.{0}.txt_attn.qkv", 2),
    (r"transformer_blocks\.(\d+)\.attn\.to_out", "double_blocks.{0}.img_attn.proj", None),
    (r"transformer_blocks\.(\d+)\.attn\.to_add_out", "double_blocks.{0}.txt_attn.proj", None),
    (r"transformer_blocks\.(\d+)\.attn\.norm_q", "double_blocks.{0}.img_attn.norm.query_norm", "norm"),
    (r"transformer_blocks\.(\d+)\.attn\.norm_k", "double_blocks.{0}.img_attn.norm.key_norm", "norm"),
    (r"transformer_blocks\.(\d+)\.attn\.norm_added_q", "double_blocks.{0}.txt_attn.norm.query_norm", "norm"),
    (r"transformer_blocks\.(\d+)\.attn\.norm_added_k", "double_blocks.{0}.txt_attn.norm.key_norm", "norm"),
    (r"transformer_blocks\.(\d+)\.ff\.linear_in", "double_blocks.{0}.img_mlp.0", None),
    (r"transformer_blocks\.(\d+)\.ff\.linear_out", "double_blocks.{0}.img_mlp.2", None),
    (r"transformer_blocks\.(\d+)\.ff_context\.linear_in", "double_blocks.{0}.txt_mlp.0", None),
    (r"transformer_blocks\.(\d+)\.ff_context\.linear_out", "double_blocks.{0}.txt_mlp.2", None),
    (r"single_transformer_blocks\.(\d+)\.attn\.to_qkv_mlp_proj", "single_blocks.{0}.linear1", None),
    (r"single_transformer_blocks\.(\d+)\.attn\.to_out", "single_blocks.{0}.linear2", None),
    (r"single_transformer_blocks\.(\d+)\.attn\.norm_q", "single_blocks.{0}.norm.query_norm", "norm"),
    (r"single_transformer_blocks\.(\d+)\.attn\.norm_k", "single_blocks.{0}.norm.key_norm", "norm"),
]


def source_of(name, fmt="bfl"):
    """The fast engine's layer `name` -> (the file's layer, its weight's key suffix, part: None, 0/1/2 (a third of a
    fused q/k/v), "swap" (shift/scale halves swapped) or "norm")."""
    if fmt == "diffusers":  # the same names, but to_out.0 in the double blocks and the long time embedder name
        n = re.sub(r"^(transformer_blocks\.\d+\.attn\.to_out)$", r"\1.0", name)
        n = n.replace("time_guidance_embed.linear_", "time_guidance_embed.timestep_embedder.linear_")
        return n, "weight", None
    for pat, src, part in _ONE:
        m = re.fullmatch(pat, name)
        if m:
            return src.format(*m.groups()), ("scale" if part == "norm" else "weight"), (None if part == "norm" else part)
    raise KeyError(name)


# ------------------------------------------------------------------------------------------ numbers
def _fp8_table(kind):
    import numpy as np
    t = np.zeros(256, np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        if kind == "F8_E4M3":
            e, m = (b >> 3) & 0xF, b & 7
            v = (m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
            if e == 15 and m == 7:
                v = 0.0  # (NaN in e4m3fn: never in real weights)
        else:  # F8_E5M2
            e, m = (b >> 2) & 0x1F, b & 3
            v = (m / 4) * 2.0 ** -14 if e == 0 else (1 + m / 4) * 2.0 ** (e - 15)
            if e == 31:
                v = 0.0
        t[b] = s * v
    return t


class Reader:
    """Tensors out of a .safetensors file one at a time, as float32 numpy (bf16, fp16, fp32, fp8, int8, uint8)."""

    def __init__(self, path):
        import mmap
        self.header, self.start = read_header(path)
        self.meta = self.header.pop("__metadata__", {}) or {}
        self.keys = {_strip(k): k for k in self.header}
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self._tables = {}

    def has(self, key):
        return key in self.keys

    def raw(self, key):
        import numpy as np
        h = self.header[self.keys[key]]
        a, b = h["data_offsets"]
        buf = memoryview(self.mm)[self.start + a:self.start + b]
        dt, shape = h["dtype"], h["shape"]
        if dt == "BF16":
            u = np.frombuffer(buf, np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape)
        if dt in ("F16", "F32", "F64"):
            return np.frombuffer(buf, {"F16": np.float16, "F32": np.float32, "F64": np.float64}[dt]).astype(np.float32).reshape(shape)
        if dt in ("I8", "U8"):
            return np.frombuffer(buf, np.int8 if dt == "I8" else np.uint8).reshape(shape)
        if dt.startswith("F8"):
            if dt not in self._tables:
                self._tables[dt] = _fp8_table(dt)
            return self._tables[dt][np.frombuffer(buf, np.uint8)].reshape(shape)
        raise ValueError(f"{key}: numbers stored as {dt} can't be read")

    def weight(self, base, suffix="weight"):
        """A layer's weight in full numbers, its stored scale applied (ComfyUI int8: weight_scale per row or one
        number; fp8_scaled: scale_weight / weight_scale)."""
        import numpy as np
        key = f"{base}.{suffix}"
        if not self.has(key):
            raise KeyError(key)
        w = self.raw(key)
        dt = self.header[self.keys[key]]["dtype"]
        if dt in ("I8", "U8") or dt.startswith("F8"):
            sc = next((s for s in (f"{base}.weight_scale", f"{base}.scale_weight") if self.has(s)), None)
            if sc is None and dt in ("I8", "U8"):
                raise ValueError(f"{key} is 8-bit with no scale stored next to it")
            if sc is not None:
                s = self.raw(sc).astype(np.float32)
                if s.ndim == 1 and s.size == w.shape[0]:
                    s = s[:, None]
                w = w.astype(np.float32) * s
        return np.ascontiguousarray(w, dtype=np.float32)

    def close(self):
        self.mm.close()
        self.f.close()


# ------------------------------------------------------------------------------------------ the conversion (fast engine's Python)
def convert(src, ref, out, say=print, *, rd=None, info=None, source_fn=None, what="Klein"):
    """Write the 4-bit copy of `src` into `out`, laid out as the ready-made copy `ref` (both folders). Other models'
    converters (qwen21_ckpt.py) pass their own reader, file info and layer-name map."""
    import mlx.core as mx
    import numpy as np
    ref, out = Path(ref), Path(out)
    rd = rd or Reader(src)
    info = info or detect({**rd.header})
    source_of = source_fn or globals()["source_of"]
    if not info:
        raise ValueError("this isn't a FLUX.2 Klein picture model")
    idx = json.loads((ref / "transformer" / "model.safetensors.index.json").read_text())
    by_file = {}
    for k, fn in idx["weight_map"].items():
        by_file.setdefault(fn, []).append(k)
    # the ready-made copy's tensors: shapes and how each is stored
    ref_shapes = {}
    for fn in by_file:
        h, _ = read_header(ref / "transformer" / fn)
        meta = h.pop("__metadata__", {}) or {}
        by_file[fn] = (by_file[fn], meta)
        for k, v in h.items():
            ref_shapes[k] = (v["dtype"], v["shape"])
    names = sorted({k.rsplit(".", 1)[0] for k in ref_shapes})
    part = out.with_name(out.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    (part / "transformer").mkdir(parents=True)
    done, total, started = 0, len(names), time.time()
    cache = {}  # a fused q/k/v, kept for its three parts
    made = {}
    for fn, (keys, meta) in by_file.items():
        arrays = {}
        for name in sorted({k.rsplit(".", 1)[0] for k in keys}):
            src_name, suffix, how = source_of(name, info["fmt"])
            if isinstance(how, int):
                if src_name not in cache:
                    cache.clear()
                    cache[src_name] = rd.weight(src_name, suffix)
                full = cache[src_name]
                n3 = full.shape[0] // 3
                w = full[how * n3:(how + 1) * n3]
            else:
                w = rd.weight(src_name, suffix)
                if how == "swap":  # BFL's (shift, scale) -> (scale, shift)
                    h2 = w.shape[0] // 2
                    w = np.concatenate([w[h2:], w[:h2]], 0)
            if rd.has(f"{src_name}.bias") and info["fmt"] == "bfl":
                raise ValueError(f"{src_name} has a bias, which the fast engine's Klein doesn't: this file can't be used")
            wq_key = f"{name}.weight"
            dt, shape = ref_shapes[wq_key]
            if f"{name}.scales" in ref_shapes:  # a 4-bit layer: shrunk the same way
                _, sshape = ref_shapes[f"{name}.scales"]
                group = w.shape[1] // sshape[1]
                bits = shape[1] * 32 // w.shape[1]
                if group <= 0 or bits not in (2, 3, 4, 6, 8) or w.shape[0] != shape[0]:
                    raise ValueError(f"{src_name} is {w.shape[0]}×{w.shape[1]}; the fast engine's {what} needs "
                                     f"{shape[0]}×{sshape[1] * max(group, 1)}: this file is for another model size")
                q, s, b = mx.quantize(mx.array(w).astype(mx.bfloat16), group_size=group, bits=bits)
                if list(q.shape) != list(shape) or list(s.shape) != list(sshape):
                    raise ValueError(f"{src_name} doesn't fit the fast engine's {name} ({list(q.shape)} vs {shape})")
                arrays[wq_key], arrays[f"{name}.scales"], arrays[f"{name}.biases"] = q, s, b
            else:
                if list(w.shape) != list(shape):
                    raise ValueError(f"{src_name} is {list(w.shape)}; the fast engine's {name} is {shape}: this file "
                                     "is for another model size")
                arrays[wq_key] = mx.array(w).astype(mx.bfloat16)
            mx.eval(*[arrays[k] for k in arrays if k.startswith(name + ".")])
            made[name] = True
            done += 1
            if done % 8 == 0 or done == total:
                say({"type": "progress", "done": done, "total": total, "seconds": round(time.time() - started)})
        missing = [k for k in keys if k not in arrays]
        if missing:
            raise ValueError(f"{len(missing)} layers weren't made (e.g. {missing[0]})")
        mx.save_safetensors(str(part / "transformer" / fn), arrays, metadata={k: str(v) for k, v in meta.items()})
        del arrays
        mx.clear_cache()
    rd.close()
    shutil.copyfile(ref / "transformer" / "model.safetensors.index.json", part / "transformer" / "model.safetensors.index.json")
    for item in ref.iterdir():  # the text reader, picture decoder and tokenizer: the ready-made copy's (linked)
        if item.name in ("transformer", ".protoart-done") or item.name.startswith("."):
            continue
        os.symlink(item.resolve(), part / item.name)
    (part / ".protoart-done").write_text(json.dumps({"source": str(src), "reference": str(ref), **info}))
    shutil.rmtree(out, ignore_errors=True)
    part.rename(out)
    return {"layers": done, **info}


def main():
    if sys.argv[1] == "convert":
        def say(m):
            print(json.dumps(m), flush=True)
        try:
            r = convert(sys.argv[2], sys.argv[3], sys.argv[4], say)
            say({"type": "done", **r})
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            say({"type": "error", "msg": str(e)})


if __name__ == "__main__":
    main()
