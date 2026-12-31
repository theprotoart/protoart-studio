"""🧩 Single-file MOSS-Image checkpoints (Civitai's "MOSS Image" checkpoints, ComfyUI's format), e.g. a full finetune
shipped as one fp8 file. Reading only: no MLX here, so the app can tell what a file is and the worker
(moss_worker.convert, in MOSS-Image's own Python) can turn it into the app's MOSS-Image format layer by layer.

ComfyUI's MOSS-Image keeps the original layer names (video_embedder, text_embedder, time_embedding, layers.N.proj.q/
k/v/o, proj.ffn_up_gate, proj.ffn_down, …): the same names moss-image-mlx reads. What differs:
- a prefix ("model.diffusion_model." or "diffusion_model."),
- fp8 weights with a scale ("<layer>.scale_weight", or "<layer>.weight_scale" in ComfyUI's newer quantized files),
- q/k/v fused into one "proj.qkv" in repacked files.
Only the picture model (the "transformer") is in such a file: MOSS-Image's own prompt reader and picture decoder are
used with it.
"""
import json
import struct
from pathlib import Path

import numpy as np

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.")
SKIP_SUFFIXES = (".scale_weight", ".weight_scale", ".scale_input", ".input_scale", ".comfy_quant",
                 ".comfy_attention.config")  # (ComfyUI's notes: how a layer is stored, which attention to use)
SKIP_KEYS = ("scaled_fp8", "rope.bands")


def is_moss_keys(keys):
    """A MOSS-Image picture model: its shared modulation and fused feed-forward (ComfyUI's own test, any prefix)."""
    keys = list(keys)
    return any(k.endswith("shared_block_modulation.weight") for k in keys) and \
        any(k.endswith("layers.0.proj.ffn_up_gate.weight") for k in keys)


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100_000_000:
            raise ValueError("not a .safetensors file")
        head = json.loads(f.read(n))
    meta = head.pop("__metadata__", {}) or {}
    return head, meta, 8 + n


def _f8_table(exp_bits, man_bits, bias, fn):
    """Every float8 byte as float32 (E4M3FN: no infinities, 0x7F/0xFF NaN; E5M2: IEEE-like)."""
    out = np.zeros(256, np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> man_bits) & ((1 << exp_bits) - 1)
        m = b & ((1 << man_bits) - 1)
        if fn and e == (1 << exp_bits) - 1 and m == (1 << man_bits) - 1:
            out[b] = np.nan
        elif not fn and e == (1 << exp_bits) - 1:
            out[b] = np.nan if m else s * np.inf
        elif e == 0:
            out[b] = s * (m / (1 << man_bits)) * 2.0 ** (1 - bias)
        else:
            out[b] = s * (1 + m / (1 << man_bits)) * 2.0 ** (e - bias)
    return out


F8_E4M3 = _f8_table(4, 3, 7, fn=True)
F8_E5M2 = _f8_table(5, 2, 15, fn=False)


def decode(raw, dtype, shape):
    """bytes of one tensor -> float32 numpy array."""
    if dtype == "F8_E4M3":
        a = F8_E4M3[np.frombuffer(raw, np.uint8)]
    elif dtype == "F8_E5M2":
        a = F8_E5M2[np.frombuffer(raw, np.uint8)]
    elif dtype == "BF16":
        a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dtype == "F16":
        a = np.frombuffer(raw, np.float16).astype(np.float32)
    elif dtype == "F32":
        a = np.frombuffer(raw, np.float32).copy()
    elif dtype == "I8":  # (INT8 checkpoints: times their per-row scale in weight())
        a = np.frombuffer(raw, np.int8).astype(np.float32)
    else:
        raise ValueError(f"this checkpoint stores weights as {dtype}, which Protoart Studio can't read yet "
                         "(it reads fp8, int8, bf16, fp16 and fp32 checkpoints)")
    return a.reshape(shape) if shape else a.reshape(())


class Reader:
    """One tensor at a time (a memory map: the 5 GB file is never read whole). `path` may also be a folder of
    .safetensors parts (the official MOSS-Image-Base `transformer/` folder, in the reference layer names)."""

    def __init__(self, path):
        self.path = Path(path)
        files = sorted(self.path.glob("*.safetensors")) if self.path.is_dir() else [self.path]
        if not files:
            raise ValueError(f"no .safetensors files in {self.path}")
        self.head, self.meta, self._where = {}, {}, {}
        for f in files:
            head, meta, start = read_header(f)
            mm = np.memmap(f, np.uint8, mode="r")
            self.meta.update(meta)
            for k, v in head.items():
                self.head[k] = v
                self._where[k] = (mm, start)
        self.start = 0

    def raw(self, key):
        t = self.head[key]
        mm, start = self._where[key]
        a, b = t["data_offsets"]
        return bytes(mm[start + a:start + b]), t["dtype"], t["shape"]

    def tensor(self, key):
        return decode(*self.raw(key))

    def keys(self):
        return list(self.head)


def _strip(key):
    for p in PREFIXES:
        if key.startswith(p):
            return key[len(p):]
    return key


def plan(keys):
    """-> {moss-image-mlx name: (file key, scale key or None, part)}: part is None, or 0/1/2 to take q/k/v out of
    a fused proj.qkv. Keys that aren't the picture model's (a bundled text encoder or VAE, ComfyUI's markers) are
    left out; the converted model is checked against the full list of layers afterwards."""
    keys = list(keys)
    have = set(keys)
    mp = next((p for p in PREFIXES if any(k.startswith(p + "shared_block_modulation") for k in keys)), "")
    out = {}
    for k in keys:
        if not k.startswith(mp) or k.endswith(SKIP_SUFFIXES) or k in SKIP_KEYS:
            continue
        name = k[len(mp):]
        if name in SKIP_KEYS or name.split(".")[0] in ("text_encoders", "vae", "first_stage_model", "conditioner", "cond_stage_model"):
            continue
        name = name.replace("time_embedding.2.", "time_embedding.1.")  # (moss-image-mlx's sanitize)
        scale = None
        if name.endswith(".weight"):
            base = k[:-len(".weight")]
            scale = next((s for s in (base + ".scale_weight", base + ".weight_scale") if s in have), None)
        if ".proj.qkv." in name:
            for i, part in enumerate(("q", "k", "v")):
                out[name.replace(".proj.qkv.", f".proj.{part}.")] = (k, scale, i)
        else:
            out[name] = (k, scale, None)
    return out


def hadamard(n):
    """ConvRot's normalised regular Hadamard matrix (n a power of 4: Kronecker powers of a 4 × 4 regular Hadamard;
    symmetric and orthogonal, so it undoes itself). As comfy-kitchen builds it (Apache-2.0)."""
    if n < 4 or n & (n - 1) or round(np.log(n) / np.log(4)) != np.log(n) / np.log(4):
        raise ValueError(f"a ConvRot group of {n} isn't a power of 4")
    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], np.float32)
    h = h4
    while h.shape[0] < n:
        h = np.kron(h, h4)
    return h / np.float32(np.sqrt(n))


def quant_note(reader, file_key):
    """ComfyUI's note on how one layer is stored ("<layer>.comfy_quant": JSON bytes), or {}."""
    k = file_key[:-len(".weight")] + ".comfy_quant" if file_key.endswith(".weight") else None
    if not k or k not in reader.head:
        return {}
    try:
        return json.loads(reader.raw(k)[0].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {}


def weight(reader, file_key, scale_key, part):
    """One layer's weights as float32: fp8 or int8 times its scale (a number, or one per output row), a ConvRot
    rotation undone, q/k/v split."""
    a = reader.tensor(file_key)
    if scale_key is not None:
        s = reader.tensor(scale_key).astype(np.float32)
        if s.size == 1:
            a = a * float(s.reshape(-1)[0])
        elif s.ndim >= 1 and s.shape[0] == a.shape[0]:
            a = a * s.reshape((a.shape[0],) + (1,) * (a.ndim - 1))
        else:
            raise ValueError(f"{file_key}: a scale of shape {list(s.shape)} isn't one this app can read yet")
    note = quant_note(reader, file_key) if reader.head[file_key]["dtype"] == "I8" else {}
    if note.get("convrot"):  # (ComfyUI INT8 ConvRot: stored as W·H in groups along the inputs; H·H = 1)
        g = int(note.get("convrot_groupsize") or 256)
        out, inp = a.shape
        if inp % g:
            raise ValueError(f"{file_key}: {inp} inputs don't split into ConvRot groups of {g}")
        a = (a.reshape(out, inp // g, g) @ hadamard(g)).reshape(out, inp)
    if part is not None:
        n = a.shape[0] // 3
        a = a[part * n:(part + 1) * n]
    if not np.isfinite(a).all():
        raise ValueError(f"{file_key} has broken numbers (NaN or infinite) in it: the file may be damaged")
    return a


def config_from(reader, names):
    """The picture model's size, from its layers (as ComfyUI works it out)."""
    pl = plan(reader.keys())
    shape = lambda n: reader.head[pl[n][0]]["shape"]  # noqa: E731
    dim = shape("shared_block_modulation.weight")[0] // 6
    ffn = shape("layers.0.proj.ffn_up_gate.weight")[0] // 2
    layers = len({n.split(".")[1] for n in names if n.startswith("layers.")})
    return {"dim": dim, "ffn_dim": ffn, "num_heads": dim // 128, "num_layers": layers,
            "text_dim": shape("text_embedder.proj.weight")[1], "latent_channels": shape("video_embedder.weight")[1]}


def turbo_name(name):
    return "turbo" in (name or "").lower()
