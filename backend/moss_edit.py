"""✏️ MOSS-Image edits: your picture (and up to three more) as references for an edit LoRA, run inside the MOSS worker
(moss-image-mlx, which only makes pictures from words, gains what it needs here, without changing its files).

How the references go in (the "Moss-Image-Edit" layout, for chinoll's edit LoRA; read from ComfyUI's MOSS-Image
model and Text Encode MOSS-Image Edit node for the shapes only, written here for MLX):
  1. each picture is encoded by FLUX.2's VAE encoder (MOSS-Image's own; OpenMOSS-Team/MOSS-Image-SFT, Apache-2.0),
     the mean taken, packed 2×2 into the 128 channels the picture model reads, and normalised with the VAE's batch-norm
     statistics: the exact inverse of how moss-image-mlx unpacks a result before its decoder;
  2. the references' tokens go through every block once, at timestep 0 and seeing only each other, and each block's
     keys (normed and rotated) and values are kept;
  3. at every step, every block's image and text tokens attend to those keys and values as well as to themselves.
     Reference i sits at RoPE position (r = i + 1, t = 0, rows and columns centred), the start of the text; the image
     and text keep their usual positions.
The text encoder doesn't see the pictures in this layout, so the instruction says what to change ("Make the jacket
red", "Dress the person in image 1 in the outfit from image 2").
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REFS = []          # the current request's reference latents (mx arrays (1, 128, h, w)); empty: plain text to image
_KV = {}           # id(model) -> (refs key, [(k, v) per block])
_PLAIN_CALL = None
PROBE = {}         # 🔍 one attention check per request (printed to the log by the worker)


# --- numpy helpers (tested without MLX) ----------------------------------------------------------------------------
def pack(z_nhwc):
    """VAE latent (1, 2h, 2w, 32) NHWC -> packed (1, 128, h, w): the inverse of moss-image-mlx's decode_packed
    unpacking z.reshape(b, c // 4, 2, 2, h, w).transpose(0, 4, 2, 5, 3, 1).reshape(b, 2h, 2w, c // 4)."""
    b, hh, ww, c = z_nhwc.shape
    h, w = hh // 2, ww // 2
    return z_nhwc.reshape(b, h, 2, w, 2, c).transpose(0, 5, 2, 4, 1, 3).reshape(b, 4 * c, h, w)


def unpack(z):
    """(1, 128, h, w) -> (1, 2h, 2w, 32): moss-image-mlx's own unpacking (for the test of pack)."""
    b, c, h, w = z.shape
    return z.reshape(b, c // 4, 2, 2, h, w).transpose(0, 4, 2, 5, 3, 1).reshape(b, 2 * h, 2 * w, c // 4)


def ref_coords(shapes):
    """(N, 4) RoPE coordinates (r, t, h, w) of the references' tokens, row by row: reference i at r = i + 1, t = 0."""
    out = []
    for i, (h, w) in enumerate(shapes):
        hh, ww = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        c = np.zeros((h * w, 4), np.float32)
        c[:, 0] = i + 1
        c[:, 2] = hh.reshape(-1) - np.float32((h - 1) / 2)
        c[:, 3] = ww.reshape(-1) - np.float32((w - 1) / 2)
        out.append(c)
    return np.concatenate(out, 0)


def phases(coords, head_dim, base):
    """sin, cos (N, head_dim) as moss-image-mlx's rope_table builds them (four axes, head_dim / 8 bands each)."""
    bands_n = head_dim // 8
    exponent = np.arange(bands_n, dtype=np.float32) / np.float32(bands_n)
    bands = (np.float32(1) / (np.float32(base) ** exponent)).astype(np.float32)
    phase = coords[..., None] * bands
    n = phase.shape[0]
    s, c = np.sin(phase).reshape(n, -1), np.cos(phase).reshape(n, -1)
    return np.concatenate([s, s], -1), np.concatenate([c, c], -1)


def ref_size(w, h, edge=512):
    """A reference's size: its long edge `edge` (never bigger than it was), both sides multiples of 16, not cropped."""
    k = min(1.0, edge / max(w, h))
    return max(16, int(round(w * k / 16)) * 16), max(16, int(round(h * k / 16)) * 16)


# --- the VAE encoder (MLX) ------------------------------------------------------------------------------------------
def _encoder_classes():
    import mlx.core as mx
    import mlx.nn as nn
    from moss_image_mlx.vae import Attention, ResnetBlock, conv3_strips, group_apply, group_norm, group_stats

    class Down(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=0)

        def __call__(self, x):  # diffusers' Downsample2D(padding=0): pad right and bottom by 1, then stride 2
            return self.conv(mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)]))

    class DownBlock(nn.Module):
        def __init__(self, cin, cout, layers, groups, down):
            super().__init__()
            self.resnets = [ResnetBlock(cin if i == 0 else cout, cout, groups) for i in range(layers)]
            if down:
                self.downsamplers = [Down(cout)]

        def __call__(self, x):
            for r in self.resnets:
                x = r(x)
            if "downsamplers" in self:
                x = self.downsamplers[0](x)
                mx.eval(x)
            return x

    class Mid(nn.Module):
        def __init__(self, ch, groups):
            super().__init__()
            self.resnets = [ResnetBlock(ch, ch, groups), ResnetBlock(ch, ch, groups)]
            self.attentions = [Attention(ch, groups)]

        def __call__(self, x):
            return self.resnets[1](self.attentions[0](self.resnets[0](x)))

    class Encoder(nn.Module):
        def __init__(self, latent, widths, layers, groups):
            super().__init__()
            self.conv_in = nn.Conv2d(3, widths[0], 3, padding=1)
            self.down_blocks = [DownBlock(widths[max(i - 1, 0)], widths[i], layers, groups, i < len(widths) - 1)
                                for i in range(len(widths))]
            self.mid_block = Mid(widths[-1], groups)
            self.conv_norm_out = group_norm(groups, widths[-1])
            self.conv_out = nn.Conv2d(widths[-1], 2 * latent, 3, padding=1)

        def __call__(self, x):
            h = conv3_strips(self.conv_in, x)
            for b in self.down_blocks:
                h = b(h)
            h = self.mid_block(h)
            stats = group_stats(self.conv_norm_out, h)
            return conv3_strips(self.conv_out, h, pre=lambda t: nn.silu(group_apply(self.conv_norm_out, t, stats)))

    class VAEEncoder(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            latent = cfg["latent_channels"]
            self.latent = latent
            self.encoder = Encoder(latent, cfg["block_out_channels"], cfg["layers_per_block"], cfg["norm_num_groups"])
            self.use_quant = cfg.get("use_quant_conv", True)
            if self.use_quant:
                self.quant_conv = nn.Conv2d(2 * latent, 2 * latent, 1)
            self.bn_eps = cfg.get("batch_norm_eps", 1e-4)
            self.running_mean = mx.zeros((4 * latent,))
            self.running_var = mx.ones((4 * latent,))

        def encode_packed(self, image):
            """image (1, H, W, 3) in [-1, 1], H and W multiples of 16 -> normalised packed latent (1, 128, H/16, W/16)."""
            m = self.encoder(image.astype(mx.float32))
            if self.use_quant:
                m = self.quant_conv(m)
            z = m[..., :self.latent]  # the mean (no sampling)
            b, hh, ww, c = z.shape
            z = z.reshape(b, hh // 2, 2, ww // 2, 2, c).transpose(0, 5, 2, 4, 1, 3).reshape(b, 4 * c, hh // 2, ww // 2)
            return (z - self.running_mean[None, :, None, None]) / mx.sqrt(self.running_var + self.bn_eps)[None, :, None, None]

    return VAEEncoder


def load_encoder(vae_dir):
    """FLUX.2's VAE encoder from a diffusers-layout vae/ folder (config.json + *.safetensors with encoder.* keys)."""
    import mlx.core as mx
    vae_dir = Path(vae_dir)
    cfg = json.loads((vae_dir / "config.json").read_text())
    enc = _encoder_classes()(cfg)
    weights = {}
    for f in sorted(vae_dir.glob("*.safetensors")):
        for key, value in mx.load(str(f)).items():
            if key.startswith("bn."):
                if key.endswith(("running_mean", "running_var")):
                    weights[key[3:]] = value.astype(mx.float32)
                continue
            if not key.startswith(("encoder.", "quant_conv.")):
                continue
            if value.ndim == 4:  # conv OIHW -> OHWI
                value = value.transpose(0, 2, 3, 1)
            weights[key] = value.astype(mx.float32)
    if not any(k.startswith("encoder.") for k in weights):
        raise ValueError(f"no VAE encoder in {vae_dir}")
    from mlx.utils import tree_flatten
    missing = sorted(k for k, _ in tree_flatten(enc.parameters()) if k not in weights)
    if missing:  # (a part left at its starting values would give a wrong picture, not an error)
        raise ValueError(f"VAE encoder in {vae_dir} is missing {len(missing)} weights, e.g. {missing[:3]}")
    enc.load_weights([(k, v) for k, v in weights.items() if k in dict(tree_flatten(enc.parameters()))], strict=True)
    mx.eval(enc.parameters())
    return enc


def encode_refs(vae_dir, paths, edge=512, first_size=None):
    """The reference pictures as packed, normalised latents (list of mx arrays (1, 128, h, w)). first_size (w, h): the
    picture being edited at exactly the size drawn (chinoll's LoRA was trained with source and target the same size;
    a smaller reference zooms the scene out, or the edit fails: the result kept only the style, Jan 2027)."""
    import mlx.core as mx
    from PIL import Image
    enc = load_encoder(vae_dir)
    out = []
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        w, h = (int(first_size[0]), int(first_size[1])) if (i == 0 and first_size) else ref_size(*im.size, edge=edge)
        x = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 127.5 - 1.0
        z = enc.encode_packed(mx.array(x[None]))
        mx.eval(z)
        out.append(z)
    del enc
    mx.clear_cache()
    return out


# --- the picture model with references (MLX) ------------------------------------------------------------------------
def _block(layer, x, rope, mod, extra=None, keep=False):
    """One block as moss-image-mlx runs it (the non-"precise" path), with the references' keys and values (`extra`)
    joined to its own; keep=True also returns its own keys (normed, rotated) and values."""
    import mlx.core as mx
    from moss_image_mlx.dit import _gated_add, _head_norm, _norm_modulate, rotate, situ
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (mod[:, i:i + 1] for i in range(6))
    p, heads = layer.proj, layer.heads
    y = _norm_modulate(x, layer.norm1.weight, scale_a, shift_a)
    q = _head_norm(layer.q_norm, p["q"](y), heads)
    k = _head_norm(layer.k_norm, p["k"](y), heads)
    v = p["v"](y)
    b, n, dim = q.shape
    hd = dim // heads
    sin, cos = rope
    q = rotate(q.reshape(b, n, heads, hd), sin, cos).transpose(0, 2, 1, 3)
    k = rotate(k.reshape(b, n, heads, hd), sin, cos).transpose(0, 2, 1, 3)
    v = v.reshape(b, n, heads, hd).transpose(0, 2, 1, 3)
    mine = (k, v) if keep else None
    if extra is not None:
        k = mx.concatenate([k, extra[0].astype(k.dtype)], axis=2)
        v = mx.concatenate([v, extra[1].astype(v.dtype)], axis=2)
        if PROBE.get("want"):  # 🔍 (log) how much of the picture's attention goes to your picture's tokens, 256 queries
            PROBE["want"] = False
            n_ref = extra[0].shape[2]
            qs = q[:, :, :256].astype(mx.float32)
            w = mx.softmax((qs @ k.astype(mx.float32).transpose(0, 1, 3, 2)) * hd ** -0.5, axis=-1)
            PROBE["share"] = float(mx.mean(mx.sum(w[..., -n_ref:], axis=-1)).item())
            PROBE["fair"] = n_ref / k.shape[2]
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5).transpose(0, 2, 1, 3).reshape(b, n, dim)
    x = _gated_add(x, p["o"](out), gate_a)
    y = _norm_modulate(x, layer.norm2.weight, scale_f, shift_f)
    hidden, gate = mx.split(p["ffn_up_gate"](y), 2, axis=-1)
    x = _gated_add(x, p["ffn_down"](situ(hidden, gate)), gate_f)
    return (x, mine) if keep else x


def ref_kv(model, refs):
    """Every block's keys and values for the references: their tokens through all blocks at timestep 0, seeing only
    each other (they never depend on the picture being drawn, so this runs once per request)."""
    import mlx.core as mx
    dtype = model.video_embedder.weight.dtype
    mod, _ = model.modulation(0.0)
    c = model.config["latent_channels"]
    x = mx.concatenate([model.video_embedder(r.reshape(1, c, -1).transpose(0, 2, 1).astype(dtype)) for r in refs], axis=1)
    hd = model.config["dim"] // model.config["num_heads"]
    s, co = phases(ref_coords([tuple(r.shape[-2:]) for r in refs]), hd, model.config["rope_base"])
    rope = (mx.array(s).astype(dtype)[None, :, None, :], mx.array(co).astype(dtype)[None, :, None, :])
    kv = []
    for layer in model.layers:
        x, mine = _block(layer, x, rope, mod, keep=True)
        mx.eval(x, *mine)
        kv.append(mine)
    return kv


def _call(self, latents, timestep, context, skip_layers=()):
    """MOSSImageTransformer.__call__ with the references (REFS) when there are any; otherwise the original."""
    if not REFS:
        return _PLAIN_CALL(self, latents, timestep, context, skip_layers)
    import mlx.core as mx
    key = tuple(id(r) for r in REFS)
    cached = _KV.get(id(self))
    if cached is None or cached[0] != key:
        _KV.clear()
        _KV[id(self)] = (key, ref_kv(self, REFS))
        PROBE.update(want=True, calls=0)
    PROBE["calls"] = PROBE.get("calls", 0) + 1
    kv = _KV[id(self)][1]
    b, c, height, width = latents.shape
    dtype = self.video_embedder.weight.dtype
    mod, head = self.modulation(timestep)
    video = self.video_embedder(latents.reshape(1, c, height * width).transpose(0, 2, 1).astype(dtype))
    sin, cos = self.rope(height, width, context.shape[1], dtype)
    n_img = height * width
    text = self.text_embedder(context, (sin[:, n_img:], cos[:, n_img:]), False)
    x = mx.concatenate([video, text], axis=1)
    skip = set(skip_layers or ())
    for index, layer in enumerate(self.layers):
        if index not in skip:
            x = _block(layer, x, (sin, cos), mod, extra=kv[index])
    x = self.final_norm_video(x[:, :n_img])
    x = x * (1 + head[:, 1:2]) + head[:, 0:1]
    x = self.final_linear_video(x)
    return x.transpose(0, 2, 1).reshape(1, c, height, width)


def install():
    """Patch moss-image-mlx's picture model once (it runs as before while REFS is empty)."""
    global _PLAIN_CALL
    from moss_image_mlx.dit import MOSSImageTransformer
    if _PLAIN_CALL is None:
        _PLAIN_CALL = MOSSImageTransformer.__call__
        MOSSImageTransformer.__call__ = _call


def clear():
    REFS.clear()
    _KV.clear()
