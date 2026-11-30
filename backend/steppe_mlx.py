"""🌾 Steppe 2× upscaler (TensorForger/Steppe-Flux.2, MIT) on the Apple GPU (MLX).

Steppe is a small generative model that doubles a picture in the FLUX.2 VAE's latent space: the picture is turned
into latents by the VAE (FLUX.2 Klein / FLUX 3 already have it in memory), Steppe makes latents twice the size in one
step, and the VAE turns them back into pixels. No second pass of the big model, no prompt.

Written from the reference PyTorch code (vendor/steppe/flux_transformer.py and sampling.py, MIT: plain window
transformer, shifted 8×8 window attention with relative position bias and QK-norm, adaLN-zero blocks, learned
source path, residual flow). check_steppe.py compares this port with that code on the Mac.

Everything here runs channels-last (N, H, W, C), as MLX's convolutions do.
"""
import json
import math

import numpy as np

try:
    import mlx.core as mx
except ImportError:  # the app's own Python (tests, check_steppe.py's PyTorch half): only the numpy helpers
    mx = None

LAT = 32
WINDOW = 8
FREQ = 256
SIGMA_SCALE, HFF_SCALE, GUIDANCE_SCALE = 1000.0, 1000.0, 500.0
REPO = "TensorForger/Steppe-Flux.2"
FILE = "steppe_flux_2_200M_1step.safetensors"
LITE = "steppe_flux_2_20M_1step.safetensors"
DEFAULTS = {"width": 768, "depth": 18, "head_dim": 64, "mlp_hidden": 3072, "condition_dim": 512,
            "source_encoder_width": 512, "source_encoder_blocks": 2}


def _groups(c, most=32):
    g = min(most, c)
    while c % g:
        g -= 1
    return g


def _silu(x):
    return x * mx.sigmoid(x)


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def bilinear2x(x):
    """F.interpolate(scale_factor=2, mode="bilinear", align_corners=False) on (N, H, W, C): each new sample is ¾ of
    its own source and ¼ of the neighbour on its side (the edge repeats)."""
    def up(a, axis):
        n = a.shape[axis]
        prev = mx.concatenate([mx.take(a, mx.array([0]), axis=axis), mx.take(a, mx.arange(0, n - 1), axis=axis)], axis=axis)
        nxt = mx.concatenate([mx.take(a, mx.arange(1, n), axis=axis), mx.take(a, mx.array([n - 1]), axis=axis)], axis=axis)
        even, odd = 0.75 * a + 0.25 * prev, 0.75 * a + 0.25 * nxt
        out = mx.stack([even, odd], axis=axis + 1)
        shape = list(a.shape)
        shape[axis] = 2 * n
        return out.reshape(shape)
    return up(up(x, 1), 2)


def pixel_shuffle2(x):
    """F.pixel_shuffle(·, 2) on (N, H, W, 4C): channel c*4 + i*2 + j goes to row 2h+i, column 2w+j."""
    n, h, w, c4 = x.shape
    c = c4 // 4
    return x.reshape(n, h, w, c, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(n, 2 * h, 2 * w, c)


def window_partition(t):
    n, h, w, d = t.shape
    r, c = h // WINDOW, w // WINDOW
    return t.reshape(n, r, WINDOW, c, WINDOW, d).transpose(0, 1, 3, 2, 4, 5).reshape(n, r * c, WINDOW * WINDOW, d)


def window_merge(t, h, w):
    n, _, _, d = t.shape
    r, c = h // WINDOW, w // WINDOW
    return t.reshape(n, r, c, WINDOW, WINDOW, d).transpose(0, 1, 3, 2, 4, 5).reshape(n, h, w, d)


def shift_mask(h, w, shift=WINDOW // 2):
    """Swin's mask for cyclically shifted windows (True = may attend): (windows, 64, 64)."""
    region = np.zeros((h, w), np.float32)
    label = 0
    for rs in (slice(0, -WINDOW), slice(-WINDOW, -shift), slice(-shift, None)):
        for cs in (slice(0, -WINDOW), slice(-WINDOW, -shift), slice(-shift, None)):
            region[rs, cs] = label
            label += 1
    r, c = h // WINDOW, w // WINDOW
    win = region.reshape(r, WINDOW, c, WINDOW).transpose(0, 2, 1, 3).reshape(r * c, WINDOW * WINDOW)
    return win[:, :, None] == win[:, None, :]


def relative_index():
    co = np.stack(np.meshgrid(np.arange(WINDOW), np.arange(WINDOW), indexing="ij")).reshape(2, -1)
    rel = co[:, :, None] - co[:, None, :] + WINDOW - 1
    return rel[0] * (2 * WINDOW - 1) + rel[1]


def sinusoidal(values, scale):
    half = FREQ // 2
    f = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half)
    a = values.astype(mx.float32)[:, None] * scale * f[None, :]
    return mx.concatenate([mx.sin(a), mx.cos(a)], axis=1)


class Steppe:
    def __init__(self, path, dtype=None):
        dtype = mx.float16 if dtype is None else dtype
        w, meta = mx.load(str(path), return_metadata=True)
        meta = meta or {}
        if meta.get("steppe.latent_space", "flux_2") != "flux_2":
            raise ValueError("this Steppe file is for another picture decoder (it needs the FLUX.2 one)")
        self.guided = meta.get("steppe.kind", "single_step") == "single_step"
        cfg = dict(DEFAULTS)
        cfg.update(json.loads(meta.get("steppe.model_config") or "{}"))
        self.cfg = cfg
        self.dtype = dtype
        # PyTorch convolutions are (out, in, kh, kw); MLX's are (out, kh, kw, in)
        self.w = {k: (v.transpose(0, 2, 3, 1) if v.ndim == 4 else v).astype(dtype if v.ndim > 1 or "bias" in k else mx.float32)
                  for k, v in w.items()}
        self.residual_std = mx.array(cfg.get("residual_std") or [1.0] * LAT, dtype=mx.float32)
        self.heads = cfg["width"] // cfg["head_dim"]
        self.rel = mx.array(relative_index())
        # the condition's RMS norm uses PyTorch's default epsilon for the weights' dtype (bfloat16 in the files)
        self.cond_eps = 2.0 ** -7

    # --- pieces
    def _lin(self, x, p, bias=True):
        y = x @ self.w[p + ".weight"].T
        return y + self.w[p + ".bias"].astype(y.dtype) if bias and (p + ".bias") in self.w else y

    def _conv(self, x, p, pad=1, groups=1):
        y = mx.conv2d(x, self.w[p + ".weight"], padding=pad, groups=groups)
        b = self.w.get(p + ".bias")
        return y if b is None else y + b.astype(y.dtype)

    def _gn(self, x, p, eps=1e-6):
        n, h, w, c = x.shape
        g = _groups(c)
        xf = x.astype(mx.float32).reshape(n, h, w, g, c // g)
        mean = xf.mean(axis=(1, 2, 4), keepdims=True)
        var = ((xf - mean) ** 2).mean(axis=(1, 2, 4), keepdims=True)
        y = ((xf - mean) * mx.rsqrt(var + eps)).reshape(n, h, w, c)
        y = y * self.w[p + ".weight"].astype(mx.float32) + self.w[p + ".bias"].astype(mx.float32)
        return y.astype(x.dtype)

    def _proj(self, emb, p):
        h = self._lin(emb.astype(self.dtype), p + ".0")
        return self._lin(_silu(h), p + ".2")

    def condition(self, sigma, hff, guidance):
        s = self._proj(sinusoidal(mx.array([sigma]), SIGMA_SCALE), "conditioning.sigma_projection")
        if hff is None:
            hf = self.w["conditioning.null_hff"].astype(s.dtype)[None]
        else:
            hf = self._proj(sinusoidal(mx.array([hff]), HFF_SCALE), "conditioning.hff_projection")
        c = s + hf
        if self.guided:
            c = c + self._proj(sinusoidal(mx.array([guidance - 1.0]), GUIDANCE_SCALE), "conditioning.guidance_projection")
        c = c.astype(mx.float32)
        c = c * mx.rsqrt((c * c).mean(axis=-1, keepdims=True) + self.cond_eps)
        return c.astype(self.dtype)

    def _resblock(self, x, p):
        h = self._conv(_silu(self._gn(x, p + ".norm_first")), p + ".conv_first")
        return x + self._conv(_silu(self._gn(h, p + ".norm_second")), p + ".conv_second")

    def _source(self, src):
        p = "source_encoder"
        f = self._conv(src, p + ".input_conv")
        for i in range(self.cfg["source_encoder_blocks"]):
            f = self._resblock(f, f"{p}.blocks.{i}")
        f = pixel_shuffle2(self._conv(_silu(self._gn(f, p + ".upsample_norm")), p + ".upsample"))
        return self._conv(f, p + ".output", pad=0)

    def _attention(self, t, p, shift, bias_shift):
        n, h, w, d = t.shape
        hd = self.cfg["head_dim"]
        if shift:
            t = mx.roll(t, (-shift, -shift), axis=(1, 2))
        win = window_partition(self._lin(t, p + ".qkv"))
        nw, wt = win.shape[1], win.shape[2]
        qkv = win.reshape(n * nw, wt, 3, self.heads, hd).transpose(2, 0, 3, 1, 4)
        q = mx.fast.rms_norm(qkv[0], self.w[p + ".query_norm.weight"].astype(qkv.dtype), 1e-6)
        k = mx.fast.rms_norm(qkv[1], self.w[p + ".key_norm.weight"].astype(qkv.dtype), 1e-6)
        bias = self.w[p + ".relative_bias"][:, self.rel].astype(q.dtype)[None]  # (1, heads, 64, 64)
        if shift:
            bias = mx.where(bias_shift[:, None], bias, mx.array(-float("inf"), dtype=q.dtype))  # (windows, heads, 64, 64)
            bias = mx.broadcast_to(bias[None], (n,) + bias.shape).reshape(n * nw, self.heads, wt, wt)
        o = mx.fast.scaled_dot_product_attention(q, k, qkv[2], scale=1.0 / math.sqrt(hd), mask=bias)
        o = o.transpose(0, 2, 1, 3).reshape(n, nw, wt, d)
        o = window_merge(self._lin(o, p + ".attention_output"), h, w)
        if shift:
            o = mx.roll(o, (shift, shift), axis=(1, 2))
        return o

    def _ff(self, t, p):
        hdn = self._lin(t, p + ".feed_forward_input")
        hdn = self._conv(hdn, p + ".feed_forward_conv", pad=1, groups=hdn.shape[-1])
        return self._lin(_gelu_tanh(hdn), p + ".feed_forward_output")

    @staticmethod
    def _ln(x, eps=1e-6):
        return mx.fast.layer_norm(x, None, None, eps)

    def velocity(self, noisy, src, cond):
        """noisy: (1, H, W, 32) at the new size, src: (1, H/2, W/2, 32) normalized source latents."""
        n, h, w, _ = noisy.shape
        x = mx.concatenate([noisy.astype(self.dtype), bilinear2x(src.astype(self.dtype))], axis=-1)
        t = self._conv(x, "input_conv") + self._source(src.astype(self.dtype))
        mask = mx.array(shift_mask(h, w))
        for i in range(self.cfg["depth"]):
            p = f"blocks.{i}"
            m = self._lin(_silu(cond), p + ".modulation.1")[:, None, None, :]
            sa, ca, ga, sf, cf, gf = mx.split(m, 6, axis=-1)
            shift = WINDOW // 2 if i % 2 == 1 else 0
            t = t + ga * self._attention(self._ln(t) * (1 + ca) + sa, p, shift, mask)
            t = t + gf * self._ff(self._ln(t) * (1 + cf) + sf, p)
            mx.eval(t)  # one block at a time: its temporaries are freed before the next (8 GB Macs)
        sh, sc = mx.split(self._lin(_silu(cond), "output_modulation.1")[:, None, None, :], 2, axis=-1)
        return self._lin(self._ln(t) * (1 + sc) + sh, "output")

    def upscale(self, src, seed=0, hff=0.9, guidance=1.0):
        """src: (1, h, w, 32) FLUX.2 latents, unpacked and batch-norm normalized (Flux2VAE.normalize_latents, channels
        last) -> (1, 2h, 2w, 32), the same space. One step (the released 1-step models)."""
        if not self.guided:
            raise ValueError("use a 1-step Steppe file (steppe_flux_2_*_1step)")
        _, h, w, c = src.shape
        mult = WINDOW // 2
        ph, pw = -h % mult, -w % mult
        x = src.astype(mx.float32)
        if ph or pw:  # repeat the last row / column up to the window grid (F.pad replicate)
            if ph:
                x = mx.concatenate([x, mx.repeat(x[:, -1:], ph, axis=1)], axis=1)
            if pw:
                x = mx.concatenate([x, mx.repeat(x[:, :, -1:], pw, axis=2)], axis=2)
        H, W = 2 * x.shape[1], 2 * x.shape[2]
        noise = mx.random.normal((1, H, W, c), key=mx.random.key(int(seed) % 2 ** 32))  # -1 (random) and big seeds too
        cond = self.condition(1.0, hff, guidance)
        v = self.velocity(noise, x, cond).astype(mx.float32)
        out = bilinear2x(x) + self.residual_std * (noise - v)
        return out[:, : 2 * h, : 2 * w]
