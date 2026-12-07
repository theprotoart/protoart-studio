"""✂️ AlphaAnything's alpha branch on the Apple GPU (MLX): see-through cut-outs (glass, hair, smoke) from FLUX.2 Klein 9B.

AlphaAnything (Wang et al., Apache-2.0: github.com/WLuLi/AlphaAnything) teaches FLUX.2 Klein 9B with a LoRA to draw
the picked object alone, and adds a small "alpha branch" beside the FLUX.2 VAE's decoder: while the decoder turns the
latents into colours, block by block, the branch reads each block's features (one way: the colours never change) and
grows a matte at the same pace, ending in one score per pixel that maps to the alpha (sin² of the Endpoint-Aware
coordinate).

Written from alphaanything/modules/alpha_decoder.py, models/flux2_klein/vae.py and modules/alpha_math.py. The
decoder itself is mflux's (run block by block in row strips by its VAEBlockDecoder, as for every picture); this file
only adds the branch. Channels last (N, H, W, C) throughout. PyTorch's Conv3d with a (1, k, k) kernel on one frame
is a 2D convolution, and its GroupNorm on one frame is the 2D one, so the branch is 2D here.
"""
import json
import math

try:
    import mlx.core as mx
except ImportError:  # the app's own Python: nothing here runs there
    mx = None

EXTRACTION_PREFIX = "Extract the object described by the text, preserving fine details and transparency:"
REPO = "WLuLi/AlphaAnything"
I2RGBA = "flux2_klein_base_9b_i2rgba"
T2RGBA = "flux2_klein_base_9b_t2rgba"
LORA_FILE = "pytorch_lora_weights.safetensors"
ALPHA_FILE = "alpha_decoder.safetensors"
CONFIG_FILE = "adapter_config.json"


def group_count(c, most=32):
    for g in range(min(int(c), most), 0, -1):
        if c % g == 0:
            return g
    return 1


def lora_scale(adapter_config, file_metadata):
    """The LoRA weight that gives the configured alpha / rank, as AlphaAnything's loader does (the file's own PEFT
    metadata may hold another alpha, which mflux applies; this corrects for it)."""
    lc = (adapter_config or {}).get("lora") or {}
    rank, alpha = float(lc.get("rank", 64)), float(lc.get("alpha", 128))
    rs = bool(lc.get("use_rslora", False))
    target = alpha / (math.sqrt(rank) if rs else rank)
    loaded = 1.0  # no metadata: mflux applies the update at alpha = rank
    raw = (file_metadata or {}).get("lora_adapter_metadata")
    if raw:
        try:
            cfg = {k.rpartition(".")[2]: v for k, v in json.loads(raw).items()}
            r, a = float(cfg.get("r", rank)), float(cfg.get("lora_alpha", alpha))
            loaded = a / (math.sqrt(r) if cfg.get("use_rslora") else r)
        except (ValueError, TypeError, AttributeError):
            pass
    return target / loaded


def ea_alpha(score):
    """Endpoint-Aware score -> alpha: sin²(π/2 · clamp((score + 1) / 2, 0, 1))."""
    u = mx.clip((score.astype(mx.float32) + 1.0) * 0.5, 0.0, 1.0)
    s = mx.sin(u * (math.pi / 2.0))
    return s * s


class AlphaBranch:
    def __init__(self, weights, config):
        """weights: alpha_decoder.safetensors as loaded (PyTorch layout), config: adapter_config.json."""
        cfg = dict((config or {}).get("vae_alpha_adapter") or {})
        self.stages = [int(v) for v in cfg.get("stage_channels", [256, 256, 192, 128, 96])]
        self.heads = int(cfg.get("attention_heads", 8))
        rank = int(cfg.get("injection_rank", 64))
        self.inj_scale = float(cfg.get("injection_alpha", rank)) / rank
        w = {}
        for k, v in weights.items():
            k = k[len("alpha_decoder."):] if k.startswith("alpha_decoder.") else k
            if v.ndim == 5:  # Conv3d (out, in, 1, kh, kw) -> MLX conv2d (out, kh, kw, in)
                v = v[:, :, 0].transpose(0, 2, 3, 1)
            elif v.ndim == 4:  # Conv2d (out, in, kh, kw)
                v = v.transpose(0, 2, 3, 1)
            w[k] = v.astype(mx.float32)
        self.w = w

    # --- pieces
    def _conv(self, x, p, pad=None, bias=True):
        k = self.w[p + ".weight"]
        y = mx.conv2d(x, k, padding=(k.shape[1] // 2) if pad is None else pad)
        b = self.w.get(p + ".bias") if bias else None
        return y if b is None else y + b

    def _gn(self, x, p, eps=1e-5):
        n, h, wd, c = x.shape
        g = group_count(c)
        xf = x.astype(mx.float32).reshape(n, h, wd, g, c // g)
        mean = xf.mean(axis=(1, 2, 4), keepdims=True)
        var = ((xf - mean) ** 2).mean(axis=(1, 2, 4), keepdims=True)
        y = ((xf - mean) * mx.rsqrt(var + eps)).reshape(n, h, wd, c)
        return y * self.w[p + ".weight"] + self.w[p + ".bias"]

    @staticmethod
    def _silu(x):
        return x * mx.sigmoid(x)

    def _res(self, x, p):
        r = self._conv(self._silu(self._gn(x, p + ".norm1")), p + ".conv1")
        return x + self._conv(self._silu(self._gn(r, p + ".norm2")), p + ".conv2")

    def _locon(self, rgb, p):
        return self._conv(self._conv(rgb, p + ".lora_A", bias=False), p + ".lora_B", bias=False) * self.inj_scale

    def _inject(self, a, rgb, stage, i, count):
        gate = self.w[stage + ".injection_gate"].reshape(())
        return a + self._locon(rgb.astype(mx.float32), f"{stage}.injections.{i}") * (gate / math.sqrt(count))

    def _cross(self, a, rgb, p):
        n, h, wd, c = a.shape
        hd = c // self.heads
        q = self._conv(self._gn(a, p + ".alpha_norm"), p + ".to_q")
        nr = self._gn(rgb.astype(mx.float32), p + ".rgb_norm")
        k, v = self._conv(nr, p + ".to_k"), self._conv(nr, p + ".to_v")
        tok = lambda t: t.reshape(n, h * wd, self.heads, hd).transpose(0, 2, 1, 3)  # noqa: E731
        qt, kt, vt = tok(q), tok(k), tok(v)
        mx.eval(qt, kt, vt)
        # in slices of queries: all at once, a 1024 picture's 16,384 tokens asked Metal for one 8 GB buffer (its
        # limit is 4 GB) on an 8 GB Mac; each slice's scores stay under ~0.5 GB, the result is the same
        step = max(256, int(2 ** 27 // max(1, self.heads * kt.shape[2])))
        parts = []
        for i in range(0, qt.shape[2], step):
            part = mx.fast.scaled_dot_product_attention(qt[:, :, i:i + step], kt, vt, scale=1.0 / math.sqrt(hd))
            mx.eval(part)
            parts.append(part)
        o = mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0]
        o = o.transpose(0, 2, 1, 3).reshape(n, h, wd, c)
        return a + self._conv(o, p + ".to_out")

    def _count(self, prefix):
        i = 0
        while f"{prefix}.injections.{i}.lora_A.weight" in self.w:
            i += 1
        return i

    # --- the steps the decoder walks through (alphaanything/models/flux2_klein/vae.py:_decode_rgba)
    def init(self, rgb):
        p = "alpha_init"
        x = self._conv(rgb.astype(mx.float32), p + ".proj")
        return self._conv(self._silu(self._gn(x, p + ".norm")), p + ".spatial")

    def mid_inject(self, a, rgb, i):
        return self._inject(a, rgb, "mid_stage", i, self._count("mid_stage"))

    def mid_finish(self, a, rgb):
        a = self._res(a, "mid_stage.blocks.0")
        a = self._cross(a, rgb, "mid_stage.cross_attention")
        i = 1
        while f"mid_stage.blocks.{i}.conv1.weight" in self.w:
            a = self._res(a, f"mid_stage.blocks.{i}")
            i += 1
        return a

    def stage_begin(self, s, a):
        p = f"up_stages.{s}.transition"
        return self._conv(a, p) if p + ".weight" in self.w else a

    def stage_inject(self, s, a, rgb, i):
        return self._inject(a, rgb, f"up_stages.{s}", i, self._count(f"up_stages.{s}"))

    def stage_finish(self, s, a):
        i = 0
        while f"up_stages.{s}.blocks.{i}.conv1.weight" in self.w:
            a = self._res(a, f"up_stages.{s}.blocks.{i}")
            i += 1
        return a

    def stage_upsample(self, s, a, size):
        p = f"up_stages.{s}.upsample.conv"
        if p + ".weight" not in self.w:
            return a
        n, h, wd, c = a.shape
        if (h, wd) != tuple(size):  # nearest-exact to the decoder's new size (2× here)
            fy, fx = size[0] // h, size[1] // wd
            a = mx.broadcast_to(a[:, :, None, :, None, :], (n, h, fy, wd, fx, c)).reshape(n, h * fy, wd * fx, c)
        return self._conv(a, p)

    def score(self, a):
        p = "ea_score_head"
        a = self._conv(a, p + ".input")
        for i in range(2):
            a = self._res(a, f"{p}.blocks.{i}")
        return self._conv(a, p + ".output")


def decode_rgba(vae, packed, branch):
    """FLUX.2 latents (B, 128, h, w: the transformer's packed, normalized tokens) -> (rgb (B, H, W, 3) in [-1, 1],
    alpha (B, H, W, 1) in [0, 1]). mflux's decoder runs block by block in row strips; the branch reads each block."""
    from mlx import nn
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder as D
    latent = vae.unpack_packed_latents(packed)
    x = mx.transpose((latent / vae.scaling_factor) + vae.shift_factor, (0, 2, 3, 1))
    if getattr(vae, "post_quant_conv", None) is not None:
        x = vae.post_quant_conv(x.astype(vae.post_quant_conv.weight.dtype))
    dec = vae.decoder
    x = D._evaluated(nn.Conv2d.__call__(D._conv(dec.conv_in), x))
    a = branch.init(x)
    mid = dec.mid_block
    x = D._resnet(mid.resnets[0], x, True, True)
    a = branch.mid_inject(a, x, 0)
    for i, (att, res) in enumerate(zip(list(mid.attentions or []), mid.resnets[1:]), start=1):
        x = D._attention(att, x)
        x = D._resnet(res, x, True, True)
        a = branch.mid_inject(a, x, i)
    a = branch.mid_finish(a, x)
    mx.eval(a)
    for s, up in enumerate(dec.up_blocks):
        a = branch.stage_begin(s, a)
        for i, res in enumerate(up.resnets):
            x = D._resnet(res, x, True, True)
            a = branch.stage_inject(s, a, x, i)
        a = branch.stage_finish(s, a)
        for ups in up.upsamplers or []:
            x = D._upsample(ups, x, True)
        a = branch.stage_upsample(s, a, x.shape[1:3])
        mx.eval(a)
    conv_out = D._conv(dec.conv_out)
    rgb = D._map_rows(x, D._norm(dec.conv_norm_out),
                      lambda src, r0, r1, h: D._conv3x3_rows(conv_out, src, r0, r1, h), True, norm_fp32=True)
    alpha = ea_alpha(branch.score(a))
    return mx.clip(rgb.astype(mx.float32), -1.0, 1.0), alpha
