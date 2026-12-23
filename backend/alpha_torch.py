"""✂️ AlphaAnything's alpha branch in PyTorch, for Protoart Studio PC: see-through cut-outs (glass, hair, smoke) from
FLUX.2 Klein 9B on the NVIDIA card. The same steps as alpha_mlx.py (the Mac's), written from AlphaAnything's own
PyTorch modules (Wang et al., Apache-2.0: github.com/WLuLi/AlphaAnything; alphaanything/modules/alpha_decoder.py,
models/flux2_klein/vae.py, modules/alpha_math.py), walking diffusers' FLUX.2 VAE decoder (AutoencoderKLFlux2) block by
block while the branch reads each block's features (one way: the colours never change). Channels first (N, C, H, W).
"""
import math

import torch
import torch.nn.functional as F

from alpha_mlx import EXTRACTION_PREFIX, group_count  # noqa: F401  (shared constants; alpha_mlx imports MLX lazily)


def ea_alpha(score):
    """Endpoint-Aware score -> alpha: sin²(π/2 · clamp((score + 1) / 2, 0, 1))."""
    u = ((score.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    s = torch.sin(u * (math.pi / 2.0))
    return s * s


class AlphaBranch:
    def __init__(self, weights, config, device="cpu"):
        cfg = dict((config or {}).get("vae_alpha_adapter") or {})
        self.heads = int(cfg.get("attention_heads", 8))
        rank = int(cfg.get("injection_rank", 64))
        self.inj_scale = float(cfg.get("injection_alpha", rank)) / rank
        w = {}
        for k, v in weights.items():
            k = k[len("alpha_decoder."):] if k.startswith("alpha_decoder.") else k
            if v.ndim == 5:  # Conv3d (out, in, 1, kh, kw) on one frame = Conv2d (out, in, kh, kw)
                v = v[:, :, 0]
            w[k] = v.float().to(device)
        self.w = w

    def _conv(self, x, p, bias=True):
        k = self.w[p + ".weight"]
        return F.conv2d(x, k, self.w.get(p + ".bias") if bias else None, padding=k.shape[-1] // 2)

    def _gn(self, x, p, eps=1e-5):
        return F.group_norm(x.float(), group_count(x.shape[1]), self.w[p + ".weight"], self.w[p + ".bias"], eps)

    def _res(self, x, p):
        r = self._conv(F.silu(self._gn(x, p + ".norm1")), p + ".conv1")
        return x + self._conv(F.silu(self._gn(r, p + ".norm2")), p + ".conv2")

    def _locon(self, rgb, p):
        return self._conv(self._conv(rgb, p + ".lora_A", bias=False), p + ".lora_B", bias=False) * self.inj_scale

    def _inject(self, a, rgb, stage, i, count):
        gate = self.w[stage + ".injection_gate"].reshape(())
        return a + self._locon(rgb.float(), f"{stage}.injections.{i}") * (gate / math.sqrt(count))

    def _cross(self, a, rgb, p):
        n, c, h, wd = a.shape
        hd = c // self.heads
        q = self._conv(self._gn(a, p + ".alpha_norm"), p + ".to_q")
        nr = self._gn(rgb.float(), p + ".rgb_norm")
        k, v = self._conv(nr, p + ".to_k"), self._conv(nr, p + ".to_v")
        tok = lambda t: t.reshape(n, self.heads, hd, h * wd).transpose(2, 3)  # noqa: E731  (n, heads, tokens, hd)
        o = F.scaled_dot_product_attention(tok(q), tok(k), tok(v))
        o = o.transpose(2, 3).reshape(n, c, h, wd)
        return a + self._conv(o, p + ".to_out")

    def _count(self, prefix):
        i = 0
        while f"{prefix}.injections.{i}.lora_A.weight" in self.w:
            i += 1
        return i

    def init(self, rgb):
        x = self._conv(rgb.float(), "alpha_init.proj")
        return self._conv(F.silu(self._gn(x, "alpha_init.norm")), "alpha_init.spatial")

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
        if tuple(a.shape[-2:]) != tuple(size):
            a = F.interpolate(a, size=tuple(size), mode="nearest-exact")
        return self._conv(a, p)

    def score(self, a):
        p = "ea_score_head"
        a = self._conv(a, p + ".input")
        for i in range(2):
            a = self._res(a, f"{p}.blocks.{i}")
        return self._conv(a, p + ".output")


@torch.no_grad()
def decode_rgba(vae, latents, branch):
    """FLUX.2 latents as diffusers' VAE decodes them (B, 32, h, w: after the batch-norm denormalize and unpatchify) ->
    (rgb (B, 3, H, W) in [-1, 1], alpha (B, 1, H, W) in [0, 1])."""
    dt = next(vae.parameters()).dtype
    x = latents.to(dt)
    if getattr(vae, "post_quant_conv", None) is not None:
        x = vae.post_quant_conv(x)
    dec = vae.decoder
    x = dec.conv_in(x)
    a = branch.init(x)
    mid = dec.mid_block
    x = mid.resnets[0](x, None)
    a = branch.mid_inject(a, x, 0)
    for i, (att, res) in enumerate(zip(list(mid.attentions or []), mid.resnets[1:]), start=1):
        if att is not None:
            x = att(x)
        x = res(x, None)
        a = branch.mid_inject(a, x, i)
    a = branch.mid_finish(a, x)
    for s, up in enumerate(dec.up_blocks):
        a = branch.stage_begin(s, a)
        for i, res in enumerate(up.resnets):
            x = res(x, None)
            a = branch.stage_inject(s, a, x, i)
        a = branch.stage_finish(s, a)
        for ups in up.upsamplers or []:
            x = ups(x)
        a = branch.stage_upsample(s, a, x.shape[-2:])
    x = dec.conv_act(dec.conv_norm_out(x))
    rgb = dec.conv_out(x)
    return rgb.float().clamp(-1.0, 1.0), ea_alpha(branch.score(a))
