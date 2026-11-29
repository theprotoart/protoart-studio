"""ControlNet on MLX: diffusers' ControlNetModel (SD 1.5 / SDXL, full, mid or small) and ControlNetUnionModel
(Xinsir Union ProMax: one SDXL model for every map type), read from diffusers-named weights.

Written from diffusers' published ControlNetModel / ControlNetUnionModel (Apache-2.0): the UNet's own down and middle
blocks (shared with unet.UNet), a small conditioning encoder for the map, and 1×1 output convs whose results are
added to the UNet's skip connections and middle block (`UNet(..., control=)`).
"""
import math

import mlx.core as mx

from .ops import silu
from .unet import UNet


class ControlNet(UNet):
    def __init__(self, weights, cfg, bits=None, group_size=64, attn_mb=0):
        """weights: {diffusers name: mx.array}; cfg: the UNet's config (a ControlNet has the UNet's down blocks)."""
        union = "task_embedding" in weights
        if union:  # nn.MultiheadAttention keeps q, k and v in one matrix: split so they're ordinary linears
            for k in [k for k in weights if k.endswith(".attn.in_proj_weight") or k.endswith(".attn.in_proj_bias")]:
                base, part = k.rsplit(".in_proj_", 1)
                for n, v in zip("qkv", mx.split(weights.pop(k), 3, axis=0)):
                    weights[f"{base}.{n}.{part}"] = v
            self.task = weights.pop("task_embedding").astype(mx.float32)
        super().__init__(weights, cfg, bits=bits, group_size=group_size, attn_mb=attn_mb)
        self.union = union
        self.n_cond = 0
        while f"controlnet_cond_embedding.blocks.{self.n_cond}.weight" in self.w:
            self.n_cond += 1

    def _cond(self, img):
        """The map (B, H, W, 3), values 0..1 -> features at the latent size (ControlNetConditioningEmbedding)."""
        h = silu(self._conv(img.astype(self.dtype), "controlnet_cond_embedding.conv_in"))
        for i in range(self.n_cond):
            h = silu(self._conv(h, f"controlnet_cond_embedding.blocks.{i}", stride=2 if i % 2 else 1))
        return self._conv(h, "controlnet_cond_embedding.conv_out")

    def _mha_over_batch(self, x, name, heads=8):
        """torch.nn.MultiheadAttention with batch_first=False, as Union ProMax calls it on (batch, tokens, ch): it
        attends across the batch (for CFG, the unconditional and conditional rows) at each token. Kept as it is."""
        xt = x.transpose(1, 0, 2)  # (tokens, batch, ch): torch's (N, L, E)
        n, length, c = xt.shape
        q, k, v = (self._lin(xt, f"{name}.{p}").reshape(n, length, heads, -1).transpose(0, 2, 1, 3) for p in "qkv")
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(c // heads))
        o = self._lin(o.transpose(0, 2, 1, 3).reshape(n, length, c), f"{name}.out_proj")
        return o.transpose(1, 0, 2)

    def _union_fuse(self, h, c, mode):
        """ControlNetUnionModel's fusion for one map: a tiny transformer over the map's and the latent's mean
        features (+ the map type's task embedding) gives a per-channel shift; the map's features + it are added."""
        feat = c.astype(mx.float32).mean(axis=(1, 2)) + self.task[mode]
        seq = mx.stack([feat, h.astype(mx.float32).mean(axis=(1, 2))], axis=1).astype(self.dtype)
        i = 0
        while f"transformer_layes.{i}.ln_1.weight" in self.w:
            t = f"transformer_layes.{i}"
            seq = seq + self._mha_over_batch(self._ln(seq, t + ".ln_1"), t + ".attn")
            y = self._lin(self._ln(seq, t + ".ln_2"), t + ".mlp.c_fc")
            seq = seq + self._lin(y * mx.sigmoid(1.702 * y), t + ".mlp.c_proj")
            i += 1
        alpha = self._lin(seq[:, 0], "spatial_ch_projs")
        return h + (c + alpha[:, None, None, :])

    def __call__(self, x, t, added=None, cond=None, scale=1.0, mode=None):
        """-> (down residuals, middle residual), already × scale. cond: the map (B, H, W, 3) at the picture's size,
        0..1; mode: the Union control mode (0 openpose, 1 depth, 2 soft edges, 3 canny / lines, … 6 tile)."""
        x = x.astype(self.dtype)
        b = x.shape[0]
        temb = self._temb(t, added, b)
        if self.union:
            n_types = self.task.shape[0]
            onehot = mx.zeros((b, n_types), dtype=mx.float32)
            onehot = onehot + (mx.arange(n_types) == int(mode))[None].astype(mx.float32)
            dim = self.cfg.get("addition_time_embed_dim", 256)
            half = dim // 2
            freqs = mx.exp(-math.log(10000) * mx.arange(half, dtype=mx.float32) / half)
            args = onehot.reshape(-1, 1) * freqs[None]
            ce = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1).reshape(b, -1).astype(self.dtype)
            temb = temb + self._lin(silu(self._lin(ce, "control_add_embedding.linear_1")), "control_add_embedding.linear_2")
        h = self._conv(x, "conv_in")
        c = self._cond(cond)
        h = self._union_fuse(h, c, int(mode)) if self.union else h + c
        h, skips = self._down(h, temb)
        h = self._mid(h, temb)
        downs = [self._conv(s, f"controlnet_down_blocks.{k}") * scale for k, s in enumerate(skips)]
        return downs, self._conv(h, "controlnet_mid_block") * scale
