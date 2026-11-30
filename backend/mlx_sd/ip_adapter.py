"""🖼 Image prompt (IP-Adapter, h94/IP-Adapter: basic, Plus and Plus Face; SD 1.5 and SDXL) on MLX.

Written from diffusers' ImageProjection / IPAdapterPlusImageProjection / IPAdapterAttnProcessor2_0 (Apache-2.0)
and reads the adapter files as h94 publishes them ("image_proj.*", "ip_adapter.<n>.to_k_ip / to_v_ip").

The picture's CLIP embeddings are made in the app (PyTorch, once per picture: engine._ip_embeds); here they become
image tokens, and every cross-attention layer of the UNet adds   scale × attention(q, to_k_ip(tokens), to_v_ip(tokens))
to its attention over the prompt (unet.UNet.set_ip).
"""
import math

import mlx.core as mx

from .ops import Weights


def attn2_names(unet_weights):
    """The UNet's cross-attention layers in diffusers' attn_processors order (down blocks, up blocks, then the middle
    block; within one, attentions then transformer blocks): the n-th one reads the file's ip_adapter.<2n+1>."""
    names = [k[: -len(".to_k.weight")] for k in unet_weights if k.endswith(".attn2.to_k.weight")]

    def key(n):
        p = n.split(".")
        part = {"down_blocks": 0, "up_blocks": 1, "mid_block": 2}[p[0]]
        nums = [int(x) for x in p if x.isdigit()]
        return (part, *nums)
    return sorted(names, key=key)


def layer_scales(names, scale, take=None, family="sdxl"):
    """How much of the picture each layer takes: all of them, or (SDXL, as InstantStyle does) only the style layer
    (up_blocks.0.attentions.1) or only the layout layer (down_blocks.2.attentions.1). The same as engine.ip_scale."""
    out = {}
    for n in names:
        if family == "sdxl" and take == "style":
            out[n] = scale if n.startswith("up_blocks.0.attentions.1.") else 0.0
        elif family == "sdxl" and take == "layout":
            out[n] = scale if n.startswith("down_blocks.2.attentions.1.") else 0.0
        else:
            out[n] = scale
    return out


class IPAdapter(Weights):
    def __init__(self, weights, bits=None):
        super().__init__(weights, bits=bits)
        self.plus = "image_proj.latents" in self.w

    def tokens(self, embeds):
        """embeds: (B, 1024) image embeddings (basic) or (B, 257, 1280) the encoder's second-to-last hidden states
        (Plus / Plus Face) -> (B, T, cross_attention_dim)."""
        x = embeds.astype(self.dtype)
        if not self.plus:  # ImageProjection: one linear layer makes 4 tokens, then a LayerNorm
            b = x.shape[0]
            y = self._lin(x.reshape(b, -1), "image_proj.proj")
            return self._ln(y.reshape(b, 4, -1), "image_proj.norm")
        # IPAdapterPlusImageProjection (the Resampler): learned queries read the picture's features
        lat = self.w["image_proj.latents"].astype(self.dtype)
        lat = mx.broadcast_to(lat, (x.shape[0],) + lat.shape[1:])
        x = self._lin(x, "image_proj.proj_in")
        i = 0
        while f"image_proj.layers.{i}.0.to_q.weight" in self.w:
            p = f"image_proj.layers.{i}"
            feats = self._ln(x, p + ".0.norm1")
            q_in = self._ln(lat, p + ".0.norm2")
            kv_in = mx.concatenate([feats, q_in], axis=1)
            heads = self.w[p + ".0.to_q.weight"].shape[0] // 64
            b, n, _ = q_in.shape
            q = self._lin(q_in, p + ".0.to_q", bias=False).reshape(b, n, heads, 64).transpose(0, 2, 1, 3)
            k, v = mx.split(self._lin(kv_in, p + ".0.to_kv", bias=False), 2, axis=-1)
            k = k.reshape(b, -1, heads, 64).transpose(0, 2, 1, 3)
            v = v.reshape(b, -1, heads, 64).transpose(0, 2, 1, 3)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(64))
            lat = self._lin(o.transpose(0, 2, 1, 3).reshape(b, n, -1), p + ".0.to_out", bias=False) + lat
            y = self._lin(self._ln(lat, p + ".1.0"), p + ".1.1", bias=False)
            y = 0.5 * y * (1.0 + mx.erf(y / math.sqrt(2.0)))  # (exact GELU, as nn.GELU)
            lat = self._lin(y, p + ".1.3", bias=False) + lat
            i += 1
        return self._ln(self._lin(lat, "image_proj.proj_out"), "image_proj.norm_out")

    def layer_weights(self, names):
        """{cross-attention layer: (to_k_ip name, to_v_ip name)} in this file."""
        out = {}
        for n, name in enumerate(names):
            kid = 2 * n + 1
            if f"ip_adapter.{kid}.to_k_ip.weight" in self.w:
                out[name] = (f"ip_adapter.{kid}.to_k_ip", f"ip_adapter.{kid}.to_v_ip")
        if len(out) != len(names):
            raise ValueError(f"this image prompt file has {len(out)} of the model's {len(names)} attention layers "
                             "(it's made for another kind of model)")
        return out
