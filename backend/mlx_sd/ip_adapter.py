"""🖼 Image prompt (IP-Adapter, h94/IP-Adapter: basic, Plus and Plus Face; SD 1.5 and SDXL) and 👤 Keep the face (h94's
FaceID Plus v2, SD 1.5) on MLX.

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


def attn_names(unet_weights):
    """Every attention layer (self- and cross-), in diffusers' attn_processors order: what FaceID's built-in LoRA
    (ip_adapter.<n>.to_q_lora …) is numbered by."""
    names = [k[: -len(".to_q.weight")] for k in unet_weights if k.endswith((".attn1.to_q.weight", ".attn2.to_q.weight"))]

    def key(n):
        p = n.split(".")
        part = {"down_blocks": 0, "up_blocks": 1, "mid_block": 2}[p[0]]
        nums = [int(x) for x in p if x.isdigit()]
        return (part, *nums, int(p[-1][-1]))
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
        # 👤 FaceID's own LoRA for the picture model's attention (kept as it is: it's added to the UNet, not run here)
        self.lora_raw = {k: weights.pop(k) for k in list(weights) if "_lora." in k}
        super().__init__(weights, bits=bits)
        self.faceid = "image_proj.perceiver_resampler.proj_in.weight" in self.w  # 👤 FaceID Plus (v2)
        self.plus = "image_proj.latents" in self.w

    def _resample(self, lat, x, p):
        """IPAdapterPlusImageProjectionBlock × depth: the queries (lat) read the picture's features (x)."""
        i = 0
        while f"{p}.layers.{i}.0.to_q.weight" in self.w:
            q_ = f"{p}.layers.{i}"
            feats = self._ln(x, q_ + ".0.norm1")
            q_in = self._ln(lat, q_ + ".0.norm2")
            kv_in = mx.concatenate([feats, q_in], axis=1)
            heads = self.w[q_ + ".0.to_q.weight"].shape[0] // 64
            b, n, _ = q_in.shape
            q = self._lin(q_in, q_ + ".0.to_q", bias=False).reshape(b, n, heads, 64).transpose(0, 2, 1, 3)
            k, v = mx.split(self._lin(kv_in, q_ + ".0.to_kv", bias=False), 2, axis=-1)
            k = k.reshape(b, -1, heads, 64).transpose(0, 2, 1, 3)
            v = v.reshape(b, -1, heads, 64).transpose(0, 2, 1, 3)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(64))
            lat = self._lin(o.transpose(0, 2, 1, 3).reshape(b, n, -1), q_ + ".0.to_out", bias=False) + lat
            y = self._lin(self._ln(lat, q_ + ".1.0"), q_ + ".1.1", bias=False)
            lat = self._lin(_gelu(y), q_ + ".1.3", bias=False) + lat
            i += 1
        return lat

    def tokens(self, embeds, clip=None):
        """embeds: (B, 1024) image embeddings (basic), (B, 257, 1280) the encoder's second-to-last hidden states (Plus /
        Plus Face), or (B, 512) the face identity (FaceID Plus v2, with clip = the face picture's hidden states)
        -> (B, T, cross_attention_dim)."""
        x = embeds.astype(self.dtype)
        b = x.shape[0]
        if self.faceid:  # IPAdapterFaceIDPlusImageProjection with Plus v2's shortcut
            y = self._lin(_gelu(self._lin(x.reshape(b, -1), "image_proj.proj.0")), "image_proj.proj.2")
            ide = self._ln(y.reshape(b, 4, -1), "image_proj.norm")
            p = "image_proj.perceiver_resampler"
            feats = self._lin(clip.astype(self.dtype).reshape(b, -1, clip.shape[-1]), p + ".proj_in")
            lat = self._resample(ide, feats, p)
            out = self._ln(self._lin(lat, p + ".proj_out"), p + ".norm_out")
            return ide + 1.0 * out
        if not self.plus:  # ImageProjection: one linear layer makes 4 tokens, then a LayerNorm
            y = self._lin(x.reshape(b, -1), "image_proj.proj")
            return self._ln(y.reshape(b, 4, -1), "image_proj.norm")
        # IPAdapterPlusImageProjection (the Resampler): learned queries read the picture's features
        lat = self.w["image_proj.latents"].astype(self.dtype)
        lat = mx.broadcast_to(lat, (b,) + lat.shape[1:])
        lat = self._resample(lat, self._lin(x, "image_proj.proj_in"), "image_proj")
        return self._ln(self._lin(lat, "image_proj.proj_out"), "image_proj.norm_out")

    def unet_loras(self, names):
        """FaceID's LoRA as {UNet module: [(down, up, 1.0)]} (diffusers loads it with load_lora_weights at weight 1, for
        every attention layer, whatever the face's strength). names: attn_names(unet.w)."""
        out = {}
        for kid, name in enumerate(names):
            for part, mod in (("to_q", "to_q"), ("to_k", "to_k"), ("to_v", "to_v"), ("to_out", "to_out.0")):
                d = self.lora_raw.get(f"ip_adapter.{kid}.{part}_lora.down.weight")
                u = self.lora_raw.get(f"ip_adapter.{kid}.{part}_lora.up.weight")
                if d is not None and u is not None:
                    out.setdefault(f"{name}.{mod}", []).append((d, u, 1.0))
        return out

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


def _gelu(y):
    return 0.5 * y * (1.0 + mx.erf(y / math.sqrt(2.0)))  # (exact GELU, as nn.GELU / diffusers' "gelu")
