"""SD 1.5 / SDXL UNet on MLX (Apple's own array library for Apple chips), read from diffusers-named weights.

A plain functional version: the weights stay a dict of MLX arrays (loaded lazily, memory-mapped, like DiffusionBee's
engine), activations are NHWC, attention uses MLX's fused scaled_dot_product_attention (Metal FlashAttention-style),
and the prompt's cross-attention keys/values are worked out once per picture (see `prepare`).
Written from the published diffusers UNet2DConditionModel architecture (Apache-2.0); no DiffusionBee code.
LoRAs and 8-bit layers: see ops.py.
"""
import math

import mlx.core as mx

from .ops import Weights, gelu as nn_gelu, silu as nn_silu


class UNet(Weights):
    def __init__(self, weights, cfg, bits=None, group_size=64, attn_mb=0):
        """weights: {diffusers name: mx.array (torch layout)}; cfg: the diffusers unet config.json dict.
        bits=8 keeps the big linear layers compressed (unpacked on the GPU as they're used)."""
        super().__init__(weights, bits=bits, group_size=group_size)
        self.cfg = cfg
        self.attn_mb = attn_mb
        heads = cfg.get("attention_head_dim", 8)
        nb = len(cfg["block_out_channels"])
        self.heads = list(heads) if isinstance(heads, (list, tuple)) else [heads] * nb
        # (diffusers' attention_head_dim is the number of heads for SD 1.5 / SDXL)
        self.linear_proj = bool(cfg.get("use_linear_projection"))
        tl = cfg.get("transformer_layers_per_block", 1)
        self.tlayers = list(tl) if isinstance(tl, (list, tuple)) else [tl] * nb
        self.kv = {}
        self.ip_kv = {}  # 🖼 image prompt: cross-attention layer -> (key, value, scale) from the picture's tokens
        self.freeu = None  # {"b1", "b2", "s1", "s2"}: FreeU (Si et al. 2023), as diffusers' enable_freeu

    # ---------- building blocks ----------
    def _resnet(self, x, temb, name):
        h = self._conv(nn_silu(self._gn(x, name + ".norm1")), name + ".conv1")
        h = h + self._lin(nn_silu(temb), name + ".time_emb_proj")[:, None, None, :]
        h = self._conv(nn_silu(self._gn(h, name + ".norm2")), name + ".conv2")
        if name + ".conv_shortcut.weight" in self.w:
            x = self._conv(x, name + ".conv_shortcut")
        return x + h

    def _attn(self, x, name, heads, ctx=None):
        b, n, c = x.shape
        q = self._lin(x, name + ".to_q", bias=False).reshape(b, n, heads, -1).transpose(0, 2, 1, 3)
        if ctx is None:
            k = self._lin(x, name + ".to_k", bias=False).reshape(b, n, heads, -1).transpose(0, 2, 1, 3)
            v = self._lin(x, name + ".to_v", bias=False).reshape(b, n, heads, -1).transpose(0, 2, 1, 3)
        else:
            k, v = self.kv[name]
        o = self._sdpa(q, k, v)
        for ik, iv, s in (self.ip_kv.get(name, ()) if ctx is not None else ()):
            # 🖼 IP-Adapter: + scale × attention over each image prompt's tokens, in order (IPAdapterAttnProcessor)
            o = o + s * self._sdpa(q, ik, iv)
        o = o.transpose(0, 2, 1, 3).reshape(b, n, c)
        return self._lin(o, name + ".to_out.0")

    def _sdpa(self, q, k, v):
        """Attention in query chunks small enough that the score table stays under `attn_mb` (like attention
        slicing in PyTorch: on 8 GB Macs the full table for a big picture pushes the GPU into swap)."""
        scale = 1.0 / math.sqrt(q.shape[-1])
        b, h, n, _d = q.shape
        per_row = b * h * k.shape[2] * 2 * 3  # scores + softmax + a spare, fp16
        chunk = max(256, int(self.attn_mb * 1e6 // per_row))
        if not self.attn_mb or chunk >= n:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
        outs = []
        for i in range(0, n, chunk):
            o = mx.fast.scaled_dot_product_attention(q[:, :, i:i + chunk], k, v, scale=scale)
            mx.eval(o)  # finish (and free) this chunk's table before the next
            outs.append(o)
        return mx.concatenate(outs, axis=2)

    def _transformer(self, x, name, heads, layers):
        b, h, w, c = x.shape
        res = x
        x = self._gn(x, name + ".norm", eps=1e-6)
        if self.linear_proj:
            x = self._lin(x.reshape(b, h * w, c), name + ".proj_in")
        else:
            x = self._conv(x, name + ".proj_in").reshape(b, h * w, c)
        for i in range(layers):
            t = f"{name}.transformer_blocks.{i}"
            x = x + self._attn(self._ln(x, t + ".norm1"), t + ".attn1", heads)
            x = x + self._attn(self._ln(x, t + ".norm2"), t + ".attn2", heads, ctx=True)
            y = self._lin(self._ln(x, t + ".norm3"), t + ".ff.net.0.proj")
            a, gate = mx.split(y, 2, axis=-1)
            x = x + self._lin(a * nn_gelu(gate), t + ".ff.net.2")
        if self.linear_proj:
            x = self._lin(x, name + ".proj_out").reshape(b, h, w, c)
        else:
            x = self._conv(x.reshape(b, h, w, c), name + ".proj_out")
        return x + res

    # ---------- per picture ----------
    def prepare(self, ctx):
        """Work out every cross-attention key/value from the prompt once (DiffusionBee's 'fixed' part)."""
        self.kv = {}
        ctx = ctx.astype(self.dtype)
        b = ctx.shape[0]
        for k in self.w:
            if k.endswith(".attn2.to_k.weight"):
                name = k[: -len(".to_k.weight")]
                heads = self._heads_for(name)
                hd = self.w[name + ".to_k.weight"].shape[0] // heads  # (placeholder keeps dim 0)
                kk = self._lin(ctx, name + ".to_k", bias=False).reshape(b, -1, heads, hd).transpose(0, 2, 1, 3)
                vv = self._lin(ctx, name + ".to_v", bias=False).reshape(b, -1, heads, hd).transpose(0, 2, 1, 3)
                self.kv[name] = (kk, vv)
        mx.eval([t for p in self.kv.values() for t in p])

    def set_ip(self, ipa, tokens=None, scales=None):
        """🖼 ipa: mlx_sd.ip_adapter.IPAdapter; tokens: (B, T, cross) in the prompt's batch order; scales: {layer: s}.
        Several at once (the style picture, then 👤 the face): set_ip([(ipa, tokens, scales), …])."""
        from .ip_adapter import attn2_names
        names = attn2_names(self.w)
        self.ip_kv = {}
        for ipa_, tokens_, scales_ in (ipa if isinstance(ipa, list) else [(ipa, tokens, scales)]):
            lw = ipa_.layer_weights(names)
            tk = tokens_.astype(self.dtype)
            b = tk.shape[0]
            for name in names:
                s = float(scales_.get(name, 0.0))
                if not s:
                    continue
                heads = self._heads_for(name)
                hd = self.w[name + ".to_k.weight"].shape[0] // heads
                kn, vn = lw[name]
                k = ipa_._lin(tk, kn, bias=False).reshape(b, -1, heads, hd).transpose(0, 2, 1, 3)
                v = ipa_._lin(tk, vn, bias=False).reshape(b, -1, heads, hd).transpose(0, 2, 1, 3)
                self.ip_kv.setdefault(name, []).append((k, v, s))
        mx.eval([t for p in self.ip_kv.values() for x in p for t in x[:2]])

    def clear_ip(self):
        self.ip_kv = {}

    def _heads_for(self, name):
        if name.startswith("mid_block"):
            return self.heads[-1]
        part = name.split(".")
        i = int(part[1])
        if part[0] == "down_blocks":
            return self.heads[i]
        return list(reversed(self.heads))[i]

    def _layers_for(self, kind, i):
        return self.tlayers[i] if kind == "down" else list(reversed(self.tlayers))[i]

    def time_embedding(self, t):
        dim = self.cfg["block_out_channels"][0]
        half = dim // 2
        freqs = mx.exp(-math.log(10000) * mx.arange(half, dtype=mx.float32) / half)
        args = mx.array(t, dtype=mx.float32).reshape(-1, 1) * freqs[None]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)  # flip_sin_to_cos
        return emb.astype(self.dtype)

    def _temb(self, t, added, b):
        """The step's embedding: the timestep, plus SDXL's pooled prompt and size (added = (text_embeds, time_ids))."""
        te = self.time_embedding(t)
        if te.shape[0] != b:
            te = mx.broadcast_to(te, (b, te.shape[1]))
        temb = self._lin(nn_silu(self._lin(te, "time_embedding.linear_1")), "time_embedding.linear_2")
        if added is not None:  # SDXL: pooled text + size/crop conditioning
            text_embeds, time_ids = added
            tid = self._time_ids_embedding(time_ids)
            aug = mx.concatenate([text_embeds.astype(self.dtype), tid], axis=-1)
            temb = temb + self._lin(nn_silu(self._lin(aug, "add_embedding.linear_1")), "add_embedding.linear_2")
        return temb

    def _tlayers_at(self, name):
        """How many transformer layers a block has, from its weights (a ControlNet can have fewer than the UNet)."""
        n = 0
        while f"{name}.transformer_blocks.{n}.norm1.weight" in self.w:
            n += 1
        return n

    def _down(self, h, temb):
        """conv_in's output -> (h, the skip connections in diffusers' down_block_res_samples order)."""
        skips = [h]
        for i in range(len(self.cfg["block_out_channels"])):
            n = f"down_blocks.{i}"
            j = 0
            while f"{n}.resnets.{j}.conv1.weight" in self.w:
                h = self._resnet(h, temb, f"{n}.resnets.{j}")
                if f"{n}.attentions.{j}.proj_in.weight" in self.w:
                    h = self._transformer(h, f"{n}.attentions.{j}", self.heads[i], self._tlayers_at(f"{n}.attentions.{j}"))
                skips.append(h)
                j += 1
            if f"{n}.downsamplers.0.conv.weight" in self.w:
                h = self._conv(h, f"{n}.downsamplers.0.conv", stride=2)
                skips.append(h)
        return h, skips

    def _mid(self, h, temb):
        h = self._resnet(h, temb, "mid_block.resnets.0")
        if "mid_block.attentions.0.proj_in.weight" in self.w:  # (small ControlNets have a plain middle block)
            h = self._transformer(h, "mid_block.attentions.0", self.heads[-1], self._tlayers_at("mid_block.attentions.0"))
        return self._resnet(h, temb, "mid_block.resnets.1")

    def __call__(self, x, t, added=None, control=None):
        """x: (B, H, W, C) latents NHWC; t: timestep (scalar or (B,)); added: SDXL (text_embeds, time_ids);
        control: a ControlNet's (down residuals, middle residual), added as diffusers' UNet does."""
        x = x.astype(self.dtype)
        temb = self._temb(t, added, x.shape[0])
        h, skips = self._down(self._conv(x, "conv_in"), temb)
        h = self._mid(h, temb)
        if control is not None:
            downs, mid = control
            skips = [s + c.astype(s.dtype) for s, c in zip(skips, downs)]
            h = h + mid.astype(h.dtype)
        nb = len(self.cfg["block_out_channels"])
        for i in range(nb):
            n = f"up_blocks.{i}"
            j = 0
            while f"{n}.resnets.{j}.conv1.weight" in self.w:
                skip = skips.pop()
                if self.freeu and i < 2:  # FreeU on the two lowest-resolution up blocks
                    h, skip = self._freeu(h, skip, i)
                h = mx.concatenate([h, skip], axis=-1)
                h = self._resnet(h, temb, f"{n}.resnets.{j}")
                if f"{n}.attentions.{j}.proj_in.weight" in self.w:
                    h = self._transformer(h, f"{n}.attentions.{j}", self._heads_for(f"{n}.x"), self._layers_for("up", i))
                j += 1
            if f"{n}.upsamplers.0.conv.weight" in self.w:
                bb, hh, ww, cc = h.shape
                h = mx.broadcast_to(h[:, :, None, :, None, :], (bb, hh, 2, ww, 2, cc)).reshape(bb, hh * 2, ww * 2, cc)
                h = self._conv(h, f"{n}.upsamplers.0.conv")
        h = self._conv(nn_silu(self._gn(h, "conv_norm_out")), "conv_out")
        return h

    def _freeu(self, h, skip, i):
        """diffusers' apply_freeu: boost half the backbone channels (b) and damp the skip's lowest frequencies (s)."""
        import numpy as np
        b, s = self.freeu["b1" if i == 0 else "b2"], self.freeu["s1" if i == 0 else "s2"]
        half = h.shape[-1] // 2
        h = mx.concatenate([h[..., :half] * b, h[..., half:]], axis=-1)
        _, hh, ww, _ = skip.shape
        m = np.ones((hh, ww), np.float32)  # fourier_filter(threshold=1): the centre 2x2 of the shifted spectrum
        m[hh // 2 - 1:hh // 2 + 1, ww // 2 - 1:ww // 2 + 1] = s
        m = mx.array(np.fft.ifftshift(m))[None, :, :, None]  # (the same place without shifting the spectrum)
        f = mx.fft.fft2(skip.astype(mx.float32), axes=(1, 2)) * m
        skip = mx.real(mx.fft.ifft2(f, axes=(1, 2))).astype(skip.dtype)
        return h, skip

    def _time_ids_embedding(self, time_ids):
        dim = self.cfg.get("addition_time_embed_dim", 256)
        half = dim // 2
        freqs = mx.exp(-math.log(10000) * mx.arange(half, dtype=mx.float32) / half)
        b = time_ids.shape[0]
        args = time_ids.astype(mx.float32).reshape(-1, 1) * freqs[None]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
        return emb.reshape(b, -1).astype(self.dtype)

