"""SD / SDXL autoencoder (AutoencoderKL) on MLX, read from diffusers names. Run in bfloat16 by default: SDXL's VAE
overflows half precision (the reason diffusers upcasts it to fp32), and bfloat16 has fp32's range at half the memory."""
import math

import mlx.core as mx

from .ops import Weights, silu

OLD_ATTN = {".query.": ".to_q.", ".key.": ".to_k.", ".value.": ".to_v.", ".proj_attn.": ".to_out.0."}


class VAE(Weights):
    def __init__(self, weights, cfg, dtype=mx.bfloat16):
        fixed = {}
        for k, v in weights.items():  # older diffusers files: query/key/value/proj_attn; LDM ones: 1x1 conv attention
            for a, b in OLD_ATTN.items():
                k = k.replace(a, b)
            if ".attentions." in k and v.ndim == 4 and k.endswith(".weight"):
                v = v[:, :, 0, 0]
            fixed[k] = v
        weights.clear()
        super().__init__(fixed, dtype=dtype)
        self.scale = float(cfg.get("scaling_factor") or 0.18215)
        self.shift = float(cfg.get("shift_factor") or 0.0)
        self.nb = len(cfg.get("block_out_channels") or (128, 256, 512, 512))
        self.layers = int(cfg.get("layers_per_block") or 2)

    def _res(self, x, name):
        h = self._conv(silu(self._gn(x, name + ".norm1", eps=1e-6)), name + ".conv1")
        h = self._conv(silu(self._gn(h, name + ".norm2", eps=1e-6)), name + ".conv2")
        if name + ".conv_shortcut.weight" in self.w:
            x = self._conv(x, name + ".conv_shortcut")
        return x + h

    def _attn(self, x, name):
        b, h, w, c = x.shape
        y = self._gn(x, name + ".group_norm", eps=1e-6).reshape(b, 1, h * w, c)
        q, k, v = (self._lin(y, f"{name}.to_{p}") for p in ("q", "k", "v"))
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(c))
        return x + self._lin(o, name + ".to_out.0").reshape(b, h, w, c)

    def _mid(self, x, side):
        x = self._res(x, f"{side}.mid_block.resnets.0")
        x = self._attn(x, f"{side}.mid_block.attentions.0")
        return self._res(x, f"{side}.mid_block.resnets.1")

    def decode(self, z):
        """z: (B, h, w, 4) latents -> (B, H, W, 3) in 0..1 (float32)."""
        x = (z.astype(mx.float32) / self.scale + self.shift).astype(self.dtype)
        if "post_quant_conv.weight" in self.w:
            x = self._conv(x, "post_quant_conv")
        x = self._conv(x, "decoder.conv_in")
        x = self._mid(x, "decoder")
        for i in range(self.nb):
            for j in range(self.layers + 1):
                x = self._res(x, f"decoder.up_blocks.{i}.resnets.{j}")
            if f"decoder.up_blocks.{i}.upsamplers.0.conv.weight" in self.w:
                b, h, w, c = x.shape
                x = mx.broadcast_to(x[:, :, None, :, None, :], (b, h, 2, w, 2, c)).reshape(b, h * 2, w * 2, c)
                x = self._conv(x, f"decoder.up_blocks.{i}.upsamplers.0.conv")
            mx.eval(x)  # finish each stage before the next (keeps the peak memory down)
        x = self._conv(silu(self._gn(x, "decoder.conv_norm_out", eps=1e-6)), "decoder.conv_out")
        return mx.clip(x.astype(mx.float32) / 2 + 0.5, 0, 1)

    def encode(self, img):
        """img: (B, H, W, 3) in -1..1 -> latent mean (B, h, w, 4), scaled for the UNet."""
        x = self._conv(img.astype(self.dtype), "encoder.conv_in")
        for i in range(self.nb):
            for j in range(self.layers):
                x = self._res(x, f"encoder.down_blocks.{i}.resnets.{j}")
            if f"encoder.down_blocks.{i}.downsamplers.0.conv.weight" in self.w:
                x = mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)])
                x = self._conv(x, f"encoder.down_blocks.{i}.downsamplers.0.conv", stride=2, padding=0)
            mx.eval(x)
        x = self._mid(x, "encoder")
        x = self._conv(silu(self._gn(x, "encoder.conv_norm_out", eps=1e-6)), "encoder.conv_out")
        if "quant_conv.weight" in self.w:
            x = self._conv(x, "quant_conv")
        mean = x[..., : x.shape[-1] // 2].astype(mx.float32)
        return (mean - self.shift) * self.scale
