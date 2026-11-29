"""CLIP text encoder on MLX, read from Hugging Face transformers names (text_model.*, text_projection.weight).
SDXL uses two: CLIP-L (quick_gelu) and OpenCLIP bigG (gelu, with a projection for the pooled vector)."""
import math

import mlx.core as mx

from .ops import Weights, gelu


def quick_gelu(x):
    return x * mx.sigmoid(1.702 * x)


class CLIPText(Weights):
    def __init__(self, weights, cfg, bits=None):
        super().__init__(weights, bits=bits)
        self.heads = int(cfg["num_attention_heads"])
        self.layers = int(cfg["num_hidden_layers"])
        self.act = quick_gelu if cfg.get("hidden_act", "quick_gelu") == "quick_gelu" else gelu

    def _attn(self, x, name, mask):
        b, n, c = x.shape
        hd = c // self.heads
        q, k, v = (self._lin(x, f"{name}.{p}_proj").reshape(b, n, self.heads, hd).transpose(0, 2, 1, 3)
                   for p in ("q", "k", "v"))
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(hd), mask=mask)
        return self._lin(o.transpose(0, 2, 1, 3).reshape(b, n, c), f"{name}.out_proj")

    def __call__(self, ids, eos=None):
        """ids: (B, 77) int. -> (hidden states after each layer [list], pooled projected vector or None).
        eos: the end token's id (pooled from its first place; embeddings' extra tokens have higher ids than it)."""
        b, n = ids.shape
        tm = "text_model"
        x = self.w[f"{tm}.embeddings.token_embedding.weight"][ids] + self.w[f"{tm}.embeddings.position_embedding.weight"][:n]
        mask = mx.triu(mx.full((n, n), -1e4 if self.dtype == mx.float16 else -1e9, dtype=self.dtype), k=1)
        outs = []
        for i in range(self.layers):
            p = f"{tm}.encoder.layers.{i}"
            x = x + self._attn(self._ln(x, p + ".layer_norm1"), p + ".self_attn", mask)
            y = self._lin(self.act(self._lin(self._ln(x, p + ".layer_norm2"), p + ".mlp.fc1")), p + ".mlp.fc2")
            x = x + y
            outs.append(x)
        pooled = None
        if "text_projection.weight" in self.w:
            last = self._ln(x, f"{tm}.final_layer_norm")
            eos = mx.argmax((ids == eos).astype(mx.int32), axis=-1) if eos is not None else mx.argmax(ids, axis=-1)
            pooled = self._lin(last[mx.arange(b), eos], "text_projection", bias=False)
        return outs, pooled
