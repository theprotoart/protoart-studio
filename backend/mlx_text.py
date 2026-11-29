"""The prompt writer's small model (Qwen2.5 0.5B / 1.5B Instruct) on the Apple GPU with MLX, for ⇄ Convert, ✨ Enhance
(small model), edit rewrites and the region planner. The same weights, instructions and sampling as the PyTorch path
(postprocess/prompt_enhance.py), which stays as the fallback. Runs in the fast engine's worker (sdxl_mlx_worker.py).

Qwen2 as published (Apache-2.0): RMSNorm, grouped-query attention with q/k/v biases and RoPE (rotate-half, theta from
config), SwiGLU MLP, tied output embeddings. Word picking (`pick`) is plain numpy, so it's tested without MLX."""
import json
import math
import os

import numpy as np


def chatml(messages):
    """Qwen's chat format, as its tokenizer_config's template writes it (a system message first, then the turns)."""
    out = ""
    for m in messages:
        out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    return out + "<|im_start|>assistant\n"


def pick(logits, seen, rng, temperature=0.8, top_p=0.92, rep=1.1, banned=None, ngram=0, history=None):
    """One next word, the way transformers' generate(do_sample=True) picks it: repetition penalty on every id so far
    (prompt included), blocked ids, no repeated n-grams, temperature, then nucleus (top-p) sampling."""
    x = np.asarray(logits, dtype=np.float64).copy()
    if rep and rep != 1.0 and seen:
        ids = np.fromiter(seen, dtype=np.int64)
        ids = ids[ids < x.shape[0]]
        v = x[ids]
        x[ids] = np.where(v < 0, v * rep, v / rep)
    if banned is not None:
        x[banned] = -np.inf
    if ngram and history is not None and len(history) >= ngram:
        pre = tuple(history[-(ngram - 1):])
        for i in range(len(history) - ngram + 1):
            if tuple(history[i:i + ngram - 1]) == pre:
                x[history[i + ngram - 1]] = -np.inf
    x = x / max(temperature, 1e-5)
    x -= x.max()
    p = np.exp(x)
    p /= p.sum()
    order = np.argsort(-p)
    keep = np.cumsum(p[order]) - p[order] < top_p  # the smallest set reaching top_p (always the first)
    cand = order[keep]
    q = p[cand] / p[cand].sum()
    return int(cand[rng.choice(len(cand), p=q)])


class Qwen2:
    def __init__(self, folder, bits=None):
        import glob
        import mlx.core as mx
        from mlx_sd.ops import Weights
        self.cfg = json.load(open(os.path.join(folder, "config.json")))
        w = {}
        for f in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
            w.update(mx.load(f))
        self.w = Weights(w, dtype=mx.float16, bits=bits)
        for v in self.w.w.values():  # one layer at a time: a single big GPU job timed out on a busy 8 GB Mac
            mx.eval(v)
        c = self.cfg
        self.heads, self.kv_heads = c["num_attention_heads"], c["num_key_value_heads"]
        self.dim = c["hidden_size"]
        self.hd = self.dim // self.heads
        self.layers = c["num_hidden_layers"]
        self.eps = c.get("rms_norm_eps", 1e-6)
        self.theta = c.get("rope_theta", 1e6)
        self.out = self.w.w.get("lm_head.weight", self.w.w["model.embed_tokens.weight"])  # (tied in 0.5B / 1.5B)

    def __call__(self, ids, cache):
        """ids: (1, L) new tokens; cache: list of [k, v] per layer (filled in place). -> last position's logits."""
        import mlx.core as mx
        W = self.w
        b, n = ids.shape
        off = cache[0][0].shape[2] if cache[0][0] is not None else 0
        x = W.w["model.embed_tokens.weight"][ids]
        for i in range(self.layers):
            p = f"model.layers.{i}"
            h = mx.fast.rms_norm(x, W.w[p + ".input_layernorm.weight"], self.eps)
            q = W._lin(h, p + ".self_attn.q_proj").reshape(b, n, self.heads, self.hd).transpose(0, 2, 1, 3)
            k = W._lin(h, p + ".self_attn.k_proj").reshape(b, n, self.kv_heads, self.hd).transpose(0, 2, 1, 3)
            v = W._lin(h, p + ".self_attn.v_proj").reshape(b, n, self.kv_heads, self.hd).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, self.hd, traditional=False, base=self.theta, scale=1.0, offset=off)
            k = mx.fast.rope(k, self.hd, traditional=False, base=self.theta, scale=1.0, offset=off)
            if cache[i][0] is not None:
                k = mx.concatenate([cache[i][0], k], axis=2)
                v = mx.concatenate([cache[i][1], v], axis=2)
            cache[i] = [k, v]
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd),
                                                     mask="causal" if n > 1 else None)
            x = x + W._lin(o.transpose(0, 2, 1, 3).reshape(b, n, self.dim), p + ".self_attn.o_proj", bias=False)
            h = mx.fast.rms_norm(x, W.w[p + ".post_attention_layernorm.weight"], self.eps)
            g = W._lin(h, p + ".mlp.gate_proj", bias=False)
            x = x + W._lin(g * mx.sigmoid(g) * W._lin(h, p + ".mlp.up_proj", bias=False), p + ".mlp.down_proj", bias=False)
        x = mx.fast.rms_norm(x[:, -1], W.w["model.norm.weight"], self.eps)
        return (x @ self.out.T).astype(mx.float32)


class Writer:
    """The model + its tokenizer, kept loaded in the worker between prompts."""

    def __init__(self, folder, bits=None, block_file=None):
        from tokenizers import Tokenizer
        self.folder = folder
        self.tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self.model = Qwen2(folder, bits=bits)
        self.stop = {i for i in (self.tok.token_to_id("<|im_end|>"), self.tok.token_to_id("<|endoftext|>")) if i is not None}
        self.banned = self._foreign_ids(block_file)

    def _foreign_ids(self, block_file):
        """Vocabulary pieces in non-Latin scripts (kept out of the answer, as the PyTorch path does); worked out once
        and kept in block_file."""
        try:
            if block_file and os.path.exists(block_file):
                return np.asarray(json.load(open(block_file)), dtype=np.int64)
        except (OSError, ValueError):
            pass
        from postprocess.prompt_enhance import _foreign
        ids = [i for i in range(self.tok.get_vocab_size()) if any(_foreign(ch) for ch in self.tok.decode([i]))]
        if block_file:
            try:
                os.makedirs(os.path.dirname(block_file), exist_ok=True)
                json.dump(ids, open(block_file, "w"))
            except OSError:
                pass
        return np.asarray(ids, dtype=np.int64)

    def write(self, messages, max_tokens=150, temperature=0.8, top_p=0.92, rep=1.1, ngram=0, seed=None,
              progress=None, cancelled=lambda: False):
        import mlx.core as mx
        ids = self.tok.encode(chatml(messages), add_special_tokens=False).ids
        rng = np.random.default_rng(seed)
        cache = [[None, None] for _ in range(self.model.layers)]
        logits = self.model(mx.array([ids]), cache)
        history, seen, out = list(ids), set(ids), []
        vocab = self.model.out.shape[0]
        banned = self.banned[self.banned < vocab]
        for n in range(max_tokens):
            if cancelled():
                break
            mx.eval(logits)
            t = pick(np.array(logits[0]), seen, rng, temperature, top_p, rep, banned, ngram, history)
            if t in self.stop:
                break
            out.append(t)
            history.append(t)
            seen.add(t)
            if progress and (n + 1) % 15 == 0:
                progress(n + 1, max_tokens)
            logits = self.model(mx.array([[t]]), cache)
        return self.tok.decode(out, skip_special_tokens=True)
