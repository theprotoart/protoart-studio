"""⚖️ Word weights for MOSS-Image: (red jacket:1.3) stronger, (hat:0.5) weaker, (glasses:0) left out.

MOSS-Image reads the prompt with a Qwen3.5 language model, which pays no attention to (word:1.3): it would read the
brackets and the number as words. And scaling a word's numbers in what the reader hands on does nothing either: the
picture model's 42 layers normalise every token back to the same size. What works (the idea of the ComfyUI nodes
"MOSS-Image Prompt Weight" in KJNodes and ComfyUI-MOSS-PromptWeight; this is Protoart Studio's own code) is to weight
the words inside the picture model's attention, where the picture's tokens look at the prompt's tokens:

  * weight above 1: the picture looks at those words more: log(weight) is added to their attention scores (×1.5 =
    half as much attention again, before the scores are shared out);
  * weight below 1: what those words pass on is scaled down (their attention values × weight); 0 leaves the words out,
    below 0 pushes away from them.

Only the prompt is weighted, never the negative prompt; the words are read without the brackets and numbers. The
weights apply in every layer, at every step. Brackets with no number, like a camera's "(85mm)", stay as they are.
"""
import math
import re

_WEIGHT = re.compile(r"\(([^()]+?):\s*([+-]?\d+(?:\.\d+)?)\s*\)")
LIMITS = (-1.0, 3.0)


def parse(text):
    """'a (red jacket:1.3) and a hat' -> ('a red jacket and a hat', [(2, 12, 1.3)]): the words without the weights,
    and where each weighted phrase is in them (character start, end, weight). Only (words:number) is a weight."""
    plain, spans, at = [], [], 0
    for m in _WEIGHT.finditer(text or ""):
        plain.append(text[at:m.start()])
        start = sum(len(p) for p in plain)
        words = m.group(1)
        plain.append(words)
        w = max(LIMITS[0], min(LIMITS[1], float(m.group(2))))
        if abs(w - 1.0) > 1e-6:
            spans.append((start, start + len(words), w))
        at = m.end()
    plain.append((text or "")[at:])
    return "".join(plain), spans


def has_weights(text):
    return bool(_WEIGHT.search(text or ""))


def token_weights(tokenizer, plain, spans, max_tokens=4096):
    """The weight of each token MOSS-Image reads for `plain` (the chat-templated prompt, as its text encoder tokenises
    it): 1.0 except the tokens of a weighted phrase."""
    text = tokenizer.apply_chat_template([{"role": "user", "content": plain}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
    base = text.find(plain)
    enc = tokenizer(text, truncation=True, max_length=max_tokens, return_offsets_mapping=True)
    out = [1.0] * len(enc["input_ids"])
    if base < 0:
        return out
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        for s, e, w in spans:
            if a < base + e and b > base + s and b > a:
                out[i] = w
    return out


def masks(weights):
    """Per-token weights -> (score bias, value scale) for the prompt's tokens."""
    bias = [math.log(w) if w > 1.0 else 0.0 for w in weights]
    scale = [w if w < 1.0 else 1.0 for w in weights]
    return bias, scale


# --- the patch on moss-image-mlx's picture model -------------------------------------------------------------------
STATE = {"weights": None, "length": None, "keys": None, "boost": False}  # set per picture; "keys": the masks for the current call
_PLAIN = {}


def _weighted(plain_fn):
    def attention(q, k, v, rope, heads):
        keys = STATE.get("keys")
        if keys is None or keys[0].shape[0] != q.shape[1]:
            return plain_fn(q, k, v, rope, heads)
        import mlx.core as mx
        bias, scale = keys
        b, n, dim = q.shape
        hd = dim // heads
        sin, cos = rope
        from moss_image_mlx.dit import rotate
        dt = v.dtype
        q2 = rotate(q.reshape(b, n, heads, hd), sin, cos).astype(dt).transpose(0, 2, 1, 3)
        k2 = rotate(k.reshape(b, n, heads, hd), sin, cos).astype(dt).transpose(0, 2, 1, 3)
        v2 = (v * scale.astype(dt)[None, :, None]).reshape(b, n, heads, hd).transpose(0, 2, 1, 3)
        if STATE.get("boost"):  # (only when a word is made stronger: a mask takes the slower attention path)
            out = mx.fast.scaled_dot_product_attention(q2, k2, v2, scale=hd ** -0.5,
                                                       mask=bias.astype(dt)[None, None, None, :])
        else:
            out = mx.fast.scaled_dot_product_attention(q2, k2, v2, scale=hd ** -0.5)
        return out.transpose(0, 2, 1, 3).reshape(b, n, dim)
    return attention


def install():
    """Patch the picture model's attention (as before while no weights are set) and its call (which sets the masks
    for the prompt's call, not the negative prompt's)."""
    import moss_image_mlx.dit as dit
    if not _PLAIN:
        _PLAIN["attention"], _PLAIN["attention32"] = dit.attention, dit._attention32
        dit.attention = _weighted(_PLAIN["attention"])
        dit._attention32 = _weighted(_PLAIN["attention32"])
    current = dit.MOSSImageTransformer.__call__
    if getattr(current, "_moss_weights", False):
        return
    inner = current

    def call(self, latents, timestep, context, *args, **kwargs):
        w = STATE.get("weights")
        if w is not None and context.shape[1] == STATE.get("length"):
            import mlx.core as mx
            n_img = latents.shape[2] * latents.shape[3]
            bias, scale = masks(w)
            STATE["keys"] = (mx.array([0.0] * n_img + bias, dtype=mx.float32),
                             mx.array([1.0] * n_img + scale, dtype=mx.float32))
        try:
            return inner(self, latents, timestep, context, *args, **kwargs)
        finally:
            STATE["keys"] = None

    call._moss_weights = True
    dit.MOSSImageTransformer.__call__ = call


def arm(weights, negative_length=None):
    """Weights for this picture's prompt. The prompt's call is told from the negative prompt's by its length; when
    both are the same length the weights are left off (and that's said) rather than weighting the negative too."""
    if weights is None or len(weights) == negative_length:
        STATE.update(weights=None, length=None)
        return weights is None
    STATE.update(weights=list(weights), length=len(weights), boost=any(w > 1.0 for w in weights))
    return True


def disarm():
    STATE.update(weights=None, length=None, keys=None)
