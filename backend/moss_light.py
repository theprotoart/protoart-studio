"""⚡ MOSS-Image's light prompt reader: Qwen3.5-2B instead of the 9B, through a Plato's Key.

MOSS-Image reads the prompt with Qwen3.5-9B (its final, normalized hidden states for the chat-templated prompt). A
"Plato's Key" (Hazy Research's closed-form map; ComfyUI-PlatoKeys by Nynxz, Apache-2.0, keys in nynxz/PlatoKeys) is
one linear map, fitted once on many prompts, from Qwen3.5-2B's hidden states to the 9B's:

    9B ≈ (2B − mu_x) · Wᵀ + mu_y        (per token; both models share the tokenizer)

So the 2B (about 1.2 GB at 4-bit) reads the prompt and the key turns its answer into what MOSS-Image expects. It's
close, not the same (their held-out measure: 0.90 cosine per token), so it's a choice, not the default.

Runs in MOSS-Image's own Python (venv-moss): moss_image_mlx's reference Qwen3.5 layers and mlx-lm.
"""
import json
from pathlib import Path

REPO_2B = "Qwen/Qwen3.5-2B"
KEY_REPO = "nynxz/PlatoKeys"
KEY_FILE = "moss_image/qwen35_2b_to_qwen35_9b_moss_image_ridge.safetensors"
TAG = "plato-qwen35-2b"  # the prompt cache of the light reader is kept apart from the 9B's


def remap(weights):
    """Qwen/Qwen3.5-2B's keys ("model.language_model.…") -> the layout moss_image_mlx's sanitize reads
    ("language_model.…"); the vision tower and lm_head are left out by sanitize."""
    out = {}
    for k, v in weights.items():
        if k.startswith("model.language_model."):  # transformers' Qwen3_5ForConditionalGeneration
            k = k[len("model."):]
        elif k.startswith("language_model.model."):  # an older layout
            k = "language_model." + k[len("language_model.model."):]
        out[k] = v
    return out


def check_meta(meta):
    """The key must read what this reader gives (Qwen3.5-2B's last, normalized layer) and give MOSS-Image's 9B."""
    m = meta or {}
    if m.get("plato.target_preset") not in (None, "", "moss_image"):
        raise ValueError(f"this Plato's Key is for {m.get('plato.target_preset')}, not MOSS-Image")
    if str(m.get("plato.source_layer", "last")) != "last" or str(m.get("plato.source_layer_norm", "true")).lower() == "false":
        raise ValueError("this Plato's Key reads another layer of Qwen3.5-2B than the last (normalized) one")
    if str(m.get("plato.num_layers", "1")) not in ("1", ""):
        raise ValueError("this Plato's Key is a multi-layer one (for Krea 2), not MOSS-Image's")
    return True


def project(hidden, w, mu_x, mu_y):
    """(1, L, d_2B) -> (1, L, d_9B), in float32 like the reference, back to bfloat16."""
    import mlx.core as mx
    x = hidden.astype(mx.float32) - mu_x.astype(mx.float32)
    return (x @ w.astype(mx.float32).T + mu_y.astype(mx.float32)).astype(mx.bfloat16)


class LightReader:
    """The same calls as moss_image_mlx.text_encoder.TextEncoder (token_ids / encode), so the pipeline uses it as is."""

    def __init__(self, qwen_dir, key_path, bits=4):
        import mlx.core as mx
        from mlx_lm.models.qwen3_5 import Qwen3_5TextModel, TextModelArgs
        from moss_image_mlx import text_encoder as te
        from transformers import AutoTokenizer
        qwen_dir = Path(qwen_dir)
        config = json.loads((qwen_dir / "config.json").read_text())
        args = TextModelArgs.from_dict(config.get("text_config") or config)
        self.model = Qwen3_5TextModel(args)
        te._use_reference_layers(self.model, args)
        weights = {}
        for f in sorted(qwen_dir.glob("*.safetensors")):
            weights.update(mx.load(str(f)))
        weights = te.sanitize(remap(weights))
        # Read the weights from the disk on the CPU, one at a time, before the GPU touches them: read lazily inside
        # one big GPU job, a model on a slow external drive kept the GPU waiting until macOS's watchdog stopped it
        # ("GPU Timeout Error", the first try on an 8 GB Mac)
        with mx.stream(mx.cpu):
            for name in list(weights):
                mx.eval(weights[name])
        self.model.load_weights(list(weights.items()), strict=True)
        del weights
        if bits:  # 4 bits, the way MOSS-Image's own reader is made smaller (moss_image_mlx.quantize)
            from moss_image_mlx.quantize import quantize_text_encoder
            quantize_text_encoder(self.model, {"bits": int(bits), "group_size": 64, "mode": "affine"})
        # made smaller layer by layer (short GPU jobs), so the full-size copy can leave memory as it goes
        mx.eval(self.model.embed_tokens.parameters())
        for layer in self.model.layers:
            mx.eval(layer.parameters())
        mx.eval(self.model.norm.parameters())
        mx.clear_cache()
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(str(qwen_dir))
        k, meta = mx.load(str(key_path), return_metadata=True)
        self.meta = meta or {}
        check_meta(self.meta)
        self.w, self.mu_x, self.mu_y = k["weight"], k["mu_x"], k["mu_y"]
        if self.w.ndim != 2 or self.w.shape[1] != args.hidden_size:
            raise ValueError(f"this Plato's Key reads {self.w.shape[-1]}-wide states; Qwen3.5-2B's are {args.hidden_size}")
        self.strip = str(self.meta.get("plato.strip_prompt", "true")).lower() != "false"

    def token_ids(self, prompt, max_tokens=4096):
        # the same template as MOSS-Image's 9B reader (and the key's calibration): thinking on, generation prompt added
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt.strip() if self.strip else prompt}],
                                                  tokenize=False, add_generation_prompt=True, enable_thinking=True)
        return self.tokenizer(text, truncation=True, max_length=max_tokens)["input_ids"]

    def encode(self, prompt, max_tokens=4096):
        import mlx.core as mx
        ids = mx.array(self.token_ids(prompt, max_tokens))[None]
        out = project(self.model(ids), self.w, self.mu_x, self.mu_y)
        mx.eval(out)
        return out
