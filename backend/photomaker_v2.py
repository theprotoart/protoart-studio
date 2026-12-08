"""👤 PhotoMaker V2 (TencentARC, Apache-2.0): your person, from 1–4 photos, in any SDXL model — Create → 👤 Your person.

How it works (as PhotoMaker's own pipeline does, with plain diffusers around it):
  · each photo gives two things: its face identity (InsightFace antelopev2's glintr100 recognizer, the same file 👤 Keep the
    face / InstantID uses) and the whole photo seen by CLIP ViT-L/14;
  · the prompt names the person with a class word and the trigger word right after it ("a man img on a beach"); the class
    word is repeated twice per photo, and PhotoMaker's ID encoder fuses each copy's text embedding with the photos;
  · the first steps (Style strength) follow the prompt alone, then the person's embedding takes over, so the picture's
    layout and style come from the words and the face from the photos;
  · PhotoMaker also has a LoRA for SDXL's UNet: loaded like the app's own internal LoRAs.

Files: TencentARC/PhotoMaker-V2 photomaker-v2.bin (1.8 GB, a PyTorch pickle of tensors only). It's read once with
torch.load(weights_only=True) — which refuses anything but tensors — and kept as two .safetensors files; the .bin is then
deleted. The ID encoder below is PhotoMaker's model_v2.py and resampler.py (Apache-2.0, © THL A29 Limited, a Tencent
company), rewritten without einops. Licence: PhotoMaker Apache-2.0; InsightFace antelopev2 non-commercial research only.
"""
import hashlib
import math
import os
import re
import shutil
from pathlib import Path

REPO, FILE = "TencentARC/PhotoMaker-V2", "photomaker-v2.bin"
SHA256 = "0eeac57d7e09b95cee670a18e0d939ff303dd6f76d317c950bf584c6c9bdb8f5"
DOWNLOAD_GB = 1.8
TRIGGER = "img"
NUM_TOKENS = 2
MAX_PHOTOS = 4
CLASS_WORDS = ("man", "woman", "person", "boy", "girl", "child", "kid", "baby", "lady", "guy", "gentleman", "teenager",
               "teen", "people", "men", "women", "male", "female")
LICENCE = "PhotoMaker V2 (TencentARC): Apache-2.0; InsightFace antelopev2 (face identity): non-commercial research only"


# ------------------------------------------------------------------------------------------ files
def folder():
    import paths
    return Path(paths.HOME) / "weights" / "photomaker-v2"


def ready():
    d = folder()
    return (d / "id_encoder.safetensors").is_file() and (d / "lora.safetensors").is_file()


def lora_file():
    return str(folder() / "lora.safetensors")


def prepare(emit=None, allow_download=True):
    """Download photomaker-v2.bin once, check it, keep its two parts as .safetensors, delete the .bin."""
    if ready():
        return folder()
    if not allow_download:
        raise ValueError("PhotoMaker V2 isn't downloaded yet: connect to the internet once (1.8 GB).")
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file
    d = folder()
    tmp = d.parent / "photomaker-v2.download"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        if emit:
            emit({"type": "status", "msg": "Downloading PhotoMaker V2 (1.8 GB, one time)…"})
        path = hf_hub_download(REPO, FILE, local_dir=str(tmp))
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
        if h.hexdigest() != SHA256:
            raise ValueError("The PhotoMaker V2 download didn't match its published checksum: try again.")
        if emit:
            emit({"type": "status", "msg": "Unpacking PhotoMaker V2 (one time)…"})
        sd = torch.load(path, map_location="cpu", weights_only=True)  # (tensors only: anything else is refused)
        if set(sd) != {"id_encoder", "lora_weights"}:
            raise ValueError("That isn't a PhotoMaker V2 file.")
        part = d.with_name(d.name + ".part")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        save_file({k: v.contiguous() for k, v in sd["id_encoder"].items()}, str(part / "id_encoder.safetensors"))
        save_file({k: v.contiguous() for k, v in sd["lora_weights"].items()}, str(part / "lora.safetensors"))
        del sd
        shutil.rmtree(d, ignore_errors=True)
        part.rename(d)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # (the 1.8 GB .bin isn't kept)
    return d


# ------------------------------------------------------------------------------------------ the prompt
def split_prompt(prompt):
    """-> (prompt with the trigger, the class word). Adds the trigger after the first person word when it isn't there
    ("a woman on a beach" -> "a woman img on a beach"); with no person word, the picture is "a person img, …"."""
    p = str(prompt or "").strip()
    m = re.search(r"\b([A-Za-z]+)\s+" + TRIGGER + r"\b", p)
    if m:
        if len(re.findall(r"\b" + TRIGGER + r"\b", p)) > 1:
            raise ValueError(f"Write “{TRIGGER}” once, after the word for the person (e.g. “a man {TRIGGER}”).")
        return p, m.group(1)
    m = re.search(r"\b(" + "|".join(CLASS_WORDS) + r")\b", p, re.I)
    if m:
        return p[:m.end()] + f" {TRIGGER}" + p[m.end():], m.group(1)
    return (f"a person {TRIGGER}, " + p) if p else f"a person {TRIGGER}", "person"


def text_only(prompt_with_trigger):
    """The prompt without the trigger word: what the first steps follow."""
    return re.sub(r"\s*\b" + TRIGGER + r"\b", "", prompt_with_trigger).replace(" ,", ",").strip()


def id_prompt(prompt_with_trigger, class_word, photos):
    """The class word repeated twice per photo where "<class> img" was (PhotoMaker's expanded prompt)."""
    rep = " ".join([class_word] * (photos * NUM_TOKENS))
    return re.sub(r"\b" + re.escape(class_word) + r"\s+" + TRIGGER + r"\b", rep, prompt_with_trigger, count=1)


def class_mask(tokenizer, text, class_word, photos):
    """-> [77] booleans: where the repeated class word's tokens are (the run of photos × 2 copies)."""
    ids = tokenizer(text, padding="max_length", max_length=tokenizer.model_max_length, truncation=True).input_ids
    cls = tokenizer(class_word, add_special_tokens=False).input_ids
    if len(cls) != 1:
        raise ValueError(f"“{class_word}” isn't a single word for the model: use man, woman, person, boy or girl.")
    want = photos * NUM_TOKENS
    for i in range(len(ids) - want + 1):
        if all(t == cls[0] for t in ids[i:i + want]):
            return [i <= j < i + want for j in range(len(ids))]
    raise ValueError("The prompt is too long for PhotoMaker: shorten it (the person word must be in the first 70 words).")


# ------------------------------------------------------------------------------------------ the ID encoder (model_v2.py)
def _modules():
    import torch
    import torch.nn as nn
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    VISION = dict(hidden_size=1024, intermediate_size=4096, num_attention_heads=16, num_hidden_layers=24, patch_size=14,
                  projection_dim=768)

    class MLP(nn.Module):
        def __init__(self, in_dim, out_dim, hidden_dim, use_residual=True):
            super().__init__()
            self.layernorm = nn.LayerNorm(in_dim)
            self.fc1 = nn.Linear(in_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, out_dim)
            self.use_residual = use_residual
            self.act_fn = nn.GELU()

        def forward(self, x):
            r = x
            x = self.fc2(self.act_fn(self.fc1(self.layernorm(x))))
            return x + r if self.use_residual else x

    def feed_forward(dim, mult=4):
        return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, int(dim * mult), bias=False), nn.GELU(),
                             nn.Linear(int(dim * mult), dim, bias=False))

    class PerceiverAttention(nn.Module):
        def __init__(self, *, dim, dim_head=64, heads=8):
            super().__init__()
            self.dim_head, self.heads = dim_head, heads
            inner = dim_head * heads
            self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.to_q = nn.Linear(dim, inner, bias=False)
            self.to_kv = nn.Linear(dim, inner * 2, bias=False)
            self.to_out = nn.Linear(inner, dim, bias=False)

        def forward(self, x, latents):
            x, latents = self.norm1(x), self.norm2(latents)
            b, n, _ = latents.shape
            q = self.to_q(latents)
            k, v = self.to_kv(torch.cat((x, latents), dim=-2)).chunk(2, dim=-1)

            def heads(t):
                return t.view(t.shape[0], t.shape[1], self.heads, -1).transpose(1, 2)
            q, k, v = heads(q), heads(k), heads(v)
            scale = 1 / math.sqrt(math.sqrt(self.dim_head))
            w = (q * scale) @ (k * scale).transpose(-2, -1)
            w = torch.softmax(w.float(), dim=-1).type(w.dtype)
            return self.to_out((w @ v).permute(0, 2, 1, 3).reshape(b, n, -1))

    class FacePerceiverResampler(nn.Module):
        def __init__(self, *, dim, depth, dim_head, heads, embedding_dim, output_dim, ff_mult):
            super().__init__()
            self.proj_in = nn.Linear(embedding_dim, dim)
            self.proj_out = nn.Linear(dim, output_dim)
            self.norm_out = nn.LayerNorm(output_dim)
            self.layers = nn.ModuleList([nn.ModuleList([PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                                                        feed_forward(dim, ff_mult)]) for _ in range(depth)])

        def forward(self, latents, x):
            x = self.proj_in(x)
            for attn, ff in self.layers:
                latents = attn(x, latents) + latents
                latents = ff(latents) + latents
            return self.norm_out(self.proj_out(latents))

    class QFormerPerceiver(nn.Module):
        def __init__(self, id_dim, cross_dim, num_tokens, embedding_dim=1024, ratio=4):
            super().__init__()
            self.num_tokens, self.cross_dim = num_tokens, cross_dim
            self.token_proj = nn.Sequential(nn.Linear(id_dim, id_dim * ratio), nn.GELU(),
                                            nn.Linear(id_dim * ratio, cross_dim * num_tokens))
            self.token_norm = nn.LayerNorm(cross_dim)
            self.perceiver_resampler = FacePerceiverResampler(dim=cross_dim, depth=4, dim_head=128,
                                                              heads=cross_dim // 128, embedding_dim=embedding_dim,
                                                              output_dim=cross_dim, ff_mult=4)

        def forward(self, x, last_hidden_state):
            x = self.token_norm(self.token_proj(x).reshape(-1, self.num_tokens, self.cross_dim))
            return x + self.perceiver_resampler(x, last_hidden_state)

    class FuseModule(nn.Module):
        def __init__(self, embed_dim):
            super().__init__()
            self.mlp1 = MLP(embed_dim * 2, embed_dim, embed_dim, use_residual=False)
            self.mlp2 = MLP(embed_dim, embed_dim, embed_dim, use_residual=True)
            self.layer_norm = nn.LayerNorm(embed_dim)

        def forward(self, prompt_embeds, id_embeds, mask):
            """prompt_embeds [1, 77, 2048]; id_embeds [photos × 2, 2048]; mask [77] (photos × 2 True)."""
            pe = prompt_embeds[0].clone()
            tok = pe[mask]
            fused = self.mlp1(torch.cat([tok, id_embeds.to(tok.dtype)], dim=-1)) + tok
            fused = self.layer_norm(self.mlp2(fused))
            pe[mask] = fused.to(pe.dtype)
            return pe[None]

    class IDEncoder(CLIPVisionModelWithProjection):
        def __init__(self):
            super().__init__(CLIPVisionConfig(**VISION))
            self.fuse_module = FuseModule(2048)
            self.visual_projection_2 = nn.Linear(1024, 1280, bias=False)
            self.qformer_perceiver = QFormerPerceiver(512, 2048, NUM_TOKENS)

        def forward(self, pixels, prompt_embeds, mask, face_ids):
            """pixels [photos, 3, 224, 224]; face_ids [photos, 512] -> prompt_embeds with the person fused in."""
            hidden = self.vision_model(pixels)[0]
            ids = self.qformer_perceiver(face_ids, hidden).reshape(-1, 2048)  # photos × 2 tokens
            return self.fuse_module(prompt_embeds, ids, mask)

    return IDEncoder


def load_encoder(device, dtype):
    import torch
    from safetensors.torch import load_file
    enc = _modules()()
    missing, unexpected = enc.load_state_dict(load_file(str(folder() / "id_encoder.safetensors")), strict=False)
    missing = [k for k in missing if not k.endswith("position_ids")]  # (a buffer some versions save, some don't)
    unexpected = [k for k in unexpected if not k.endswith("position_ids")]
    if missing or unexpected:
        raise ValueError(f"PhotoMaker's ID encoder didn't load ({len(missing)} missing, {len(unexpected)} unexpected "
                         "layers): remove its folder in weights and let it download again.")
    return enc.to(device=device, dtype=dtype).eval().requires_grad_(False), torch


# ------------------------------------------------------------------------------------------ the person's embeddings
def embeddings(pipe, encoder, photos, face_ids, prompt, negative, do_cfg, device, dtype):
    """-> dict for one prompt: the text-only embeddings (first steps) and the person's (the rest).
    photos: PIL pictures; face_ids: [photos, 512] numpy (glintr100)."""
    import torch
    from transformers import CLIPImageProcessor
    with_trigger, cls = split_prompt(prompt)
    n = len(photos)
    expanded = id_prompt(with_trigger, cls, n)
    mask = class_mask(pipe.tokenizer_2, expanded, cls, n)
    if class_mask(pipe.tokenizer, expanded, cls, n) != mask:
        raise ValueError("PhotoMaker couldn't find the person word in the prompt: put it near the start.")
    with torch.no_grad():
        pe_id, npe, ppe, nppe = pipe.encode_prompt(expanded, device=device, num_images_per_prompt=1,
                                                   do_classifier_free_guidance=do_cfg, negative_prompt=negative or "")
        pe_txt = pipe.encode_prompt(text_only(with_trigger), device=device, num_images_per_prompt=1,
                                    do_classifier_free_guidance=False)[0]
        pixels = CLIPImageProcessor()(images=[p.convert("RGB") for p in photos], return_tensors="pt").pixel_values
        fused = encoder(pixels.to(device, dtype), pe_id.to(dtype), torch.tensor(mask, device=device),
                        torch.as_tensor(face_ids, device=device, dtype=dtype))
    return {"text": pe_txt, "person": fused.to(pe_id.dtype), "negative": npe, "pooled": ppe, "negative_pooled": nppe,
            "prompt_used": with_trigger}


def merge_step(style_pct, steps):
    """Style strength (10–50 %): the share of steps that follow the prompt alone before the person comes in."""
    s = max(0.0, min(0.6, float(20 if style_pct is None else style_pct) / 100))
    return max(0, min(steps - 1, int(s * steps)))
