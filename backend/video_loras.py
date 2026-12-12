"""🎬 Your own LoRAs for the video model (MiniMax-H3): picked in Video → 🎚 LoRAs, in the LoRA folder like any other
(type MiniMax-H3, the family the picture model's LoRAs share: the same 50 blocks).

Two kinds:
  - a ⚡ speed-up LoRA (a "turbo" / few-step one from Civitai or Hugging Face, made for ComfyUI's MiniMax-H3 files, the
    same layout as the app's) used in place of the app's own 8-step turbo LoRA, at 8 steps;
  - any other LoRA (a style, a motion, a character) added on top, each at its own strength.
The model reads a LoRA's layers as "diffusion_model.<layer>.lora_A / lora_B / alpha" (h3_image_mlx.core.Weights.delta).
A file written another way (lora_down / lora_up, "transformer." or "model.diffusion_model.") is copied once into the
app's cache with those names; your file is never changed.
A LoRA marked adult (by its name, its training tags, Civitai, or your own mark in Models) works with a picture
(⭐ Reference, 🖼 Start, 🏁 End) too, but then the finished clip is checked as a face swap is: an explicit clip made
from a picture of someone isn't saved (that person never agreed to it). From words alone nothing changes.
"""
import json
import re
import struct
from pathlib import Path

import lora_fix

SPEED_RE = re.compile(r"(turbo|\d+[-_ ]?steps?|steps?[-_ ]?\d+|(?<![a-z])p?dm[ae]?d(?![a-z])|distill|lightning|"
                      r"(?<![a-z])lcm(?![a-z])|acc[-_ ]?lora)", re.I)
STEPS = 8          # a speed-up LoRA is run at 8 steps, as the app's own turbo LoRA (their pages say 6-8 or 4-8)
MAX_EXTRA = 4      # LoRAs on top of the speed-up one


def is_speed(name):
    """A speed-up (turbo / few-step) LoRA, by its name."""
    return bool(SPEED_RE.search(Path(str(name or "")).stem.replace(".", " ")))


# kohya / ai-toolkit names write the layer's dots as underscores ("lora_unet_blocks_0_attn_qkv_proj"); the model's
# own are "blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1" (left as they were, the LoRA was silently never used)
KOHYA_BLOCK = re.compile(r"^blocks_(\d+)_(attn|mlp)_([a-z0-9_]+?)(\.(?:lora_A|lora_B)\.weight|\.alpha)$")


def model_key(key):
    """A LoRA tensor's name as the video model reads it, or None for something that isn't a LoRA layer."""
    if key == "__metadata__":
        return None
    t = lora_fix.target(key)
    if not re.search(r"\.(lora_A|lora_B)\.weight$|\.alpha$", t):
        return None
    m = KOHYA_BLOCK.match(t)
    if m:
        t = f"blocks.{m.group(1)}.{m.group(2)}.{m.group(3)}{m.group(4)}"
    return "diffusion_model." + t


def needs_copy(head):
    keys = [k for k in head if k != "__metadata__"]
    return any(model_key(k) not in (None, k) for k in keys)


def ready(path, cache_dir):
    """The path the video model should read for this LoRA: the file itself, or a cached copy with its layers named
    the model's way. -> (path, layers) where layers is how many LoRA layers it has."""
    path = Path(path)
    head, start = lora_fix.read_header(path)
    layers = sum(1 for k in head if (model_key(k) or "").endswith(".lora_A.weight"))
    if not needs_copy(head):
        return str(path), layers
    st = path.stat()
    out = Path(cache_dir) / f"{path.stem}-h3names2-{int(st.st_mtime)}-{st.st_size}.safetensors"
    if out.exists():
        return str(out), layers
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = [(k, model_key(k)) for k in head if model_key(k)]
    new, off, seen = {}, 0, set()
    if "__metadata__" in head:
        new["__metadata__"] = head["__metadata__"]
    rows = []
    for k, nk in keep:
        if nk in seen:  # the same layer written twice: the first kept
            continue
        seen.add(nk)
        a, b = head[k]["data_offsets"]
        new[nk] = dict(head[k], data_offsets=[off, off + (b - a)])
        off += b - a
        rows.append(k)
    raw = json.dumps(new, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    tmp = out.with_suffix(".part")
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        dst.write(struct.pack("<Q", len(raw)))
        dst.write(raw)
        for k in rows:
            a, b = head[k]["data_offsets"]
            src.seek(start + a)
            left = b - a
            while left:
                chunk = src.read(min(left, 8 << 20))
                if not chunk:
                    raise ValueError(f"{path.name} ends early: the file may be damaged")
                dst.write(chunk)
                left -= len(chunk)
    tmp.replace(out)
    return str(out), layers


def is_adult(row, marks):
    """A LoRA row (loras.all_loras) that is adult by its name, its training tags, Civitai's mark or your own mark.
    (For this rule an automatic flag isn't undone by marking it safe: the clip made from a picture is still checked.)"""
    import nsfw
    name = row.get("name") or ""
    return bool(row.get("nsfw_auto") or nsfw.name_flag(name, Path(str(row.get("file") or "")).stem)
                or (marks or {}).get(name) is True)
